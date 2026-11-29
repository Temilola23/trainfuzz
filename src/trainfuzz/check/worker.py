"""One rank of a `trainfuzz check` run, started by dcp.world.World with the same protocol as dcp.worker: a ready
line, then one JSON command per stdin line and one JSON result per stdout line."""

import argparse
import datetime
import faulthandler
import json
import os
import signal
import sys
import traceback
import warnings


def first_line(e):
    msg = f"{type(e).__name__}: {(str(e).strip().splitlines() or [''])[0][:300]}"
    failures = getattr(e, "failures", None)  # DCP's CheckpointException: {rank: (exception, stack)}
    if failures:
        inner = next(iter(failures.values()))
        inner = inner[0] if isinstance(inner, tuple) else inner
        msg = f"{type(e).__name__}: {first_line(inner)}"
    return msg


def run(cmd, rank, W, ctl):
    """ctl: a second Gloo group for check's own collectives, so they never pair with a collective of the training
    when one rank has raised and the others are still in a step."""
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from trainfuzz.check import train
    from trainfuzz.check.setup import load_setup
    from trainfuzz.dcp.runtime import canon, gather, load_ckpt, save_ckpt, thash

    par, out_dir = cmd["par"], cmd["dir"]
    res = dict(rank=rank, steps=[], error=None)
    cur = {"phase": "setup"}

    def mark(phase):
        cur["phase"] = phase
        print(f"TRAINFUZZ_PHASE rank={rank} phase={phase}", file=sys.stderr, flush=True)

    def save(name, obj):
        if rank == 0:
            torch.save(obj, os.path.join(out_dir, name))

    def hashes(d, pfx=""):
        return {pfx + k: thash({k: v}) for k, v in d.items()}

    def on_step(s, rec):
        lt = torch.tensor([rec["loss"]], dtype=torch.float64)
        dist.all_reduce(lt, group=ctl)
        res["steps"].append(
            dict(
                step=s,
                loss=lt.item() / W,  # each data-parallel slice counts once per rank that holds it
                local_loss=rec["loss"],
                gnorm=rec["gnorm"],
                hashes={**hashes(rec["grads"], "g:"), **hashes(rec["state"])},
            )
        )
        save(f"s{s}.pt", dict(grads=rec["grads"], state=rec["state"]))

    def body():
        setup = load_setup(cmd["setup"])
        mark("build")
        mesh = None
        if par in ("fsdp2", "tp"):
            mesh = init_device_mesh("cpu", (W,))
        elif par == "fsdp2+tp":
            mesh = init_device_mesh("cpu", (W // cmd["tp"], cmd["tp"]), mesh_dim_names=("dp", "tp"))
        model = train.build(setup, cmd["seed"], cmd["dtype"])
        if cmd["load"]:  # everything the checkpoint must restore starts wrong
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(7.0)
                for b in model.buffers():
                    if b.is_floating_point():
                        b.add_(5.0)
        model = train.parallelize(setup, model, par, mesh, find_unused=cmd.get("unused", False))
        opt = train.make_optimizer(setup, model)
        dp, dpr = 1, 0
        if par in ("fsdp2", "ddp"):
            dp, dpr = W, rank
        elif par == "fsdp2+tp":
            dp, dpr = mesh.size(0), mesh.get_coordinate()[0]
        # which rank holds each element of a sharded parameter: the full tensor of a DTensor filled with the rank
        # number. With a Replicate placement too, it names one of the ranks that hold the element.
        from torch.distributed.tensor import DTensor, Replicate

        owners = {}
        for n, p in model.named_parameters():
            if isinstance(p, DTensor):
                tag = torch.full(p.to_local().shape, rank, dtype=torch.int32)
                full = DTensor.from_local(
                    tag, p.device_mesh, p.placements, run_check=False, shape=p.shape, stride=p.stride()
                ).full_tensor()
                reps = [isinstance(x, Replicate) for x in p.placements]
                if not all(reps):
                    owners[canon(n)] = dict(tag=full, replicas=any(reps))
        save("owners.pt", owners)
        s0, s1 = cmd["steps"]
        if cmd["load"]:
            mark("load")
            ex = load_ckpt({}, {}, {}, model, opt, cmd["ckpt"], rank)
            g = gather(model, opt)
            res["load"] = dict(step=int(ex["step"]), hashes=hashes(g))
            save("load.pt", g)
        else:
            g = gather(model, opt)
            res["init"] = dict(hashes=hashes(g))
            save("init.pt", g)
        train.run_steps(
            setup, model, opt, range(s0, s1), cmd, dp, dpr, mark=lambda s, sub: mark(f"step{s}:{sub}"), on_step=on_step
        )
        if cmd["save"]:
            mark("save")
            save_ckpt({}, {}, model, opt, cmd["ckpt"], s1, {})
            dist.barrier()

    try:
        body()
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # DCP's CheckpointException is a BaseException
        # World reads this line when the other ranks then hang (some ranks raise, the rest wait in a collective)
        print(f"TRAINFUZZ_ERR rank={rank} phase={cur['phase']} msg={first_line(e)}", file=sys.stderr, flush=True)
        print("TRAINFUZZ_TB " + traceback.format_exc().replace("\n", "\nTRAINFUZZ_TB "), file=sys.stderr, flush=True)
        res["error"] = dict(phase=cur["phase"], msg=first_line(e), tb=traceback.format_exc()[-3000:])
    # every rank reports whether it raised; a rank that is stuck in a collective never gets here, and World's
    # watchdog reports the hang instead
    flag = torch.tensor([1 if res["error"] else 0])
    flags = [torch.zeros(1, dtype=flag.dtype) for _ in range(W)]
    dist.all_gather(flags, flag, group=ctl)
    res["error_ranks"] = [r for r, f in enumerate(flags) if f.item()]
    return res


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    for a in ("--rank", "--world", "--port", "--cov"):
        ap.add_argument(a, type=int, default=1)
    ap.add_argument("--device", choices=["cpu"], default="cpu")
    args = ap.parse_args()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # the setup's own prints go to the rank log

    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{args.port}",
        rank=args.rank,
        world_size=args.world,
        # longer than the watchdog: a rank waiting for a rank that raised must still be waiting when World looks
        timeout=datetime.timedelta(seconds=int(os.environ.get("TRAINFUZZ_PG_TIMEOUT", 900))),
    )
    ctl = dist.new_group(backend="gloo")
    proto.write(json.dumps({"ready": True, "rank": args.rank}) + "\n")
    for ln in sys.stdin:
        cmd = json.loads(ln)
        if cmd.get("cmd") == "exit":
            break
        proto.write(json.dumps(run(cmd, args.rank, args.world, ctl)) + "\n")
    os._exit(0)


if __name__ == "__main__":
    main()
