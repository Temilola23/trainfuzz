"""trainfuzz check: train the user's model sharded and in one process, compare every step.

Exit status: 0 every step matched, 1 a value differed, 2 a rank raised, hung or crashed, 3 the setup file or the
arguments cannot be checked."""

import argparse
import json
import math
import os
import shutil
import signal
import sys
import tempfile

from trainfuzz.check.setup import SetupError

PARALLEL = ("fsdp2", "tp", "fsdp2+tp", "ddp", "none")
EXIT = {"match": 0, "mismatch": 1, "error": 2, "hang": 2, "crash": 2, "setup": 3}
DESCRIPTION = """Train the model in SETUP.py for a few steps sharded across ranks and in one process, from the same
initial weights and batches, and compare the loss, gradients, parameters and optimizer state after every step.
SETUP.py defines build_model(), make_batch(step) and loss_fn(model, batch), and optionally make_optimizer(params),
tp_plan(model) and fsdp_units(model)."""


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(EXIT["setup"], f"{self.prog}: error: {message}\n")


def norm_type(s):
    v = float(s)
    if math.isnan(v) or v == 0:
        raise argparse.ArgumentTypeError(f"not a norm type: {s} (use 2, 1, inf or -inf)")
    return s


def parse(argv):
    ap = Parser(prog="trainfuzz check", description=DESCRIPTION)
    ap.add_argument("setup", metavar="SETUP.py")
    ap.add_argument(
        "--parallel",
        default="fsdp2",
        help="fsdp2, tp, fsdp2+tp, ddp or none (every rank trains the whole model on the whole batch); "
        "a comma-separated list checks each in turn (default fsdp2)",
    )
    ap.add_argument("--ranks", type=int, default=2, help="number of ranks (default 2)")
    ap.add_argument("--tp", type=int, default=2, help="tensor-parallel degree of fsdp2+tp (default 2)")
    ap.add_argument("--steps", type=int, default=3, help="optimizer steps (default 3)")
    ap.add_argument(
        "--dtype",
        choices=["f64", "f32", "bf16"],
        default="f64",
        help="dtype of the model and the floating-point batch tensors on both sides (default f64)",
    )
    ap.add_argument("--clip", type=norm_type, metavar="NORM_TYPE", help="clip_grad_norm_ before every step")
    ap.add_argument("--max-norm", type=float, default=1.0, help="max_norm of --clip (default 1.0)")
    ap.add_argument(
        "--checkpoint",
        type=int,
        metavar="K",
        help="save with torch.distributed.checkpoint after K steps, load into a fresh model on new ranks and "
        "train the remaining steps there",
    )
    ap.add_argument("--load-ranks", type=int, help="ranks that load the checkpoint (default --ranks)")
    ap.add_argument("--load-parallel", choices=PARALLEL, help="layout that loads the checkpoint (default --parallel)")
    ap.add_argument("--seed", type=int, default=0, help="torch.manual_seed before build_model() (default 0)")
    ap.add_argument("--timeout", type=float, default=300, help="seconds before a run counts as hung (default 300)")
    ap.add_argument("--rtol", type=float, help="relative tolerance (default by dtype)")
    ap.add_argument("--atol", type=float, help="absolute tolerance (default by dtype)")
    ap.add_argument("--json", metavar="PATH", help="also write the results as JSON")
    ap.add_argument("--keep", action="store_true", help="keep the run directory: rank logs and per-step states")
    ap.add_argument("--config", metavar="PATH", help="TOML config file or --pyproject for pyproject.toml")
    ap.add_argument(
        "--mp-param-dtype",
        choices=["f32", "f16", "bf16"],
        help="FSDP2 MixedPrecisionPolicy param_dtype (CPU not supported, skipped)",
    )
    ap.add_argument(
        "--mp-reduce-dtype",
        choices=["f32", "f16", "bf16"],
        help="FSDP2 MixedPrecisionPolicy reduce_dtype (CPU not supported, skipped)",
    )
    ap.add_argument(
        "--reshard-after-forward",
        action="store_true",
        help="FSDP2 reshard_after_forward=True (default False; CPU not supported, skipped)",
    )
    ap.add_argument(
        "--grad-accum",
        type=int,
        metavar="N",
        help="gradient accumulation: each step runs N micro-batches and sums gradients (default 1)",
    )
    ap.add_argument(
        "--tolerance-ignore",
        metavar="GLOB",
        action="append",
        help="tensor name glob pattern to ignore in comparison (use multiple times)",
    )
    ap.add_argument(
        "--per-tensor-tol",
        metavar="NAME=RTOL/ATOL",
        action="append",
        help="per-tensor tolerance override, e.g. fc1.weight=1e-5/1e-7 (use multiple times)",
    )
    ap.add_argument(
        "--fully-shard-kwargs",
        metavar="KEY=VALUE",
        action="append",
        help="pass-through kwargs for fully_shard, e.g. cpu_offload=False (use multiple times)",
    )
    a = ap.parse_args(argv)

    # Load config file if specified, merge with CLI args
    if a.config:
        from trainfuzz.check.config import load_toml_config, load_pyproject_config

        if a.config == "--pyproject":
            file_config = load_pyproject_config()
        else:
            file_config = load_toml_config(a.config)

        # Map config file keys to argparse attributes and merge
        for key in [
            "parallel", "ranks", "tp", "steps", "dtype", "clip", "max_norm", "checkpoint", "load_ranks",
            "load_parallel", "seed", "timeout", "rtol", "atol", "keep", "mp_param_dtype", "mp_reduce_dtype",
            "reshard_after_forward", "grad_accum",
        ]:
            config_val = file_config.get(key)
            if config_val is not None:
                current_val = getattr(a, key, None)
                # CLI args override config file (only if not default)
                if key == "keep":
                    if not current_val:
                        setattr(a, key, config_val)
                elif key == "reshard_after_forward":
                    if not current_val:
                        setattr(a, key, config_val)
                elif current_val is None or current_val == (1.0 if key == "max_norm" else None):
                    setattr(a, key, config_val)
        # Handle list-based config
        for key in ["tolerance_ignore", "per_tensor_tol", "fully_shard_kwargs"]:
            config_val = file_config.get(key)
            if config_val:
                current_val = getattr(a, key, None) or []
                setattr(a, key, current_val + (config_val if isinstance(config_val, list) else [config_val]))

    pars = a.parallel.split(",")
    for p in pars:
        if p not in PARALLEL:
            ap.error(f"--parallel {p}: choose from {', '.join(PARALLEL)}")
    a.parallel = pars
    if a.ranks < 1 or a.steps < 1 or a.tp < 1:
        ap.error("--ranks, --steps and --tp must be at least 1")
    if a.checkpoint is None:
        if a.load_ranks is not None or a.load_parallel is not None:
            ap.error("--load-ranks and --load-parallel need --checkpoint")
    elif not 1 <= a.checkpoint < a.steps:
        ap.error(f"--checkpoint K must be between 1 and --steps - 1 ({a.steps - 1}): the load needs steps after it")
    for par, n in [(p, a.ranks) for p in pars] + [(a.load_parallel, a.load_ranks)]:
        if par == "fsdp2+tp" and (n or a.ranks) % a.tp:
            ap.error(f"fsdp2+tp on {n or a.ranks} ranks: the rank count must divide by --tp {a.tp}")
    return a


def data_parallel(par, ranks, tp):
    return {"fsdp2": ranks, "ddp": ranks, "fsdp2+tp": ranks // tp}.get(par, 1)


def legs(c):
    """The worlds of one check: the run, or the run up to the checkpoint and the run that loads it."""
    k = c["checkpoint"]
    first = dict(ranks=c["ranks"], par=c["par"], steps=[0, k or c["steps"]], save=k is not None, load=False)
    if k is None:
        return [first]
    second = dict(ranks=c["load_ranks"] or c["ranks"], par=c["load_parallel"] or c["par"], steps=[k, c["steps"]])
    return [first, dict(second, save=False, load=True)]


def hang_result(rep, leg):
    raised = [r for r in rep if r.get("err")]
    waiting = [r for r in rep if not r.get("returned") and not r.get("err")]
    return dict(
        status="hang",
        leg=leg,
        raised=[dict(rank=r["rank"], phase=r.get("err_phase"), msg=r["err"]) for r in raised],
        waiting=[dict(rank=r["rank"], phase=r.get("phase"), loc=r.get("loc")) for r in waiting],
    )


def exit_name(rc):
    if rc is None:
        return None
    if rc < 0:
        try:
            return f"{signal.Signals(-rc).name} (signal {-rc})"
        except ValueError:
            return f"signal {-rc}"
    return f"exit code {rc}"


def crash_result(rep, rcs, leg):
    """A rank process died. rep: World.hang_report of the rank logs; rcs: exit codes when the death was seen (None for
    ranks still running, which were then killed)."""
    ranks = [
        dict(rank=x["rank"], exit=exit_name(rc), phase=x.get("phase"), err=x.get("err"), err_phase=x.get("err_phase"))
        for x, rc in zip(rep, rcs)
    ]
    return dict(status="crash", leg=leg, ranks=ranks, msg="a rank process exited")


def run_check(c, say=print):
    """c: one configuration (see main). Returns a result dict; result["status"] is a key of EXIT."""
    import torch

    from trainfuzz.check import compare, train
    from trainfuzz.check.setup import load_setup, validate
    from trainfuzz.dcp.runtime import DT
    from trainfuzz.dcp.world import World

    try:
        setup = load_setup(c["setup"])
        if setup.defaults:
            say(f"  using defaults for: {', '.join(setup.defaults)}")
        infos = [
            validate(setup, c["seed"], DT[c["dtype"]], data_parallel(leg["par"], leg["ranks"], c["tp"]), leg["par"])
            for leg in legs(c)
        ]
    except SetupError as e:
        return dict(status="setup", msg=str(e))
    rtol, atol = compare.tolerance(c["dtype"])
    rtol = c["rtol"] if c["rtol"] is not None else rtol
    atol = c["atol"] if c["atol"] is not None else atol
    tcfg = dict(dtype=c["dtype"], seed=c["seed"], clip=c["clip"], max_norm=c["max_norm"])
    try:
        init, ref = train.reference(setup, tcfg, c["steps"])
    except Exception as e:
        return dict(status="setup", msg=f"the single-process run raised: {type(e).__name__}: {e}")
    res = dict(status="match", rtol=rtol, atol=atol, steps=[], counts=compare.counts(ref[0]), defaults=setup.defaults)
    workdir = tempfile.mkdtemp(prefix="trainfuzz_check_", dir=os.environ.get("CK_ROOT") or None)
    res["dir"] = workdir
    # Gloo's own timeout must outlast the watchdog, or a rank waiting for one that raised reports a Gloo error
    os.environ["TRAINFUZZ_PG_TIMEOUT"] = str(int(c["timeout"]) + 600)
    ckpt = os.path.join(workdir, "ckpt")
    prev_state = None
    try:
        for i, leg in enumerate(legs(c)):
            d = os.path.join(workdir, f"run{i}")
            os.makedirs(d)
            s0, s1 = leg["steps"]
            verb = "loading on" if leg["load"] else "running"
            say(f"  {verb} {leg['par']}, {leg['ranks']} ranks, steps {s0}-{s1 - 1}")
            # DDP must be told about parameters that get no gradient, as a user would (find_unused_parameters)
            cmd = dict(tcfg, setup=setup.path, tp=c["tp"], dir=d, ckpt=ckpt, unused=bool(infos[i]["unused"]), **leg)
            try:
                world = World(leg["ranks"], os.path.join(d, "logs"), cov=False, module="trainfuzz.check.worker")
            except RuntimeError:
                return dict(res, status="crash", leg=i, ranks=[], msg=f"the ranks did not start; see {d}/logs")
            try:
                status, out = world.run(cmd, c["timeout"], err_grace=15, restart=False)
            finally:
                world.close()
            if status == "timeout":
                return dict(res, **hang_result(out or [], i))
            if status != "ok":
                rcs = (out or [{}])[0].get("rcs") or [None] * leg["ranks"]
                return dict(res, **crash_result(world.hang_report([0] * leg["ranks"], None), rcs, i))
            errs = [r for r in out if r["error"]]
            if errs:
                done = [r["rank"] for r in out if not r["error"]]
                return dict(
                    res,
                    status="error",
                    leg=i,
                    raised=[dict(rank=r["rank"], **r["error"]) for r in errs],
                    finished=done,
                )
            owners = torch.load(os.path.join(d, "owners.pt"), weights_only=False)
            if leg["load"]:
                got = torch.load(os.path.join(d, "load.pt"), weights_only=False)
                hs = [r["load"]["hashes"] for r in out]
                diff = None
                if out[0]["load"]["step"] != s0:
                    diff = dict(step=s0, phase="load", tensor="extra.step", ref=s0, got=out[0]["load"]["step"])
                # bitwise against what was saved, then against the single-process state at that step
                diff = diff or compare.compare_state(s0, "load", prev_state, got, hs, 0.0, 0.0, owners)
                if diff:
                    diff["ref_label"] = "saved"
                diff = diff or compare.compare_state(s0, "load", ref[s0 - 1]["state"], got, hs, rtol, atol, owners)
            else:
                got = torch.load(os.path.join(d, "init.pt"), weights_only=False)
                hs = [r["init"]["hashes"] for r in out]
                diff = compare.compare_state(s0, "init", init, got, hs, rtol, atol, owners)
            if diff:
                return dict(res, status="mismatch", leg=i, diff=diff)
            for s in range(s0, s1):
                rank_steps = [next(x for x in r["steps"] if x["step"] == s) for r in out]
                got = torch.load(os.path.join(d, f"s{s}.pt"), weights_only=False)
                res["steps"].append(dict(step=s, loss=rank_steps[0]["loss"], ref_loss=ref[s]["loss"]))
                diff = compare.compare_step(s, ref[s], got, rank_steps, rtol, atol, owners)
                if diff:
                    return dict(res, status="mismatch", leg=i, diff=compare.zero_grad_hint(diff, ref[s], atol))
                prev_state = got["state"]
        return res
    finally:
        if not c["keep"]:
            shutil.rmtree(workdir, ignore_errors=True)


def fmt(x):
    return f"{x:.6g}" if isinstance(x, float) else str(x)


def report(r, c):
    """The lines printed for one finished check."""
    out = []
    for s in r.get("steps", []):
        mark = "matched"
        if r["status"] == "mismatch" and r["diff"]["step"] == s["step"]:
            mark = "DIFFERS"
        out.append(f"  step {s['step']}  loss {fmt(s['loss'])}  (single process {fmt(s['ref_loss'])})  {mark}")
    st = r["status"]
    if st == "setup":
        out.append(f"setup error: {r['msg']}")
    elif st == "match":
        n = r["counts"]
        out.append(
            f"all {c['steps']} steps matched the single-process run: loss, {n['grads']} gradients, "
            f"{n['params']} parameters and buffers, {n['optim']} optimizer state tensors per step "
            f"(rtol {r['rtol']:g}, atol {r['atol']:g})"
        )
    elif st == "mismatch":
        d = r["diff"]
        what = d["tensor"] if d["phase"] in ("loss", "clip") else f"{d['phase']} of {d['tensor']}"
        label = d.get("ref_label", "single process")
        out.append(f"first difference: step {d['step']}, {what}")
        if "max_abs" in d:
            out.append(
                f"  max abs diff {d['max_abs']:.3g}, max rel diff {d['max_rel']:.3g} "
                f"(tolerance rtol {r['rtol']:g}, atol {r['atol']:g})"
            )
        if d.get("index") is not None and "got" in d:
            held = f", held by rank {d['rank']}" if d.get("rank") is not None else ""
            out.append(f"  worst element {d['index']}: {label} {fmt(d['ref'])}, sharded {fmt(d['got'])}{held}")
            if d.get("ranks"):
                rs = d["ranks"]
                where = f"rank {rs[0]}'s shard" if len(rs) == 1 else f"the shards of ranks {listing(rs)}"
                rep = " (each replicated on other ranks)" if d["replicas"] else ""
                out.append(f"  the elements outside the tolerance are in {where}{rep}")
        elif "got" in d:
            out.append(f"  {label} {fmt(d['ref'])}, sharded {fmt(d['got'])}")
        if d.get("local"):
            out.append(f"  loss on each rank's slice: {', '.join(fmt(x) for x in d['local'])}")
        if d.get("note"):
            out.append(f"  {d['note']}")
    elif st == "error":
        ranks = [x["rank"] for x in r["raised"]]
        who = "every rank" if not r["finished"] else "rank" + ("s " if len(ranks) > 1 else " ") + listing(ranks)
        out.append(f"error: {who} raised")
        for x in r["raised"]:
            out.append(f"  rank {x['rank']} at {x['phase']}: {x['msg']}")
        if r["finished"]:
            out.append(f"  ranks {listing(r['finished'])} finished without an error")
    elif st == "hang":
        raised, waiting = r["raised"], r["waiting"]
        if raised:
            out.append(
                f"hang: rank{'s' if len(raised) > 1 else ''} {listing([x['rank'] for x in raised])} raised and the "
                "others waited for it"
            )
        else:
            out.append(f"hang: no rank finished within {c['timeout']:g} s and none raised")
        for x in raised:
            out.append(f"  rank {x['rank']} at {x['phase']}: {x['msg']}")
        for x in waiting:
            out.append(f"  rank {x['rank']} at {x['phase']}, waiting in {x['loc'] or 'an unknown frame'}")
    else:
        died = [x for x in r.get("ranks", []) if x["exit"] and x["exit"] != "exit code 0"]
        if died:
            out.append("crash: " + ", ".join(f"rank {x['rank']} exited with {x['exit']}" for x in died))
        else:
            out.append(f"crash: {r['msg']}")
        for x in r.get("ranks", []):
            if x["err"]:
                out.append(f"  rank {x['rank']} at {x['err_phase']}: {x['err']}")
            elif x["exit"] and x["exit"] != "exit code 0":
                out.append(f"  rank {x['rank']} was at {x['phase'] or 'start-up'}")
            else:
                out.append(f"  rank {x['rank']} was running, at {x['phase'] or 'start-up'}")
    if r.get("dir") and c["keep"]:
        out.append(f"  run directory: {r['dir']}")
    return out


def listing(xs):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def main(argv=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    results, worst = [], 0
    for par in a.parallel:
        c = dict(vars(a), par=par)
        clip = f", clip {a.clip}-norm to {a.max_norm:g}" if a.clip else ""
        ck = ""
        if a.checkpoint:
            ck = f", checkpoint after step {a.checkpoint - 1} loaded on "
            ck += f"{a.load_parallel or par}, {a.load_ranks or a.ranks} ranks"
        print(f"trainfuzz check {a.setup}: {par} on {a.ranks} ranks, {a.steps} steps, {a.dtype}{clip}{ck}", flush=True)
        r = run_check(c, say=lambda s: print(s, flush=True))
        for ln in report(r, c):
            print(ln, flush=True)
        results.append(dict(config={k: c[k] for k in ("setup", "par", "ranks", "steps", "dtype", "clip")}, **r))
        worst = max(worst, EXIT[r["status"]])
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1, default=str)
    return worst
