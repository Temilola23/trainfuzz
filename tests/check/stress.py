"""False-positive stress for trainfuzz check: random correct setups (setups/random_setup.py) under random layouts,
rank counts, dtypes, clipping, optimizers and checkpoint resumes. Every result that is not "match" goes to a JSONL
file with its spec and arguments for triage; known() names the verified bugs and known upstream issues it can
recognize from the report alone.

    python tests/check/stress.py OUT.jsonl SEED0 COUNT       # inside the Docker image, multi-rank
"""

import json
import math
import os
import random
import sys
import time

from trainfuzz.check.cli import parse, run_check

SETUP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "setups", "random_setup.py")
LAYOUTS = ("fsdp2", "tp", "fsdp2+tp", "ddp", "none")


def gen(seed):
    """(spec, argv) for one random check."""
    rng = random.Random(seed)
    par = rng.choice(LAYOUTS)
    ranks = rng.choice((2, 4)) if par == "fsdp2+tp" else rng.choice((2, 3, 4))
    tpd = 2 if par == "fsdp2+tp" else ranks
    ck = rng.random() < 0.3
    load_par = rng.choice(LAYOUTS) if ck else None
    load_ranks = (rng.choice((2, 4)) if load_par == "fsdp2+tp" else rng.choice((2, 3, 4))) if ck else None
    uses_tp = "tp" in par or (load_par is not None and "tp" in load_par)
    kind = rng.choice(("mlp", "lm"))
    even = rng.random() < 0.7
    # tensor-parallel degree of each leg that uses TP; "even" widths divide by all of them
    degrees = [tpd] if "tp" in par else []
    if load_par and "tp" in load_par:
        degrees.append(2 if load_par == "fsdp2+tp" else load_ranks)
    lcm = math.lcm(*degrees) if degrees else 1

    def width():
        return lcm * rng.randint(1, 3) if uses_tp and even else rng.randint(1, 13)

    spec = dict(
        kind=kind,
        d=width() if kind == "mlp" else rng.choice((4, 6, 8)),
        widths=[width() for _ in range(rng.randint(1, 3))],
        act=rng.choice(("tanh", "gelu", "relu", "silu")),
        ln=rng.random() < 0.5,
        frozen=rng.choice((-1, -1, 0, 1, 2)),
        tied=kind == "lm" and not uses_tp and rng.random() < 0.5,
        vocab=rng.randint(8, 17),
        opt=rng.choice(("sgd", "adam", "adamw")),
        lr=rng.choice((1e-3, 1e-2, 1e-1)),
        momentum=rng.choice((0.0, 0.9)),
        wd=rng.choice((0.0, 0.01)),
        foreach=rng.choice((None, True, False)),
    )
    if kind == "mlp" and uses_tp:  # the model's input and output width are not sharded; keep them divisible anyway
        spec["d"] = lcm * rng.randint(1, 3) if even else spec["d"]
    steps = rng.choice((2, 3))
    argv = [SETUP, "--parallel", par, "--ranks", str(ranks), "--steps", str(steps)]
    argv += ["--dtype", rng.choice(("f64", "f64", "f32"))]
    clip = rng.choice((None, "2", "1", "inf"))
    if clip:
        argv += [f"--clip={clip}", "--max-norm", str(rng.choice((0.1, 1.0)))]
    if par == "fsdp2+tp" or load_par == "fsdp2+tp":
        argv += ["--tp", "2"]
    if ck:
        argv += ["--checkpoint", "1", "--load-parallel", load_par, "--load-ranks", str(load_ranks)]
    return spec, argv


def summary(r):
    d = r.get("diff") or {}
    out = dict(status=r["status"])
    if d:
        out.update({k: d.get(k) for k in ("step", "phase", "tensor", "note", "ref", "got", "max_rel") if k in d})
    for k in ("raised", "waiting", "ranks"):
        if r.get(k):
            out[k] = [{kk: str(v)[:200] for kk, v in x.items() if kk != "tb"} for x in r[k]]
    if r.get("msg"):
        out["msg"] = r["msg"][:400]
    return out


KNOWN = [  # (label, test on the summary)
    ("§15", lambda s: "self indexing axis dim should be positive" in json.dumps(s)),
    ("§30", lambda s: "infinity norm on an empty tensor" in json.dumps(s)),
    ("§9", lambda s: "require placement changes" in json.dumps(s)),  # a TP-sharded dim smaller than the degree
    ("#150336", lambda s: "must have same reduction dim" in json.dumps(s)),  # uneven TP shards in an MLP
    # the same with 3-D activations: the Linear's reshape of an uneven or empty TP shard raises on some ranks
    ("#150336", lambda s: "would remove or reshape sharded dimension" in json.dumps(s)),
    # §31 on a 2 x 2 mesh: the ranks with the (n, 0) TP shard raise in full_tensor() before the first step
    ("§31", lambda s: s["status"] == "hang" and "Expected cond to be True" in json.dumps(s.get("raised", []))),
    (  # FSDP2 over a TP shard that is empty in its other dim: full_tensor() hangs before the first step
        "§31",
        lambda s: (
            s["status"] == "hang"
            and not s.get("raised")
            and all(w["phase"] == "build" and "full_tensor" in (w["loc"] or "") for w in s.get("waiting", [{}]))
        ),
    ),
]


def known(s):
    return list(dict.fromkeys(k for k, f in KNOWN if f(s)))


def main(out, seed0, count):
    with open(out, "a") as f:
        for seed in range(seed0, seed0 + count):
            spec, argv = gen(seed)
            os.environ["TRAINFUZZ_TEST_RANDOM"] = json.dumps(spec)
            t = time.time()
            a = parse(argv + ["--timeout", "60"])
            r = run_check(dict(vars(a), par=a.parallel[0]), say=lambda s: None)
            s = summary(r)
            rec = dict(seed=seed, spec=spec, argv=argv[1:], secs=round(time.time() - t, 1), known=known(s), **s)
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            print(seed, r["status"], rec["known"], " ".join(argv[1:]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
