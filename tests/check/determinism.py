"""Determinism of trainfuzz check: the example controls and one injected fault, each run N times. Every run must give
the same verdict and the same numbers (losses, and for the fault the reported difference) bit for bit.

    python tests/check/determinism.py [N]      # inside the Docker image; N defaults to 5
"""

import json
import os
import sys

from trainfuzz.check.cli import parse, run_check

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EX = os.path.join(ROOT, "examples", "check")
CASES = [(os.path.join(EX, f"{e}.py"), ["--ranks", "4", "--parallel", p], {}) for e in ("mlp", "gpt", "lora", "moe")
         for p in ("fsdp2", "tp", "fsdp2+tp", "ddp")]  # fmt: skip
CASES.append(
    (
        os.path.join(ROOT, "tests", "check", "setups", "mutate.py"),
        ["--ranks", "4", "--parallel", "fsdp2"],
        {"TRAINFUZZ_TEST_MUTATE": "update:1:1.001"},
    )
)


def fingerprint(r):
    """What a user reads: the verdict, every step's two losses, and the first difference."""
    return json.dumps(dict(status=r["status"], steps=r.get("steps"), diff=r.get("diff")), sort_keys=True, default=str)


def main(n):
    bad = 0
    for setup, argv, env in CASES:
        os.environ.pop("TRAINFUZZ_TEST_MUTATE", None)
        os.environ.update(env)
        a = parse([setup, *argv])
        prints = {fingerprint(run_check(dict(vars(a), par=a.parallel[0]), say=lambda s: None)) for _ in range(n)}
        status = json.loads(next(iter(prints)))["status"]
        same = len(prints) == 1
        bad += not same
        name = os.path.basename(setup) + " " + " ".join(argv) + (f" {env}" if env else "")
        verdict = "identical" if same else f"{len(prints)} different results"
        print(f"{name}\t{status}\t{verdict} in {n} runs", flush=True)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 5) else 0)
