"""Mutation testing of trainfuzz check's own code: each mutant breaks one thing check must do, and the check tests
must fail on it. A mutant that survives is a blind spot in the tests (or an equivalent change, said in its entry).

    python tests/check/mutation.py [NAME ...]     # inside the Docker image; prints one line per mutant

Each mutant runs on a fresh copy of src/ in a temporary directory: the host tests first, then the multi-rank
subset, both stopping at the first failure."""

import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
C, CLI, W, T, S = (f"trainfuzz/check/{f}.py" for f in ("compare", "cli", "worker", "train", "setup"))

# name: (file, old, new); old must occur exactly once
MUTANTS = {
    "skip-loss": (C, 'd = scalar_diff(step, "loss", "loss",', 'd = None and scalar_diff(step, "loss", "loss",'),
    "skip-grads": (C, "d = first_value_diff(step, rg, gg, rtol, atol, owners) or", "d = None and"),
    "skip-clip-norm": (C, 'if ref["gnorm"] is not None:', "if False:"),
    "skip-params": (C, 'for phase in ("param", "optim"):', 'for phase in ("optim",):'),
    "skip-optim": (C, 'for phase in ("param", "optim"):', 'for phase in ("param",):'),
    "ignore-buffers": (
        C,
        'rs = {k: v for k, v in ref["state"].items() if PHASE_OF[k[0]] == phase}',
        'rs = {k: v for k, v in ref["state"].items() if PHASE_OF[k[0]] == phase and k[0] != "b"}',
    ),
    "rank0-only": (
        C,
        "    for k in keys:\n        for r in range(1, len(rank_hashes)):",
        "    for k in []:\n        for r in []:",
    ),
    "ignore-sharded-only-keys": (C, "for k in list(ref) + [k for k in got if k not in ref]:", "for k in list(ref):"),
    "swap-ref-and-sharded": (
        C,
        "first_value_diff(step, rg, gg, rtol, atol, owners)",
        "first_value_diff(step, gg, rg, rtol, atol, owners)",
    ),
    "all-ranks-blamed": (C, 'own["tag"][excess > 0].unique()', 'own["tag"].unique()'),
    "tolerance-x10": (
        CLI,
        'rtol, atol = compare.tolerance(c["dtype"])',
        'rtol, atol = (10 * x for x in compare.tolerance(c["dtype"]))',
    ),
    "skip-last-step": (
        CLI,
        "            for s in range(s0, s1):\n                rank_steps",
        "            for s in range(s0, s1 - 1):\n                rank_steps",
    ),
    "skip-init": (CLI, 'diff = compare.compare_state(s0, "init", init, got, hs, rtol, atol, owners)', "diff = None"),
    "load-not-bitwise": (
        CLI,
        'diff = diff or compare.compare_state(s0, "load", prev_state, got, hs, 0.0, 0.0, owners)',
        "diff = diff",
    ),
    "load-rank0-only": (
        C,
        "return first_value_diff(step, ref, got, rtol, atol, owners, phase) or first_rank_diff(",
        "return first_value_diff(step, ref, got, rtol, atol, owners, phase) or None and first_rank_diff(",
    ),
    "no-hashes": (W, 'hashes={**hashes(rec["grads"], "g:"), **hashes(rec["state"])},', "hashes={},"),
    "local-loss": (W, "loss=lt.item() / W,", 'loss=rec["loss"],'),
    "flags-on-training-group": (W, "dist.all_gather(flags, flag, group=ctl)", "dist.all_gather(flags, flag)"),
    "ddp-ignores-unused": (T, "DDP(model, find_unused_parameters=find_unused)", "DDP(model)"),
    "no-rng-check": (S, "    if not same_value(*losses):", "    if False:"),
    "no-slice-mean-check": (S, "        if bad:\n", "        if False:\n"),
    "nan-unequal-norms": (
        C,
        'if not same_float(x["gnorm"], rank_steps[0]["gnorm"]):',
        'if x["gnorm"] != rank_steps[0]["gnorm"]:',
    ),
}

MULTIRANK = [  # the multi-rank tests each mutant runs, likeliest killers first
    "tests/check/test_check_multirank.py::test_examples_match_on_four_ranks[mlp-fsdp2]",
    "tests/check/test_check_multirank.py::test_examples_match_on_four_ranks[mlp-ddp]",
    "tests/check/test_check_multirank.py::test_loss_and_gradient_mutations",
    "tests/check/test_check_multirank.py::test_update_mutation_names_the_tensor_and_the_rank",
    "tests/check/test_check_multirank.py::test_update_mutation_under_ddp_is_a_rank_divergence",
    "tests/check/test_check_multirank.py::test_detection_threshold_follows_the_tolerance",
    "tests/check/test_check_multirank.py::test_a_change_in_one_place_is_reported_there",
    "tests/check/test_check_multirank.py::test_a_change_before_the_first_step_is_reported_in_the_initial_state",
    "tests/check/test_check_multirank.py::test_load_mutation",
    "tests/check/test_check_multirank.py::test_optimizer_state_changed_after_a_load_is_reported_in_the_load",
    "tests/check/test_check_multirank.py::test_a_model_with_unused_parameters_matches",
    "tests/check/test_check_multirank.py::test_one_rank_raising_is_a_hang_that_names_it",
    "tests/check/test_check_known.py::test_known_bug_is_reported_and_its_control_matches",
]


def pytest(src, args):
    env = dict(os.environ, PYTHONPATH=src)
    cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *args]
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    last = [ln for ln in (p.stdout + p.stderr).splitlines() if ln.strip()][-1:] or [""]
    failed = [ln.split(" ", 1)[1].split(" - ")[0] for ln in p.stdout.splitlines() if ln.startswith("FAILED ")]
    return p.returncode, (failed[0] if failed else last[0])


def run(name):
    tmp = tempfile.mkdtemp(prefix="mutant_")
    try:
        src = os.path.join(tmp, "src")
        shutil.copytree(os.path.join(ROOT, "src"), src)
        if name != "none":
            f, old, new = MUTANTS[name]
            path = os.path.join(src, f)
            text = open(path).read()
            assert text.count(old) == 1, (name, text.count(old))
            open(path, "w").write(text.replace(old, new))
        t = time.time()
        rc, why = pytest(src, ["tests/check/test_check_unit.py"])
        if rc == 0:
            rc, why = pytest(src, ["-m", "multirank", *MULTIRANK])
        verdict = "survived" if rc == 0 else "killed"
        return f"{name}\t{verdict}\t{time.time() - t:.0f}s\t{why}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    base = run("none")
    print(base, flush=True)
    if "\tsurvived\t" not in base:  # the unmutated code must pass, or no verdict below means anything
        sys.exit(1)
    for name in sys.argv[1:] or MUTANTS:
        print(run(name), flush=True)
