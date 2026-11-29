"""Recall of trainfuzz check on the verified bugs that a training step can reach through what check runs (FSDP2, TP,
FSDP2 + TP, DDP, gradient clipping, optimizers, a DCP checkpoint). Each entry is a user-style setup in
examples/check/known_bugs/ with a control that changes one setting and must match.

    python tests/check/test_check_known.py     # prints the verdict of every bug and control on this torch build
"""

import os
import sys

import pytest
import torch

from trainfuzz.check.cli import parse, run_check

pytestmark = pytest.mark.multirank

BUGS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "examples", "check")
BUGS = os.path.join(BUGS, "known_bugs")
ON_2_14 = pytest.mark.skipif(not torch.__version__.startswith("2.14."), reason="known bug verified on 2.14.0")

# (§, setup, argv, expected status, where it shows, control: (env, argv))
KNOWN = [
    ("8", "fused_sgd.py", ["--ranks", "2"], "error", "step0:opt", ({"FUSED": "0"}, None)),
    ("9", "tp_rowwise_small_input.py", ["--parallel", "tp", "--ranks", "4"], "error", "step0:opt", ({"IN": "4"}, None)),
    (
        "11",
        "tp_loss_uneven_shards.py",
        ["--parallel", "tp", "--ranks", "2"],
        "mismatch",
        "0:loss",
        ({"LOSS": "manual"}, None),
    ),
    (
        "15",
        "tp_embedding_empty_shard.py",
        ["--parallel", "tp", "--ranks", "4"],
        "hang",
        "step0:fwd",
        ({"VOCAB": "8"}, None),
    ),
    (
        "25",
        "clip_inf_nan_off_rank0.py",
        ["--ranks", "4", "--clip", "inf"],
        "mismatch",
        "0:clip",
        ({}, ["--ranks", "4", "--clip", "2"]),
    ),
    (
        "26",
        "fused_adamw_noncontig_grad.py",
        ["--parallel", "tp", "--ranks", "2"],
        "mismatch",
        "0:param",
        ({"FUSED": "0"}, None),
    ),
    (
        "30",
        "clip_inf_empty_shard.py",
        ["--ranks", "4", "--clip", "inf"],
        "hang",
        "step0:clip",
        ({}, ["--ranks", "4", "--clip", "2"]),
    ),
    (
        "31",
        "fsdp2_tp_empty_dim.py",
        ["--parallel", "fsdp2+tp", "--ranks", "3", "--tp", "3"],
        "hang",
        "build",
        ({"HIDDEN": "3"}, None),
    ),
    (
        "34",
        "sp_sgd_momentum_checkpoint.py",
        ["--parallel", "tp", "--ranks", "2", "--steps", "2", "--checkpoint", "1"],
        "error",
        "save",
        ({"OPT": "adamw"}, None),
    ),
    ("72", "tp_mse_loss.py", ["--parallel", "tp", "--ranks", "2"], "mismatch", "0:grad", ({"MSE": "manual"}, None)),
    (
        "74",
        "ddp_buffer_odd_stride.py",
        ["--parallel", "ddp", "--ranks", "2"],
        "error",
        "step0:fwd",
        ({"CANON": "1"}, None),
    ),
]


def check(setup, argv, env=None):
    a = parse([os.path.join(BUGS, setup), *argv, "--timeout", "120"])
    old = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        return run_check(dict(vars(a), par=a.parallel[0]), say=lambda s: None)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k)
            else:
                os.environ[k] = v


def where(r):
    """Where a failing check says the bug showed: 'step:phase' of a difference, else the phase a rank raised in or
    the ranks waited in."""
    if r["status"] == "mismatch":
        return f"{r['diff']['step']}:{r['diff']['phase']}"
    xs = r.get("raised") or r.get("waiting") or []
    return (xs[0].get("phase") if xs else None) or ""


@ON_2_14
@pytest.mark.parametrize("sec, setup, argv, status, at, control", KNOWN, ids=[k[0] for k in KNOWN])
def test_known_bug_is_reported_and_its_control_matches(sec, setup, argv, status, at, control):
    r = check(setup, argv)
    assert (r["status"], where(r)) == (status, at), r
    env, cargv = control
    c = check(setup, cargv or argv, env)
    assert c["status"] == "match", c


if __name__ == "__main__":
    print(f"torch {torch.__version__}")
    for sec, setup, argv, _, _, (env, cargv) in KNOWN:
        r, c = check(setup, argv), check(setup, cargv or argv, env)
        print(f"§{sec}\t{setup}\t{' '.join(argv)}\t{r['status']} at {where(r)}\tcontrol: {c['status']}", flush=True)
    sys.exit(0)
