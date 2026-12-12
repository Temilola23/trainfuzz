"""trainfuzz check on the host: setup loading and validation, arguments, the reference run, the comparison and the
report. Real ranks are in test_check_multirank.py."""

import math
import os
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

from trainfuzz.check import compare, train
from trainfuzz.check.cli import EXIT, parse, report
from trainfuzz.check.setup import SetupError, load_setup, local_batch, validate

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EX = os.path.join(ROOT, "examples", "check")
CFG = dict(dtype="f64", seed=0, clip=None, max_norm=1.0)

GOOD = """
import torch, torch.nn as nn, torch.nn.functional as F
def build_model():
    return nn.Linear(4, 2)
def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, 4, generator=g), torch.randn(8, 2, generator=g)
def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)
"""


def write(tmp_path, src, name="setup.py"):
    p = tmp_path / name
    p.write_text(src)
    return str(p)


def test_every_example_loads_and_validates():
    for f in ("mlp", "gpt", "lora", "moe"):
        s = load_setup(os.path.join(EX, f + ".py"))
        assert s.tp_plan is not None
        for par, dp in (("fsdp2", 4), ("tp", 1), ("fsdp2+tp", 2), ("ddp", 2), ("none", 1)):
            validate(s, 0, torch.float64, dp, par)
    assert load_setup(os.path.join(EX, "mlp.py")).make_optimizer is None
    assert load_setup(os.path.join(EX, "gpt.py")).make_optimizer is not None


@pytest.mark.parametrize(
    "src, msg",
    [
        ("x = 1", "defines no build_model()"),
        (GOOD.replace("def make_batch(step):", "def make_batch():"), "check calls make_batch(step)"),
        (GOOD + "\ntp_plan = {}\n", "tp_plan in"),
        ("raise ValueError('boom')", "failed to import: ValueError: boom"),
    ],
)
def test_load_setup_rejects(tmp_path, src, msg):
    with pytest.raises(SetupError, match=msg.replace("(", r"\(").replace(")", r"\)")):
        load_setup(write(tmp_path, src))


def test_load_setup_accepts_misnamed_loss_fn_with_default(tmp_path):
    """If loss_fn is missing (even if 'loss' is defined with wrong name), use default loss_fn."""
    src = GOOD.replace("def loss_fn(model, batch):", "def loss(model, batch):")
    path = write(tmp_path, src)
    s = load_setup(path)
    assert "loss_fn" in s.defaults  # loss_fn was generated as default


def test_load_setup_paths(tmp_path):
    with pytest.raises(SetupError, match="no such file"):
        load_setup(str(tmp_path / "missing.py"))
    with pytest.raises(SetupError, match="ending in .py"):
        load_setup(write(tmp_path, GOOD, "setup.txt"))
    # a setup file may import a module next to it
    (tmp_path / "helper_mod_for_check.py").write_text("D = 4\n")
    s = load_setup(write(tmp_path, "import helper_mod_for_check\n" + GOOD))
    assert s.mod.helper_mod_for_check.D == 4


def edit(*pairs):
    src = GOOD
    for a, b in pairs:
        assert a in src
        src = src.replace(a, b)
    return src


B6 = (("torch.randn(8, 4", "torch.randn(6, 4"), ("torch.randn(8, 2", "torch.randn(6, 2"))
DROPOUT = ("return nn.Linear(4, 2)", "return nn.Sequential(nn.Linear(4, 2), nn.Dropout(0.5))")
BN = ("return nn.Linear(4, 2)", "return nn.Sequential(nn.Linear(4, 2), nn.BatchNorm1d(2))")
SUM = ("F.mse_loss(model(x), y)", "F.mse_loss(model(x), y, reduction='sum')")
# the loss value is a mean over samples, the gradient is not: the term's gradient scales with the batch
BATCH_TERM = ("F.mse_loss(model(x), y)", "F.mse_loss(model(x), y) + (model(x).sum() - model(x).sum().detach())")


@pytest.mark.parametrize(
    "src, dp, par, msg",
    [
        (edit(("return nn.Linear(4, 2)", "N.append(1); return nn.Linear(4, 1 + len(N))"),
              ("def build", "N = []\ndef build")),
         1, "fsdp2", "different weights for the same seed"),
        (edit(("manual_seed(step)", "manual_seed(int(torch.randint(9, ())))")),
         1, "fsdp2", "different data on two calls"),
        (edit(("torch.randn(8, 4", "torch.randn(6, 4")), 4, "fsdp2", "different sizes in dim 0"),
        (edit(("torch.randn(8, 4", "torch.randn(6, 4")), 1, "fsdp2", r"loss_fn\(model, batch\) raised .*RuntimeError"),
        (edit(*B6), 4, "ddp", "batch size 6 does not divide by the 4 data-parallel ranks"),
        (edit(*B6), 2, "ddp", None),
        (edit(("x, y = batch", "x, y = batch; return model(x).sum(0)")), 1, "none", "one-element tensor that requires"),
        (edit(("nn.Linear(4, 2)", "nn.Linear(4, 2).requires_grad_(False)")), 1, "none", "no trainable parameters"),
        (GOOD, 1, "tp", "needs tp_plan"),
        (GOOD, 3, "fsdp2", "batch size 8 does not divide by the 3"),
        (GOOD, 4, "fsdp2", None),
        (edit(DROPOUT), 1, "none", "draws random numbers"),
        (edit(BN), 2, "ddp", r"not a mean over the samples.*BatchNorm \(1\) normalizes over the rank's slice"),
        (edit(BN), 1, "none", None),
        (edit(SUM), 4, "fsdp2", "the loss of batch 0 is .*, but the mean of the losses of its 4 slices is"),
        (edit(SUM), 1, "none", None),
        (edit(BATCH_TERM), 2, "ddp", "the gradient of weight on batch 0 differs from the mean"),
    ],
    ids=["nondeterministic-init", "nondeterministic-batch", "ragged-batch", "user-code-raises", "batch-6-on-4",
         "batch-6-on-2", "loss-not-scalar", "frozen", "tp-without-plan", "batch-8-on-3", "ok", "dropout",
         "batchnorm-dp2", "batchnorm-dp1", "sum-loss-dp4", "sum-loss-dp1", "whole-batch-term"],
)  # fmt: skip
def test_validate(tmp_path, src, dp, par, msg):
    s = load_setup(write(tmp_path, src))
    if msg is None:
        validate(s, 0, torch.float64, dp, par)
    else:
        with pytest.raises(SetupError, match=msg):
            validate(s, 0, torch.float64, dp, par)


def test_validate_names_the_parameters_with_no_gradient(tmp_path):
    src = edit(("return nn.Linear(4, 2)", "return nn.ModuleDict(dict(a=nn.Linear(4, 2), b=nn.Linear(3, 3)))"),
               ("model(x)", "model['a'](x)"))  # fmt: skip
    assert validate(load_setup(write(tmp_path, src)), 0, torch.float64, 2, "ddp") == dict(unused=["b.weight", "b.bias"])
    assert validate(load_setup(write(tmp_path, GOOD)), 0, torch.float64, 2, "ddp") == dict(unused=[])


def test_local_batch_splits_dim0_and_casts_floats_only():
    x = torch.arange(8.0).reshape(8, 1)
    ids = torch.arange(8)
    b = local_batch({"x": x, "ids": ids, "meta": (x, "tag")}, torch.float64, dp=4, dpr=1)
    assert b["x"].dtype == torch.float64 and b["x"].flatten().tolist() == [2.0, 3.0]
    assert b["ids"].dtype == torch.int64 and b["ids"].tolist() == [2, 3]
    assert isinstance(b["meta"], tuple) and b["meta"][1] == "tag"
    assert local_batch(x, torch.float32).shape == (8, 1)  # dp=1: the whole batch


def test_parse_defaults_and_lists():
    a = parse(["s.py"])
    assert (a.parallel, a.ranks, a.steps, a.dtype, a.clip, a.checkpoint) == (["fsdp2"], 2, 3, "f64", None, None)
    a = parse(["s.py", "--parallel", "fsdp2,tp", "--clip", "inf", "--checkpoint", "2", "--load-ranks", "4"])
    assert a.parallel == ["fsdp2", "tp"] and float(a.clip) == math.inf and a.load_ranks == 4
    assert float(parse(["s.py", "--clip=-inf"]).clip) == -math.inf


def test_config_file_sets_defaults_and_flags_win(tmp_path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "x"\n\n[tool.trainfuzz.check]\nparallel = "fsdp2,tp"\nranks = 4\nsteps = 5\n'
        'dtype = "f32"\nclip = "inf"\nkeep = true\ntolerance-ignore = ["*.bias"]\n'
    )
    a = parse(["s.py", "--config", str(pyproject)])
    assert (a.parallel, a.ranks, a.steps, a.dtype, float(a.clip), a.keep) == (
        ["fsdp2", "tp"],
        4,
        5,
        "f32",
        math.inf,
        True,
    )
    assert a.tolerance_ignore == ["*.bias"]
    a = parse(["s.py", "--config", str(pyproject), "--ranks", "2", "--parallel", "ddp", "--tolerance-ignore", "x"])
    assert (a.parallel, a.ranks, a.steps) == (["ddp"], 2, 5) and a.tolerance_ignore == ["*.bias", "x"]
    plain = tmp_path / "check.toml"
    plain.write_text("steps = 7\n")
    assert parse(["s.py", "--config", str(plain)]).steps == 7


@pytest.mark.parametrize(
    "toml", ["rankz = 4\n", 'dtype = "f16"\n', 'parallel = "fsdp3"\n', "ranks = 0\n", "steps = \n"]
)
def test_config_file_errors_exit_3(tmp_path, toml):
    p = tmp_path / "check.toml"
    p.write_text(toml)
    with pytest.raises(SystemExit) as e:
        parse(["s.py", "--config", str(p)])
    assert e.value.code == EXIT["setup"]


@pytest.mark.parametrize(
    "argv",
    [
        ["s.py", "--parallel", "fsdp3"],
        ["s.py", "--checkpoint", "3"],  # needs a step after the load
        ["s.py", "--checkpoint", "0"],
        ["s.py", "--load-ranks", "2"],
        ["s.py", "--parallel", "fsdp2+tp", "--ranks", "3"],
        ["s.py", "--checkpoint", "1", "--load-parallel", "fsdp2+tp", "--load-ranks", "3"],
        ["s.py", "--clip", "0"],
        ["s.py", "--clip", "two"],
        ["s.py", "--ranks", "0"],
    ],
)
def test_parse_rejects_with_exit_3(argv, capsys):
    with pytest.raises(SystemExit) as e:
        parse(argv)
    assert e.value.code == EXIT["setup"] == 3


def test_reference_is_deterministic_and_clips():
    s = load_setup(os.path.join(EX, "mlp.py"))
    init, a = train.reference(s, CFG, 2)
    _, b = train.reference(s, CFG, 2)
    assert compare.compare_step(1, a[1], b[1], [summary(b[1])], 0.0, 0.0, {}) is None
    assert a[0]["gnorm"] is None and set(a[0]["grads"]) == {"fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias"}
    _, c = train.reference(s, dict(CFG, clip="inf"), 2)
    want = max(g.abs().max().item() for g in c[0]["grads"].values())
    assert math.isclose(c[0]["gnorm"], want)
    assert compare.counts(a[0]) == dict(grads=4, params=4, optim=12)  # AdamW: step, exp_avg, exp_avg_sq


def test_fsdp_units_default_inner_first_and_override():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(2, 2), nn.ReLU()) for _ in range(2))
            self.head = nn.Linear(2, 2)

    m = M()
    s = load_setup(os.path.join(EX, "mlp.py"))
    units = train.fsdp_units(s, m)
    # the Linear inside each Sequential before the Sequential itself; ReLU (no parameters) and head are skipped
    assert units == [m.blocks[1][0], m.blocks[0][0], m.blocks[0], m.blocks[1]]
    s.fsdp_units = lambda model: [model.head]
    assert train.fsdp_units(s, m) == [m.head]


def summary(rec, **kw):
    return dict(dict(loss=rec["loss"], local_loss=rec["loss"], gnorm=rec["gnorm"], hashes={}), **kw)


def ref_step():
    s = load_setup(os.path.join(EX, "mlp.py"))
    _, recs = train.reference(s, CFG, 1)
    return recs[0]


def clone(rec):
    grads = {k: v.clone() for k, v in rec["grads"].items()}
    return dict(rec, grads=grads, state={k: v.clone() for k, v in rec["state"].items()})


def test_compare_step_reports_the_first_difference_in_order():
    ref = ref_step()
    rt, at = compare.tolerance("f64")
    assert (rt, at) == (1e-7, 1e-9)
    got = clone(ref)
    assert compare.compare_step(0, ref, got, [summary(ref)], rt, at, {}) is None
    # optimizer state and a parameter differ: the parameter comes first
    got["state"]["o:fc1.weight:exp_avg"] += 1.0
    got["state"]["p:fc2.bias"][3] += 1e-3
    d = compare.compare_step(0, ref, got, [summary(ref)], rt, at, {})
    assert (d["phase"], d["tensor"], d["index"]) == ("param", "fc2.bias", [3])
    # a gradient comes before both, and a loss before everything
    got["grads"]["fc2.weight"][1, 2] *= 1.01
    d = compare.compare_step(0, ref, got, [summary(ref)], rt, at, {})
    assert (d["phase"], d["tensor"], d["index"]) == ("grad", "fc2.weight", [1, 2])
    assert math.isclose(d["max_rel"], 0.01, rel_tol=1e-6)
    d = compare.compare_step(0, ref, got, [summary(ref, loss=ref["loss"] * (1 + 1e-6))], rt, at, {})
    assert d["phase"] == "loss" and math.isclose(d["max_rel"], 1e-6, rel_tol=1e-3)


def test_compare_step_tolerance_edges():
    ref = ref_step()
    rt, at = compare.tolerance("f64")
    got = clone(ref)
    w = ref["grads"]["fc1.weight"]
    got["grads"]["fc1.weight"] = w * (1 + 0.5 * rt)  # inside the tolerance
    assert compare.compare_step(0, ref, got, [summary(ref)], rt, at, {}) is None
    got["grads"]["fc1.weight"] = w * (1 + 2 * rt)
    assert compare.compare_step(0, ref, got, [summary(ref)], rt, at, {})["tensor"] == "fc1.weight"
    got["grads"]["fc1.weight"] = w.clone()
    got["grads"]["fc1.weight"][0, 0] = math.nan  # NaN on one side only
    d = compare.compare_step(0, ref, got, [summary(ref)], rt, at, {})
    assert d["index"] == [0, 0] and d["max_abs"] == math.inf
    del got["grads"]["fc1.weight"]
    assert compare.compare_step(0, ref, got, [summary(ref)], rt, at, {})["note"] == "missing from the sharded run"


def test_compare_step_names_the_rank_and_the_ranks_with_differences():
    ref = ref_step()
    got = clone(ref)
    w = got["grads"]["fc1.weight"]  # (64, 16), rows split 16 per rank over 4 ranks
    w[20:22] *= 1.001
    tag = torch.arange(4, dtype=torch.int32).repeat_interleave(16)[:, None].expand(64, 16)
    owners = {"fc1.weight": dict(tag=tag, replicas=False)}
    d = compare.compare_step(0, ref, got, [summary(ref)], 1e-7, 1e-9, owners)
    assert d["rank"] == 1 and d["ranks"] == [1] and 20 <= d["index"][0] < 22
    lines = report(dict(status="mismatch", diff=d, rtol=1e-7, atol=1e-9, steps=[]), dict(keep=False))
    assert lines[0] == "first difference: step 0, grad of fc1.weight"
    assert "held by rank 1" in lines[2] and lines[3] == "  the elements outside the tolerance are in rank 1's shard"


def test_compare_step_cross_rank_views():
    ref = ref_step()
    hs = {"g:fc1.weight": "a", "p:fc1.weight": "b", "o:fc1.weight:step": "c"}
    ranks = [summary(ref, hashes=hs), summary(ref, hashes=hs), summary(ref, hashes=dict(hs, **{"p:fc1.weight": "x"}))]
    d = compare.compare_step(0, ref, clone(ref), ranks, 1e-7, 1e-9, {})
    assert (d["phase"], d["tensor"], d["rank"]) == ("param", "fc1.weight", 2)
    ranks[1] = summary(ref, hashes=hs, gnorm=1.0)
    ref = dict(ref, gnorm=0.5)
    ranks[0]["gnorm"] = ranks[2]["gnorm"] = 0.5
    d = compare.compare_step(0, ref, clone(ref), ranks, 1e-7, 1e-9, {})
    assert (d["phase"], d["rank"]) == ("clip", 1)


def test_zero_gradient_hint_keeps_the_verdict():
    ref = ref_step()
    got = clone(ref)
    got["state"]["p:fc2.bias"] += 1e-3
    d = compare.compare_step(0, ref, got, [summary(ref)], 1e-7, 1e-9, {})
    assert compare.zero_grad_hint(d, ref, 1e-9) == d  # an ordinary gradient: no note
    ref["grads"]["fc2.bias"] = torch.full_like(ref["grads"]["fc2.bias"], 1e-12)
    h = compare.zero_grad_hint(d, ref, 1e-9)
    assert h["tensor"] == "fc2.bias" and "zero up to rounding" in h["note"] and "--dtype f64" in h["note"]
    g = dict(d, phase="grad")
    assert compare.zero_grad_hint(g, ref, 1e-9) == g  # only parameter and optimizer-state differences


def test_tensor_names():
    assert compare.tensor_name("g:blocks.0.attn.q.weight") == "blocks.0.attn.q.weight"
    assert compare.tensor_name("o:fc1.weight:exp_avg_sq") == "fc1.weight (exp_avg_sq)"
    assert compare.tensor_name("b:bn.running_mean") == "bn.running_mean (buffer)"


def test_report_errors_and_hangs():
    c = dict(keep=False, timeout=300.0, steps=3)
    r = dict(
        status="hang",
        raised=[dict(rank=3, phase="step0:clip", msg="RuntimeError: empty")],
        waiting=[dict(rank=0, phase="step0:clip", loc="clip_grad.py:f > c10d.py:all_reduce")],
    )
    assert report(r, c) == [
        "hang: rank 3 raised and the others waited for it",
        "  rank 3 at step0:clip: RuntimeError: empty",
        "  rank 0 at step0:clip, waiting in clip_grad.py:f > c10d.py:all_reduce",
    ]
    r = dict(status="error", raised=[dict(rank=r, phase="step0:opt", msg="E") for r in (0, 1)])
    assert report(dict(r, finished=[]), c)[0] == "error: every rank raised"
    assert report(dict(r, finished=[2, 3]), c)[-1] == "  ranks 2 and 3 finished without an error"
    assert report(dict(status="setup", msg="no"), c) == ["setup error: no"]


def test_module_entry_points():
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src"))
    r = subprocess.run([sys.executable, "-m", "trainfuzz"], capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "trainfuzz check SETUP.py" in r.stderr
    r = subprocess.run([sys.executable, "-m", "trainfuzz", "check", "nope.py"], capture_output=True, text=True, env=env)
    assert r.returncode == 3 and "setup error:" in r.stdout and "no such file" in r.stdout


def test_default_make_batch(tmp_path):
    """load_setup uses default make_batch when not provided, for models with Linear or Embedding."""
    # Model with Linear layer: should get default make_batch
    src = """
import torch, torch.nn as nn, torch.nn.functional as F
def build_model():
    return nn.Linear(4, 2)
def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)
"""
    path = write(tmp_path, src)
    s = load_setup(path)
    assert s.make_batch is not None
    assert "make_batch" in s.defaults
    # make_batch should produce consistent batches
    b1 = s.make_batch(0)
    b2 = s.make_batch(0)
    assert isinstance(b1, torch.Tensor)
    assert torch.equal(b1, b2)


def test_default_loss_fn(tmp_path):
    """load_setup uses default loss_fn when not provided, for recognized model structures."""
    # Model with Linear layer: should get default MSE loss
    src = """
import torch, torch.nn as nn
def build_model():
    return nn.Linear(4, 2)
def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(2, 4, generator=g), torch.randn(2, 2, generator=g)
"""
    path = write(tmp_path, src)
    s = load_setup(path)
    assert s.loss_fn is not None
    assert "loss_fn" in s.defaults
    # loss_fn should work
    model = s.build_model()
    batch = s.make_batch(0)
    loss = s.loss_fn(model, batch)
    assert loss.requires_grad


def test_default_make_batch_embedding(tmp_path):
    """Default make_batch handles Embedding layers for token models."""
    src = """
import torch, torch.nn as nn, torch.nn.functional as F
def build_model():
    return nn.Sequential(
        nn.Embedding(100, 16),
        nn.Linear(16, 100)
    )
def loss_fn(model, batch):
    return F.cross_entropy(model(batch).reshape(-1, 100), batch.reshape(-1))
"""
    path = write(tmp_path, src)
    s = load_setup(path)
    assert "make_batch" in s.defaults
    batch = s.make_batch(0)
    assert batch.dtype == torch.long  # Token IDs are long


def test_no_default_for_unrecognized_model(tmp_path):
    """load_setup fails if make_batch/loss_fn are missing and model is unrecognized."""
    # Model with no Linear or Embedding: should not get defaults
    src = """
import torch, torch.nn as nn
def build_model():
    # A custom module with no recognized layers
    class CustomModule(nn.Module):
        def forward(self, x):
            return x
    return CustomModule()
"""
    path = write(tmp_path, src)
    with pytest.raises(SetupError, match="cannot infer a default"):
        load_setup(path)
