"""trainfuzz check on real ranks: clean setups match, known PyTorch bugs and injected faults are reported at the step,
phase, tensor and rank where they happen."""

import json
import os
import subprocess
import sys

import pytest
import torch

from trainfuzz.check.cli import parse, run_check

pytestmark = pytest.mark.multirank

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EX = os.path.join(ROOT, "examples", "check")
BUGS = os.path.join(EX, "known_bugs")
MUTATE = os.path.join(ROOT, "tests", "check", "setups", "mutate.py")
ON_2_14 = pytest.mark.skipif(not torch.__version__.startswith("2.14."), reason="known bug verified on 2.14.0")


def check(setup, *argv, par=None, env=None):
    a = parse([setup, *argv])
    old = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    try:
        return run_check(dict(vars(a), par=par or a.parallel[0]), say=lambda s: None)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k)
            else:
                os.environ[k] = v


@pytest.mark.parametrize("par", ["fsdp2", "tp", "fsdp2+tp", "ddp", "none"])
@pytest.mark.parametrize("example", ["mlp", "gpt", "lora", "moe"])
def test_examples_match_on_four_ranks(example, par):
    r = check(os.path.join(EX, example + ".py"), "--ranks", "4", par=par)
    assert r["status"] == "match", r
    assert [s["step"] for s in r["steps"]] == [0, 1, 2]


@pytest.mark.parametrize(
    "example, argv",
    [
        ("gpt", ["--ranks", "4", "--steps", "4", "--checkpoint", "2", "--load-ranks", "2"]),
        ("gpt", ["--ranks", "4", "--steps", "4", "--checkpoint", "2", "--load-parallel", "tp", "--load-ranks", "2"]),
        ("moe", ["--parallel", "ddp", "--checkpoint", "1", "--load-parallel", "fsdp2", "--load-ranks", "4"]),
        ("lora", ["--parallel", "fsdp2+tp", "--ranks", "4", "--checkpoint", "2", "--load-parallel", "fsdp2"]),
        ("mlp", ["--parallel", "tp", "--ranks", "4", "--checkpoint", "1", "--load-parallel", "fsdp2+tp"]),
    ],
)
def test_checkpoint_resume_matches(example, argv):
    r = check(os.path.join(EX, example + ".py"), *argv)
    assert r["status"] == "match", r


@pytest.mark.parametrize("par", ["fsdp2", "tp", "fsdp2+tp"])
def test_inf_norm_clip_matches_without_an_empty_shard(par):
    r = check(os.path.join(EX, "gpt.py"), "--ranks", "4", "--clip", "inf", par=par)
    assert r["status"] == "match", r


# known PyTorch bugs, reached from a user-style setup file -------------------------------------------------------
@ON_2_14
def test_clip_inf_with_an_empty_fsdp2_shard_hangs():  # docs/bugs.md §30, pytorch/pytorch#207025
    f = os.path.join(BUGS, "clip_inf_empty_shard.py")
    r = check(f, "--ranks", "4", "--clip", "inf", "--timeout", "120")
    assert r["status"] == "hang", r
    assert [x["rank"] for x in r["raised"]] == [3]  # Linear(8, 5): rows 2, 2, 1, 0
    assert r["raised"][0]["phase"] == "step0:clip"
    assert "infinity norm on an empty tensor" in r["raised"][0]["msg"]
    assert [x["rank"] for x in r["waiting"]] == [0, 1, 2]
    assert all(x["phase"] == "step0:clip" and "wait_tensor" in x["loc"] for x in r["waiting"])
    # controls: the 2-norm on the same shards, and the inf norm with no empty shard (2 ranks: rows 3, 2)
    assert check(f, "--ranks", "4", "--clip", "2")["status"] == "match"
    assert check(f, "--ranks", "2", "--clip", "inf")["status"] == "match"


@ON_2_14
@pytest.mark.parametrize("ranks", [2, 4])
def test_mse_loss_backward_on_dtensors_is_world_size_times_too_large(ranks):  # §72
    f = os.path.join(BUGS, "tp_mse_loss.py")
    r = check(f, "--parallel", "tp", "--ranks", str(ranks))
    assert r["status"] == "mismatch", r
    d = r["diff"]
    assert (d["step"], d["phase"], d["tensor"]) == (0, "grad", "0.weight")
    assert abs(d["got"] / d["ref"] - ranks) < 1e-9
    assert r["steps"][0]["loss"] == pytest.approx(r["steps"][0]["ref_loss"], rel=1e-12)  # the value is right
    # control: the same loss written out by hand takes DTensor's pointwise path and matches
    assert check(f, "--parallel", "tp", "--ranks", str(ranks), env=dict(MSE="manual"))["status"] == "match"


@ON_2_14
def test_fused_sgd_on_fsdp2_raises_on_every_rank():  # §8
    f = os.path.join(BUGS, "fused_sgd.py")
    r = check(f, "--ranks", "2")
    assert r["status"] == "error" and r["finished"] == []
    assert [x["rank"] for x in r["raised"]] == [0, 1]
    assert all(x["phase"] == "step0:opt" and "_fused_sgd_" in x["msg"] for x in r["raised"])
    assert check(f, "--ranks", "2", env=dict(FUSED="0"))["status"] == "match"


# injected faults: each is reported where it was injected --------------------------------------------------------
def mutate(spec, *argv, par=None):
    return check(MUTATE, *argv, par=par, env=dict(TRAINFUZZ_TEST_MUTATE=spec))


@pytest.mark.parametrize("par", ["fsdp2", "ddp", "tp"])
def test_no_mutation_matches(par):
    assert mutate("none:0:1", "--ranks", "4", par=par)["status"] == "match"


@pytest.mark.parametrize("par", ["fsdp2", "ddp", "tp"])
@pytest.mark.parametrize("spec, step, phase", [("loss:0:1.001", 0, "loss"), ("grad:2:1.001", 2, "grad")])
def test_loss_and_gradient_mutations(par, spec, step, phase):
    r = mutate(spec, "--ranks", "4", par=par)
    assert r["status"] == "mismatch", r
    d = r["diff"]
    assert (d["step"], d["phase"]) == (step, phase)
    if phase == "grad":
        assert d["tensor"] == "fc1.weight"  # the first parameter in model order


@pytest.mark.parametrize("par", ["fsdp2", "tp"])
def test_update_mutation_names_the_tensor_and_the_rank(par):
    r = mutate("update:1:1.001", "--ranks", "4", par=par)
    d = r["diff"]
    assert (d["step"], d["phase"], d["tensor"], d["rank"], d["ranks"]) == (1, "param", "fc2.weight", 1, [1])


def test_update_mutation_under_ddp_is_a_rank_divergence():
    # DDP parameters are plain replicas: rank 0's copy matches the single process, rank 1's does not
    d = mutate("update:1:1.001", "--ranks", "4", par="ddp")["diff"]
    assert (d["step"], d["phase"], d["tensor"], d["rank"]) == (1, "param", "fc2.weight", 1)
    assert d["note"] == "rank 1's full tensor differs from rank 0's"


@pytest.mark.parametrize(
    "dtype, eps, caught",
    [("f64", 1e-6, True), ("f64", 1e-7, True), ("f64", 1e-8, False), ("f32", 1e-3, True), ("f32", 1e-4, False)],
)
def test_detection_threshold_follows_the_tolerance(dtype, eps, caught):
    # f64: rtol 1e-7; f32: rtol 2e-4. A relative change of one rank's gradient shard below rtol is not a difference.
    # --steps 2: measured at the step of the change; at later steps momentum can amplify one element past rtol
    r = mutate(f"update:1:{1 + eps}", "--ranks", "4", "--dtype", dtype, "--steps", "2")
    assert r["status"] == ("mismatch" if caught else "match"), r
    if caught:
        d = r["diff"]
        assert d["step"] == 1 and d["tensor"].startswith("fc2.weight") and d["ranks"] == [1]


@pytest.mark.parametrize("load_par, ranks", [("fsdp2", "2"), ("ddp", "2"), ("tp", "4")])
def test_load_mutation(load_par, ranks):
    r = mutate("load:0:1.001", "--ranks", "4", "--checkpoint", "1", "--load-parallel", load_par, "--load-ranks", ranks)
    d = r["diff"]
    assert (r["status"], d["step"], d["phase"], d["tensor"]) == ("mismatch", 1, "load", "fc2.weight"), r
    if load_par == "ddp":
        assert d["rank"] == 1 and "differs from rank 0's" in d["note"]
    else:
        assert d["ranks"] == [1] and d["ref_label"] == "saved"


# completeness: a change in exactly one place of what a step produces is reported there -------------------------
ONE_PLACE = [
    # kind, layout, ranks, phase, tensor, how it shows: ranks whose shard differs, or the rank whose full view differs
    ("buffer", "fsdp2", 4, "param", "stat (buffer)", ("view", 1)),
    ("buffer", "tp", 2, "param", "stat (buffer)", ("view", 1)),
    ("exp_avg_sq", "fsdp2", 4, "optim", "fc2.weight (exp_avg_sq)", ("shard", [1])),
    ("exp_avg_sq", "tp", 2, "optim", "fc2.weight (exp_avg_sq)", ("shard", [1])),
    ("exp_avg_sq", "ddp", 2, "optim", "fc2.weight (exp_avg_sq)", ("view", 1)),
    ("step", "fsdp2", 4, "optim", "fc2.weight (step)", ("view", 1)),
    ("step", "ddp", 2, "optim", "fc2.weight (step)", ("view", 1)),
    ("lastshard", "fsdp2", 4, "param", "odd.weight", ("shard", [3])),
    ("frozen", "fsdp2", 4, "param", "pre.scale", ("shard", [1])),
    ("frozen", "tp", 2, "param", "pre.scale", ("view", 1)),
    ("unusedgrad", "fsdp2", 2, "grad", "spare.weight", ("note", "present in the sharded run only")),
    ("unusedgrad", "ddp", 2, "grad", "spare.weight", ("note", "present in the sharded run only")),
]


@pytest.mark.parametrize("kind, par, ranks, phase, tensor, shows", ONE_PLACE, ids=[f"{k[0]}-{k[1]}" for k in ONE_PLACE])
def test_a_change_in_one_place_is_reported_there(kind, par, ranks, phase, tensor, shows):
    r = mutate(f"{kind}:1:1.5", "--ranks", str(ranks), par=par)
    assert r["status"] == "mismatch", r
    d = r["diff"]
    assert (d["step"], d["phase"], d["tensor"]) == (1, phase, tensor), d
    how, want = shows
    if how == "shard":
        assert d["ranks"] == want, d
    elif how == "view":
        assert d["rank"] == want and "differs from rank 0's" in d["note"], d
    else:
        assert want in d["note"], d
    assert mutate(f"{kind}:1:1", "--ranks", str(ranks), par=par)["status"] == "match"  # the same hook, no change


@pytest.mark.parametrize("par, shows", [("fsdp2", ("shard", [1])), ("tp", ("shard", [1])), ("ddp", ("view", 1))])
def test_a_change_before_the_first_step_is_reported_in_the_initial_state(par, shows):
    r = mutate("init:0:1.5", "--ranks", "4", par=par)
    d = r["diff"]
    assert (r["status"], d["step"], d["phase"], d["tensor"]) == ("mismatch", 0, "init", "fc2.weight"), r
    how, want = shows
    if how == "shard":
        assert d["ranks"] == want, d
    else:
        assert d["rank"] == want and "differs from rank 0's" in d["note"], d


@pytest.mark.parametrize("load_par, ranks", [("fsdp2", "2"), ("tp", "2")])
def test_optimizer_state_changed_after_a_load_is_reported_in_the_load(load_par, ranks):
    argv = ["--ranks", "4", "--checkpoint", "1", "--load-parallel", load_par, "--load-ranks", ranks]
    r = mutate("loadoptim:0:1.5", *argv)
    d = r["diff"]
    assert (r["status"], d["step"], d["phase"], d["tensor"]) == ("mismatch", 1, "load", "fc2.weight (momentum_buffer)")
    assert d["ranks"] == [1] and d["ref_label"] == "saved", d


# failures that are not value differences -------------------------------------------------------------------------
def workers_left():
    """Rank processes of check still alive in this container."""
    n = 0
    for p in os.listdir("/proc"):
        try:
            argv = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0") if p.isdigit() else []
        except OSError:
            continue
        n += b"trainfuzz.check.worker" in argv
    return n


def test_a_hang_with_no_error_is_reported_per_rank():
    r = check(os.path.join(ROOT, "tests", "check", "setups", "hang.py"), "--timeout", "30")
    assert r["status"] == "hang" and r["raised"] == []
    w = {x["rank"]: x for x in r["waiting"]}
    assert w[0]["phase"] == "step1:fwd" and "barrier" in w[0]["loc"]
    assert w[1]["phase"] == "step1:fwd"
    assert workers_left() == 0


ONE_RANK = os.path.join(ROOT, "tests", "check", "setups", "one_rank.py")


@pytest.mark.parametrize("par", ["fsdp2", "ddp", "tp"])
def test_one_rank_raising_is_a_hang_that_names_it(par):
    r = check(ONE_RANK, "--timeout", "60", par=par, env=dict(ONE_RANK="raise"))
    assert r["status"] == "hang", r
    assert [(x["rank"], x["phase"], x["msg"]) for x in r["raised"]] == [(1, "step1:fwd", "ValueError: rank 1 only")]
    assert [x["rank"] for x in r["waiting"]] == [0]
    assert workers_left() == 0


@pytest.mark.parametrize("mode, exit_", [("segv", "SIGSEGV (signal 11)"), ("exit", "exit code 3")])
@pytest.mark.parametrize("par", ["fsdp2", "ddp"])
def test_one_rank_dying_is_a_crash_that_names_it(par, mode, exit_):
    r = check(ONE_RANK, "--timeout", "60", par=par, env=dict(ONE_RANK=mode))
    assert r["status"] == "crash", r
    assert [(x["rank"], x["exit"], x["phase"]) for x in r["ranks"] if x["rank"] == 1] == [(1, exit_, "step1:fwd")]
    assert workers_left() == 0


@pytest.mark.parametrize("par", ["fsdp2", "ddp", "none"])
def test_tied_embeddings_match(par):
    r = check(os.path.join(ROOT, "tests", "check", "setups", "tied.py"), "--ranks", "2", par=par)
    assert r["status"] == "match", r


@pytest.mark.parametrize("par", ["fsdp2", "ddp"])
def test_a_model_with_unused_parameters_matches(par):  # mutate.py's spare layer; DDP gets find_unused_parameters
    r = check(MUTATE, "--ranks", "2", par=par, env=dict(TRAINFUZZ_TEST_MUTATE="none:0:1", SPARE="1"))
    assert r["status"] == "match", r
    assert r["counts"]["grads"] == 6  # fc1, fc2 and odd; spare gets none, pre.scale is frozen


@ON_2_14
def test_an_unused_parameter_breaks_the_checkpoint_load():  # examples/repros/dcp/unused_param_optim_state.py
    env = dict(TRAINFUZZ_TEST_MUTATE="none:0:1", SPARE="1")
    r = check(MUTATE, "--ranks", "2", "--checkpoint", "1", env=env)
    assert r["status"] == "error" and r["finished"] == [], r
    msg = "CheckpointException: RuntimeError: Missing key in checkpoint state_dict: optim.state.spare.weight."
    assert all(x["phase"] == "load" and x["msg"].startswith(msg) for x in r["raised"]), r


@pytest.mark.parametrize("par", ["fsdp2", "ddp"])
def test_a_setup_with_only_build_model_matches(tmp_path, par):
    p = tmp_path / "setup.py"
    p.write_text(
        "import torch.nn as nn\n\ndef build_model():\n"
        "    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))\n"
    )
    r = check(str(p), "--ranks", "2", par=par)
    assert r["status"] == "match", r


def test_dropout_is_a_setup_error_before_any_rank_starts(tmp_path):
    p = tmp_path / "setup.py"
    src = open(os.path.join(EX, "mlp.py")).read()
    p.write_text(src.replace("F.gelu(self.fc1(x))", "F.dropout(F.gelu(self.fc1(x)), 0.1)"))
    r = check(str(p), "--ranks", "2")
    assert r["status"] == "setup" and "draws random numbers" in r["msg"], r


def test_tp_plan_that_leaves_a_parent_parameter_plain(tmp_path):
    p = tmp_path / "setup.py"
    src = open(os.path.join(EX, "mlp.py")).read()
    src = src.replace(
        "        self.fc2 = nn.Linear(hidden, d)\n",
        "        self.fc2 = nn.Linear(hidden, d)\n        self.s = nn.Parameter(torch.ones(d))\n",
    )
    src = src.replace("return self.fc2(F.gelu(self.fc1(x)))", "return self.fc2(F.gelu(self.fc1(x))) * self.s")
    p.write_text(src)
    r = check(str(p), "--parallel", "tp")
    assert r["status"] == "error" and r["finished"] == []
    assert all(x["phase"] == "build" and "leaves its own parameters (s) plain" in x["msg"] for x in r["raised"])
    assert check(str(p), "--parallel", "fsdp2")["status"] == "match"


def test_cli_exit_codes_and_json(tmp_path):
    def run(*argv, env=None):
        e = dict(os.environ, **(env or {}))
        return subprocess.run(
            [sys.executable, "-m", "trainfuzz", "check", *argv], capture_output=True, text=True, env=e
        )

    out = tmp_path / "r.json"
    r = run(os.path.join(EX, "mlp.py"), "--parallel", "fsdp2,tp", "--ranks", "4", "--json", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("all 3 steps matched") == 2
    res = json.loads(out.read_text())
    assert [x["config"]["par"] for x in res] == ["fsdp2", "tp"] and all(x["status"] == "match" for x in res)
    r = run(MUTATE, "--ranks", "4", env=dict(TRAINFUZZ_TEST_MUTATE="update:1:1.001"))
    assert r.returncode == 1 and "first difference: step 1, param of fc2.weight" in r.stdout
    assert "the elements outside the tolerance are in rank 1's shard" in r.stdout
    r = run(os.path.join(EX, "mlp.py"), "--parallel", "tp", "--ranks", "4", "--clip", "inf", "--tp", "3")
    assert r.returncode == 0  # --tp only applies to fsdp2+tp
    r = run(os.path.join(EX, "known_bugs", "clip_inf_empty_shard.py"), "--parallel", "tp")
    assert r.returncode == 3 and "needs tp_plan(model)" in r.stdout
