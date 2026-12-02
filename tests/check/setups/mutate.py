"""Test-only setup: an MLP whose sharded run is perturbed at one step, to measure what check catches. Every change
lands in exactly one place.

TRAINFUZZ_TEST_MUTATE=KIND:STEP:SCALE, KIND one of
  loss        rank 1 scales its loss (and so its gradients) by SCALE
  grad        rank 1 scales the gradient flowing back from the model output by SCALE (the loss is unchanged)
  update      rank 1 scales its local gradient of fc2.weight by SCALE after check compared the gradients and before
              the optimizer step
  init        rank 1 scales its local shard of fc2.weight by SCALE after parallelizing, before step 0 (STEP is unused)
  load        rank 1 scales its local shard of fc2.weight by SCALE right after a checkpoint load (STEP is unused)
  loadoptim   rank 1 scales its local momentum buffer of fc2.weight by SCALE right after a checkpoint load
  buffer      rank 1 scales the buffer `stat`, which the forward pass does not read, after the optimizer step
  exp_avg_sq  rank 1 scales its local exp_avg_sq of fc2.weight after the optimizer step (the optimizer is AdamW)
  step        rank 1 scales the step counter of fc2.weight by SCALE after the optimizer step (AdamW)
  lastshard   the last rank scales its local odd.weight, the only shard of rows 6 of 7 on 4 ranks, after the step
  frozen      rank 1 scales its local part of the frozen parameter pre.scale after the optimizer step
  unusedgrad  every rank gives the unused parameter spare.weight a gradient of ones before backward (SCALE != 1)
The single-process run never initializes torch.distributed, so it is never perturbed."""

import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

KIND, STEP, SCALE = os.environ.get("TRAINFUZZ_TEST_MUTATE", "none:0:1").split(":")
STEP, SCALE = int(STEP), float(SCALE)
ADAM = KIND in ("exp_avg_sq", "step")
# a layer that never gets a gradient (unusedgrad, or SPARE=1). Not by default: DCP cannot load a checkpoint of a
# model with one into a fresh optimizer, see examples/repros/dcp/unused_param_optim_state.py
SPARE = KIND == "unusedgrad" or os.environ.get("SPARE") == "1"
state = {"step": None, "model": None}


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.linspace(0.5, 1.5, 16), requires_grad=False)

    def forward(self, x):
        return x * self.scale


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 64)
        self.fc2 = nn.Linear(64, 16)
        self.odd = nn.Linear(16, 7)  # 7 rows: 2, 2, 2, 1 on 4 ranks
        self.spare = nn.Linear(4, 4) if SPARE else None  # never used
        self.pre = Scale()  # frozen
        self.register_buffer("stat", torch.arange(4.0))

    def forward(self, x):
        h = self.fc2(torch.tanh(self.fc1(self.pre(x))))
        return h + self.odd(x).sum(-1, keepdim=True)


def on(rank=1):
    if not dist.is_initialized():
        return False
    return dist.get_rank() == (dist.get_world_size() - 1 if rank == "last" else rank)


def now(kind, rank=1):
    return KIND == kind and state["step"] == STEP and on(rank)


def local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def build_model():
    m = state["model"] = MLP()

    def after_load(module, keys):
        if KIND == "load" and on():
            with torch.no_grad():
                local(module.fc2.weight).mul_(SCALE)

    m.register_load_state_dict_post_hook(after_load)
    return m


def make_batch(step):
    state["step"] = step
    g = torch.Generator().manual_seed(step)
    x = torch.randn(8, 16, generator=g)
    return x, torch.cos(x)


def loss_fn(model, batch):
    x, y = batch
    if KIND == "unusedgrad" and SCALE != 1 and state["step"] == STEP and dist.is_initialized():
        w = state["model"].spare.weight
        w.grad = torch.ones_like(w)
    out = model(x)
    if now("grad"):
        out.register_hook(lambda g: g * SCALE)
    loss = F.mse_loss(out, y)
    return loss * SCALE if now("loss") else loss


def make_optimizer(params):  # called after the model is parallelized
    m = state["model"]
    if KIND == "init" and on():
        with torch.no_grad():
            local(m.fc2.weight).mul_(SCALE)
    if ADAM:
        opt = torch.optim.AdamW(params, lr=1e-2)
    else:
        opt = torch.optim.SGD(params, lr=0.1, momentum=0.9)

    def pre(opt, args, kwargs):
        if now("update"):
            local(m.fc2.weight.grad).mul_(SCALE)

    def post(opt, args, kwargs):
        with torch.no_grad():
            if now("buffer"):
                m.stat.mul_(SCALE)
            if now("exp_avg_sq"):
                local(opt.state[m.fc2.weight]["exp_avg_sq"]).mul_(SCALE)
            if now("step"):
                opt.state[m.fc2.weight]["step"].mul_(SCALE)
            if now("lastshard", "last"):
                local(m.odd.weight).mul_(SCALE)
            if now("frozen"):
                local(m.pre.scale).mul_(SCALE)

    def after_load(opt):
        if KIND == "loadoptim" and on():
            with torch.no_grad():
                local(opt.state[m.fc2.weight]["momentum_buffer"]).mul_(SCALE)

    opt.register_step_pre_hook(pre)
    opt.register_step_post_hook(post)
    opt.register_load_state_dict_post_hook(after_load)
    return opt


def tp_plan(model):
    return {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()}
