"""Test-only setup: an MLP whose sharded run is perturbed on rank 1 at one step, to measure what check catches.

TRAINFUZZ_TEST_MUTATE=KIND:STEP:SCALE, KIND one of
  loss    rank 1 scales its loss (and so its gradients) by SCALE
  grad    rank 1 scales the gradient flowing back from the model output by SCALE (the loss is unchanged)
  update  rank 1 scales its local gradient of fc2.weight by SCALE after check compared the gradients and before
          the optimizer step
  load    rank 1 scales its local shard of fc2.weight by SCALE right after a checkpoint load (STEP is unused)
The single-process run never initializes torch.distributed, so it is never perturbed."""

import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

KIND, STEP, SCALE = os.environ.get("TRAINFUZZ_TEST_MUTATE", "none:0:1").split(":")
STEP, SCALE = int(STEP), float(SCALE)
state = {"step": None, "model": None}


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 64)
        self.fc2 = nn.Linear(64, 16)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))


def now(kind):
    return KIND == kind and state["step"] == STEP and dist.is_initialized() and dist.get_rank() == 1


def build_model():
    m = state["model"] = MLP()

    def after_load(module, keys):
        if KIND == "load" and dist.is_initialized() and dist.get_rank() == 1:
            w = module.fc2.weight
            with torch.no_grad():
                (w.to_local() if hasattr(w, "to_local") else w).mul_(SCALE)

    m.register_load_state_dict_post_hook(after_load)
    return m


def make_batch(step):
    state["step"] = step
    g = torch.Generator().manual_seed(step)
    x = torch.randn(8, 16, generator=g)
    return x, torch.cos(x)


def loss_fn(model, batch):
    x, y = batch
    out = model(x)
    if now("grad"):
        out.register_hook(lambda g: g * SCALE)
    loss = F.mse_loss(out, y)
    return loss * SCALE if now("loss") else loss


def make_optimizer(params):
    opt = torch.optim.SGD(params, lr=0.1, momentum=0.9)

    def pre(opt, args, kwargs):
        if now("update"):
            g = state["model"].fc2.weight.grad
            (g.to_local() if hasattr(g, "to_local") else g).mul_(SCALE)

    opt.register_step_pre_hook(pre)
    return opt


def tp_plan(model):
    return {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()}
