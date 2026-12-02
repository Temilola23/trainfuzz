"""Test-only setup: at step 1 rank 1 alone fails, as ONE_RANK says: raise (a Python exception), segv (the process
gets SIGSEGV) or exit (os._exit(3))."""

import os
import signal

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

MODE = os.environ.get("ONE_RANK", "raise")


def build_model():
    return nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 8))


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, 8, generator=g), torch.randn(8, 8, generator=g), step


def loss_fn(model, batch):
    x, y, step = batch
    if step == 1 and dist.is_initialized() and dist.get_rank() == 1:
        if MODE == "raise":
            raise ValueError("rank 1 only")
        if MODE == "segv":
            os.kill(os.getpid(), signal.SIGSEGV)
        if MODE == "exit":
            os._exit(3)
    return F.mse_loss(model(x), y)


def tp_plan(model):
    return {"0": ColwiseParallel(), "2": RowwiseParallel()}
