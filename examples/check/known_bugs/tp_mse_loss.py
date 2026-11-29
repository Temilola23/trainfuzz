"""Known bug, docs/bugs.md §72: F.mse_loss on DTensors. The head keeps its outputs sharded (as torchtitan does
for the loss-parallel cross-entropy), so the loss is computed on DTensors. Its value is right, but its backward
is world-size times too large, and no rank raises.

    trainfuzz check examples/check/known_bugs/tp_mse_loss.py --parallel tp --ranks 2              # exit 1
    MSE=manual trainfuzz check examples/check/known_bugs/tp_mse_loss.py --parallel tp --ranks 2   # matches
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.distributed.tensor.parallel import ColwiseParallel


def build_model():
    return nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4))


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, 8, generator=g), torch.randn(8, 4, generator=g)


def loss_fn(model, batch):
    x, y = batch
    out = model(x)
    if isinstance(out, DTensor):  # sharded on the output features: shard the target the same way
        y = distribute_tensor(y, out.device_mesh, out.placements)
    if os.environ.get("MSE") == "manual":
        return ((out - y) ** 2).mean()
    return F.mse_loss(out, y)


def tp_plan(model):
    return {"2": ColwiseParallel(use_local_output=False)}
