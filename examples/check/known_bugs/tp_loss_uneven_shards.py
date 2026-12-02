"""Known bug, docs/bugs.md §11: smooth L1 and Huber loss on unevenly sharded DTensors. The head keeps its 3 output
features sharded 2, 1 on 2 ranks. These losses take DTensor's decomposition path, which skips the uneven-shard
check that mean() has, so the loss is the plain average of the two ranks' means. No rank raises.

    trainfuzz check examples/check/known_bugs/tp_loss_uneven_shards.py --parallel tp --ranks 2                 # exit 1
    LOSS=manual trainfuzz check examples/check/known_bugs/tp_loss_uneven_shards.py --parallel tp --ranks 2     # matches
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.distributed.tensor.parallel import ColwiseParallel

LOSS = os.environ.get("LOSS", "smooth_l1")


def build_model():
    return nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 3))


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, 8, generator=g), torch.randn(8, 3, generator=g)


def loss_fn(model, batch):
    x, y = batch
    out = model(x)
    if isinstance(out, DTensor):  # sharded on the output features: shard the target the same way
        y = distribute_tensor(y, out.device_mesh, out.placements)
    if LOSS == "manual":  # smooth L1 written out takes DTensor's pointwise path and mean()
        d = (out - y).abs()
        return torch.where(d < 1, 0.5 * d**2, d - 0.5).mean()
    return getattr(F, LOSS + "_loss")(out, y)


def tp_plan(model):
    return {"2": ColwiseParallel(use_local_output=False)}
