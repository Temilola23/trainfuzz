"""Known bug, docs/bugs.md §31: FSDP2 over a tensor-parallel weight whose local shard is empty in its other dim.
Linear(2, 6) under RowwiseParallel on 3 ranks leaves rank 2 a (6, 0) shard; fully_shard turns it into (0, 0), and
full_tensor() of that weight hangs every rank before the first step.

    cd examples/check/known_bugs
    trainfuzz check fsdp2_tp_empty_dim.py --parallel fsdp2+tp --ranks 3 --tp 3              # exit 2
    HIDDEN=3 trainfuzz check fsdp2_tp_empty_dim.py --parallel fsdp2+tp --ranks 3 --tp 3     # matches
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

HIDDEN = int(os.environ.get("HIDDEN", "2"))


def build_model():
    return nn.Sequential(nn.Linear(6, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 6))


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, 6, generator=g), torch.randn(8, 6, generator=g)


def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)


def tp_plan(model):
    return {"0": ColwiseParallel(), "2": RowwiseParallel()}
