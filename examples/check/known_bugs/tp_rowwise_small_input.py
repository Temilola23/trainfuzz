"""Known bug, docs/bugs.md §9: RowwiseParallel on a Linear with fewer input features than ranks. The weight is
split 1, 1, 1, 0 columns on 4 ranks, but in backward the strategy that would keep its gradient Shard(1) is
filtered out, the gradient comes back Replicate, and the optimizer's in-place update raises on every rank.

    trainfuzz check examples/check/known_bugs/tp_rowwise_small_input.py --parallel tp --ranks 4          # exit 2
    IN=4 trainfuzz check examples/check/known_bugs/tp_rowwise_small_input.py --parallel tp --ranks 4     # matches
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import Replicate
from torch.distributed.tensor.parallel import RowwiseParallel

IN = int(os.environ.get("IN", "3"))


def build_model():
    return nn.Sequential(nn.Linear(IN, 13))


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, IN, generator=g), torch.randn(8, 13, generator=g)


def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)


def make_optimizer(params):
    return torch.optim.SGD(params, lr=0.1)


def tp_plan(model):
    return {"0": RowwiseParallel(input_layouts=Replicate())}
