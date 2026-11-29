"""A two-layer MLP regression, the smallest useful setup file.

trainfuzz check examples/check/mlp.py --parallel fsdp2,tp,fsdp2+tp,ddp --ranks 4
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel


class MLP(nn.Module):
    def __init__(self, d=16, hidden=64):
        super().__init__()
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


def build_model():
    return MLP()


def make_batch(step):
    g = torch.Generator().manual_seed(1000 + step)
    x = torch.randn(8, 16, generator=g)
    return x, torch.sin(x)


def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)


def tp_plan(model):
    return {"fc1": ColwiseParallel(), "fc2": RowwiseParallel()}
