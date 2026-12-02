"""Known bug, docs/bugs.md §26: the CPU fused AdamW kernel reads a non-contiguous gradient as if it were
contiguous. The model stores one weight transposed, so in one process its gradient is non-contiguous and the
fused step updates it with the wrong values. Under tensor parallelism the weight is a replicated DTensor with a
contiguous local tensor, so the sharded run is the correct one here: check reports the difference at the first
parameter update. Under DDP both runs read the gradient the same wrong way and match.

    trainfuzz check examples/check/known_bugs/fused_adamw_noncontig_grad.py --parallel tp --ranks 2            # exit 1
    FUSED=0 trainfuzz check examples/check/known_bugs/fused_adamw_noncontig_grad.py --parallel tp --ranks 2    # matches
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import Replicate
from torch.distributed.tensor.parallel import ColwiseParallel

FUSED = os.environ.get("FUSED", "1") == "1"


class Proj(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(5, 8).t())  # (8, 5) with strides (1, 8)

    def forward(self, x):
        return x @ self.w


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = Proj()
        self.fc = nn.Linear(5, 8)

    def forward(self, x):
        return self.fc(torch.tanh(self.proj(x)))


def build_model():
    return Model()


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, 8, generator=g), torch.randn(8, 8, generator=g)


def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)


def make_optimizer(params):
    return torch.optim.AdamW(params, lr=1e-2, fused=FUSED)


def tp_plan(model):
    return {"fc": ColwiseParallel(output_layouts=Replicate())}
