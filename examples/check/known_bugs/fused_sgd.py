"""Known bug, docs/bugs.md §8: SGD(fused=True) has no DTensor sharding strategy, so its step raises on every rank
under FSDP2 (fused AdamW works).

    trainfuzz check examples/check/known_bugs/fused_sgd.py --ranks 2              # every rank raises, exit 2
    FUSED=0 trainfuzz check examples/check/known_bugs/fused_sgd.py --ranks 2      # matches
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model():
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 8))


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, 8, generator=g), torch.randn(8, 8, generator=g)


def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)


def make_optimizer(params):
    return torch.optim.SGD(params, lr=0.1, momentum=0.9, fused=os.environ.get("FUSED", "1") == "1")
