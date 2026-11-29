"""Known bug, docs/bugs.md §25: Gloo's all_reduce MAX drops a NaN that is not on rank 0, so inf-norm gradient
clipping under FSDP2 returns a finite total norm where one process returns NaN, and clips with it. The NaN comes
from a guarded square root, a common way to get one: the value is 0, its gradient is NaN. The rows that get it
(4 and 5 of fc1.weight) sit on rank 2 of 4, or rank 1 of 2.

    trainfuzz check examples/check/known_bugs/clip_inf_nan_off_rank0.py --ranks 4 --clip inf    # exit 1
    trainfuzz check examples/check/known_bugs/clip_inf_nan_off_rank0.py --ranks 4 --clip 2      # matches (NaN on both)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 4)

    def forward(self, x):
        out = self.fc2(torch.tanh(self.fc1(x)))
        w = self.fc1.weight[4:6]
        return out + torch.where(w > 100, torch.sqrt(w - 100), torch.zeros_like(w)).sum()


def build_model():
    return Model()


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, 4, generator=g), torch.randn(8, 4, generator=g)


def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)
