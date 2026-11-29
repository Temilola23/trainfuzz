"""Known bug, docs/bugs.md §74 (the cause of pytorch/pytorch#68407): DDP broadcasts the buffers before every
forward, and a module whose only buffer is contiguous but has a non-canonical stride on a size-1 dim breaks that
broadcast: the flattened buffer aliases the input and the copy back raises on every rank. The buffer here is
built like #68407's PositionalEncoding, by transposing a column into a row.

    trainfuzz check examples/check/known_bugs/ddp_buffer_odd_stride.py --parallel ddp --ranks 2            # exit 2
    CANON=1 trainfuzz check examples/check/known_bugs/ddp_buffer_odd_stride.py --parallel ddp --ranks 2    # matches
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

CANON = os.environ.get("CANON", "0") == "1"


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)
        pe = torch.arange(8.0) / 8
        self.register_buffer("pe", pe.view(1, 8) if CANON else pe.view(8, 1).t())  # strides (8, 1) or (1, 1)

    def forward(self, x):
        return self.fc(x) + self.pe


def build_model():
    return Model()


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, 8, generator=g), torch.randn(8, 8, generator=g)


def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)
