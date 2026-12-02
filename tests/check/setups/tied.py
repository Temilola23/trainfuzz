"""Test-only setup: a small language model whose head shares the embedding's weight."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(16, 8)
        self.blocks = nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 8))
        self.head = nn.Linear(8, 16, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, x):
        return self.head(self.blocks(self.emb(x)))


def build_model():
    return Model()


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    x = torch.randint(0, 16, (8, 6), generator=g)
    return x, torch.roll(x, 1, 1)


def loss_fn(model, batch):
    x, y = batch
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())
