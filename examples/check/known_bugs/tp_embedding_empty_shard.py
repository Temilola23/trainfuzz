"""Known bug, docs/bugs.md §15: a vocabulary-parallel embedding with fewer rows than it needs for every rank.
A vocabulary of 5 on 4 ranks is split 2, 2, 1, 0; rank 3 raises inside the embedding lookup while the others wait
for it in the reduction of the output.

    trainfuzz check examples/check/known_bugs/tp_embedding_empty_shard.py --parallel tp --ranks 4            # exit 2
    VOCAB=8 trainfuzz check examples/check/known_bugs/tp_embedding_empty_shard.py --parallel tp --ranks 4    # matches
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import Replicate
from torch.distributed.tensor.parallel import RowwiseParallel

VOCAB = int(os.environ.get("VOCAB", "5"))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, 8)
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        return self.fc(self.emb(x))


def build_model():
    return Model()


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randint(1, VOCAB, (8, 6), generator=g), torch.randn(8, 6, 4, generator=g)


def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)


def tp_plan(model):
    return {"emb": RowwiseParallel(input_layouts=Replicate(), output_layouts=Replicate())}
