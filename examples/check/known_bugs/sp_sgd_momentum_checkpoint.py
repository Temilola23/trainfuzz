"""Known bug, docs/bugs.md §34: sequence parallelism with SGD momentum. The LayerNorm weight is replicated and its
gradient Partial(sum); SGD builds the momentum buffer as a clone of the gradient, so the buffer is Partial too,
and DCP refuses to save it on every rank. Training itself matches one process.

    cd examples/check/known_bugs
    trainfuzz check sp_sgd_momentum_checkpoint.py --parallel tp --ranks 2 --steps 2 --checkpoint 1             # exit 2
    trainfuzz check sp_sgd_momentum_checkpoint.py --parallel tp --ranks 2 --steps 2                            # matches
    OPT=adamw trainfuzz check sp_sgd_momentum_checkpoint.py --parallel tp --ranks 2 --steps 2 --checkpoint 1   # matches
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import Replicate, Shard
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, SequenceParallel

OPT = os.environ.get("OPT", "sgd")


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(16, 8)
        self.norm = nn.LayerNorm(8)
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 8)
        self.head = nn.Linear(8, 16)

    def forward(self, x):
        h = self.emb(x)
        h = h + self.fc2(F.gelu(self.fc1(self.norm(h))))
        return self.head(h)


def build_model():
    return Model()


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    x = torch.randint(0, 16, (4, 6), generator=g)
    return x, torch.roll(x, 1, 1)


def loss_fn(model, batch):
    x, y = batch
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def make_optimizer(params):
    if OPT == "sgd":
        return torch.optim.SGD(params, lr=0.1, momentum=0.9)
    return torch.optim.AdamW(params, lr=1e-3)


def tp_plan(model):  # torchtitan's layout: the sequence dim stays sharded between the blocks
    return {
        "emb": RowwiseParallel(input_layouts=Replicate(), output_layouts=Shard(1)),
        "norm": SequenceParallel(),
        "fc1": ColwiseParallel(input_layouts=Shard(1)),
        "fc2": RowwiseParallel(output_layouts=Shard(1)),
        "head": ColwiseParallel(input_layouts=Shard(1), output_layouts=Replicate()),
    }
