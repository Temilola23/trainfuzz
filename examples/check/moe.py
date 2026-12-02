"""A small mixture-of-experts language model: each block routes every token to its top 2 of 4 experts.

Every expert runs on every token and the router's gates zero out the experts a token was not sent to. Under FSDP2
each expert is its own sharded unit, and an expert that no token on some rank chose would skip its forward there
while the other ranks wait in its all-gather; dense dispatch keeps the same modules running on every rank.

    trainfuzz check examples/check/moe.py --parallel fsdp2,tp,fsdp2+tp --ranks 4
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

VOCAB, D, HIDDEN, EXPERTS, TOP_K, LAYERS = 32, 16, 32, 4, 2, 2


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, D)

    def forward(self, x):
        return self.fc2(F.silu(self.fc1(x)))


class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(D, EXPERTS, bias=False)
        self.experts = nn.ModuleList(Expert() for _ in range(EXPERTS))

    def forward(self, x):
        probs = self.router(x).softmax(-1)
        w, idx = probs.topk(TOP_K, dim=-1)
        gates = torch.zeros_like(probs).scatter(-1, idx, w / w.sum(-1, keepdim=True))
        return sum(gates[..., e : e + 1] * ex(x) for e, ex in enumerate(self.experts))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(D)
        self.moe = MoE()

    def forward(self, x):
        return x + self.moe(self.norm(x))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = nn.RMSNorm(D)
        self.head = nn.Linear(D, VOCAB, bias=False)

    def forward(self, idx):
        h = self.emb(idx)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm(h))


def build_model():
    return Model()


def make_batch(step):
    g = torch.Generator().manual_seed(77 + step)
    t = torch.randint(0, VOCAB, (8, 7), generator=g)
    return t[:, :-1], t[:, 1:]


def loss_fn(model, batch):
    x, y = batch
    return F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))


def tp_plan(model):
    plan = {}
    for i in range(LAYERS):
        for e in range(EXPERTS):
            plan[f"blocks.{i}.moe.experts.{e}.fc1"] = ColwiseParallel()
            plan[f"blocks.{i}.moe.experts.{e}.fc2"] = RowwiseParallel()
    return plan
