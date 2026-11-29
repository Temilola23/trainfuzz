"""Test-only setup: a random small model built from the JSON spec in TRAINFUZZ_TEST_RANDOM (see stress.py, which
writes it). Every spec is a correct setup: whatever check reports for it is either a PyTorch bug or a check bug.

Spec keys: kind ("mlp" or "lm"), d (input width), widths (hidden widths), act, ln (LayerNorm before each block),
frozen (index of a Linear whose parameters do not train, or -1), tied (lm only: head shares the embedding),
vocab, opt, lr, momentum, wd, foreach, tp_even (unused here; the plan is the same either way)."""

import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import Replicate
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

SPEC = json.loads(os.environ.get("TRAINFUZZ_TEST_RANDOM", '{"kind": "mlp", "d": 6, "widths": [5], "act": "tanh"}'))
ACT = {"tanh": nn.Tanh, "gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}
BATCH, SEQ = 12, 4  # 12 divides by 2, 3 and 4 data-parallel ranks


class Pair(nn.Module):
    """LayerNorm (optional), Linear up, activation, Linear down: a tensor-parallel colwise/rowwise pair."""

    def __init__(self, d, h, act, ln):
        super().__init__()
        self.ln = nn.LayerNorm(d) if ln else nn.Identity()
        self.up = nn.Linear(d, h)
        self.act = ACT[act]()
        self.down = nn.Linear(h, d)

    def forward(self, x):
        return x + self.down(self.act(self.up(self.ln(x))))


class Model(nn.Module):
    def __init__(self, s):
        super().__init__()
        d = s["d"]
        self.emb = nn.Embedding(s["vocab"], d) if s["kind"] == "lm" else None
        self.blocks = nn.ModuleList([Pair(d, h, s["act"], s.get("ln", False)) for h in s["widths"]])
        out = s["vocab"] if s["kind"] == "lm" else d
        self.head = nn.Linear(d, out, bias=s["kind"] != "lm")
        if s.get("tied") and self.emb is not None:
            self.head.weight = self.emb.weight
        linears = [m for m in self.modules() if isinstance(m, nn.Linear)]
        if 0 <= s.get("frozen", -1) < len(linears):
            for p in linears[s["frozen"]].parameters():
                p.requires_grad_(False)

    def forward(self, x):
        h = self.emb(x) if self.emb is not None else x
        for b in self.blocks:
            h = b(h)
        return self.head(h)


def build_model():
    return Model(SPEC)


def make_batch(step):
    g = torch.Generator().manual_seed(1000 + step)
    if SPEC["kind"] == "lm":
        x = torch.randint(0, SPEC["vocab"], (BATCH, SEQ), generator=g)
        return x, torch.roll(x, 1, 1)
    x = torch.randn(BATCH, SPEC["d"], generator=g)
    return x, torch.sin(x)


def loss_fn(model, batch):
    x, y = batch
    out = model(x)
    if SPEC["kind"] == "lm":
        return F.cross_entropy(out.flatten(0, 1), y.flatten())
    return F.mse_loss(out, y)


def make_optimizer(params):
    o = SPEC.get("opt", "adamw")
    kw = dict(lr=SPEC.get("lr", 1e-2), weight_decay=SPEC.get("wd", 0.0), foreach=SPEC.get("foreach"))
    if o == "sgd":
        return torch.optim.SGD(params, momentum=SPEC.get("momentum", 0.0), **kw)
    return (torch.optim.Adam if o == "adam" else torch.optim.AdamW)(params, **kw)


def tp_plan(model):
    plan = {}
    for i in range(len(model.blocks)):
        plan[f"blocks.{i}.up"] = ColwiseParallel()
        plan[f"blocks.{i}.down"] = RowwiseParallel()
    plan["head"] = ColwiseParallel(output_layouts=Replicate())
    if model.emb is not None:
        plan["emb"] = RowwiseParallel(input_layouts=Replicate(), output_layouts=Replicate())
    return plan
