"""A small GPT-style language model: token and position embeddings, pre-norm blocks with causal attention and an
MLP, and a vocabulary head trained with cross-entropy. The TP plan is the usual Megatron one: q, k, v and the first
MLP layer column-wise, the attention output and the second MLP layer row-wise, the head column-wise with gathered
logits. Embeddings and norms stay replicated.

    trainfuzz check examples/check/gpt.py --parallel fsdp2,tp,fsdp2+tp --ranks 4
    trainfuzz check examples/check/gpt.py --ranks 4 --steps 4 --checkpoint 2 --load-ranks 2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import Replicate
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

VOCAB, SEQ, D, HEADS, LAYERS = 64, 8, 32, 4, 2


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.hd = D // HEADS
        self.q = nn.Linear(D, D)
        self.k = nn.Linear(D, D)
        self.v = nn.Linear(D, D)
        self.o = nn.Linear(D, D)

    def forward(self, x):
        B, L, _ = x.shape
        # -1 heads: under tensor parallelism each rank holds HEADS / tp of them
        q, k, v = (f(x).reshape(B, L, -1, self.hd).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, L, -1))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D, 4 * D)
        self.fc2 = nn.Linear(4 * D, D)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D)
        self.attn = Attention()
        self.ln2 = nn.LayerNorm(D)
        self.mlp = MLP()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, D)
        self.pos = nn.Embedding(SEQ, D)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.ln_f = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB, bias=False)

    def forward(self, idx):
        h = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.blocks:
            h = b(h)
        return self.head(self.ln_f(h))


def build_model():
    return GPT()


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    t = torch.randint(0, VOCAB, (8, SEQ + 1), generator=g)
    return t[:, :-1], t[:, 1:]


def loss_fn(model, batch):
    x, y = batch
    logits = model(x)
    return F.cross_entropy(logits.reshape(-1, VOCAB), y.reshape(-1))


def make_optimizer(params):
    return torch.optim.AdamW(params, lr=1e-3, weight_decay=0.1)


def tp_plan(model):
    plan = {"head": ColwiseParallel(output_layouts=Replicate())}
    for i in range(LAYERS):
        b = f"blocks.{i}"
        plan.update({f"{b}.attn.{n}": ColwiseParallel() for n in ("q", "k", "v")})
        plan[f"{b}.attn.o"] = RowwiseParallel()
        plan[f"{b}.mlp.fc1"] = ColwiseParallel()
        plan[f"{b}.mlp.fc2"] = RowwiseParallel()
    return plan
