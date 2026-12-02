"""LoRA fine-tuning: frozen base layers with trainable low-rank adapters (lora_b starts at zero, as in the LoRA
paper and torchtune). Only the adapters reach the optimizer. Under tensor parallelism the adapter that produces a
sharded output is sharded like its base layer, and the adapter that reads a sharded input is row-wise.

    trainfuzz check examples/check/lora.py --parallel fsdp2,tp,fsdp2+tp --ranks 4 --steps 4
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel

D, HIDDEN, RANK, ALPHA, LAYERS = 16, 32, 4, 8, 2


class LoRALinear(nn.Module):
    def __init__(self, din, dout):
        super().__init__()
        self.base = nn.Linear(din, dout)
        self.base.requires_grad_(False)
        self.lora_a = nn.Linear(din, RANK, bias=False)
        self.lora_b = nn.Linear(RANK, dout, bias=False)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x):
        return self.base(x) + self.lora_b(self.lora_a(x)) * (ALPHA / RANK)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = LoRALinear(D, HIDDEN)
        self.fc2 = LoRALinear(HIDDEN, D)

    def forward(self, x):
        return x + self.fc2(F.silu(self.fc1(x)))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


def build_model():
    return Model()


def make_batch(step):
    g = torch.Generator().manual_seed(500 + step)
    x = torch.randn(8, 4, D, generator=g)
    return x, x.flip(-1)


def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)


def make_optimizer(params):
    return torch.optim.AdamW(params, lr=1e-2)


def tp_plan(model):
    plan = {}
    for i in range(LAYERS):
        b = f"blocks.{i}"
        plan[f"{b}.fc1.base"] = ColwiseParallel()
        plan[f"{b}.fc1.lora_b"] = ColwiseParallel()
        plan[f"{b}.fc2.base"] = RowwiseParallel()
        plan[f"{b}.fc2.lora_a"] = RowwiseParallel()
    return plan
