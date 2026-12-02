"""Test-only setup: at step 1 rank 0 waits in an extra barrier that no other rank enters, and nothing raises."""

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def build_model():
    return nn.Sequential(nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 8))


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, 8, generator=g), torch.randn(8, 8, generator=g), step


def loss_fn(model, batch):
    x, y, step = batch
    if step == 1 and dist.is_initialized() and dist.get_rank() == 0:
        dist.barrier()
    return F.mse_loss(model(x), y)
