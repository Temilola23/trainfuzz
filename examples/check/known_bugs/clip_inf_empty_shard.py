"""Known bug, docs/bugs.md §30 (pytorch/pytorch#207025): inf-norm gradient clipping when FSDP2 leaves a rank an
empty shard. Linear(8, 5) on 4 ranks splits its 5 rows 2, 2, 1, 0, so rank 3 holds no rows; the clip raises there
while ranks 0 to 2 wait for it in the all-reduce.

    trainfuzz check examples/check/known_bugs/clip_inf_empty_shard.py --ranks 4 --clip inf     # hangs, exit 2
    trainfuzz check examples/check/known_bugs/clip_inf_empty_shard.py --ranks 4 --clip 2       # matches
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model():
    return nn.Sequential(nn.Linear(8, 5), nn.Tanh(), nn.Linear(5, 8))


def make_batch(step):
    g = torch.Generator().manual_seed(step)
    return torch.randn(8, 8, generator=g), torch.randn(8, 8, generator=g)


def loss_fn(model, batch):
    x, y = batch
    return F.mse_loss(model(x), y)
