# Small training helpers shared by the methods.

import csv
import math
import os

import torch


# Linear warm-up, then cosine decay down to min_lr.
def cosine_lr(it, total, base, min_lr, warmup):
    if it < warmup:
        return base * (it + 1) / warmup
    t = (it - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base - min_lr) * (1 + math.cos(math.pi * t))


@torch.no_grad()
def ema_update(ema, model, decay):
    for e, m in zip(ema.parameters(), model.parameters()):
        e.lerp_(m, 1.0 - decay)


# Writes to a temporary file first, so a disconnect never leaves a half-written checkpoint.
def atomic_save(obj, path):
    torch.save(obj, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def fmt(metrics):
    return " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
