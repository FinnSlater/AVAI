# Shared evaluation helpers, so every method is scored on identical inputs.

import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import add_gaussian_noise, load_val_pair


# Adds the same seeded noise to a given evaluation image in every method's script.
def degrade_val_lr(lr, sigma, idx):
    if sigma <= 0:
        return lr
    g = torch.Generator().manual_seed(10_000 + idx)
    noise = torch.randn(lr.shape, generator=g).to(lr.device)
    return add_gaussian_noise(lr, torch.tensor([sigma], device=lr.device), noise)


# Aligned centre crop of an LR/HR pair. A crop size of zero keeps the full image.
def center_crop_pair(lr, hr, scale, hr_crop):
    if not hr_crop:
        return lr, hr
    c = hr_crop // scale
    assert c * scale == hr_crop and c <= min(lr.shape[-2:]), f"bad crop {hr_crop} for scale {scale}"
    y, x = (lr.shape[-2] - c) // 2, (lr.shape[-1] - c) // 2
    return lr[..., y:y + c, x:x + c], hr[..., y * scale:(y + c) * scale, x * scale:(x + c) * scale]


def save_png(img, path):
    arr = (img[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


# Mean metrics over validation images. With predict set to None it scores bicubic upsampling instead.
@torch.no_grad()
def validate(predict, val_npys, scale, device, metrics, sigma=0.0, limit=0, save_dir=None, n_save=0, hr_crop=0):
    sums, n = {}, 0
    for idx, (h, l) in enumerate(val_npys):
        if limit and idx >= limit:
            break

        lr, hr = center_crop_pair(*load_val_pair(h, l, scale), scale, hr_crop)
        lr = degrade_val_lr(lr[None].float().div(255).to(device), sigma, idx)
        hr = hr[None].float().div(255).to(device)
        if predict is None:
            sr = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)
        else:
            sr = predict(lr, sigma).float()

        for k, v in metrics(sr, hr).items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
        if save_dir and idx < n_save:
            os.makedirs(save_dir, exist_ok=True)
            save_png(sr, os.path.join(save_dir, f"{os.path.basename(h)[:4]}_s{int(sigma)}.png"))
    return {k: v / n for k, v in sums.items()}
