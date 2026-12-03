# Iterative back-projection (Irani and Peleg) on the saved clean diffusion outputs.
# Each step adds the upsampled LR residual up(LR - D(x)), with D the operator that made the LR.
# It uses only the LR image, never HR.

import csv
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from metrics import SRMetrics
from operators import BicubicDown
from dip_analysis import paired
from results import DIFF

RUNS_BP = [("x8", "diffusion_x8/eval_s0", 8, (8,)), ("x16", "diffusion_x16/eval_s0", 16, (8, 2))]
STEPS = [1, 10]
IDS = [f"{i:04d}" for i in range(801, 811)]


def load(path):
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1)[None]


def lr_fit(x, lr, down):
    return -10 * math.log10(F.mse_loss(down(x), lr).item())


# Runs back-projection on one image and returns the raw output plus the result after each step in STEPS.
def back_project(sr, lr, size, down):
    x, outs = sr, {"raw": sr}
    for n in range(1, max(STEPS) + 1):
        up = F.interpolate(lr - down(x), size=size, mode="bicubic", align_corners=False)
        x = (x + up).clamp(0, 1)
        if n in STEPS:
            outs[n] = x
    return outs


# Per-image scores of the saved final-step images, used by the qualitative figure.
def write_scores(folder, res):
    with open(os.path.join(folder, "per_image_bp.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "diffusion_bp_psnr_y", "diffusion_bp_ssim_y", "diffusion_bp_lpips"])
        r = res[max(STEPS)]
        for n, i in enumerate(IDS):
            w.writerow([i, r["psnr_y"][n], r["ssim_y"][n], r["lpips"][n]])


def print_table(label, res, col):
    print(f"\n{label}: diffusion raw vs back-projected (10 images; change vs raw with paired 95% CI)")
    print(f"{'':6} {'PSNR-Y':>7} {'SSIM-Y':>7} {'LPIPS':>7} {'LR fit':>7}   colour R/G/B   | dPSNR [CI]  dLPIPS [CI]")
    for k in ["raw"] + STEPS:
        r = res[k]
        c = np.mean(col[k], 0)
        line = (f"{('raw' if k == 'raw' else f'BP {k}'):6} {np.mean(r['psnr_y']):7.2f} {np.mean(r['ssim_y']):7.3f} "
                f"{np.mean(r['lpips']):7.3f} {np.mean(r['fit']):7.2f}   " + " ".join(f"{v:+5.2f}" for v in c))
        if k != "raw":
            g, lo, hi = paired(r["psnr_y"], res["raw"]["psnr_y"])
            gl, lol, hil = paired(r["lpips"], res["raw"]["lpips"])
            line += f" | {g:+.2f} [{lo:+.2f},{hi:+.2f}]  {gl:+.3f} [{lol:+.3f},{hil:+.3f}]"
        print(line)


@torch.no_grad()
def main():
    for label, folder, scale, factors in RUNS_BP:
        folder = os.path.join(DIFF, folder)
        down, metrics = BicubicDown(factors), SRMetrics(scale, "cpu", use_lpips=True)
        os.makedirs(os.path.join(folder, "images_bp"), exist_ok=True)
        res = {k: {m: [] for m in ("psnr_y", "ssim_y", "lpips", "fit")} for k in ["raw"] + STEPS}
        col = {k: [] for k in ["raw"] + STEPS}

        for i in IDS:
            lr, sr, hr = (load(os.path.join(folder, "images", f"{i}_{k}.png")) for k in ("lr", "diffusion", "hr"))
            outs = back_project(sr, lr, hr.shape[-2:], down)

            for k, y in outs.items():
                y = (y * 255).round() / 255  # Scores what a saved PNG would hold.
                for m, v in metrics(y, hr).items():
                    if m in res[k]:
                        res[k][m].append(v)
                res[k]["fit"].append(lr_fit(y, lr, down))
                col[k].append(((y - hr).mean((0, 2, 3)) * 255).numpy())

            Image.fromarray((outs[max(STEPS)][0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(
                os.path.join(folder, "images_bp", f"{i}_diffusion_bp.png"))

        write_scores(folder, res)
        print_table(label, res, col)


if __name__ == "__main__":
    main()
