# Sanity checks for a trained diffusion model, on validation images outside the test set.
# Checks that averaging samples helps, that outputs match the LR when downsampled, and that there is no colour cast.

import argparse
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT / "diffusion"))

import torch
import torch.nn.functional as F

from evaluate import save_png
from metrics import SRMetrics
from operators import BicubicDown
from data import SRTrainSet
from train import build, cached_pairs, full_cfg, load_crop

# The larger scale chains two downsampling factors, as in DIP.
FACTORS = {8: (8,), 16: (8, 2)}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--cache", default="")
    p.add_argument("--out", required=True, help="run folder containing last.pt")
    p.add_argument("--scale", type=int, default=8, choices=[8, 16])
    p.add_argument("--start", type=int, default=10, help="first val image index (10 = 0811, outside the test set)")
    p.add_argument("--n_images", type=int, default=3)
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--k", type=int, default=4, help="samples per image")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--eps_bias", action="store_true", help="only measure the noise-prediction bias, then stop")
    a = p.parse_args()
    a.cache = a.cache or os.path.join(a.data, "cache")
    return a


# Same mixed precision choice as training, unless full precision is asked for.
def pick_amp(a, device):
    if a.fp32 or device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


# Rebuilds the network from the checkpoint's settings and loads its EMA weights.
def load_ema(a, device):
    ck = torch.load(os.path.join(a.out, "last.pt"), map_location=device)
    ema = build(full_cfg(ck["config"]), a.scale, device)
    ema.load_state_dict(ck["ema"])
    return ema.eval(), ck["it"]


# How well an output explains the LR image: PSNR between its downsampled version and the LR.
def lr_psnr(x, lr, down):
    return -10 * math.log10(F.mse_loss(down(x).clamp(0, 1), lr).item())


# Draws several samples for one image and scores bicubic, one sample, their mean and HR itself.
# Each entry holds PSNR-Y against HR, the LR fit, and the mean error per colour channel.
@torch.no_grad()
def check_image(ema, lr, hr, a, metrics, down, amp, seed):
    torch.manual_seed(seed)
    samples = ema.sample(lr.expand(a.k, -1, -1, -1), amp)
    one, mean = samples[:1], samples.mean(0, keepdim=True)
    bic = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)

    r = {}
    for name, x in (("bicubic", bic), ("sample", one), (f"mean{a.k}", mean), ("hr", hr)):
        psnr = metrics(x, hr)["psnr_y"] if name != "hr" else float("inf")
        colour = ((x - hr).mean((0, 2, 3)) * 255).tolist()
        r[name] = (psnr, lr_psnr(x, lr, down), colour)

    # Spread between samples shows how much the model's invented detail varies.
    spread = samples.std(0).mean().item() * 255
    return r, spread, bic, one, mean


def print_image(img_id, r, spread):
    print(f"{img_id}: {'':9} {'PSNR-Y':>7} {'LR fit':>7} mean error R/G/B (0-255)")
    for name, (ps, lp, col) in r.items():
        print(f"{name:9} {ps:7.2f} {lp:7.2f}   " + " ".join(f"{c:+5.2f}" for c in col))
    print(f"sample-to-sample std {spread:.2f} (0-255)\n")


def print_summary(rows):
    def avg(name, i):
        return sum(r[name][i] for r in rows) / len(rows)

    parts = [f"{n} PSNR {avg(n, 0):.2f}, LR fit {avg(n, 1):.2f}" for n in rows[0] if n != "hr"]
    print("mean over images: " + " | ".join(parts) + f" | hr LR fit {avg('hr', 1):.2f}")


def main():
    a = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = pick_amp(a, device)
    ema, it = load_ema(a, device)
    if a.eps_bias:
        return eps_bias(ema, a, device, amp)

    metrics, down = SRMetrics(a.scale, device), BicubicDown(FACTORS[a.scale]).to(device)
    out_dir = os.path.join(a.out, "diagnose" + ("_fp32" if a.fp32 else ""))
    os.makedirs(out_dir, exist_ok=True)
    print(f"EMA weights from iteration {it} | {'fp32' if amp is None else amp} | {a.n_images} images from index {a.start} | crop {a.crop} | K={a.k}")
    # A perfect sampler's single sample has twice the lowest possible error, and averaging samples moves towards it.
    print(f"theory for a perfect sampler: mean of {a.k} gains {10 * math.log10(2 / (1 + 1 / a.k)):.2f} dB over one sample\n")

    rows = []
    for idx, (h, l) in enumerate(cached_pairs(a, "valid", a.n_images, start=a.start)):
        img_id = os.path.basename(h)[:4]
        lr, hr = load_crop(h, l, a.scale, a.crop, device)
        r, spread, bic, one, mean = check_image(ema, lr, hr, a, metrics, down, amp, idx)
        rows.append(r)
        print_image(img_id, r, spread)

        # Side by side comparison, and the detail one sample adds over bicubic, brightened to be visible.
        save_png(torch.cat([bic, one, mean, hr], -1), os.path.join(out_dir, f"{img_id}_bic_sample_mean_hr.png"))
        save_png(((one - bic) * 4 + 0.5), os.path.join(out_dir, f"{img_id}_added_detail_x4.png"))

    print_summary(rows)
    print(f"images saved to {out_dir}")


# Mean of the predicted minus the true noise per channel at fixed timesteps, over random training crops.
# A small bias here adds up over the sampling steps and shows as a colour cast.
@torch.no_grad()
def eps_bias(ema, a, device, amp, batches=8, batch=16, lr_patch=16):
    pairs = cached_pairs(a, "train", 100)
    ds = SRTrainSet([h for h, _ in pairs], [l for _, l in pairs], a.scale, lr_patch, batches * batch)
    torch.manual_seed(0)
    crops = [ds[i] for i in range(batches * batch)]
    print(f"{'t':>4} mean(pred - true noise) R/G/B, x1000 (each value is an average over ~{batches * batch * (lr_patch * a.scale) ** 2:,} pixels)")

    for t in sorted({min(t, ema.n_times - 1) for t in (0, 10, 50, 100, 250, 500, 750, 999)}):
        tot = torch.zeros(3, device=device)
        for b in range(batches):
            chunk = crops[b * batch:(b + 1) * batch]
            lr = torch.stack([c[0] for c in chunk]).to(device).float() / 255
            hr = torch.stack([c[1] for c in chunk]).to(device).float() / 255

            # Noise the target to timestep t as in training, then compare the model's noise estimate with the truth.
            up = ema.upsample(lr)
            tt = torch.full((batch,), t, device=device, dtype=torch.long)
            x_t, eps = ema.make_noisy(ema.to_x0(hr, up), tt)
            with torch.autocast(device_type=device.type, dtype=amp, enabled=amp is not None):
                pred = ema.model(x_t, tt, ema.scale_to_minus_one_to_one(up)).float()
            tot += (pred - eps).mean((0, 2, 3)) / batches
        print(f"{t:>4}  " + " ".join(f"{v * 1000:+7.2f}" for v in tot.tolist()))


if __name__ == "__main__":
    main()
