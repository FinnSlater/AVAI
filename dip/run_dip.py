# Deep Image Prior for SR (Ulyanov et al.). There is no training set because a fresh network is fitted to each LR image.
# The fitting loop follows the lab (Adam on the LR reconstruction error, a perturbed input code and an averaged output).
# New from the lab: the exact bicubic forward model, noisy inputs, and logging HR quality per iteration.
# The HR image is never used for fitting, so the iteration count is calibrated on training images first.

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))

import torch
import torch.nn.functional as F

from data import cache_as_npy, list_pairs, load_val_pair
from evaluate import center_crop_pair, degrade_val_lr, save_png
from metrics import SRMetrics
from model import skip
from operators import BicubicDown
from utils import append_csv, fmt

# The larger scale is the official LR downscaled again by two, so its downsampler chains both factors.
FACTORS = {8: (8,), 16: (8, 2)}


def parse_args():
    p = argparse.ArgumentParser()

    # Data and output.
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--cache", default="", help="default: <data>/cache")
    p.add_argument("--out", default="", help="default: runs/dip_x<scale>")
    p.add_argument("--scale", type=int, default=8, choices=sorted(FACTORS))
    p.add_argument("--split", default="valid", choices=["valid", "train"])
    p.add_argument("--n_images", type=int, default=10)
    p.add_argument("--crop", type=int, default=512, help="HR centre-crop size")
    p.add_argument("--sigma", type=float, default=0.0, help="Gaussian noise added to the LR input (0-255)")

    # Fitting parameters, with the values from the official DIP SR settings.
    # In the lab these are num_iter, LR, reg_noise_std and exp_weight, and the network sizes passed to get_net.
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--reg_noise", type=float, default=0.05)
    p.add_argument("--ema", type=float, default=0.99)
    p.add_argument("--input_depth", type=int, default=32)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--skip", type=int, default=4)
    p.add_argument("--scales", type=int, default=5)

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--save_images", action="store_true")
    a = p.parse_args()

    # Default folders, with relative output paths taken from the project folder.
    a.cache = a.cache or os.path.join(a.data, "cache")
    a.out = a.out or str(ROOT / "runs" / (f"dip_x{a.scale}" + (f"_s{a.sigma:g}" if a.sigma else "")))
    if not os.path.isabs(a.out):
        a.out = str(ROOT / a.out)
    return a


# The lab's get_net(input_depth, 'skip', ...) with the same settings.
def build_net(a):
    return skip(a.input_depth, 3, a.channels, a.skip, a.scales)


# The lab's get_noise with INPUT = 'noise': uniform noise scaled by a tenth, at the HR size.
def make_input(a, hr_size, device):
    return torch.rand(1, a.input_depth, *hr_size, device=device) * 0.1


# The lab's optimisation loop, fitting one network to one LR image. Returns the averaged output and the time taken.
def fit_image(lr, hr, a, downsample, metrics, curve_path, device):
    torch.manual_seed(a.seed)
    net = build_net(a).to(device)
    net_input = make_input(a, hr.shape[-2:], device)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    out_avg = None

    start = time.time()
    for it in range(1, a.iters + 1):
        # Perturb the input a little at every step, as in the lab.
        perturbed = net_input + torch.randn_like(net_input) * a.reg_noise
        out = net(perturbed)

        # The lab compares the output with the noisy image directly. For SR it is downsampled first.
        loss = F.mse_loss(downsample(out), lr)
        opt.zero_grad()
        loss.backward()
        opt.step()

        # Exponential average of the outputs, as in the lab.
        with torch.no_grad():
            if out_avg is None:
                out_avg = out.detach()
            else:
                out_avg = out_avg * a.ema + out.detach() * (1 - a.ema)

        if it % a.log_every == 0:
            log_progress(curve_path, it, loss, out.detach(), out_avg, hr, metrics)

    return out_avg, time.time() - start


# The HR scores are only recorded; they never affect the fitting or when it stops.
def log_progress(curve_path, it, loss, out, out_avg, hr, metrics):
    psnr_lr = -10 * torch.log10(loss).item()
    raw = metrics(out, hr)
    smooth = metrics(out_avg, hr)

    append_csv(curve_path, {
        "it": it,
        "loss": loss.item(),
        "psnr_lr": psnr_lr,
        "psnr_y": raw["psnr_y"],
        "psnr_y_smooth": smooth["psnr_y"],
        "ssim_y_smooth": smooth["ssim_y"],
    })
    print(f"  it {it:>5d} | fit to LR {psnr_lr:6.2f} dB | HR {raw['psnr_y']:.2f} dB | averaged {smooth['psnr_y']:.2f} dB",
          flush=True)


# Lists the LR/HR pairs for the chosen split, decoding each PNG once into the cache.
def list_images(a):
    hr_dir = os.path.join(a.data, f"DIV2K_{a.split}_HR")
    lr_dir = os.path.join(a.data, f"DIV2K_{a.split}_LR_x{a.scale}")
    pairs = list_pairs(hr_dir, lr_dir)[:a.n_images]

    hr_npys = cache_as_npy([h for h, _ in pairs], os.path.join(a.cache, os.path.basename(hr_dir)), 1)
    lr_npys = cache_as_npy([l for _, l in pairs], os.path.join(a.cache, os.path.basename(lr_dir)), 1)
    return list(zip(hr_npys, lr_npys))


# Loads one image pair as tensors between zero and one: the centre crop, with seeded noise on the LR.
# The noise seed depends only on the image's position, so every method sees exactly the same noisy input.
def load_image(hr_npy, lr_npy, idx, a, device):
    lr, hr = load_val_pair(hr_npy, lr_npy, a.scale)
    lr, hr = center_crop_pair(lr, hr, a.scale, a.crop)
    lr = degrade_val_lr(lr[None].float().div(255).to(device), a.sigma, idx)
    hr = hr[None].float().div(255).to(device)
    return lr, hr


# Ids of images already in the results table, so re-running the same command carries on where it stopped.
def finished_ids(table):
    if not os.path.exists(table):
        return set()
    with open(table) as f:
        return {r["id"] for r in csv.DictReader(f)}


# Averages the per-image table into summary.json.
def write_summary(table, a):
    with open(table) as f:
        rows = list(csv.DictReader(f))
    metric_keys = [k for k in rows[0] if k not in ("id", "seconds")]
    means = {k: sum(float(r[k]) for r in rows) / len(rows) for k in metric_keys}

    summary = {**means, "n_images": len(rows), "sigma": a.sigma, "scale": a.scale, "iters": a.iters}
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"mean over {len(rows)} images: " + fmt(means))


def main():
    a = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for sub in ("curves", "images"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)

    downsample = BicubicDown(FACTORS[a.scale]).to(device)
    curve_metrics = SRMetrics(a.scale, device)
    final_metrics = SRMetrics(a.scale, device, use_lpips=a.lpips)
    images = list_images(a)
    print(f"DIP x{a.scale} | sigma {a.sigma:g} | {len(images)} {a.split} images | {a.iters} iterations | device {device}")

    table = os.path.join(a.out, "per_image.csv")
    done = finished_ids(table)

    for idx, (hr_npy, lr_npy) in enumerate(images):
        img_id = os.path.basename(hr_npy)[:4]
        if img_id in done:
            print(f"{img_id}: done, skipping")
            continue

        # Fit DIP to this image.
        lr, hr = load_image(hr_npy, lr_npy, idx, a, device)
        curve_path = os.path.join(a.out, "curves", f"{img_id}.csv")
        if os.path.exists(curve_path):
            os.remove(curve_path)  # Left over from a run that stopped part-way through this image.
        sr, seconds = fit_image(lr, hr, a, downsample, curve_metrics, curve_path, device)

        # Score DIP and bicubic upsampling against HR, and add a row to the table.
        bicubic = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)
        dip_scores = final_metrics(sr, hr)
        bicubic_scores = final_metrics(bicubic, hr)
        print(f"{img_id}: DIP {fmt(dip_scores)} | bicubic {fmt(bicubic_scores)} | {seconds / 60:.1f} min")

        row = {"id": img_id, "seconds": round(seconds, 1)}
        row.update({f"dip_{k}": v for k, v in dip_scores.items()})
        row.update({f"bicubic_{k}": v for k, v in bicubic_scores.items()})
        append_csv(table, row)

        if a.save_images:
            for name, img in (("dip", sr), ("bicubic", bicubic), ("hr", hr), ("lr", lr)):
                save_png(img, os.path.join(a.out, "images", f"{img_id}_{name}.png"))

    write_summary(table, a)


if __name__ == "__main__":
    main()
