# Trains SwinIR-light on DIV2K, then evaluates it on the test crops. The training process follows the SwinIR paper.
import argparse
import copy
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
from torch.utils.data import DataLoader

from data import SRTrainSet, add_gaussian_noise, cache_as_npy, list_pairs, load_val_pair
from evaluate import center_crop_pair, degrade_val_lr, save_png
from metrics import SRMetrics
from model import SwinIRLight
from utils import append_csv, atomic_save, cosine_lr, ema_update, fmt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--cache", default="", help="default: <data>/cache")
    p.add_argument("--out", default="", help="default: runs/swinir_x<scale>")
    p.add_argument("--scale", type=int, default=8, choices=[8, 16])

    # Training.
    p.add_argument("--iters", type=int, default=50_000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr_patch", type=int, default=0, help="LR crop, multiple of 8")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--noise_max", type=float, default=0.0, help="train on LR + noise")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--ckpt_every", type=int, default=2000)
    p.add_argument("--val_every", type=int, default=5000)
    p.add_argument("--val_start", type=int, default=10, help="periodic val uses val images from this index")
    p.add_argument("--val_n", type=int, default=10)
    p.add_argument("--val_crop", type=int, default=512)

    # Evaluation.
    p.add_argument("--eval_only", action="store_true", help="evaluate the EMA weights in <out>/last.pt")
    p.add_argument("--sigma", type=float, default=0.0, help="Gaussian noise added to the LR input (0-255)")
    p.add_argument("--n_images", type=int, default=10)
    p.add_argument("--crop", type=int, default=512)
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--save_images", action="store_true")
    a = p.parse_args()

    # Default folders, with relative output paths taken from the project folder.
    a.cache = a.cache or os.path.join(a.data, "cache")
    a.out = a.out or str(ROOT / "runs" / f"swinir_x{a.scale}")
    if not os.path.isabs(a.out):
        a.out = str(ROOT / a.out)
    a.lr_patch = a.lr_patch or 384 // a.scale
    return a


# The HR/LR pairs of a split as cached .npy files, optionally only n of them from index start.
def cached_pairs(a, split, n=0, workers=1, start=0):
    hr_dir = os.path.join(a.data, f"DIV2K_{split}_HR")
    lr_dir = os.path.join(a.data, f"DIV2K_{split}_LR_x{a.scale}")
    pairs = list_pairs(hr_dir, lr_dir)[start:]
    if n:
        pairs = pairs[:n]

    hr_cache = os.path.join(a.cache, os.path.basename(hr_dir))
    lr_cache = os.path.join(a.cache, os.path.basename(lr_dir))
    hr_npys = cache_as_npy([h for h, _ in pairs], hr_cache, workers)
    lr_npys = cache_as_npy([l for _, l in pairs], lr_cache, workers)
    return list(zip(hr_npys, lr_npys))


# Loads one pair as the centre crop, with values between zero and one and a batch dimension.
def load_crop(h, l, scale, crop, device):
    lr, hr = center_crop_pair(*load_val_pair(h, l, scale), scale, crop)
    return lr[None].float().div(255).to(device), hr[None].float().div(255).to(device)


# Bicubic upsampling of the LR image to the HR size, the baseline every method is compared with.
def bicubic(lr, hr):
    return F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)


# Mean metricss for the EMA model and bicubic on the same clean validation crops.
@torch.no_grad()
def quick_val(ema, val_npys, a, device, metrics):
    sums = {}
    for h, l in val_npys:
        lr, hr = load_crop(h, l, a.scale, a.val_crop, device)
        r = {**metrics(ema(lr).float(), hr), **{f"bicubic_{k}": v for k, v in metrics(bicubic(lr, hr), hr).items()}}
        for k, v in r.items():
            sums[k] = sums.get(k, 0.0) + v / len(val_npys)
    return sums


# Scores the same test crops and noise as DIP and diffusion, writing one row per image.
@torch.no_grad()
def evaluate(ema, a, device):
    out = os.path.join(a.out, f"eval_s{a.sigma:g}")
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    table = os.path.join(out, "per_image.csv")
    done = set()
    if os.path.exists(table):
        with open(table) as f:
            done = {r["id"] for r in csv.DictReader(f)}

    metrics = SRMetrics(a.scale, device, use_lpips=a.lpips)
    for idx, (h, l) in enumerate(cached_pairs(a, "valid", a.n_images)):
        img_id = os.path.basename(h)[:4]
        if img_id in done:
            print(f"{img_id}: done, skipping")
            continue

        lr, hr = load_crop(h, l, a.scale, a.crop, device)
        lr = degrade_val_lr(lr, a.sigma, idx)
        t0 = time.time()
        sr = ema(lr).float()
        if device.type == "cuda":
            torch.cuda.synchronize()
        secs = time.time() - t0

        bic = bicubic(lr, hr)
        r_s, r_b = metrics(sr, hr), metrics(bic, hr)
        print(f"{img_id}: swinir {fmt(r_s)} | bicubic {fmt(r_b)} | {secs:.2f} s", flush=True)
        if a.save_images:
            for name, img in (("swinir", sr), ("bicubic", bic), ("hr", hr), ("lr", lr)):
                save_png(img, os.path.join(out, "images", f"{img_id}_{name}.png"))
        append_csv(table, {"id": img_id, "seconds": round(secs, 3), **{f"swinir_{k}": v for k, v in r_s.items()},
                           **{f"bicubic_{k}": v for k, v in r_b.items()}})

    with open(table) as f:
        rows = list(csv.DictReader(f))
    keys = [k for k in rows[0] if k not in ("id", "seconds")]
    summary = {k: sum(float(r[k]) for r in rows) / len(rows) for k in keys}
    print(f"mean over {len(rows)} images: " + fmt(summary))
    summary.update(n_images=len(rows), sigma=a.sigma)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


# Newer GPUs use bfloat16. Older ones use float16 with a gradient scaler.
def pick_amp_dtype(cuda):
    if not cuda:
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


# Resumes from the last checkpoint if is one. Returns the iteration to start from.
def restore(ck, model, ema, opt, scaler):
    if not ck:
        return 0
    model.load_state_dict(ck["model"])
    ema.load_state_dict(ck["ema"])
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    print(f"resumed from iteration {ck['it']}")
    return ck["it"]


def make_loader(train_npys, a, start, cuda):
    hr_paths = [h for h, _ in train_npys]
    lr_paths = [l for _, l in train_npys]
    ds = SRTrainSet(hr_paths, lr_paths, a.scale, a.lr_patch, length=(a.iters - start) * a.batch)
    return DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, pin_memory=cuda,
                      drop_last=True, persistent_workers=a.workers > 0)


def log_training(a, it, mean_loss, lr_now, ms_per_it, cuda):
    hours_left = ms_per_it * (a.iters - it) / 3.6e6
    mem_gb = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
    print(f"it {it:>7d} | loss {mean_loss:.4f} | lr {lr_now:.2e} | {ms_per_it:.0f} ms/it | "
          f"ETA {hours_left:.2f} h | mem {mem_gb:.1f} GB", flush=True)
    append_csv(os.path.join(a.out, "train_log.csv"),
               {"it": it, "loss": mean_loss, "lr": lr_now, "ms_per_it": ms_per_it})


def main():
    a = parse_args()
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    amp_dtype = pick_amp_dtype(cuda)
    os.makedirs(a.out, exist_ok=True)
    last_path = os.path.join(a.out, "last.pt")

    model = SwinIRLight(scale=a.scale).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SwinIR-light x{a.scale} | params {n_params / 1e6:.3f}M | device {device} | amp {amp_dtype}")
    ck = torch.load(last_path, map_location=device) if os.path.exists(last_path) else None

    # With --eval_only there is no training. The saved EMA weights are scored on the test crops..
    if a.eval_only:
        ema.load_state_dict(ck["ema"])
        evaluate(ema, a, device)
        return

    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(0.9, 0.99))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    it = restore(ck, model, ema, opt, scaler)
    if it >= a.iters:
        print(f"already trained to iteration {it} (--iters {a.iters})")
        return
    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)

    train_npys = cached_pairs(a, "train", workers=a.workers)
    loader = make_loader(train_npys, a, it, cuda)
    val_npys = cached_pairs(a, "valid", a.val_n, start=a.val_start)
    metrics = SRMetrics(a.scale, device)
    print(f"{len(train_npys)} train images, HR patch {a.lr_patch * a.scale} | batch {a.batch} | {a.iters} iters")

    loss_sum, n_win, t_win = 0.0, 0, time.time()
    model.train()
    for lr_b, hr_b in loader:
        lr_b = lr_b.to(device, non_blocking=True).float().div_(255)
        hr_b = hr_b.to(device, non_blocking=True).float().div_(255)

        # Noise-blind training draws a fresh noise level for every patch when noise_max is set.
        if a.noise_max > 0:
            sigma = torch.rand(lr_b.shape[0], device=device) * a.noise_max
            lr_b = add_gaussian_noise(lr_b, sigma)

        for g in opt.param_groups:
            g["lr"] = cosine_lr(it, a.iters, a.lr, a.min_lr, a.warmup)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            sr = model(lr_b)
        loss = F.l1_loss(sr.float(), hr_b)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        # The EMA decay ramps up early on, so the average is not dominated by the random initial weights.
        ema_update(ema, model, min(a.ema, (1 + it) / (10 + it)))
        it += 1
        loss_sum += loss.item()
        n_win += 1

        if it % a.log_every == 0:
            ms_per_it = 1000 * (time.time() - t_win) / n_win
            log_training(a, it, loss_sum / n_win, opt.param_groups[0]["lr"], ms_per_it, cuda)
            loss_sum, n_win, t_win = 0.0, 0, time.time()

        finished = it == a.iters
        if it % a.val_every == 0 or finished:
            r = quick_val(ema, val_npys, a, device, metrics)
            print(f"[val ema, {len(val_npys)} crops of {a.val_crop}] it {it}: {fmt(r)}", flush=True)
            append_csv(os.path.join(a.out, "val_log.csv"), {"it": it, **r})
            t_win = time.time()  # Keeps validation time out of the speed figure.

        if it % a.ckpt_every == 0 or finished:
            checkpoint = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                          "scaler": scaler.state_dict(), "it": it}
            atomic_save(checkpoint, last_path)

    print(f"done at iteration {it}. Evaluate with --eval_only (same --out).")


if __name__ == "__main__":
    main()
