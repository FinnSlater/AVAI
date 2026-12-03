# Trains the conditional DDPM on DIV2K, then evaluates it on the test crops.
# The model, loss, and optimiser follow the lab. New from the lab: the SR data, noisy inputs, EMA weights, and checkpointing.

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
from model import Denoiser, Diffusion
from utils import append_csv, atomic_save, ema_update, fmt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(ROOT / "data"))
    p.add_argument("--cache", default="", help="default: <data>/cache")
    p.add_argument("--out", default="", help="default: runs/diffusion_x<scale>")
    p.add_argument("--scale", type=int, default=8, choices=[8, 16])

    # Model and noise schedule, using the lab's configuration.
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--t_dim", type=int, default=256)
    p.add_argument("--n_times", type=int, default=1000)
    p.add_argument("--beta_min", type=float, default=1e-4)
    p.add_argument("--beta_max", type=float, default=2e-2)
    p.add_argument("--target", default="residual", choices=["residual", "image"])

    # Training.
    p.add_argument("--iters", type=int, default=100_000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr_patch", type=int, default=24, help="LR crop size")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--noise_max", type=float, default=0.0, help="train on LR + noise")
    p.add_argument("--init_from", default="", help="checkpoint to fine-tune from")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--ckpt_every", type=int, default=2000)
    p.add_argument("--val_every", type=int, default=5000)
    p.add_argument("--val_start", type=int, default=10, help="periodic val uses val images from this index")
    p.add_argument("--val_n", type=int, default=4)
    p.add_argument("--val_crop", type=int, default=256)

    # Evaluation.
    p.add_argument("--eval_only", action="store_true", help="evaluate the EMA weights in <out>/last.pt")
    p.add_argument("--sigma", type=float, default=0.0, help="Gaussian noise added to the LR input (0-255)")
    p.add_argument("--n_images", type=int, default=10)
    p.add_argument("--crop", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--save_images", action="store_true")
    p.add_argument("--n_samples", type=int, default=1)
    a = p.parse_args()

    # Default folders, with relative output paths taken from the project folder.
    a.cache = a.cache or os.path.join(a.data, "cache")
    a.out = a.out or str(ROOT / "runs" / f"diffusion_x{a.scale}")
    if not os.path.isabs(a.out):
        a.out = str(ROOT / a.out)
    return a


CONFIG_KEYS = ("hidden", "layers", "t_dim", "n_times", "beta_min", "beta_max", "target")


# The model settings stored in a checkpoint, so a resumed run rebuilds the same network.
def full_cfg(cfg):
    return {k: cfg[k] for k in CONFIG_KEYS}


# The lab's denoiser and diffusion process, built from those settings.
def build(cfg, scale, device):
    net = Denoiser(3, [cfg["hidden"]] * cfg["layers"], cfg["t_dim"])
    return Diffusion(net, scale, cfg["n_times"], [cfg["beta_min"], cfg["beta_max"]], cfg["target"]).to(device)


# HR and LR folders for one DIV2K split.
def split_dirs(a, split):
    return os.path.join(a.data, f"DIV2K_{split}_HR"), os.path.join(a.data, f"DIV2K_{split}_LR_x{a.scale}")


# The HR/LR pairs of a split as cached .npy files, optionally only n of them from index start.
def cached_pairs(a, split, n=0, workers=1, start=0):
    hr_dir, lr_dir = split_dirs(a, split)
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


def sample_seeded(diff, lr, seed, amp_dtype):
    torch.manual_seed(seed)  # The same starting noise for an image on every run.
    return diff.sample(lr, amp_dtype)


# Mean of several samples, drawn as one batch.
def sample_eval(diff, lr, seed, amp_dtype, a):
    torch.manual_seed(seed)
    return diff.sample(lr.expand(a.n_samples, -1, -1, -1), amp_dtype).mean(0, keepdim=True)


def eval_dir_name(a):
    return f"eval_s{a.sigma:g}" + (f"_n{a.n_samples}" if a.n_samples > 1 else "")


# Mean metrics for the EMA model and bicubic on the same validation crops.
# The first sample is saved so training progress can be watched.
@torch.no_grad()
def quick_val(ema, val_npys, a, device, metrics, amp_dtype, it):
    sums = {}
    for idx, (h, l) in enumerate(val_npys):
        lr, hr = load_crop(h, l, a.scale, a.val_crop, device)
        sr = sample_seeded(ema, lr, a.seed + idx, amp_dtype)
        bic = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)

        r = {**metrics(sr, hr), **{f"bicubic_{k}": v for k, v in metrics(bic, hr).items()}}
        for k, v in r.items():
            sums[k] = sums.get(k, 0.0) + v / len(val_npys)
        if idx == 0:
            save_png(torch.cat([bic, sr, hr], -1), os.path.join(a.out, "val_images", f"it{it:07d}.png"))
    return sums


# Scores the same test crops as DIP, writing one row per image so a disconnect loses at most one image.
@torch.no_grad()
def evaluate(ema, a, device, amp_dtype):
    out = os.path.join(a.out, eval_dir_name(a))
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
        sr = sample_eval(ema, lr, a.seed + idx, amp_dtype, a)
        secs = time.time() - t0

        bic = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False)
        r_d, r_b = metrics(sr, hr), metrics(bic, hr)
        print(f"{img_id}: diffusion {fmt(r_d)} | bicubic {fmt(r_b)} | {secs:.0f} s", flush=True)
        append_csv(table, {"id": img_id, "seconds": round(secs, 1), **{f"diffusion_{k}": v for k, v in r_d.items()},
                           **{f"bicubic_{k}": v for k, v in r_b.items()}})
        if a.save_images:
            for name, img in (("diffusion", sr), ("bicubic", bic), ("hr", hr), ("lr", lr)):
                save_png(img, os.path.join(out, "images", f"{img_id}_{name}.png"))

    with open(table) as f:
        rows = list(csv.DictReader(f))
    keys = [k for k in rows[0] if k not in ("id", "seconds")]
    summary = {k: sum(float(r[k]) for r in rows) / len(rows) for k in keys}
    summary.update(n_images=len(rows), sigma=a.sigma)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"mean over {len(rows)} images: " + fmt({k: v for k, v in summary.items() if k not in ("n_images", "sigma")}))


# Newer GPUs use bfloat16. Older ones use float16 with a gradient scaler, as in the lab.
def pick_amp_dtype(cuda):
    if not cuda:
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


# Resumes from the last checkpoint, or starts from another run's EMA weights when fine-tuning.
# Returns the iteration to start from.
def restore(ck, diff, ema, opt, scaler, cfg, a, device):
    if ck:
        diff.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        print(f"resumed from iteration {ck['it']}")
        return ck["it"]

    if a.init_from:
        init = torch.load(a.init_from, map_location=device)
        diff.load_state_dict(init["ema"])
        ema.load_state_dict(init["ema"])
        print(f"initialised from {a.init_from} (iteration {init['it']})")
    return 0


def make_loader(train_npys, a, start, cuda):
    hr_paths = [h for h, _ in train_npys]
    lr_paths = [l for _, l in train_npys]
    ds = SRTrainSet(hr_paths, lr_paths, a.scale, a.lr_patch, length=(a.iters - start) * a.batch)
    return DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, pin_memory=cuda,
                      drop_last=True, persistent_workers=a.workers > 0)


def log_training(a, it, mean_loss, seconds_per_it, cuda):
    hours_left = seconds_per_it * (a.iters - it) / 3600
    mem_gb = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
    print(f"it {it:>7d} | loss {mean_loss:.5f} | {1000 * seconds_per_it:.0f} ms/it | "
          f"ETA {hours_left:.2f} h | mem {mem_gb:.1f} GB", flush=True)
    append_csv(os.path.join(a.out, "train_log.csv"),
               {"it": it, "loss": mean_loss, "ms_per_it": 1000 * seconds_per_it})


def main():
    a = parse_args()
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp_dtype = pick_amp_dtype(cuda)
    os.makedirs(os.path.join(a.out, "val_images"), exist_ok=True)
    last_path = os.path.join(a.out, "last.pt")

    # A resumed run keeps the architecture stored in its checkpoint.
    ck = torch.load(last_path, map_location=device) if os.path.exists(last_path) else None
    cfg = full_cfg(ck["config"]) if ck else {k: getattr(a, k) for k in CONFIG_KEYS}
    diff = build(cfg, a.scale, device)
    ema = copy.deepcopy(diff).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in diff.parameters())
    print(f"Diffusion x{a.scale} | params {n_params / 1e6:.2f}M | {cfg} | device {device} | amp {amp_dtype}")

    # With --eval_only there is no training: the saved EMA weights are scored on the test crops.
    if a.eval_only:
        ema.load_state_dict(ck["ema"])
        evaluate(ema, a, device, amp_dtype)
        return

    opt = torch.optim.Adam(diff.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    start = restore(ck, diff, ema, opt, scaler, cfg, a, device)
    if start >= a.iters:
        print(f"already trained to iteration {start}")
        return
    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)

    train_npys = cached_pairs(a, "train", workers=a.workers)
    loader = make_loader(train_npys, a, start, cuda)
    val_npys = cached_pairs(a, "valid", a.val_n, start=a.val_start)
    metrics = SRMetrics(a.scale, device, use_lpips=a.lpips)
    print(f"{len(train_npys)} train images, HR patch {a.lr_patch * a.scale} | batch {a.batch} | {a.iters} iters")

    # Lab training step: MSE between the true and predicted noise.
    denoising_loss = torch.nn.MSELoss()
    it, loss_sum, t_win = start, 0.0, time.time()
    diff.train()
    for lr_b, hr_b in loader:
        lr_b = lr_b.to(device, non_blocking=True).float().div_(255)
        hr_b = hr_b.to(device, non_blocking=True).float().div_(255)
        if a.noise_max > 0:
            sigma = torch.rand(lr_b.shape[0], device=device) * a.noise_max
            lr_b = add_gaussian_noise(lr_b, sigma)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, epsilon, pred_epsilon = diff(hr_b, lr_b)
        loss = denoising_loss(pred_epsilon.float(), epsilon)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        # The EMA decay ramps up early on, so the average is not dominated by the random initial weights.
        ema_update(ema, diff, min(a.ema, (1 + it) / (10 + it)))
        it += 1
        loss_sum += loss.item()

        if it % a.log_every == 0:
            seconds_per_it = (time.time() - t_win) / a.log_every
            log_training(a, it, loss_sum / a.log_every, seconds_per_it, cuda)
            loss_sum, t_win = 0.0, time.time()

        finished = it == a.iters
        if it % a.ckpt_every == 0 or finished:
            checkpoint = {"model": diff.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                          "scaler": scaler.state_dict(), "it": it, "config": cfg}
            atomic_save(checkpoint, last_path)

        if it % a.val_every == 0 or finished:
            t_val = time.time()
            r = quick_val(ema, val_npys, a, device, metrics, amp_dtype, it)
            print(f"[val ema, {len(val_npys)} crops of {a.val_crop}] it {it}: {fmt(r)} | "
                  f"{time.time() - t_val:.0f} s", flush=True)
            append_csv(os.path.join(a.out, "val_log.csv"), {"it": it, **r})
            t_win = time.time()  # Keeps validation time out of the speed figure.

    print(f"done at iteration {it}.")


if __name__ == "__main__":
    main()
