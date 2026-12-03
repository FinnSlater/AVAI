# Combined DIP and diffusion results: tables, the colour check and figures. Not from the lab.
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from dip_analysis import OUT, RUNS, paired, read_csv
from style import METHOD, RUN_COLOUR, SMALL, kilo, setup

# The diffusion folders may sit in their own results folder or directly in the runs folder.
DIFF = next(p for p in (os.path.join(RUNS, "diffusion_results"), RUNS) if os.path.isdir(os.path.join(p, "diffusion_x8")))
METRICS = ["psnr_y", "ssim_y", "lpips"]
NAMES = {"psnr_y": "PSNR (Y, dB)", "ssim_y": "SSIM (Y)", "lpips": "LPIPS"}
SIGMAS = [0, 5, 10, 15, 25, 50]
DIP_DIR = {0: "dip_x8_lab", **{s: f"dip_x8_s{s}" for s in SIGMAS[1:]}}

# Each setting: label, DIP folder, diffusion folder and noise level.
SETTINGS = [(f"x8 s{s}" if s else "x8", DIP_DIR[s], f"diffusion_x8/eval_s{s}", s) for s in SIGMAS]
SETTINGS += [("x16", "dip_x16", "diffusion_x16/eval_s0", 0), ("x16 ft", "dip_x16", "diffusion_x16_ft/eval_s0", 0)]


def load(label, dip_dir, diff_dir, sigma):
    dip = {r["id"]: r for r in read_csv(os.path.join(RUNS, dip_dir, "per_image.csv"))}
    dif = {r["id"]: r for r in read_csv(os.path.join(DIFF, diff_dir, "per_image.csv"))}
    ids = sorted(dip)
    assert ids == sorted(dif), f"{label}: image sets differ"

    # Same crops and noise in both runs, so the bicubic scores must agree.
    for i in ids:
        assert abs(dip[i]["bicubic_psnr_y"] - dif[i]["bicubic_psnr_y"]) < 1e-3, f"{label} {i}: inputs differ"

    v = {m: {"Bicubic": [dip[i][f"bicubic_{m}"] for i in ids], "DIP": [dip[i][f"dip_{m}"] for i in ids],
             "Diffusion": [dif[i][f"diffusion_{m}"] for i in ids]} for m in METRICS}
    return {"label": label, "sigma": sigma, "ids": ids, "v": v, "dip_dir": dip_dir, "diff_dir": diff_dir}


# Mean signed error per RGB channel against HR on the pixel scale, averaged over images.
def channel_error(folder, ids, key):
    errs = []
    for i in ids:
        x = np.asarray(Image.open(os.path.join(folder, "images", f"{i}_{key}.png")).convert("RGB"), dtype=np.float64)
        hr = np.asarray(Image.open(os.path.join(folder, "images", f"{i}_hr.png")).convert("RGB"), dtype=np.float64)
        errs.append((x - hr).mean((0, 1)))
    return np.mean(errs, 0)


def smooth(y, k=10):
    return np.convolve(y, np.ones(k) / k, mode="valid")


def print_tables(res):
    print("Means over 10 images; differences are paired, with 95% CI and wins out of 10")
    for m in METRICS:
        p = 2 if m == "psnr_y" else 3
        lower = m == "lpips"
        print(f"\n{NAMES[m]}")
        print(f"{'setting':8} {'Bicubic':>7} {'DIP':>7} {'Diff':>7} | {'Diff - Bicubic [95% CI]':>27} | {'Diff - DIP [95% CI]':>27}")
        for r in res.values():
            v = r["v"][m]
            cells = []
            for ref in ("Bicubic", "DIP"):
                g, lo, hi = paired(v["Diffusion"], v[ref])
                w = sum((a < b) if lower else (a > b) for a, b in zip(v["Diffusion"], v[ref]))
                cells.append(f"{g:+.{p}f} [{lo:+.{p}f},{hi:+.{p}f}] {w:>2}/10")
            print(f"{r['label']:8} {np.mean(v['Bicubic']):7.{p}f} {np.mean(v['DIP']):7.{p}f} "
                  f"{np.mean(v['Diffusion']):7.{p}f} | {cells[0]:>27} | {cells[1]:>27}")


def print_colour(res):
    print("\nMean signed colour error against HR, R/G/B (0-255), clean inputs")
    for label in ("x8", "x16", "x16 ft"):
        r = res[label]
        dif = channel_error(os.path.join(DIFF, r["diff_dir"]), r["ids"], "diffusion")
        dip = channel_error(os.path.join(RUNS, r["dip_dir"]), r["ids"], "dip")
        bic = channel_error(os.path.join(RUNS, r["dip_dir"]), r["ids"], "bicubic")
        print(f"{label:7} bicubic " + " ".join(f"{c:+5.2f}" for c in bic) + " | DIP " +
              " ".join(f"{c:+5.2f}" for c in dip) + " | diffusion " + " ".join(f"{c:+5.2f}" for c in dif))


def print_per_image(res):
    print("\nPer-image PSNR-Y, diffusion minus bicubic (dB)")
    print(f"{'setting':8} " + " ".join(f"{i:>5}" for i in res["x8"]["ids"]))
    for r in res.values():
        v = r["v"]["psnr_y"]
        print(f"{r['label']:8} " + " ".join(f"{a - b:+5.2f}" for a, b in zip(v["Diffusion"], v["Bicubic"])))

    print("\nDiffusion validation PSNR-Y (4 crops of 256) minus bicubic, by iteration")
    for run in ("diffusion_x8", "diffusion_x16", "diffusion_x16_ft"):
        rows = read_csv(os.path.join(DIFF, run, "val_log.csv"))
        print(f"{run:17} " + " ".join(f"{int(x['it']):>5}:{x['psnr_y'] - x['bicubic_psnr_y']:+.2f}" for x in rows))


# Diffusion training loss and validation gain over bicubic.
@plt.rc_context(SMALL)
def training_figure():
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.6))
    for run, key, name in (("diffusion_x8", "x8", r"$\times$8"), ("diffusion_x16", "x16", r"$\times$16")):
        col = RUN_COLOUR[key]
        tl = {r["it"]: r for r in read_csv(os.path.join(DIFF, run, "train_log.csv"))}  # Drops rows repeated by a resume.
        it = sorted(tl)
        axes[0].plot(it[9:], smooth([tl[i]["loss"] for i in it]), color=col, lw=1.3, label=name)
        vl = read_csv(os.path.join(DIFF, run, "val_log.csv"))
        axes[1].plot([x["it"] for x in vl], [x["psnr_y"] - x["bicubic_psnr_y"] for x in vl], color=col,
                     marker="^", ms=3, lw=1.3, label=name)

    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"$\epsilon$-MSE")
    axes[1].axhline(0, color=METHOD["Bicubic"]["color"], lw=0.6)
    axes[1].set_ylabel("val PSNR gain (dB)")
    for ax in axes:
        ax.set_xlabel("iteration")
        kilo(ax)
    axes[0].legend(frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "diffusion_training.pdf"))
    fig.savefig(os.path.join(OUT, "diffusion_training.png"), dpi=200)


def main():
    os.makedirs(OUT, exist_ok=True)
    res = {s[0]: load(*s) for s in SETTINGS}
    print_tables(res)
    print_colour(res)
    print_per_image(res)

    setup()
    training_figure()
    print(f"\nfigures written to {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
