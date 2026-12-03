# Tables and figures for the DIP experiments, read from the runs folder.

import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from style import BLUE, GREEN, GREY, INK, METHOD, NAVY, PINK, SMALL, YELLOW, setup

RUNS = os.path.join(os.path.dirname(__file__), "..", "runs")
OUT = os.path.join(os.path.dirname(__file__), "..", "figures")

# Two-sided t values for a ninety-five percent interval, keyed by degrees of freedom.
T95 = {2: 4.303, 9: 2.262}

# Each setting: label, noise level, scale, evaluation folder, and calibration folder.
SETTINGS = [("x8", 0, 8, "dip_x8_lab", "dip_calib"),
            ("x8 s5", 5, 8, "dip_x8_s5", "dip_calib_s5"),
            ("x8 s10", 10, 8, "dip_x8_s10", "dip_calib_s10"),
            ("x8 s15", 15, 8, "dip_x8_s15", "dip_calib_s15"),
            ("x8 s25", 25, 8, "dip_x8_s25", "dip_calib_s25"),
            ("x8 s50", 50, 8, "dip_x8_s50", "dip_calib_s50"),
            ("x16", 0, 16, "dip_x16", "dip_calib_x16")]
METRICS = ["psnr_y", "ssim_y", "lpips"]


def read_csv(path):
    with open(path) as f:
        return [{k: (v if k == "id" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]


def curve(folder, img_id):
    rows = read_csv(os.path.join(RUNS, folder, "curves", f"{img_id}.csv"))
    by_it = {r["it"]: r for r in rows}  # Drops the duplicate row a resume can leave.
    return [by_it[k] for k in sorted(by_it)]


# Mean paired difference between two methods over the same images, with its confidence interval.
def paired(dip, bic):
    d = np.array(dip) - np.array(bic)
    half = T95[len(d) - 1] * d.std(ddof=1) / math.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=200)


# Evaluation scores and calibration curves for one setting.
def load_setting(sigma, scale, ev, cal):
    rows = read_csv(os.path.join(RUNS, ev, "per_image.csv"))
    iters = json.load(open(os.path.join(RUNS, ev, "summary.json")))["iters"]
    r = {"sigma": sigma, "scale": scale, "iters": iters, "rows": rows}
    for m in METRICS:
        dip, bic = [x[f"dip_{m}"] for x in rows], [x[f"bicubic_{m}"] for x in rows]
        better = [(a < b) if m == "lpips" else (a > b) for a, b in zip(dip, bic)]
        r[m] = (np.mean(dip), np.mean(bic), *paired(dip, bic), sum(better))

    # Calibration: the peak of the mean curve, the cost of running to the end, and each image's own peak.
    mc = read_csv(os.path.join(RUNS, cal, "mean_curve.csv"))
    peak = max(mc, key=lambda x: x["psnr_y_smooth"])
    ids = [x["id"] for x in read_csv(os.path.join(RUNS, cal, "per_image.csv"))]
    curves = {i: curve(cal, i) for i in ids}
    r["calib"] = {"peak_it": peak["it"], "peak": peak["psnr_y_smooth"], "end": mc[-1]["psnr_y_smooth"],
                  "img_peaks": [max(c, key=lambda x: x["psnr_y_smooth"])["it"] for c in curves.values()],
                  "psnr_lr_at_stop": np.mean([min(c, key=lambda x: abs(x["it"] - iters))["psnr_lr"]
                                              for c in curves.values()]),
                  "mean_curve": mc, "curves": curves}
    return r


def print_tables(results):
    print(f"{'setting':8} {'iters':>5} | " + " | ".join(f"{m:^38}" for m in METRICS))
    print(f"{'':8} {'':>5} | " + " | ".join(f"{'DIP':>6} {'bic':>6} {'gain [95% CI]':>18} {'wins':>4}" for _ in METRICS))
    for label, r in results.items():
        cells = []
        for m in METRICS:
            dip, bic, g, lo, hi, w = r[m]
            p = 2 if m == "psnr_y" else 3
            cells.append(f"{dip:6.{p}f} {bic:6.{p}f} {g:+6.{p}f} [{lo:+.{p}f},{hi:+.{p}f}] {w:>2}/10")
        print(f"{label:8} {r['iters']:>5} | " + " | ".join(cells))

    print("\nCalibration (3 train images, 6000 iters)")
    print(f"{'setting':8} {'peak it':>7} {'peak':>6} {'at 6000':>7} {'loss':>5} {'per-image peaks':>20} "
          f"{'psnr_lr@stop':>12} {'noise floor':>11}")
    for label, r in results.items():
        c = r["calib"]
        floor = f"{20 * math.log10(255 / r['sigma']):.1f}" if r["sigma"] else "-"
        print(f"{label:8} {c['peak_it']:>7.0f} {c['peak']:6.2f} {c['end']:7.2f} {c['peak'] - c['end']:5.2f} "
              f"{str([int(i) for i in c['img_peaks']]):>20} {c['psnr_lr_at_stop']:12.1f} {floor:>11}")

    print("\nPer-image PSNR gain over bicubic (dB)")
    ids = [x["id"] for x in results["x8"]["rows"]]
    print(f"{'setting':8} " + " ".join(f"{i:>5}" for i in ids))
    for label, r in results.items():
        print(f"{label:8} " + " ".join(f"{x['dip_psnr_y'] - x['bicubic_psnr_y']:+5.2f}" for x in r["rows"]))


# Mean calibration curves, as the gain over the mean bicubic PSNR of the same images.
def calibration_figure(results):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    colours = [BLUE, GREEN, YELLOW, PINK, NAVY, INK]  # One per noise level, from clean to the most noise.
    for k, (label, r) in enumerate(results.items()):
        cal = [s for s in SETTINGS if s[0] == label][0][4]
        bic = np.mean([x["bicubic_psnr_y"] for x in read_csv(os.path.join(RUNS, cal, "per_image.csv"))])
        mc = r["calib"]["mean_curve"]
        col = GREY if r["scale"] == 16 else colours[k]
        name = r"$\times$16" if r["scale"] == 16 else rf"$\sigma$={r['sigma']}"
        ax.plot([x["it"] for x in mc], [x["psnr_y_smooth"] - bic for x in mc], color=col, lw=1.3, label=name)
        ax.plot(r["calib"]["peak_it"], r["calib"]["peak"] - bic, "o", color=col, ms=3)
    ax.axhline(0, color=METHOD["Bicubic"]["color"], lw=0.6)
    ax.set_xlabel("iteration")
    ax.set_ylabel("PSNR gain over bicubic (dB)")
    ax.set_ylim(-4, 3)
    ax.legend(frameon=False, fontsize=6, ncol=2)
    save(fig, "dip_calibration_curves")


# Fit to the noisy LR against HR quality for one calibration image, with the noise level marked.
@plt.rc_context(SMALL)
def noise_floor_figure(results):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.95))
    for ax, label in zip(axes, ["x8 s10", "x8 s50"]):
        r = results[label]
        c = r["calib"]["curves"]["0001"]
        it = [x["it"] for x in c]
        ax.plot(it, [x["psnr_lr"] for x in c], color=PINK, lw=1.3, label="fit to noisy LR")
        ax.plot(it, [x["psnr_y_smooth"] for x in c], color=NAVY, lw=1.3, label="HR PSNR (smoothed)")
        ax.axhline(20 * math.log10(255 / r["sigma"]), color=PINK, lw=0.8, alpha=0.5, label="noise level")
        ax.axvline(r["iters"], color=INK, lw=0.8, alpha=0.5, label="chosen stop")
        ax.set_xscale("log")
        ax.set_title(rf"$\sigma$ = {r['sigma']}")
        ax.set_xlabel("iteration")
        ax.set_ylabel("PSNR (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False,
               handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(OUT, "dip_noise_floor.pdf"))
    fig.savefig(os.path.join(OUT, "dip_noise_floor.png"), dpi=200)


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {label: load_setting(sigma, scale, ev, cal) for label, sigma, scale, ev, cal in SETTINGS}
    print_tables(results)

    setup()
    calibration_figure(results)
    noise_floor_figure(results)
    print(f"\nfigures written to {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
