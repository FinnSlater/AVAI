# SwinIR against bicubic, DIP and diffusion: tables and figures. Not from the lab.
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from dip_analysis import OUT, RUNS, paired, read_csv
from results import DIFF, METRICS, NAMES, SETTINGS, SIGMAS, channel_error, load, smooth
from style import METHOD, RUN_COLOUR, SMALL, kilo, method_kw, setup

# Qualitative figure rows: label, DIP folder, diffusion folder, image id, top-left corner of the zoomed region, and its size.
ROWS = [(r"$\times$8, clean", "dip_x8_lab", "diffusion_x8/eval_s0", "0803", (120, 280), 192),
        (r"$\times$8, $\sigma$=50", "dip_x8_s50", "diffusion_x8/eval_s50", "0806", (200, 180), 192),
        (r"$\times$16, clean", "dip_x16", "diffusion_x16/eval_s0", "0802", (160, 260), 192)]

# The SwinIR folders may sit in their own results folder or directly in the runs folder.
SWIN = next(p for p in (os.path.join(RUNS, "swinir_results"), RUNS) if os.path.isdir(os.path.join(p, "swinir_x8")))
CLEAN, NOISE = "SwinIR", "SwinIR (noise-trained)"
RUN = {CLEAN: "swinir_x8", NOISE: "swinir_x8_noise"}
LAB = {"Bicubic": "Bicubic", "DIP": "DIP", "Diffusion": "Diff", CLEAN: "SwinIR", NOISE: "SwinIR-n"}


# Where the SwinIR outputs for one setting live. Only the clean model exists at the larger scale.
def swin_dirs(label, sigma):
    if label.startswith("x16"):
        return {CLEAN: os.path.join(SWIN, "swinir_x16", "eval_s0")}
    return {k: os.path.join(SWIN, d, f"eval_s{sigma}") for k, d in RUN.items()}


# DIP and diffusion scores for one setting, with the SwinIR scores added.
def load_all(setting):
    r = load(*setting)
    base = {x["id"]: x for x in read_csv(os.path.join(RUNS, r["dip_dir"], "per_image.csv"))}
    for name, folder in swin_dirs(r["label"], r["sigma"]).items():
        rows = {x["id"]: x for x in read_csv(os.path.join(folder, "per_image.csv"))}
        assert sorted(rows) == r["ids"], f"{folder}: image sets differ"
        for i in r["ids"]:  # Same inputs, so the bicubic scores must agree.
            assert abs(rows[i]["bicubic_psnr_y"] - base[i]["bicubic_psnr_y"]) < 1e-3, f"{folder} {i}: inputs differ"
        for m in METRICS:
            r["v"][m][name] = [rows[i][f"swinir_{m}"] for i in r["ids"]]
    return r


# Means, then paired differences against each other method with intervals and win counts.
def tables(res):
    for m in METRICS:
        p, lower = (2 if m == "psnr_y" else 3), m == "lpips"
        print(f"\n{NAMES[m]}: means over 10 images")
        for r in res.values():
            print(f"{r['label']:8} " + "  ".join(f"{LAB[k]} {np.mean(x):.{p}f}" for k, x in r["v"][m].items()))
        print("paired difference [95% CI], wins out of 10")
        for r in res.values():
            v = r["v"][m]
            for name in (CLEAN, NOISE):
                if name in v:
                    cells = []
                    for ref in ("Bicubic", "DIP", "Diffusion"):
                        g, lo, hi = paired(v[name], v[ref])
                        w = sum((a < b) if lower else (a > b) for a, b in zip(v[name], v[ref]))
                        cells.append(f"{ref} {g:+.{p}f} [{lo:+.{p}f},{hi:+.{p}f}] {w}/10")
                    print(f"{r['label']:8} {LAB[name]:8} vs " + " | ".join(cells))


def save(fig, name, dpi=200):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=dpi)


# Every method against the noise level.
def noise_figure(res):
    noise = [res[s[0]] for s in SETTINGS if s[0].startswith("x8")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for ax, m in zip(axes, METRICS):
        for name in METHOD:
            ax.plot(SIGMAS, [np.mean(r["v"][m][name]) for r in noise], **method_kw(name))
        ax.set_xlabel(r"noise $\sigma$ (0-255)")
        ax.set_title(NAMES[m])
        ax.set_xticks(SIGMAS)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(METHOD), frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, "noise_metrics_all")


# SwinIR training loss and validation gain over bicubic.
@plt.rc_context(SMALL)
def training_figure():
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.6))
    runs = (("swinir_x8", "x8", r"$\times$8"), ("swinir_x8_noise", "x8 noise", r"$\times$8 noise"),
            ("swinir_x16", "x16", r"$\times$16"))
    for run, key, lab in runs:
        tl = {r["it"]: r["loss"] for r in read_csv(os.path.join(SWIN, run, "train_log.csv"))}  # Drops rows repeated by a resume.
        it, c = sorted(tl), RUN_COLOUR[key]
        axes[0].plot(it[9:], smooth([tl[i] for i in it]), color=c, lw=1.3, label=lab)
        vl = read_csv(os.path.join(SWIN, run, "val_log.csv"))
        axes[1].plot([x["it"] for x in vl], [x["psnr_y"] - x["bicubic_psnr_y"] for x in vl], color=c, marker="D",
                     ms=3, lw=1.3, label=lab)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("L1 loss")
    axes[1].axhline(0, color=METHOD["Bicubic"]["color"], lw=0.6)
    axes[1].set_ylabel("val PSNR gain (dB)")
    for ax in axes:
        ax.set_xlabel("iteration")
        kilo(ax)
    axes[0].legend(frameon=False)
    fig.tight_layout(pad=0.3)
    save(fig, "swinir_training")


# Zoomed crops of every method for the hand-picked examples in ROWS.
def qualitative_figure():
    cols = [("lr", "LR"), ("bicubic", "Bicubic"), ("dip", "DIP"), ("diffusion", "Diffusion"),
            ("diffusion_bp", "Diffusion + BP"), ("clean", "SwinIR"), ("noise", "SwinIR\n(noise-trained)"), ("hr", "HR")]
    fig, axes = plt.subplots(len(ROWS), len(cols), figsize=(7.1, 7.1 * len(ROWS) / len(cols) + 0.75))
    for i, (label, dip, diff, img_id, (x, y), s) in enumerate(ROWS):
        sw = swin_dirs("x16" if "x16" in diff else "x8", int(diff.rsplit("eval_s", 1)[1]))
        for j, (key, title) in enumerate(cols):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=7)
            if j == 0:
                ax.set_ylabel(f"{label}\n({img_id})", fontsize=7)
            if key in ("clean", "noise"):
                folder, fkey = sw.get(CLEAN if key == "clean" else NOISE, ""), "swinir"
            else:
                folder, fkey = (os.path.join(DIFF, diff) if key.startswith("diffusion") else os.path.join(RUNS, dip)), key
            sub = "images_bp" if key == "diffusion_bp" else "images"
            path = os.path.join(folder, sub, f"{img_id}_{fkey}.png")
            if not os.path.exists(path):
                ax.text(0.5, 0.5, "not\ntrained" if key == "noise" else "not\napplied", ha="center", va="center",
                        fontsize=6, color="#888888", transform=ax.transAxes)
                ax.set_aspect("equal")
                for sp in ax.spines.values():
                    sp.set_visible(False)
                continue
            img = Image.open(path).convert("RGB")
            if key == "lr":  # Shows the LR pixels at HR size.
                img = img.resize((512, 512), Image.NEAREST)
            ax.imshow(img.crop((x, y, x + s, y + s)))
            if key not in ("lr", "hr"):
                csv_name = "per_image_bp.csv" if key == "diffusion_bp" else "per_image.csv"
                q = next(z for z in read_csv(os.path.join(folder, csv_name)) if z["id"] == img_id)
                ax.set_xlabel(f"{q[f'{fkey}_psnr_y']:.2f} / {q[f'{fkey}_lpips']:.3f}", fontsize=6)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.89, bottom=0.06, wspace=0.05, hspace=0.2)
    save(fig, "qualitative_all", 300)


def main():
    res = {s[0]: load_all(s) for s in SETTINGS if s[0] != "x16 ft"}
    tables(res)
    print("\nMean signed colour error, SwinIR, R/G/B (0-255), clean inputs")
    for label in ("x8", "x16"):
        for name, d in swin_dirs(label, 0).items():
            print(f"{label:4} {LAB[name]:8} " + " ".join(f"{c:+5.2f}" for c in channel_error(d, res[label]["ids"], "swinir")))
    print("\nPer-image PSNR-Y, SwinIR minus DIP: " + " ".join(res["x8"]["ids"]))
    for label in ("x8", "x16"):
        v = res[label]["v"]["psnr_y"]
        print(f"{label:4} " + " ".join(f"{a - b:+.2f}" for a, b in zip(v[CLEAN], v["DIP"])))
    for label in ("x8", "x16"):
        t = [x["seconds"] for x in read_csv(os.path.join(swin_dirs(label, 0)[CLEAN], "per_image.csv"))]
        print(f"{label} median seconds per image {np.median(t):.3f}")
    setup()
    noise_figure(res)
    training_figure()
    qualitative_figure()
    print(f"figures written to {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
