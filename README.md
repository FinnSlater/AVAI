# Super-resolution on DIV2K: DIP, conditional diffusion, and SwinIR-light

COMSM0160 Advanced Visual AI coursework. Three super-resolution methods are compared on DIV2K bicubic x8, with Gaussian noise added to the LR input (sigma 0, 5, 10, 15, 25, 50) and a harder x16 setting:

- Deep Image Prior (taught): a fresh network fitted to each LR image, built on the DIP lab.
- Conditional diffusion (taught): the diffusion lab's DDPM, conditioned on the upsampled LR image and trained on the HR minus bicubic residual.
- SwinIR-light (extension): our own implementation of the lightweight SwinIR transformer.


## Layout

| Folder | Contents |
|---|---|
| `common/` | Shared code: DIV2K download and loading, the bicubic forward operator, metrics (PSNR-Y, SSIM-Y, LPIPS), evaluation helpers. |
| `dip/` | `model.py` (the lab's `skip` network) and `run_dip.py` (fitting, calibration and evaluation). |
| `diffusion/` | `model.py` (the lab's DDPM adapted for SR), `train.py` (training and evaluation), `diagnose.py` (sanity checks). |
| `swinir_light/` | `model.py` and `train.py` (training and evaluation). |
| `analysis/` | Scripts that turn the saved results into the report's tables and figures. |
| `runs/` | Every result used in the report: per-image scores, DIP fitting curves, training logs and output images. |
| `checkpoints/` | The trained diffusion and SwinIR weights. |
| `figures/` | The report's figures, as written by `analysis/`. |

Each `.ipynb` file is the Colab notebook used to run that method on an L4 GPU. Each one only calls the scripts above.

Comments at the top of each file and above each function say which parts come from the labs and which are new.

## Setup

```bash
pip install torch numpy pillow matplotlib lpips
python common/download_div2k.py
```

The second command downloads DIV2K (HR and bicubic x8, train and validation) into `data/` and builds the x16 inputs by downscaling the x8 LR images by a further factor of two.

## Checking the trained models

The trained diffusion and SwinIR models are in `checkpoints/`:

| Checkpoint | Model |
|---|---|
| `diffusion_x8.pt` | Diffusion, x8 |
| `diffusion_x16.pt` | Diffusion, x16 |
| `diffusion_x16_ft.pt` | Diffusion, x16 fine-tuned from x8 (ablation) |
| `swinir_x8.pt` | SwinIR-light, x8 |
| `swinir_x8_noise.pt` | SwinIR-light, x8, trained on noisy inputs |
| `swinir_x16.pt` | SwinIR-light, x16 |

Pass a checkpoint with `--ckpt`, and a new folder for the results with `--out`:

```bash
python swinir_light/train.py --scale 8 --eval_only --ckpt checkpoints/swinir_x8.pt --out runs/check/swinir_x8 --sigma 0 --lpips
python diffusion/train.py --scale 8 --eval_only --ckpt checkpoints/diffusion_x8.pt --out runs/check/diffusion_x8 --sigma 0 --lpips
```

Then compare `runs/check/swinir_x8/eval_s0/summary.json` with `runs/swinir_results/swinir_x8/eval_s0/summary.json`, and likewise for diffusion.

Use `--sigma` for the noisy settings and `--scale 16` with the x16 checkpoints. SwinIR takes well under a second per image. Diffusion runs all 1000 sampling steps, which takes about three minutes per image on an L4. DIP has no checkpoint, because it fits a new network to every image.

## Reproducing the experiments

Every command evaluates on the central 512x512 crop of validation images 0801 to 0810, with seeded noise, so all methods see identical inputs. Add `--lpips --save_images` to an evaluation to record LPIPS and save the output images, as the report's runs did.

### DIP

First calibrate the stopping iteration on training images 0001 to 0003, where HR is available. The HR image is only used for logging, never for fitting:

```bash
python dip/run_dip.py --split train --n_images 3 --iters 6000 --sigma 0 --out runs/dip_calib
python dip/run_dip.py --split train --n_images 3 --iters 6000 --sigma 50 --out runs/dip_calib_s50
python dip/run_dip.py --split train --n_images 3 --iters 6000 --scale 16 --log_every 50 --out runs/dip_calib_x16
```

Repeat for sigma 5, 10, 15 and 25. Then evaluate at the calibrated iteration counts:

| Setting | `--iters` | `--out` |
|---|---|---|
| x8, sigma 0 | 5800 | `runs/dip_x8_lab` |
| x8, sigma 5 | 2300 | `runs/dip_x8_s5` |
| x8, sigma 10 | 1150 | `runs/dip_x8_s10` |
| x8, sigma 15 | 750 | `runs/dip_x8_s15` |
| x8, sigma 25 | 500 | `runs/dip_x8_s25` |
| x8, sigma 50 | 300 | `runs/dip_x8_s50` |
| x16 | 6000 | `runs/dip_x16` |

```bash
python dip/run_dip.py --iters 5800 --sigma 0 --out runs/dip_x8_lab --lpips --save_images
python dip/run_dip.py --scale 16 --iters 6000 --out runs/dip_x16 --lpips --save_images
```

Re-running a command carries on from the last finished image.

### Diffusion

Both scales train for 50k iterations on 128x128 HR patches (the LR patch is 16 at x8 and 8 at x16):

```bash
python diffusion/train.py --scale 8 --iters 50000 --lr_patch 16 --val_every 10000 --out runs/diffusion_results/diffusion_x8
python diffusion/train.py --scale 16 --iters 50000 --lr_patch 8 --val_every 10000 --out runs/diffusion_results/diffusion_x16
```

Training resumes from `last.pt` if it is stopped. Evaluate each noise level with `--eval_only`:

```bash
python diffusion/train.py --scale 8 --out runs/diffusion_results/diffusion_x8 --eval_only --sigma 0 --lpips --save_images
```

The fine-tuning ablation in the report trained x16 for 15k iterations starting from the x8 weights, with `--init_from checkpoints/diffusion_x8.pt --iters 15000 --val_every 5000`.

### SwinIR-light

```bash
python swinir_light/train.py --scale 8 --out runs/swinir_results/swinir_x8
python swinir_light/train.py --scale 8 --noise_max 50 --out runs/swinir_results/swinir_x8_noise
python swinir_light/train.py --scale 16 --out runs/swinir_results/swinir_x16
python swinir_light/train.py --scale 8 --out runs/swinir_results/swinir_x8 --eval_only --sigma 0 --lpips --save_images
```

The defaults match the report (50k iterations, batch 16, 384x384 HR patches). Training takes about 3.4 hours at x8 and 1.6 hours at x16. The noise-trained model adds noise with sigma drawn uniformly from 0 to 50 for each patch.

## Tables and figures

Run these from the `analysis/` folder once the runs above exist. They read only the saved results and images, so they run on a CPU:

| Script | Produces |
|---|---|
| `dip_analysis.py` | DIP tables, `dip_calibration_curves`, `dip_noise_floor` |
| `results.py` | DIP against diffusion tables, the colour cast check, `diffusion_training` |
| `backproject.py` | Back-projection of the clean diffusion outputs (the Diffusion+BP rows) |
| `final.py` | Tables with SwinIR added, `noise_metrics_all`, `swinir_training`, `qualitative_all` |

Run `backproject.py` before `final.py`, because the qualitative figure uses its outputs. Figures are written to `figures/`. Tables are printed.
