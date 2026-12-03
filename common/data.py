# DIV2K loading. Each PNG is decoded once into a .npy cache, so training reads random crops without decoding images every step.

import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def _img_id(path):
    # DIV2K file names start with the four-digit image id, for both HR and LR files.
    return os.path.basename(path)[:4]


def list_pairs(hr_dir, lr_dir):
    hr = sorted(glob.glob(os.path.join(hr_dir, "*.png")))
    lr = {_img_id(p): p for p in glob.glob(os.path.join(lr_dir, "*.png"))}
    pairs = [(h, lr[_img_id(h)]) for h in hr if _img_id(h) in lr]
    if not pairs:
        raise FileNotFoundError(f"No matching HR/LR pairs in {hr_dir} and {lr_dir}")
    return pairs


def _to_npy(job):
    src, dst = job
    if not os.path.exists(dst):
        np.save(dst + ".tmp.npy", np.asarray(Image.open(src).convert("RGB")))
        os.replace(dst + ".tmp.npy", dst)
    return dst


def cache_as_npy(paths, cache_dir, workers=8):
    os.makedirs(cache_dir, exist_ok=True)
    jobs = [(p, os.path.join(cache_dir, os.path.splitext(os.path.basename(p))[0] + ".npy")) for p in paths]
    if workers > 1:
        with Pool(workers) as pool:
            return pool.map(_to_npy, jobs)
    return [_to_npy(j) for j in jobs]


def aligned_lr_size(hr_shape, lr_shape, scale):
    # Largest LR size whose upscaled footprint still fits inside the HR image.
    return min(lr_shape[0], hr_shape[0] // scale), min(lr_shape[1], hr_shape[1] // scale)


def _chw(a):
    return torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)


# Random aligned LR/HR crops with flip and rotation augmentation, returned as byte tensors.
class SRTrainSet(Dataset):
    def __init__(self, hr_npys, lr_npys, scale, lr_patch, length):
        self.hr, self.lr = hr_npys, lr_npys
        self.scale, self.p, self.length = scale, lr_patch, length

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        i = idx % len(self.hr)
        hr = np.load(self.hr[i], mmap_mode="r")
        lr = np.load(self.lr[i], mmap_mode="r")

        # Pick a random LR crop and the HR region it came from.
        h, w = aligned_lr_size(hr.shape, lr.shape, self.scale)
        p, s = self.p, self.scale
        y = int(torch.randint(0, h - p + 1, (1,)))
        x = int(torch.randint(0, w - p + 1, (1,)))

        lr_c = np.array(lr[y:y + p, x:x + p])
        hr_c = np.array(hr[y * s:(y + p) * s, x * s:(x + p) * s])

        # Horizontal flip, vertical flip, and transpose together all give all eight orientations.
        if torch.rand(1) < 0.5:
            lr_c, hr_c = lr_c[:, ::-1], hr_c[:, ::-1]
        if torch.rand(1) < 0.5:
            lr_c, hr_c = lr_c[::-1],  hr_c[::-1]
        if torch.rand(1) < 0.5:
            lr_c, hr_c = lr_c.transpose(1, 0, 2), hr_c.transpose(1, 0, 2)
        return _chw(lr_c), _chw(hr_c)


def load_val_pair(hr_npy, lr_npy, scale):
    hr, lr = np.load(hr_npy), np.load(lr_npy)
    h, w = aligned_lr_size(hr.shape, lr.shape, scale)
    return _chw(lr[:h, :w]), _chw(hr[:h * scale, :w * scale])


# Adds Gaussian noise to an LR batch with values between zero and one, with sigma given per sample on the pixel scale.
# The result is clamped.
def add_gaussian_noise(lr, sigma, noise=None):
    if noise is None:
        noise = torch.randn_like(lr)
    return (lr + noise * (sigma.view(-1, 1, 1, 1) / 255.0)).clamp(0, 1)


# Builds the larger-scale inputs by bicubic downscaling the official LR images by a further factor of two.
def make_x16(lr8_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(lr8_dir, "*.png"))):
        img = Image.open(p).convert("RGB")
        w, h = img.width // 2, img.height // 2

        # Crop to an even size first so the ratio is exact, otherwise PIL's resize ratio drifts.
        small = img.crop((0, 0, 2 * w, 2 * h)).resize((w, h), Image.BICUBIC)
        small.save(os.path.join(out_dir, _img_id(p) + "x16.png"))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "make_x16":
        make_x16(sys.argv[2], sys.argv[3])
    else:
        print("Usage: python data.py make_x16 <x8 LR folder> <output folder>")
