# PSNR, SSIM and LPIPS following common SR practice.
# Outputs are quantised to eight bits, a border as wide as the scale factor is cropped, and PSNR and SSIM use luma.

import torch
import torch.nn.functional as F


def quantize(img):
    return (img.clamp(0, 1) * 255.0).round() / 255.0


def rgb_to_y(img):
    # Standard broadcast luma weights, matching MATLAB's rgb2ycbcr.
    w = img.new_tensor([65.481, 128.553, 24.966]).view(1, 3, 1, 1)
    return ((img * w).sum(1, keepdim=True) + 16.0) / 255.0


def crop_border(img, b):
    return img[..., b:-b, b:-b] if b > 0 else img


def psnr(a, b):
    mse = (a.double() - b.double()).pow(2).flatten(1).mean(1)
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-12))


def _gaussian_kernel(size=11, sigma=1.5, device=None):
    x = torch.arange(size, dtype=torch.float64, device=device) - size // 2
    g = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).view(1, 1, size, size)


# Single-channel SSIM (Wang et al.) with a Gaussian wwindow and valid filtering, similar to the reference MATLAB code.
def ssim(a, b):
    a, b = a.double() * 255.0, b.double() * 255.0
    k = _gaussian_kernel(device=a.device)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    mu_a, mu_b = F.conv2d(a, k), F.conv2d(b, k)
    s_aa = F.conv2d(a * a, k) - mu_a ** 2
    s_bb = F.conv2d(b * b, k) - mu_b ** 2
    s_ab = F.conv2d(a * b, k) - mu_a * mu_b

    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return m.flatten(1).mean(1)


# Scores a batch of SR outputs against HR, both between zero and one, and returns batch means.
class SRMetrics:
    def __init__(self, scale, device, use_lpips=False):
        self.border = scale
        self.lpips = None
        if use_lpips:
            import lpips
            self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.no_grad()
    def __call__(self, sr, hr):
        sr = crop_border(quantize(sr), self.border)
        hr = crop_border(hr, self.border)
        sy, hy = rgb_to_y(sr), rgb_to_y(hr)
        out = {
            "psnr_y": psnr(sy, hy).mean().item(),
            "ssim_y": ssim(sy, hy).mean().item(),
            "psnr_rgb": psnr(sr, hr).mean().item(),
        }
        if self.lpips is not None:
            out["lpips"] = self.lpips(sr.float() * 2 - 1, hr.float() * 2 - 1).mean().item()
        return out
