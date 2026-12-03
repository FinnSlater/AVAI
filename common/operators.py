# The SR forward model: MATLAB-style antialiased bicubic downsampling, which is how the DIV2K LR images
# were made, plus its exact adjoint.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def matlab_cubic(x):
    ax = x.abs()
    ax2, ax3 = ax ** 2, ax ** 3
    near = (1.5 * ax3 - 2.5 * ax2 + 1) * (ax <= 1)
    far = (-0.5 * ax3 + 2.5 * ax2 - 4 * ax + 2) * ((ax > 1) & (ax <= 2))
    return near + far


# Filter taps of MATLAB's imresize for downscaling by an integer factor, with the kernel stretched for antialiasing.
def downsample_kernel(s):
    c = (s - 1) / 2
    t = torch.arange(math.floor(c - 2 * s) + 1, math.ceil(c + 2 * s), dtype=torch.float64)
    w = matlab_cubic((t - c) / s) / s
    return w / w.sum(), int(t[0]), int(t[-1])


def _symmetric_index(n, left, right, device):
    # MATLAB's symmetric padding, which repeats the edge pixel.
    i = torch.arange(-left, n + right, device=device)
    i = torch.where(i < 0, -i - 1, i)
    return torch.where(i >= n, 2 * n - 1 - i, i)


# The linear downsampling operator, applied as a chain of integer factors. The larger scale chains two factors.
class BicubicDown(nn.Module):
    def __init__(self, factors=(8,)):
        super().__init__()
        self.factors = tuple(factors)
        self.scale = math.prod(self.factors)
        self.pads = []
        for i, s in enumerate(self.factors):
            w, t0, t1 = downsample_kernel(s)
            self.register_buffer(f"k{i}", w.float().view(1, 1, -1), persistent=False)
            self.pads.append((-t0, t1 - s + 1))

    # Downsamples along the last dimension.
    def _down(self, x, i):
        s, (left, right), k = self.factors[i], self.pads[i], getattr(self, f"k{i}")
        n = x.shape[-1]
        assert n % s == 0 and n > max(left, right), f"length {n} incompatible with factor {s}"
        xp = x.index_select(-1, _symmetric_index(n, left, right, x.device))
        out = F.conv1d(xp.reshape(-1, 1, xp.shape[-1]), k.to(x.dtype), stride=s)
        return out.reshape(*x.shape[:-1], n // s)

    # Exact transpose of _down: a transposed convolution, then the padding is folded back onto the image.
    def _down_adjoint(self, v, i, n):
        s, (left, right), k = self.factors[i], self.pads[i], getattr(self, f"k{i}")
        out = F.conv_transpose1d(v.reshape(-1, 1, v.shape[-1]), k.to(v.dtype), stride=s)
        out = out.reshape(*v.shape[:-1], n + left + right)
        return v.new_zeros(*v.shape[:-1], n).index_add(-1, _symmetric_index(n, left, right, v.device), out)

    def forward(self, x):
        for i in range(len(self.factors)):
            x = self._down(x, i)
            x = self._down(x.transpose(-1, -2), i).transpose(-1, -2)
        return x

    def adjoint(self, y):
        for i in reversed(range(len(self.factors))):
            s = self.factors[i]
            y = self._down_adjoint(y.transpose(-1, -2), i, y.shape[-2] * s).transpose(-1, -2)
            y = self._down_adjoint(y, i, y.shape[-1] * s)
        return y
