# SwinIR-light (Liang et al.). The window helpers, shifted-window mask and relative position index follow the official Swin Transformer code.

import torch
import torch.nn as nn
import torch.nn.functional as F

# Uses PyTorch's fused attention kernel. When False, the explicit softmax path is used.
USE_SDPA = True


# Splits a feature map into non-overlapping windows, flattening each window into a sequence of tokens.
def window_partition(x, ws):
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, ws * ws, C)


# Inverse of window_partition.
def window_reverse(windows, ws, H, W):
    C = windows.shape[-1]
    B = windows.shape[0] // ((H // ws) * (W // ws))
    x = windows.view(B, H // ws, W // ws, ws, ws, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H, W, C)


# After the cyclic shift, a window can hold pixels from opposite edges of the image.
# This mask stops tokens from different regions attending to each other.
def shifted_window_mask(H, W, ws, shift, device):
    img = torch.zeros(1, H, W, 1, device=device)
    cnt = 0
    for hs in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
        for wsl in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
            img[:, hs, wsl, :] = cnt
            cnt += 1
    win = window_partition(img, ws).squeeze(-1)
    diff = win.unsqueeze(1) - win.unsqueeze(2)
    return torch.zeros_like(diff).masked_fill(diff != 0, -100.0)


# Stochastic depth: randomly skips the residual branch per sample during training.
class DropPath(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty(x.shape[0], *([1] * (x.ndim - 1))).bernoulli_(keep)
        return x * mask / keep


# Multi-head self-attention inside each window, with a learned relative position bias.
class WindowAttention(nn.Module):
    def __init__(self, dim, ws, heads):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        # One learned bias per head for every relative offset between two tokens in a window.
        self.rpb_table = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, heads))
        nn.init.trunc_normal_(self.rpb_table, std=0.02)
        coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (ws - 1)
        self.register_buffer("rp_index", rel[..., 0] * (2 * ws - 1) + rel[..., 1], persistent=False)

    def forward(self, x, mask=None):
        Bw, N, C = x.shape
        q, k, v = self.qkv(x).reshape(Bw, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        bias = self.rpb_table[self.rp_index.reshape(-1)].reshape(N, N, -1).permute(2, 0, 1).unsqueeze(0)

        # The shift mask is added to the bias, repeated for every image in the batch.
        if mask is not None:
            nW = mask.shape[0]
            bias = bias + mask.unsqueeze(1)
            bias = bias.unsqueeze(0).expand(Bw // nW, -1, -1, -1, -1).reshape(Bw, self.heads, N, N)

        if USE_SDPA:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        else:
            attn = (q * self.scale) @ k.transpose(-2, -1) + bias
            out = attn.softmax(dim=-1) @ v
        return self.proj(out.transpose(1, 2).reshape(Bw, N, C))


# One transformer layer: windowed attention then an MLP, each with a pre-norm and a residual connection.
class SwinBlock(nn.Module):
    def __init__(self, dim, heads, ws, shift, mlp_ratio, drop_path):
        super().__init__()
        self.ws, self.shift = ws, shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, ws, heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.drop_path = DropPath(drop_path)

    def forward(self, x, size, mask):
        H, W = size
        B, L, C = x.shape
        h = self.norm1(x).view(B, H, W, C)

        # Shifted layers roll the map before attention and roll it back afterwards.
        if self.shift:
            h = torch.roll(h, (-self.shift, -self.shift), dims=(1, 2))
        h = self.attn(window_partition(h, self.ws), mask if self.shift else None)
        h = window_reverse(h, self.ws, H, W)
        if self.shift:
            h = torch.roll(h, (self.shift, self.shift), dims=(1, 2))

        x = x + self.drop_path(h.reshape(B, L, C))
        return x + self.drop_path(self.mlp(self.norm2(x)))


# Residual Swin Transformer Block: several Swin layers, alternating plain and shifted windows, then a
# convolution and a skip connection around the whole block.
class RSTB(nn.Module):
    def __init__(self, dim, depth, heads, ws, mlp_ratio, dpr):
        super().__init__()
        self.blocks = nn.ModuleList(
            [SwinBlock(dim, heads, ws, 0 if i % 2 == 0 else ws // 2, mlp_ratio, dpr[i]) for i in range(depth)]
        )
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x, size, mask):
        res = x
        for blk in self.blocks:
            x = blk(x, size, mask)
        B, L, C = x.shape
        x = x.transpose(1, 2).reshape(B, C, *size)
        return self.conv(x).flatten(2).transpose(1, 2) + res


class SwinIRLight(nn.Module):
    def __init__(self, scale=8, dim=60, depths=(6, 6, 6, 6), heads=(6, 6, 6, 6), ws=8, mlp_ratio=2.0,
                 drop_path_rate=0.1):
        super().__init__()
        self.scale, self.ws = scale, ws
        self.register_buffer("mean", torch.tensor([0.4488, 0.4371, 0.4040]).view(1, 3, 1, 1), persistent=False)

        # Shallow features, then the transformer body.
        self.conv_first = nn.Conv2d(3, dim, 3, 1, 1)
        self.embed_norm = nn.LayerNorm(dim)
        dpr = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.layers = nn.ModuleList()
        i = 0
        for d, h in zip(depths, heads):
            self.layers.append(RSTB(dim, d, h, ws, mlp_ratio, dpr[i:i + d]))
            i += d
        self.norm = nn.LayerNorm(dim)
        self.conv_after_body = nn.Conv2d(dim, dim, 3, 1, 1)

        # The light upsampler: one convolution to enough channels, then a single pixel shuffle.
        self.upsample = nn.Sequential(nn.Conv2d(dim, 3 * scale * scale, 3, 1, 1), nn.PixelShuffle(scale))
        self.apply(self._init_weights)
        self._mask_key, self._mask = None, None

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def _get_mask(self, h, w, device):
        # Only the latest size is cached, so differently sized validation images do not pile up on the GPU.
        key = (h, w, str(device))
        if key != self._mask_key:
            self._mask_key, self._mask = key, shifted_window_mask(h, w, self.ws, self.ws // 2, device)
        return self._mask

    def forward(self, x):
        # Pad to a whole number of windows. The padding is cropped off the output.
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.ws, (-W) % self.ws
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")

        x = x - self.mean
        feat = self.conv_first(x)
        h, w = feat.shape[-2:]
        t = self.embed_norm(feat.flatten(2).transpose(1, 2))
        mask = self._get_mask(h, w, x.device)
        for layer in self.layers:
            t = layer(t, (h, w), mask)

        t = self.norm(t).transpose(1, 2).reshape(feat.shape)
        feat = self.conv_after_body(t) + feat
        out = self.upsample(feat) + self.mean
        return out[..., : H * self.scale, : W * self.scale]


# Loads every tensor whose name and shape match, for example a body trained at one scale into a model for another.
# Returns the keys that were skipped.
def load_matching(model, state):
    own = model.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(keep, strict=False)
    return sorted(set(own) - set(keep))
