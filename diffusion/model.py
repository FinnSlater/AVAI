# Conditional DDPM for SR, adapted from the lab's diffusion notebook.
# New from the lab: the network also sees the upsampled LR image (Saharia et al.), and it learns the HR minus bicubic residual (Li et al.).

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Unchanged from the lab.
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


# Unchanged from the lab.
class ConvBlock(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, activation_fn=None, drop_rate=0.,
                 stride=1, padding='same', dilation=1, groups=1, bias=True, gn=False, gn_groups=8):
        if padding == 'same':
            padding = kernel_size // 2 * dilation
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                         dilation=dilation, groups=groups, bias=bias)
        self.activation_fn = nn.SiLU() if activation_fn else None
        self.group_norm = nn.GroupNorm(gn_groups, out_channels) if gn else None

    def forward(self, x, time_embedding=None, residual=False):
        if residual:
            x = x + time_embedding
            y = x
            x = super().forward(x)
            y = y + x
        else:
            y = super().forward(x)
        y = self.group_norm(y) if self.group_norm is not None else y
        y = self.activation_fn(y) if self.activation_fn is not None else y
        return y


# Lab Denoiser. The only change is that in_project takes the noisy sample and the condition together.
class Denoiser(nn.Module):
    def __init__(self, img_C=3, hidden_dims=[256, 256], diffusion_time_embedding_dim=256):
        super().__init__()
        self.time_embedding = SinusoidalPosEmb(diffusion_time_embedding_dim)
        self.in_project = ConvBlock(2 * img_C, hidden_dims[0], kernel_size=7)
        self.time_project = nn.Sequential(
            ConvBlock(diffusion_time_embedding_dim, hidden_dims[0], kernel_size=1, activation_fn=True),
            ConvBlock(hidden_dims[0], hidden_dims[0], kernel_size=1))
        self.convs = nn.ModuleList([ConvBlock(hidden_dims[0], hidden_dims[0], kernel_size=3)])
        for idx in range(1, len(hidden_dims)):
            self.convs.append(ConvBlock(hidden_dims[idx - 1], hidden_dims[idx], kernel_size=3,
                                        dilation=3 ** ((idx - 1) // 2), activation_fn=True, gn=True, gn_groups=8))
        self.out_project = ConvBlock(hidden_dims[-1], out_channels=img_C, kernel_size=3)

    def forward(self, perturbed_x, diffusion_timestep, cond):
        y = torch.cat([perturbed_x, cond], 1)
        diffusion_embedding = self.time_embedding(diffusion_timestep)
        diffusion_embedding = self.time_project(diffusion_embedding.unsqueeze(-1).unsqueeze(-2))
        y = self.in_project(y)
        for conv in self.convs:
            y = conv(y, diffusion_embedding, residual=True)
        return self.out_project(y)


# Lab Diffusion (linear betas, epsilon prediction, ancestral sampling), conditioned on the LR image.
class Diffusion(nn.Module):
    def __init__(self, model, scale, n_times=1000, beta_minmax=[1e-4, 2e-2], target="residual"):
        super().__init__()
        self.model, self.scale, self.n_times, self.target = model, scale, n_times, target
        beta_1, beta_T = beta_minmax
        betas = torch.linspace(start=beta_1, end=beta_T, steps=n_times)
        alphas = 1 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        # Buffers instead of the lab's .to(device), so they follow the model and are saved with it.
        self.register_buffer("sqrt_betas", torch.sqrt(betas))
        self.register_buffer("alphas", alphas)
        self.register_buffer("sqrt_alphas", torch.sqrt(alphas))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(1 - alpha_bars))
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))

    def extract(self, a, t, x_shape):
        b, *_ = t.shape
        out = a.gather(-1, t)
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))

    def scale_to_minus_one_to_one(self, x):
        return x * 2 - 1

    def reverse_scale_to_zero_to_one(self, x):
        return (x + 1) * 0.5

    # New for SR: the bicubic upsample that the model is conditioned on.
    def upsample(self, lr):
        return F.interpolate(lr, scale_factor=self.scale, mode="bicubic", align_corners=False)

    # New for SR. The residual already lies in the same range as the lab's scaled image, so the lab's clamp still applies.
    def to_x0(self, hr, up):
        return hr - up if self.target == "residual" else self.scale_to_minus_one_to_one(hr)

    def from_x0(self, x0, up):
        out = up + x0 if self.target == "residual" else self.reverse_scale_to_zero_to_one(x0)
        return out.clamp(0, 1)

    def make_noisy(self, x_zeros, t):
        epsilon = torch.randn_like(x_zeros)
        sqrt_alpha_bar = self.extract(self.sqrt_alpha_bars, t, x_zeros.shape)
        sqrt_one_minus_alpha_bar = self.extract(self.sqrt_one_minus_alpha_bars, t, x_zeros.shape)
        noisy_sample = x_zeros * sqrt_alpha_bar + epsilon * sqrt_one_minus_alpha_bar
        return noisy_sample.detach(), epsilon

    # Returns the noisy sample, the true noise and the predicted noise, as in the lab.
    def forward(self, hr, lr):
        up = self.upsample(lr)
        x_zeros = self.to_x0(hr, up)
        B = x_zeros.shape[0]
        t = torch.randint(low=0, high=self.n_times, size=(B,), device=hr.device).long()
        perturbed_images, epsilon = self.make_noisy(x_zeros, t)
        pred_epsilon = self.model(perturbed_images, t, self.scale_to_minus_one_to_one(up))
        return perturbed_images, epsilon, pred_epsilon

    # Lab reverse step. Fresh noise is added at every step except the last; the lab also skipped the one before it.
    def denoise_at_t(self, x_t, timestep, t, cond):
        z = torch.randn_like(x_t) if t > 0 else torch.zeros_like(x_t)
        epsilon_pred = self.model(x_t, timestep, cond).float()
        alpha = self.extract(self.alphas, timestep, x_t.shape)
        sqrt_alpha = self.extract(self.sqrt_alphas, timestep, x_t.shape)
        sqrt_one_minus_alpha_bar = self.extract(self.sqrt_one_minus_alpha_bars, timestep, x_t.shape)
        sqrt_beta = self.extract(self.sqrt_betas, timestep, x_t.shape)
        x_t_minus_1 = 1 / sqrt_alpha * (x_t - (1 - alpha) / sqrt_one_minus_alpha_bar * epsilon_pred) + sqrt_beta * z
        return x_t_minus_1.clamp(-1., 1)

    # Lab sampler, starting from pure noise, but conditioned on the LR image and returning an SR image between zero and one.
    @torch.no_grad()
    def sample(self, lr, amp_dtype=None):
        up = self.upsample(lr)
        cond = self.scale_to_minus_one_to_one(up)
        x_t = torch.randn_like(up)
        for t in range(self.n_times - 1, -1, -1):
            timestep = torch.full((lr.shape[0],), t, device=lr.device, dtype=torch.long)
            with torch.autocast(device_type=lr.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                x_t = self.denoise_at_t(x_t, timestep, t, cond)
        return self.from_x0(x_t, up)
