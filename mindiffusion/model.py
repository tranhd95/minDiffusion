"""
A minimal DDPM (Ho et al. 2020), see docs/diffusion.md. The U-Net is a segmentation U-Net with three
changes: the noise level t is a second input, the head is a linear conv to 3 channels (the noise has
the shape of the image), and the loss is the MSE against the true noise. Its blocks are DDPM res blocks
with GroupNorm (notebooks 01-03), self-attention at the coarse levels (notebook 05), and an optional
pooled text condition vector added to the time vector for classifier-free guidance (notebook 06).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mindiffusion.utils import CfgNode as CN

# -----------------------------------------------------------------------------

def timestep_embedding(t, dim):
    """ sin and cos of t at dim // 2 frequencies, as the positions of a transformer """
    freqs = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    args = t[:, None].float() * freqs[None]
    return torch.cat([args.sin(), args.cos()], dim=1)


class Block(nn.Module):
    """ a res block, as in DDPM: x + (GroupNorm, ReLU, conv 3x3) two times, the t vector added in between.
    GroupNorm normalizes each image by itself; the residual path keeps what it removes (the colour of the image) """

    def __init__(self, cin, cout, t_dim):
        super().__init__()
        self.conv1 = nn.Sequential(nn.GroupNorm(32, cin), nn.ReLU(), nn.Conv2d(cin, cout, 3, padding=1))
        self.t_proj = nn.Linear(t_dim, cout)
        self.conv2 = nn.Sequential(nn.GroupNorm(32, cout), nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t_vec):
        h = self.conv1(x) + self.t_proj(t_vec)[:, :, None, None]  # one value for each channel
        return self.skip(x) + self.conv2(h)


class SelfAttention(nn.Module):
    """ global self-attention over the H*W positions of a feature map, with a residual skip """

    def __init__(self, channels, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x)).view(B, 3, self.n_heads, C // self.n_heads, H * W)
        q, k, v = qkv.permute(1, 0, 2, 4, 3)  # each: (B, n_heads, H*W, head_dim)
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.transpose(2, 3).reshape(B, C, H, W)
        return x + self.proj(h)


class UNet(nn.Module):
    """ guesses the noise in xt; channels[i] is the width at the resolution img_size / 2**i """

    def __init__(self, channels, attn_levels=(), cond_dim=0):
        super().__init__()
        c = channels
        self.n_freq = c[0]
        t_dim = 4 * c[0]
        self.t_mlp = nn.Sequential(nn.Linear(c[0], t_dim), nn.ReLU())  # one t vector, shared by all blocks
        self.cond_proj = (
            nn.Sequential(nn.LayerNorm(cond_dim), nn.Linear(cond_dim, t_dim), nn.ReLU(), nn.Linear(t_dim, t_dim))
            if cond_dim else None
        )
        self.stem = nn.Conv2d(3, c[0], 3, padding=1)  # GroupNorm needs more than 3 channels
        self.inc = Block(c[0], c[0], t_dim)
        self.down = nn.ModuleList([Block(c[i], c[i + 1], t_dim) for i in range(len(c) - 1)])
        self.down_attn = nn.ModuleList([SelfAttention(c[i + 1]) if (i + 1) in attn_levels else nn.Identity()
                                        for i in range(len(c) - 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in reversed(range(len(c) - 1))])
        self.dec = nn.ModuleList([Block(2 * c[i], c[i], t_dim) for i in reversed(range(len(c) - 1))])
        self.dec_attn = nn.ModuleList([SelfAttention(c[i]) if i in attn_levels else nn.Identity()
                                       for i in reversed(range(len(c) - 1))])
        self.head = nn.Conv2d(c[0], 3, 1)  # linear: no sigmoid or softmax

    def forward(self, x, t, cond=None):
        t_vec = self.t_mlp(timestep_embedding(t, self.n_freq))
        if self.cond_proj is not None and cond is not None:
            t_vec = t_vec + self.cond_proj(cond)
        h = self.inc(self.stem(x), t_vec)
        skips = []
        for block, attn in zip(self.down, self.down_attn):
            skips.append(h)
            h = attn(block(F.max_pool2d(h, 2), t_vec))
        for up, block, attn in zip(self.up, self.dec, self.dec_attn):
            h = attn(block(torch.cat([up(h), skips.pop()], dim=1), t_vec))
        return self.head(h)


class DDPM(nn.Module):
    """ the U-Net and the noise schedule: forward(x0) returns the training loss, sample(n) makes n images """

    @staticmethod
    def get_default_config():
        C = CN()
        C.channels = (64, 128, 128, 128)  # at the full, 1/2, 1/4 and 1/8 resolution
        C.attn_levels = (2, 3)  # self-attention at 1/4 and 1/8 resolution (20x20 and 10x10)
        C.cond_dim = 0  # 0 = unconditional; set from cached text embeddings for Stage 2
        C.T = 1000
        C.img_size = None  # set from the data
        return C

    def __init__(self, config):
        super().__init__()
        self.T = config.T
        self.img_size = config.img_size
        self.unet = UNet(config.channels, config.attn_levels, config.cond_dim)
        # linear schedule, indexed by t = 1 ... T; index 0 is the clean image
        beta = torch.cat([torch.zeros(1), torch.linspace(1e-4, 0.02, config.T)])
        self.register_buffer('beta', beta)
        self.register_buffer('alpha', 1 - beta)
        self.register_buffer('abar', torch.cumprod(1 - beta, dim=0))  # the fraction of signal left at step t
        print("number of parameters: %.2fM" % (sum(p.numel() for p in self.parameters()) / 1e6,))

    def forward(self, x0, cond=None):
        t = torch.randint(1, self.T + 1, (x0.size(0),), device=x0.device)  # a random noise level for each image
        eps = torch.randn_like(x0)
        abar = self.abar[t][:, None, None, None]
        xt = abar.sqrt() * x0 + (1 - abar).sqrt() * eps
        return F.mse_loss(self.unet(xt, t, cond), eps)  # predict the noise

    @torch.no_grad()
    def sample(self, n, cond=None, null_cond=None, guidance_scale=1.0, generator=None):
        device = self.beta.device
        x = torch.randn((n, 3, self.img_size, self.img_size), device=device, generator=generator)  # pure noise
        if cond is not None:
            cond = cond.to(device)
            if cond.size(0) == 1:
                cond = cond.expand(n, -1)
        if cond is not None and guidance_scale != 1.0:
            null_cond = torch.zeros_like(cond) if null_cond is None else null_cond.to(device)
            if null_cond.size(0) == 1:
                null_cond = null_cond.expand(n, -1)
        for t in range(self.T, 0, -1):
            t_batch = torch.full((n,), t, device=device)
            if cond is not None and guidance_scale != 1.0:
                eps_uncond, eps_cond = self.unet(
                    torch.cat([x, x]), torch.cat([t_batch, t_batch]), torch.cat([null_cond, cond])
                ).chunk(2)
                eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                eps = self.unet(x, t_batch, cond)
            x = (x - self.beta[t] / (1 - self.abar[t]).sqrt() * eps) / self.alpha[t].sqrt()
            if t > 1:
                z = torch.randn(x.shape, device=device, dtype=x.dtype, generator=generator)
                x = x + self.beta[t].sqrt() * z
        return x
