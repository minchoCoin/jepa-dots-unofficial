"""Independent implementation of JEPA Dots, arXiv 2611.24062."""

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18

D = 192


def mlp(n, out=D):
    return nn.Sequential(nn.Linear(n, 384), nn.SiLU(), nn.Linear(384, out))


def zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Keypoints(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(512, 32, 1)
        a = torch.linspace(-1, 1, 7)
        self.register_buffer("grid", torch.cartesian_prod(a, a))
        self.proj = mlp(64)

    def forward(self, x):
        weights = self.conv(x).flatten(2).softmax(-1)
        return self.proj((weights @ self.grid).flatten(1))


class Block(nn.Module):
    """State and action experts share attention but have distinct weights."""

    def __init__(self):
        super().__init__()
        self.norm = nn.ModuleList(nn.LayerNorm(D) for _ in range(4))
        self.qkv = nn.ModuleList(nn.Linear(D, 3 * D) for _ in range(2))
        self.out = nn.ModuleList(nn.Linear(D, D) for _ in range(2))
        self.ff = nn.ModuleList(
            nn.Sequential(
                nn.Linear(D, 4 * D), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * D, D)
            )
            for _ in range(2)
        )
        self.ada = zero(nn.Linear(D, 6 * D))

    def forward(self, x, t, mask):
        u, v, g, r, s, h = self.ada(t).chunk(6, -1)
        a, b = x.split([10, 8], 1)
        qkv = torch.cat(
            [self.qkv[0](self.norm[0](a)), self.qkv[1](self.norm[1](b) * (1 + u) + v)],
            1,
        )
        q, k, val = qkv.view(-1, 18, 3, 4, 48).permute(2, 0, 3, 1, 4).unbind()
        z = F.scaled_dot_product_attention(q, k, val, attn_mask=mask)
        left, right = z.transpose(1, 2).reshape(-1, 18, D).split([10, 8], 1)
        a = a + self.out[0](left)
        b = b + g * self.out[1](right)
        return torch.cat(
            [
                a + self.ff[0](self.norm[2](a)),
                b + h * self.ff[1](self.norm[3](b) * (1 + r) + s),
            ],
            1,
        )


class Dots(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(*list(resnet18(weights=None).children())[:-2])
        self.dyn = Keypoints()
        self.task = Keypoints()
        self.lang = nn.Linear(384, D)
        self.film = zero(nn.Linear(D, 1024))
        self.goal = nn.Linear(2 * D, D)
        self.proprio = nn.Sequential(nn.Linear(15, D), nn.SiLU(), zero(nn.Linear(D, D)))
        self.clean = nn.Linear(7, D)
        self.noisy = nn.Linear(7, D)
        self.pos = nn.Parameter(torch.randn(1, 18, D) * 0.02)
        self.time = mlp(D)
        self.blocks = nn.ModuleList(Block() for _ in range(4))
        self.world = mlp(D)
        self.velocity = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 7))
        # history | goals | clean prefix | world queries | noisy chunk
        m = torch.zeros(18, 18, dtype=torch.bool)
        m[:4, :4] = True
        m[4:6, :6] = True
        m[6:10, :4] = True
        m[6:10, 6:8] = True
        m[10:, :6] = True
        m[10:, 10:] = torch.ones(8, 8).tril().bool()
        self.register_buffer("mask", m)
        self.register_buffer("freq", torch.logspace(0, -4, D // 2) * 1000)
        self.register_buffer("basis", torch.linalg.qr(torch.randn(8, D, 24)).Q)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )

    def encode(self, images, p, text):
        # images [B,2 or 3,2,H,W,C]. Keep the future out of history batch statistics.
        B, T = images.shape[:2]
        x = images.flatten(0, 2).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, 224, mode="bilinear", align_corners=False)
        i, j = torch.randint(23, (2,)).tolist() if self.training else (11, 11)
        x = ((x[:, :, i : i + 202, j : j + 202] - self.mean) / self.std).reshape(
            B, T * 2, 3, 202, 202
        )

        def features(y):
            return self.backbone(
                y.flatten(0, 1).contiguous(memory_format=torch.channels_last)
            )

        f = features(x[:, :4])
        z = self.dyn(f).reshape(B, 4, D)
        last = f.reshape(B, 4, 512, 7, 7)[:, 2:].flatten(0, 1)
        e = self.lang(text)
        scale, bias = self.film(e).repeat_interleave(2, 0)[:, :, None, None].chunk(2, 1)
        task = self.task(last * (1 + scale) + bias).reshape(B, 2, D)
        goals = self.goal(torch.cat([task, e[:, None].expand(-1, 2, -1)], -1))
        target = None
        if T == 3:
            target = self.dyn(features(x[:, 4:])).reshape(B, 2, D)
        return torch.cat([z + self.proprio(p)[:, None], goals], 1), z, target

    def forward(self, context, clean, noisy, time):
        phase = time.reshape(-1, 1) * self.freq
        t = self.time(torch.cat([phase.sin(), phase.cos()], 1))[:, None]
        x = (
            torch.cat(
                [
                    context,
                    self.clean(clean),
                    torch.zeros_like(context[:, :2]),
                    self.noisy(noisy),
                ],
                1,
            )
            + self.pos
        )
        for block in self.blocks:
            x = block(x, t, self.mask)
        return self.world(x[:, 8:10]), self.velocity(x[:, 10:])

    def regularize(self, z):
        # Gaussian characteristic-function distance, trapezoidal quadrature.
        with torch.autocast("cuda", enabled=False):
            z = z.flatten(0, 1).float()
            dirs = F.normalize(torch.randn(8, 24, 128, device=z.device), dim=1)
            x = z @ (self.basis @ dirs).transpose(0, 1).reshape(D, 1024)
            t = torch.linspace(0, 3, 17, device=z.device)
            phi = (-0.5 * t.square()).exp()
            a = x.unsqueeze(-1) * t
            delta = (a.cos().mean(0) - phi).square() + a.sin().mean(0).square()
            return len(z) * 2 * torch.trapezoid(delta * phi, t).mean()
