from __future__ import annotations

import torch
from torch import nn

from .spatial_transformer import ScalingAndSquaring


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.InstanceNorm3d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DECollapseNetLite(nn.Module):
    def __init__(self, in_channels: int = 4, channels: tuple[int, ...] = (16, 32, 64, 128), flow_scale: float = 1.0):
        super().__init__()
        if len(channels) != 4:
            raise ValueError("DECollapseNetLite expects exactly four channel values, e.g. 16 32 64 128.")
        self.flow_scale = float(flow_scale)
        c1, c2, c3, c4 = channels
        self.enc1 = ConvBlock(in_channels, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.bottleneck = ConvBlock(c3, c4)
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(c4, c3, 2, stride=2)
        self.dec3 = ConvBlock(c3 + c3, c3)
        self.up2 = nn.ConvTranspose3d(c3, c2, 2, stride=2)
        self.dec2 = ConvBlock(c2 + c2, c2)
        self.up1 = nn.ConvTranspose3d(c2, c1, 2, stride=2)
        self.dec1 = ConvBlock(c1 + c1, c1)
        self.flow = nn.Conv3d(c1, 3, 3, padding=1)
        nn.init.normal_(self.flow.weight, mean=0.0, std=1e-5)
        nn.init.zeros_(self.flow.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.flow(d1) * self.flow_scale


class DECollapseNetDiffeomorphic(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        channels: tuple[int, ...] = (16, 32, 64, 128),
        flow_scale: float = 1.0,
        integration_steps: int = 7,
    ):
        super().__init__()
        self.velocity_net = DECollapseNetLite(in_channels=in_channels, channels=channels, flow_scale=flow_scale)
        self.integrator = ScalingAndSquaring(steps=integration_steps)
        self.integration_steps = int(integration_steps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        velocity = self.velocity_net(x)
        return self.integrator(velocity)
