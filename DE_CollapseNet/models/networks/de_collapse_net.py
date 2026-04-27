from __future__ import annotations

import torch
from torch import nn


class DECollapseNet(nn.Module):
    """Small-sample friendly multi-task skeleton for future training work."""

    def __init__(self, in_channels: int = 4, base_channels: int = 24, num_lobes: int = 6):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, base_channels, 3, padding=1),
            nn.InstanceNorm3d(base_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(base_channels, base_channels, 3, padding=1),
            nn.InstanceNorm3d(base_channels),
            nn.LeakyReLU(inplace=True),
        )
        self.segmentation_head = nn.Conv3d(base_channels, num_lobes, 1)
        self.registration_head = nn.Conv3d(base_channels, 3, 3, padding=1)
        self.collapse_head = nn.Conv3d(base_channels, 1, 1)
        self.relation_head = nn.AdaptiveAvgPool3d(1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.encoder(x)
        return {
            "segmentation_logits": self.segmentation_head(features),
            "displacement_field": self.registration_head(features),
            "collapse_map": self.collapse_head(features),
            "global_relation_embedding": self.relation_head(features).flatten(1),
        }
