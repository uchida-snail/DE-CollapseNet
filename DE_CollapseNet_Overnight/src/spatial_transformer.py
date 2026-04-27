from __future__ import annotations

import torch
import torch.nn.functional as F


class SpatialTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._grid_cache: dict[tuple[int, int, int, torch.device], torch.Tensor] = {}

    def _grid(self, shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
        key = (shape[0], shape[1], shape[2], device)
        if key not in self._grid_cache:
            d, h, w = shape
            z = torch.linspace(-1, 1, d, device=device)
            y = torch.linspace(-1, 1, h, device=device)
            x = torch.linspace(-1, 1, w, device=device)
            zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")
            self._grid_cache[key] = torch.stack([xx, yy, zz], dim=-1)[None]
        return self._grid_cache[key]

    def forward(self, src: torch.Tensor, flow: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
        _, _, d, h, w = src.shape
        base = self._grid((d, h, w), src.device)
        norm = torch.zeros_like(flow)
        norm[:, 0] = flow[:, 2] * 2.0 / max(w - 1, 1)
        norm[:, 1] = flow[:, 1] * 2.0 / max(h - 1, 1)
        norm[:, 2] = flow[:, 0] * 2.0 / max(d - 1, 1)
        grid = base + norm.permute(0, 2, 3, 4, 1)
        return F.grid_sample(src, grid, mode=mode, padding_mode="border", align_corners=True)


class ScalingAndSquaring(torch.nn.Module):
    def __init__(self, steps: int = 7):
        super().__init__()
        self.steps = int(steps)
        self.transformer = SpatialTransformer()

    def forward(self, velocity: torch.Tensor) -> torch.Tensor:
        flow = velocity / float(2**self.steps)
        for _ in range(self.steps):
            flow = flow + self.transformer(flow, flow)
        return flow
