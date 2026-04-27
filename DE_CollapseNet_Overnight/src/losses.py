from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_coeff(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    a = (a > 0.5).float()
    b = (b > 0.5).float()
    dims = tuple(range(1, a.ndim))
    inter = torch.sum(a * b, dim=dims)
    denom = torch.sum(a + b, dim=dims)
    return torch.mean((2 * inter + eps) / (denom + eps))


def soft_dice_loss(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dims = tuple(range(1, a.ndim))
    inter = torch.sum(a * b, dim=dims)
    denom = torch.sum(a + b, dim=dims)
    return 1.0 - torch.mean((2 * inter + eps) / (denom + eps))


def smoothness_loss(flow: torch.Tensor) -> torch.Tensor:
    dz = torch.mean(torch.abs(flow[:, :, 1:] - flow[:, :, :-1]))
    dy = torch.mean(torch.abs(flow[:, :, :, 1:] - flow[:, :, :, :-1]))
    dx = torch.mean(torch.abs(flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]))
    return dz + dy + dx


def bending_energy_loss(flow: torch.Tensor) -> torch.Tensor:
    ddz = torch.mean((flow[:, :, 2:] - 2 * flow[:, :, 1:-1] + flow[:, :, :-2]) ** 2)
    ddy = torch.mean((flow[:, :, :, 2:] - 2 * flow[:, :, :, 1:-1] + flow[:, :, :, :-2]) ** 2)
    ddx = torch.mean((flow[:, :, :, :, 2:] - 2 * flow[:, :, :, :, 1:-1] + flow[:, :, :, :, :-2]) ** 2)
    return ddz + ddy + ddx


def local_ncc_loss(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
    if mask is not None:
        a = a * mask
        b = b * mask
    dims = tuple(range(2, a.ndim))
    a_mean = torch.mean(a, dim=dims, keepdim=True)
    b_mean = torch.mean(b, dim=dims, keepdim=True)
    a_centered = a - a_mean
    b_centered = b - b_mean
    numerator = torch.mean(a_centered * b_centered, dim=dims)
    denominator = torch.sqrt(torch.mean(a_centered**2, dim=dims) * torch.mean(b_centered**2, dim=dims) + eps)
    return 1.0 - torch.mean(numerator / denominator)


def jacobian_determinant(flow: torch.Tensor) -> torch.Tensor:
    # flow channels are z, y, x in voxel units.
    fz, fy, fx = flow[:, 0], flow[:, 1], flow[:, 2]
    dfz_dz = F.pad(fz[:, 1:] - fz[:, :-1], (0, 0, 0, 0, 0, 1))
    dfz_dy = F.pad(fz[:, :, 1:] - fz[:, :, :-1], (0, 0, 0, 1, 0, 0))
    dfz_dx = F.pad(fz[:, :, :, 1:] - fz[:, :, :, :-1], (0, 1, 0, 0, 0, 0))
    dfy_dz = F.pad(fy[:, 1:] - fy[:, :-1], (0, 0, 0, 0, 0, 1))
    dfy_dy = F.pad(fy[:, :, 1:] - fy[:, :, :-1], (0, 0, 0, 1, 0, 0))
    dfy_dx = F.pad(fy[:, :, :, 1:] - fy[:, :, :, :-1], (0, 1, 0, 0, 0, 0))
    dfx_dz = F.pad(fx[:, 1:] - fx[:, :-1], (0, 0, 0, 0, 0, 1))
    dfx_dy = F.pad(fx[:, :, 1:] - fx[:, :, :-1], (0, 0, 0, 1, 0, 0))
    dfx_dx = F.pad(fx[:, :, :, 1:] - fx[:, :, :, :-1], (0, 1, 0, 0, 0, 0))
    a = 1 + dfz_dz
    b = dfz_dy
    c = dfz_dx
    d = dfy_dz
    e = 1 + dfy_dy
    f = dfy_dx
    g = dfx_dz
    h = dfx_dy
    i = 1 + dfx_dx
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def jacobian_folding_loss(flow: torch.Tensor) -> torch.Tensor:
    jac = jacobian_determinant(flow)
    return torch.relu(-jac).pow(2).mean()


def negative_jacobian_ratio(flow: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    jac = jacobian_determinant(flow)
    if mask is not None:
        valid = mask[:, 0] > 0.5
        if torch.any(valid):
            return torch.mean((jac[valid] <= 0).float())
    return torch.mean((jac <= 0).float())


def displacement_stats_mm(flow: torch.Tensor, spacing: torch.Tensor | None = None, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    mag_vox = torch.linalg.vector_norm(flow, dim=1)
    if spacing is not None:
        while spacing.ndim > 2:
            spacing = spacing.squeeze(1)
        scale = spacing.float().mean(dim=-1).view(-1, 1, 1, 1)
        mag = mag_vox * scale
    else:
        mag = mag_vox
    if mask is not None:
        valid = mask[:, 0] > 0.5
        vals = mag[valid]
    else:
        vals = mag.flatten()
    if vals.numel() == 0:
        zero = torch.zeros((), device=flow.device, dtype=flow.dtype)
        return zero, zero
    return torch.mean(vals), torch.quantile(vals.float(), 0.95)
