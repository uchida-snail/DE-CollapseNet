from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, random_split

from .dataset import CollapseCacheDataset
from .losses import (
    bending_energy_loss,
    dice_coeff,
    displacement_stats_mm,
    jacobian_folding_loss,
    local_ncc_loss,
    negative_jacobian_ratio,
    smoothness_loss,
    soft_dice_loss,
)
from .model_voxelmorph_lite import DECollapseNetDiffeomorphic, DECollapseNetLite
from .spatial_transformer import SpatialTransformer
from .utils_io import hours_elapsed


DEFAULT_LOSS_WEIGHTS = {
    "image": 1.0,
    "lung_dice": 0.5,
    "lobe_dice": 0.0,
    "smooth": 0.10,
    "bending": 0.05,
    "jacobian": 0.05,
    "inverse": 0.0,
}


def dataloader_kwargs(num_workers: int, pin_memory: bool, batch_size: int, shuffle: bool = True) -> dict:
    kwargs = {"batch_size": batch_size, "shuffle": shuffle, "num_workers": num_workers, "pin_memory": pin_memory}
    if num_workers > 0:
        kwargs.update({"persistent_workers": True, "prefetch_factor": 2})
    return kwargs


def build_model(
    channels: tuple[int, int, int, int] = (16, 32, 64, 128),
    flow_scale: float = 1.0,
    model_name: str = "voxelmorph_lite",
    diffeomorphic: bool = False,
):
    if diffeomorphic or model_name == "decollapsenet_diffeomorphic":
        return DECollapseNetDiffeomorphic(channels=channels, flow_scale=flow_scale)
    return DECollapseNetLite(channels=channels, flow_scale=flow_scale)


def smoke_test(
    cache_paths: list[str | Path],
    image_size: tuple[int, int, int],
    device: torch.device,
    use_amp: bool,
    channels: tuple[int, int, int, int] = (16, 32, 64, 128),
    flow_scale: float = 1.0,
    model_name: str = "voxelmorph_lite",
    diffeomorphic: bool = False,
) -> dict[str, object]:
    ds = CollapseCacheDataset(cache_paths[:1])
    batch = ds[0]
    model = build_model(channels, flow_scale, model_name, diffeomorphic).to(device)
    st = SpatialTransformer().to(device)
    batch = {k: (v[None].to(device) if torch.is_tensor(v) and k != "spacing" else v) for k, v in batch.items()}
    batch["spacing"] = batch["spacing"][None].to(device)
    with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
        loss, metrics = compute_loss_terms(model, st, batch, device, DEFAULT_LOSS_WEIGHTS)
    if not torch.isfinite(loss):
        raise RuntimeError("Smoke-test loss is NaN/Inf.")
    return {
        "smoke_loss": float(loss.detach().cpu()),
        "smoke_dice": metrics["dice"],
        "device": str(device),
        "image_size": list(image_size),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "loss_note": "Train and validation total loss use the same components: NCC, lung Dice, smoothness, bending, and Jacobian folding penalty.",
        "model_name": model_name,
        "diffeomorphic": bool(diffeomorphic or model_name == "decollapsenet_diffeomorphic"),
    }


def train_model(
    cache_paths: list[str | Path],
    out_dirs: dict[str, Path],
    image_size: tuple[int, int, int],
    epochs: int,
    max_hours: float,
    batch_size: int,
    num_workers: int,
    use_amp: bool,
    save_every: int,
    eval_every: int,
    start_time: float,
    channels: tuple[int, int, int, int] = (16, 32, 64, 128),
    flow_scale: float = 1.0,
    model_name: str = "voxelmorph_lite",
    diffeomorphic: bool = False,
    loss_weights: dict[str, float] | None = None,
    learning_rate: float = 1e-4,
    grad_accum: int = 1,
    resume: Path | None = None,
    patience: int = 300,
    minimum_delta: float = 0.001,
    target_mean_displacement: float = 7.53,
    export_figures_every: int = 0,
    min_hours: float = 0.0,
) -> tuple[Path, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    del image_size, eval_every
    weights = {**DEFAULT_LOSS_WEIGHTS, **(loss_weights or {})}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(channels, flow_scale, model_name, diffeomorphic).to(device)
    st = SpatialTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    start_epoch = 1
    if resume and resume.exists():
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1

    dataset = CollapseCacheDataset(cache_paths)
    val_len = max(1, len(dataset) // 5)
    train_len = len(dataset) - val_len
    train_ds, val_ds = random_split(dataset, [train_len, val_len], generator=torch.Generator().manual_seed(20260426))
    current_workers = int(num_workers)
    train_loader = DataLoader(train_ds, **dataloader_kwargs(current_workers, device.type == "cuda", batch_size))
    val_loader = DataLoader(val_ds, **dataloader_kwargs(0, device.type == "cuda", 1, shuffle=False))

    log_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []
    best_loss = float("inf")
    best_dice = -float("inf")
    best_jacobian = float("inf")
    best_composite = -float("inf")
    best_loss_path = out_dirs["checkpoints"] / "best_loss.pt"
    best_dice_path = out_dirs["checkpoints"] / "best_val_dice.pt"
    best_jacobian_path = out_dirs["checkpoints"] / "best_jacobian.pt"
    best_composite_path = out_dirs["checkpoints"] / "best_composite.pt"
    legacy_best_composite_path = out_dirs["checkpoints"] / "best_composite_score.pt"
    legacy_best_dice_path = out_dirs["checkpoints"] / "best_dice.pt"
    last_path = out_dirs["checkpoints"] / "last.pt"
    if resume is None:
        for stale in [best_loss_path, best_dice_path, best_jacobian_path, best_composite_path, legacy_best_composite_path, legacy_best_dice_path, last_path]:
            if stale.exists():
                stale.unlink()
    initial_metrics = {"epoch": start_epoch - 1, "train_loss": np.nan, "train_dice": np.nan, "val_loss": np.nan, "val_dice": np.nan}
    save_checkpoint(last_path, model, optimizer, start_epoch - 1, initial_metrics, channels, flow_scale, weights, model_name, diffeomorphic)
    no_improve_epochs = 0
    worker_fallback_used = False

    epoch = start_epoch
    while epoch <= epochs or (min_hours > 0 and hours_elapsed(start_time) < min_hours):
        elapsed = hours_elapsed(start_time)
        if max_hours > 0 and elapsed >= max_hours and elapsed >= min_hours:
            break
        model.train()
        t_epoch = time.time()
        losses: list[float] = []
        metric_accumulator: dict[str, list[float]] = {}
        data_time_total = 0.0
        forward_time_total = 0.0
        backward_time_total = 0.0
        t_data = time.time()
        optimizer.zero_grad(set_to_none=True)
        step_count = 0

        try:
            iterator = iter(train_loader)
        except PermissionError:
            train_loader = DataLoader(train_ds, **dataloader_kwargs(0, device.type == "cuda", batch_size))
            current_workers = 0
            worker_fallback_used = True
            iterator = iter(train_loader)

        for batch in iterator:
            data_time_total += time.time() - t_data
            batch = move_batch_to_device(batch, device)
            t_forward = time.time()
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                loss, metrics = compute_loss_terms(model, st, batch, device, weights)
            forward_time_total += time.time() - t_forward
            if not torch.isfinite(loss):
                raise RuntimeError(f"NaN/Inf loss at epoch {epoch}.")
            t_backward = time.time()
            scaler.scale(loss / max(1, grad_accum)).backward()
            step_count += 1
            if step_count % max(1, grad_accum) == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            backward_time_total += time.time() - t_backward
            losses.append(float(loss.detach().cpu()))
            for key, value in metrics.items():
                metric_accumulator.setdefault(key, []).append(float(value))
            t_data = time.time()

        if step_count % max(1, grad_accum) != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        val_metrics = evaluate_model(model, st, val_loader, device, use_amp, weights)
        gpu_memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024 if device.type == "cuda" else 0.0
        gpu_util = query_gpu_utilization()
        train_metrics = {f"train_{k}": float(np.mean(v)) for k, v in metric_accumulator.items()}
        train_loss = float(np.mean(losses)) if losses else np.nan
        composite_score = composite(val_metrics, target_mean_displacement)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_dice": train_metrics.get("train_dice", np.nan),
            **train_metrics,
            **{f"val_{k}": v for k, v in val_metrics.items()},
            "val_loss": val_metrics["total_loss"],
            "val_dice": val_metrics["dice"],
            "composite_score": composite_score,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_time_sec": time.time() - t_epoch,
            "data_loading_time_sec": data_time_total,
            "forward_time_sec": forward_time_total,
            "backward_time_sec": backward_time_total,
            "gpu_utilization_percent": gpu_util,
            "gpu_memory_mb": gpu_memory_mb,
            "cpu_percent": psutil.cpu_percent(interval=None),
            "num_workers": current_workers,
            "worker_fallback_used": worker_fallback_used,
            "loss_note": "train_loss and val_loss use identical weighted components.",
        }
        log_rows.append(row)
        val_rows.append(
            {
                "epoch": epoch,
                "val_loss": val_metrics["total_loss"],
                "val_dice": val_metrics["dice"],
                "val_negative_jacobian_ratio": val_metrics["negative_jacobian_ratio"],
                "val_mean_displacement_mm": val_metrics["mean_displacement_mm"],
                "val_p95_displacement_mm": val_metrics["p95_displacement_mm"],
                "composite_score": composite_score,
            }
        )

        improved = False
        if val_metrics["total_loss"] < best_loss:
            best_loss = val_metrics["total_loss"]
            save_checkpoint(best_loss_path, model, optimizer, epoch, row, channels, flow_scale, weights, model_name, diffeomorphic)
            improved = True
        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            save_checkpoint(best_dice_path, model, optimizer, epoch, row, channels, flow_scale, weights, model_name, diffeomorphic)
            save_checkpoint(legacy_best_dice_path, model, optimizer, epoch, row, channels, flow_scale, weights, model_name, diffeomorphic)
            improved = True
        if val_metrics["negative_jacobian_ratio"] < best_jacobian:
            best_jacobian = val_metrics["negative_jacobian_ratio"]
            save_checkpoint(best_jacobian_path, model, optimizer, epoch, row, channels, flow_scale, weights, model_name, diffeomorphic)
            improved = True
        if composite_score > best_composite + minimum_delta:
            best_composite = composite_score
            save_checkpoint(best_composite_path, model, optimizer, epoch, row, channels, flow_scale, weights, model_name, diffeomorphic)
            save_checkpoint(legacy_best_composite_path, model, optimizer, epoch, row, channels, flow_scale, weights, model_name, diffeomorphic)
            improved = True
        no_improve_epochs = 0 if improved else no_improve_epochs + 1

        if epoch % max(1, save_every) == 0:
            save_checkpoint(out_dirs["checkpoints"] / f"epoch_{epoch:04d}.pt", model, optimizer, epoch, row, channels, flow_scale, weights, model_name, diffeomorphic)
        save_checkpoint(last_path, model, optimizer, epoch, row, channels, flow_scale, weights, model_name, diffeomorphic)

        pd.DataFrame(log_rows).to_csv(out_dirs["tables"] / "training_log.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(val_rows).to_csv(out_dirs["tables"] / "validation_metrics.csv", index=False, encoding="utf-8-sig")
        if export_figures_every > 0 and epoch % export_figures_every == 0:
            save_interim_training_plot(pd.DataFrame(log_rows), out_dirs["figures"] / f"fig_training_interim_epoch_{epoch:04d}.png")

        if patience > 0 and no_improve_epochs >= patience and hours_elapsed(start_time) >= min_hours:
            break
        epoch += 1

    log_df = pd.DataFrame(log_rows)
    val_df = pd.DataFrame(val_rows)
    runtime = {
        "completed_epochs": int(log_df["epoch"].max()) if not log_df.empty else max(0, start_epoch - 1),
        "best_loss": best_loss,
        "best_dice": best_dice,
        "best_jacobian": best_jacobian,
        "best_composite_score": best_composite,
        "best_loss_checkpoint": str(best_loss_path),
        "best_dice_checkpoint": str(best_dice_path),
        "best_jacobian_checkpoint": str(best_jacobian_path),
        "best_composite_checkpoint": str(best_composite_path),
        "legacy_best_composite_checkpoint": str(legacy_best_composite_path),
        "last_checkpoint": str(last_path),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "nan_detected": False,
        "worker_fallback_used": worker_fallback_used,
        "loss_weights": weights,
        "channels": channels,
        "flow_scale": flow_scale,
        "model_name": model_name,
        "diffeomorphic": bool(diffeomorphic or model_name == "decollapsenet_diffeomorphic"),
        "min_hours": float(min_hours),
    }
    selected = best_composite_path if best_composite_path.exists() else (best_loss_path if best_loss_path.exists() else last_path)
    return selected, log_df, val_df, runtime


def move_batch_to_device(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return moved


def compute_loss_terms(model, st, batch: dict[str, object], device: torch.device, weights: dict[str, float]) -> tuple[torch.Tensor, dict[str, float]]:
    x = batch["x"].to(device)
    moving = batch["moving"].to(device)
    fixed = batch["fixed"].to(device)
    moving_mask = batch["moving_mask"].to(device)
    fixed_mask = batch["fixed_mask"].to(device)
    moving_region = batch.get("moving_region")
    fixed_region = batch.get("fixed_region")
    moving_region = moving_region.to(device) if torch.is_tensor(moving_region) else None
    fixed_region = fixed_region.to(device) if torch.is_tensor(fixed_region) else None
    spacing = batch.get("spacing")
    spacing = spacing.to(device) if torch.is_tensor(spacing) else None
    flow = model(x)
    warped = st(moving, flow)
    warped_mask = st(moving_mask, flow)
    lung_weight = torch.clamp(fixed_mask + warped_mask, 0, 1)
    image_loss = local_ncc_loss(warped, fixed, lung_weight)
    mask_loss = soft_dice_loss(warped_mask.clamp(0, 1), fixed_mask)
    lobe_loss = regional_proxy_dice_loss(st, moving_region, fixed_region, flow) if weights.get("lobe_dice", 0.0) > 0 else torch.zeros((), device=device, dtype=flow.dtype)
    smooth_loss = smoothness_loss(flow)
    bending_loss = bending_energy_loss(flow)
    fold_loss = jacobian_folding_loss(flow)
    inverse_loss = torch.zeros((), device=device, dtype=flow.dtype)
    loss = (
        weights["image"] * image_loss
        + weights["lung_dice"] * mask_loss
        + weights["lobe_dice"] * lobe_loss
        + weights["smooth"] * smooth_loss
        + weights["bending"] * bending_loss
        + weights["jacobian"] * fold_loss
        + weights["inverse"] * inverse_loss
    )
    mean_disp, p95_disp = displacement_stats_mm(flow.float(), spacing, fixed_mask)
    metrics = {
        "total_loss": float(loss.detach().cpu()),
        "image_similarity_loss": float(image_loss.detach().cpu()),
        "mask_dice_loss": float(mask_loss.detach().cpu()),
        "lobe_dice_loss": float(lobe_loss.detach().cpu()),
        "regional_proxy_dice_loss": float(lobe_loss.detach().cpu()),
        "smoothness_loss": float(smooth_loss.detach().cpu()),
        "bending_loss": float(bending_loss.detach().cpu()),
        "jacobian_loss": float(fold_loss.detach().cpu()),
        "inverse_consistency_loss": float(inverse_loss.detach().cpu()),
        "dice": float(dice_coeff(warped_mask.detach(), fixed_mask.detach()).cpu()),
        "negative_jacobian_ratio": float(negative_jacobian_ratio(flow.float(), fixed_mask).detach().cpu()),
        "mean_displacement_mm": float(mean_disp.detach().cpu()),
        "p95_displacement_mm": float(p95_disp.detach().cpu()),
    }
    return loss, metrics


def regional_proxy_dice_loss(st, moving_region: torch.Tensor | None, fixed_region: torch.Tensor | None, flow: torch.Tensor, labels: tuple[int, ...] = (1, 2, 3, 4, 5)) -> torch.Tensor:
    if moving_region is None or fixed_region is None:
        return torch.zeros((), device=flow.device, dtype=flow.dtype)
    if torch.max(moving_region) <= 0 or torch.max(fixed_region) <= 0:
        return torch.zeros((), device=flow.device, dtype=flow.dtype)
    moving_channels = torch.cat([(moving_region == label).float() for label in labels], dim=1)
    fixed_channels = torch.cat([(fixed_region == label).float() for label in labels], dim=1)
    warped_channels = st(moving_channels, flow, mode="bilinear").clamp(0, 1)
    dims = tuple(range(2, warped_channels.ndim))
    inter = torch.sum(warped_channels * fixed_channels, dim=dims)
    denom = torch.sum(warped_channels + fixed_channels, dim=dims)
    valid = denom > 1.0
    if not torch.any(valid):
        return torch.zeros((), device=flow.device, dtype=flow.dtype)
    dice = (2 * inter + 1e-6) / (denom + 1e-6)
    return 1.0 - torch.mean(dice[valid])


def evaluate_model(model, st, loader, device, use_amp: bool, weights: dict[str, float]) -> dict[str, float]:
    model.eval()
    rows: list[dict[str, float]] = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                _, metrics = compute_loss_terms(model, st, batch, device, weights)
            rows.append(metrics)
    if not rows:
        return {k: float("nan") for k in ["total_loss", "dice", "negative_jacobian_ratio", "mean_displacement_mm", "p95_displacement_mm"]}
    keys = rows[0].keys()
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def composite(metrics: dict[str, float], target_mean_displacement: float) -> float:
    del target_mean_displacement
    p95_disp = metrics.get("p95_displacement_mm", np.nan)
    p95_penalty = 0.0 if np.isnan(p95_disp) else max(0.0, float(p95_disp))
    bending = metrics.get("bending_loss", np.nan)
    bending_penalty = 0.0 if np.isnan(bending) else float(bending)
    return float(
        metrics.get("dice", 0.0)
        - 0.5 * metrics.get("negative_jacobian_ratio", 1.0)
        - 0.01 * p95_penalty
        - 0.01 * bending_penalty
    )


def query_gpu_utilization() -> float:
    try:
        import subprocess

        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        return float(raw.splitlines()[0])
    except Exception:
        return float("nan")


def save_interim_training_plot(training_log: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if training_log.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].plot(training_log["epoch"], training_log["train_loss"], label="train")
    axes[0].plot(training_log["epoch"], training_log["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].legend(fontsize=8)
    axes[1].plot(training_log["epoch"], training_log["val_dice"], color="#238b45")
    axes[1].set_title("Validation Dice")
    if "val_negative_jacobian_ratio" in training_log:
        axes[2].plot(training_log["epoch"], training_log["val_negative_jacobian_ratio"], color="#cb181d")
        axes[2].axhline(0.05, color="black", linestyle=":")
    axes[2].set_title("Negative Jacobian")
    for ax in axes:
        ax.set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    epoch: int,
    metrics: dict[str, object],
    channels: tuple[int, int, int, int],
    flow_scale: float,
    loss_weights: dict[str, float],
    model_name: str,
    diffeomorphic: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "metrics": metrics,
            "channels": tuple(channels),
            "flow_scale": float(flow_scale),
            "loss_weights": dict(loss_weights),
            "model_name": model_name,
            "diffeomorphic": bool(diffeomorphic or model_name == "decollapsenet_diffeomorphic"),
        },
        path,
    )
