from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def compare_with_traditional(dl_metrics: pd.DataFrame, traditional_metrics_path: Path, out_tables: Path) -> pd.DataFrame:
    trad = pd.read_csv(traditional_metrics_path, encoding="utf-8-sig")
    merged = trad.merge(dl_metrics, on="patient_id", how="left")
    merged["dl_minus_affine_dice"] = merged["dl_deformable_dice"] - merged["affine_dice"]
    merged["dl_minus_traditional_deformable_dice"] = merged["dl_deformable_dice"] - merged["deformable_dice"]
    if "traditional_deformable_runtime_sec" in merged.columns:
        merged["traditional_runtime_sec"] = merged["traditional_deformable_runtime_sec"]
        merged["dl_faster_than_traditional"] = merged["dl_inference_runtime_sec"] < merged["traditional_deformable_runtime_sec"]
        merged["comparison_note"] = "Traditional deformable runtime is benchmarked in the baseline pipeline; DL runtime is network-only unless otherwise stated."
    else:
        merged["dl_faster_than_traditional"] = np.nan
        merged["traditional_runtime_sec"] = np.nan
        merged["comparison_note"] = "Traditional runtime was not recorded in previous baseline; rerun DE_CollapseNet registration to populate runtime columns."
    out_path = out_tables / "dl_vs_traditional_metrics.csv"
    merged.to_csv(out_path, index=False, encoding="utf-8-sig")
    return merged


def build_lobe_collapse_dl(source_lobe_metrics: Path, out_tables: Path) -> pd.DataFrame:
    lobes = pd.read_csv(source_lobe_metrics, encoding="utf-8-sig")
    lobes = lobes.rename(columns={"lobe_collapse_ratio": "regional_weak_label_collapse_ratio"})
    lobes["metric_scope"] = "regional_weak_label_not_final_lobe"
    lobes.to_csv(out_tables / "lobe_collapse_metrics_dl.csv", index=False, encoding="utf-8-sig")
    return lobes


def runtime_summary(training_log: pd.DataFrame, dl_metrics: pd.DataFrame, runtime: dict[str, object], out_tables: Path) -> pd.DataFrame:
    row = {
        "completed_epochs": runtime.get("completed_epochs", 0),
        "best_loss": runtime.get("best_loss", np.nan),
        "best_dice": runtime.get("best_dice", np.nan),
        "best_jacobian": runtime.get("best_jacobian", np.nan),
        "best_composite_score": runtime.get("best_composite_score", np.nan),
        "best_loss_checkpoint": runtime.get("best_loss_checkpoint", ""),
        "best_dice_checkpoint": runtime.get("best_dice_checkpoint", ""),
        "best_jacobian_checkpoint": runtime.get("best_jacobian_checkpoint", ""),
        "best_composite_checkpoint": runtime.get("best_composite_checkpoint", ""),
        "last_checkpoint": runtime.get("last_checkpoint", ""),
        "device": runtime.get("device", ""),
        "gpu_name": runtime.get("gpu_name", ""),
        "mean_gpu_utilization_percent": float(training_log["gpu_utilization_percent"].mean()) if not training_log.empty and "gpu_utilization_percent" in training_log else np.nan,
        "max_gpu_memory_mb": float(training_log["gpu_memory_mb"].max()) if not training_log.empty and "gpu_memory_mb" in training_log else np.nan,
        "mean_dl_inference_runtime_sec": float(dl_metrics["dl_inference_runtime_sec"].mean()) if not dl_metrics.empty else np.nan,
        "mean_dl_inference_runtime_network_only_sec": float(dl_metrics["dl_inference_runtime_network_only_sec"].mean()) if not dl_metrics.empty and "dl_inference_runtime_network_only_sec" in dl_metrics else np.nan,
        "nan_detected": runtime.get("nan_detected", False),
        "worker_fallback_used": runtime.get("worker_fallback_used", False),
        "model_channels": " ".join(str(x) for x in runtime.get("channels", [])),
        "flow_scale": runtime.get("flow_scale", np.nan),
    }
    df = pd.DataFrame([row])
    df.to_csv(out_tables / "runtime_summary.csv", index=False, encoding="utf-8-sig")
    return df
