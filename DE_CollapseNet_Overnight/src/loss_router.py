from __future__ import annotations

from pathlib import Path

import pandas as pd


def summarize_label_bank(label_bank: pd.DataFrame, out_tables: Path, confidence_threshold: float = 0.25) -> dict[str, float]:
    out_tables.mkdir(parents=True, exist_ok=True)
    if label_bank.empty:
        coverage = pd.DataFrame()
        active = pd.DataFrame()
        confidence = pd.DataFrame()
    else:
        coverage = (
            label_bank.groupby("structure")
            .agg(
                rows=("structure", "size"),
                available=("source", lambda s: int((s.astype(str) != "missing").sum())),
                loss_allowed=("allowed_for_loss", lambda s: int(s.astype(bool).sum())),
                input_allowed=("allowed_as_input", lambda s: int(s.astype(bool).sum())),
                mean_confidence=("confidence", "mean"),
            )
            .reset_index()
        )
        active = label_bank[
            label_bank["allowed_for_loss"].astype(bool)
            & (pd.to_numeric(label_bank["confidence"], errors="coerce").fillna(0) >= confidence_threshold)
        ].copy()
        confidence = (
            label_bank.groupby(["structure", "source", "qc_status"])
            .agg(rows=("structure", "size"), mean_confidence=("confidence", "mean"), loss_allowed=("allowed_for_loss", "sum"))
            .reset_index()
        )
    coverage.to_csv(out_tables / "anatomy_coverage_table.csv", index=False, encoding="utf-8-sig")
    active.to_csv(out_tables / "loss_router_log.csv", index=False, encoding="utf-8-sig")
    confidence.to_csv(out_tables / "label_confidence_summary.csv", index=False, encoding="utf-8-sig")
    return weights_from_bank(active)


def weights_from_bank(active: pd.DataFrame) -> dict[str, float]:
    weights = {
        "image": 1.0,
        "lung_dice": 0.0,
        "lobe_dice": 0.0,
        "smooth": 0.10,
        "bending": 0.05,
        "jacobian": 0.05,
        "inverse": 0.05,
    }
    if active.empty:
        weights["lung_dice"] = 0.5
        return weights
    for loss_type, group in active.groupby("loss_type"):
        weighted = (pd.to_numeric(group["confidence"], errors="coerce").fillna(0) * pd.to_numeric(group["loss_weight"], errors="coerce").fillna(0)).mean()
        if loss_type == "dice":
            weights["lung_dice"] = max(weights["lung_dice"], float(weighted))
        elif loss_type in {"regional_dice", "lobe_dice"}:
            weights["lobe_dice"] = max(weights["lobe_dice"], float(weighted))
    if weights["lung_dice"] <= 0:
        weights["lung_dice"] = 0.5
    return weights


def write_router_active_losses(weights: dict[str, float], out_tables: Path, selected_mode: str = "full_anatomy_aware_v0") -> pd.DataFrame:
    rows = [
        {"loss_term": "loss_ncc", "weight": weights["image"], "active": weights["image"] > 0, "role": "image similarity"},
        {"loss_term": "loss_lung_dice", "weight": weights["lung_dice"], "active": weights["lung_dice"] > 0, "role": "whole-lung weak-mask overlap"},
        {"loss_term": "loss_regional_or_lobe_dice", "weight": weights["lobe_dice"], "active": weights["lobe_dice"] > 0, "role": "QC-gated regional/lobe supervision"},
        {"loss_term": "loss_vessel_distance", "weight": 0.0, "active": False, "role": "disabled until vessel QC-pass or weak-pass"},
        {"loss_term": "loss_airway_distance", "weight": 0.0, "active": False, "role": "disabled until airway QC-pass or weak-pass"},
        {"loss_term": "loss_nodule_landmark", "weight": 0.0, "active": False, "role": "disabled unless paired nodule landmarks exist"},
        {"loss_term": "loss_smooth", "weight": weights["smooth"], "active": weights["smooth"] > 0, "role": "flow smoothness"},
        {"loss_term": "loss_bending", "weight": weights["bending"], "active": weights["bending"] > 0, "role": "second-order deformation regularity"},
        {"loss_term": "loss_jacobian", "weight": weights["jacobian"], "active": weights["jacobian"] > 0, "role": "folding penalty"},
        {"loss_term": "loss_inverse", "weight": weights["inverse"], "active": weights["inverse"] > 0, "role": "inverse consistency placeholder"},
    ]
    df = pd.DataFrame(rows)
    df["selected_training_mode"] = selected_mode
    df.to_csv(out_tables / "active_loss_terms.csv", index=False, encoding="utf-8-sig")
    return df

