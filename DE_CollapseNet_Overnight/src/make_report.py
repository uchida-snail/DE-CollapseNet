from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def yes_no(value: bool) -> str:
    return "yes" if bool(value) else "no"


def safe_mean(df: pd.DataFrame, col: str) -> float:
    return float(df[col].mean()) if not df.empty and col in df else float("nan")


def unique_text(df: pd.DataFrame, col: str, default: str = "unknown") -> str:
    if df.empty or col not in df:
        return default
    vals = sorted(df[col].dropna().astype(str).unique())
    return ", ".join(vals) if vals else default


def write_reports(
    out_dirs: dict[str, Path],
    runtime: pd.DataFrame,
    training_log: pd.DataFrame,
    dl_metrics: pd.DataFrame,
    compare: pd.DataFrame,
    jacobian: pd.DataFrame,
    seg_qc: pd.DataFrame,
    relation: pd.DataFrame,
) -> None:
    rt = runtime.iloc[0].to_dict() if not runtime.empty else {}
    completed = int(rt.get("completed_epochs", 0) or 0)
    mean_gpu = rt.get("mean_gpu_utilization_percent", np.nan)
    max_mem = rt.get("max_gpu_memory_mb", np.nan)
    mean_dl_dice = safe_mean(dl_metrics, "dl_deformable_dice")
    mean_disp = safe_mean(dl_metrics, "mean_displacement_mm")
    p95_disp = safe_mean(dl_metrics, "p95_displacement_mm")
    neg_jac = safe_mean(jacobian, "negative_jacobian_ratio")
    dl_gt_affine = float((compare["dl_minus_affine_dice"] > 0).mean()) if not compare.empty and "dl_minus_affine_dice" in compare else np.nan
    dl_near_trad = (
        float((compare["dl_minus_traditional_deformable_dice"] > -0.03).mean())
        if not compare.empty and "dl_minus_traditional_deformable_dice" in compare
        else np.nan
    )
    vessel_failed = int((seg_qc["vessel_voxels"] <= 0).sum()) if not seg_qc.empty and "vessel_voxels" in seg_qc else 0
    nodule_missing = int((relation["nodule_source"] == "missing").sum()) if not relation.empty and "nodule_source" in relation else 0
    segmentation_mode = unique_text(seg_qc, "segmentation_mode")
    fulltrain_permission = unique_text(seg_qc, "fulltrain_permission")
    selected_table = read_optional_table(out_dirs["tables"] / "selected_training_mode.csv")
    active_loss_table = read_optional_table(out_dirs["tables"] / "active_loss_terms.csv")
    selected_training_mode = (
        str(selected_table.iloc[0]["selected_training_mode"]) if not selected_table.empty and "selected_training_mode" in selected_table else "unknown"
    )
    reason_for_downgrade = (
        str(selected_table.iloc[0]["reason_for_downgrade"]) if not selected_table.empty and "reason_for_downgrade" in selected_table else "unknown"
    )
    active_losses = ", ".join(active_loss_table.loc[active_loss_table.get("active", False).astype(bool), "loss_term"].astype(str)) if not active_loss_table.empty and "active" in active_loss_table else "unknown"
    disabled_losses = ", ".join(active_loss_table.loc[~active_loss_table.get("active", True).astype(bool), "loss_term"].astype(str)) if not active_loss_table.empty and "active" in active_loss_table else "unknown"
    best_composite = rt.get("best_composite_checkpoint", "")
    folding_warning = "yes" if np.isfinite(neg_jac) and neg_jac >= 0.05 else "no"

    zh = f"""# DE-CollapseNet 训练报告

## 定位
本轮流程服务于“面向胸外科导航与动态生物学切缘的双能薄层CT解剖感知三维肺塌陷形变建模”。当前结果应按分级权限解释，而不是简单宣称完整 anatomy-aware fulltrain。

## 训练状态
- 模型是否完成训练：{yes_no(completed > 0)}，完成 `{completed}` 个 epoch。
- 设备：`{rt.get("device", "")}`；GPU：`{rt.get("gpu_name", "")}`。
- 平均 GPU 利用率：`{mean_gpu}`；最大显存占用 MB：`{max_mem}`。
- 是否检测到 NaN：{yes_no(bool(rt.get("nan_detected", False)))}。
- best composite checkpoint：`{best_composite}`。

## 核心指标
- Mean DL deformable Dice：`{mean_dl_dice:.3f}`。
- Mean displacement：`{mean_disp:.2f} mm`；P95 displacement：`{p95_disp:.2f} mm`。
- Mean negative Jacobian ratio：`{neg_jac:.4f}`；是否需要重点压低 folding：{folding_warning}。
- DL Dice 高于 affine 的病例比例：`{dl_gt_affine:.2%}`。
- DL Dice 接近或超过 traditional deformable 的病例比例：`{dl_near_trad:.2%}`。

## 解剖标签状态
- selected_training_mode：`{selected_training_mode}`。
- segmentation_mode：`{segmentation_mode}`。
- fulltrain_permission：`{fulltrain_permission}`。
- active_losses：`{active_losses}`。
- disabled_losses：`{disabled_losses}`。
- reason_for_downgrade：{reason_for_downgrade}
- vessel candidate 为空的 phase 数：`{vessel_failed}`。
- nodule_source=missing 的记录数：`{nodule_missing}`。

## 解释边界
如果 `segmentation_mode` 不是 `external_model_qc_pass`，当前肺叶、血管、气道、结节标签只能作为 fallback 或区域代理候选，不能写成已通过质控的临床级开源伪标签。regional proxy 可以用于 regional-aware 工程训练，但不能称为真实肺叶分割。

## 下一步
优先比较 registration-only 与 regional-aware 是否降低 negative Jacobian ratio、稳定 displacement 分布，并继续独立修复 TotalSegmentator/lungmask。血管和结节候选先用于三维展示、空间关系表和动态生物学切缘示意图，未通过人工质控前不进入 loss。
"""
    (out_dirs["reports"] / "overnight_report_zh.md").write_text(zh, encoding="utf-8-sig")

    en = f"""# DE-CollapseNet Training Report

## Positioning
This run supports a staged anatomy-aware pulmonary collapse modeling framework for thoracic surgical navigation and dynamic biological margin analysis. The output should be interpreted according to the active QC permission level, not as automatic evidence of full anatomy-aware training.

## Training Status
- Completed training: {yes_no(completed > 0)}; completed epochs: `{completed}`.
- Device: `{rt.get("device", "")}`; GPU: `{rt.get("gpu_name", "")}`.
- Mean GPU utilization: `{mean_gpu}`; peak GPU memory MB: `{max_mem}`.
- NaN detected: {yes_no(bool(rt.get("nan_detected", False)))}.
- Best composite checkpoint: `{best_composite}`.

## Key Metrics
- Mean DL deformable Dice: `{mean_dl_dice:.3f}`.
- Mean displacement: `{mean_disp:.2f} mm`; P95 displacement: `{p95_disp:.2f} mm`.
- Mean negative Jacobian ratio: `{neg_jac:.4f}`; folding warning: {folding_warning}.
- Fraction of cases where DL Dice exceeds affine: `{dl_gt_affine:.2%}`.
- Fraction of cases where DL Dice is within 0.03 of, or better than, traditional deformable registration: `{dl_near_trad:.2%}`.

## Anatomy Label Status
- selected_training_mode: `{selected_training_mode}`.
- segmentation_mode: `{segmentation_mode}`.
- fulltrain_permission: `{fulltrain_permission}`.
- active_losses: `{active_losses}`.
- disabled_losses: `{disabled_losses}`.
- reason_for_downgrade: {reason_for_downgrade}
- Empty vessel-candidate phases: `{vessel_failed}`.
- Missing nodule-source rows: `{nodule_missing}`.

## Interpretation Boundary
Unless `segmentation_mode=external_model_qc_pass`, current lobe, vessel, airway, and nodule labels are fallback or regional proxy candidates rather than validated clinical-grade open-source pseudo-labels. Regional proxies may support regional-aware engineering training, but they are not true lobe segmentations.

## Next Step
Compare registration-only and regional-aware training for lower negative Jacobian ratio and more stable displacement distributions while independently fixing TotalSegmentator/lungmask. Vessel and nodule candidates should first support 3D visualization, relation tables, and dynamic biological margin concept figures; they should not supervise loss before QC.
"""
    (out_dirs["reports"] / "overnight_report_en.md").write_text(en, encoding="utf-8")

    error_path = out_dirs["reports"] / "error_report.txt"
    error_path.write_text("No fatal error. Pipeline completed and reports were generated.\n", encoding="utf-8")


def read_optional_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")
