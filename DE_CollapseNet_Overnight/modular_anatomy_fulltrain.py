from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import main
from src.regional_proxy import build_regional_proxies
from src.utils_io import ensure_overnight_dirs


def add_default(flag: str, values: list[str]) -> None:
    if flag not in sys.argv:
        sys.argv.extend([flag, *values])


def parse_gate_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--qc_table", default="DE_CollapseNet_Overnight/fulltrain_qc_outputs/tables/segmentation_qc.csv")
    parser.add_argument("--baseline_root", default="DE_CollapseNet")
    parser.add_argument("--regional_proxy_root", default="DE_CollapseNet_Overnight/regional_proxy_outputs")
    args, _ = parser.parse_known_args(argv)
    return args


def read_qc(qc_table: Path) -> pd.DataFrame:
    if not qc_table.exists():
        return pd.DataFrame()
    return pd.read_csv(qc_table, encoding="utf-8-sig")


def regional_proxy_ok(regional_root: Path, baseline_root: Path) -> bool:
    qc_path = regional_root / "tables" / "regional_proxy_qc.csv"
    metrics_path = regional_root / "tables" / "regional_proxy_metrics.csv"
    if not qc_path.exists() or not metrics_path.exists():
        phase_metrics = baseline_root / "outputs" / "tables" / "phase_metrics.csv"
        out_dirs = ensure_overnight_dirs(regional_root)
        build_regional_proxies(phase_metrics, out_dirs)
    if not qc_path.exists() or not metrics_path.exists():
        return False
    qc = pd.read_csv(qc_path, encoding="utf-8-sig")
    if qc.empty:
        return False
    nonempty_fraction = float((qc.get("regional_proxy_voxels", pd.Series([0] * len(qc))) > 0).mean())
    pass_review_fraction = float(qc.get("qc_status", pd.Series(["fail"] * len(qc))).astype(str).isin({"pass", "review"}).mean())
    return nonempty_fraction >= 0.80 and pass_review_fraction >= 0.80


def choose_mode(qc: pd.DataFrame, has_regional_proxy: bool) -> tuple[str, str, str, str]:
    modes = set(qc.get("segmentation_mode", pd.Series(dtype=str)).dropna().astype(str)) if not qc.empty else set()
    permissions = set(qc.get("fulltrain_permission", pd.Series(dtype=str)).dropna().astype(str)) if not qc.empty else set()
    source_blob = ""
    if not qc.empty:
        source_cols = [col for col in ["lobe_source", "vessel_source", "airway_source", "lobe_status", "vessel_status"] if col in qc]
        source_blob = " ".join(qc[source_cols].fillna("").astype(str).to_numpy().ravel().tolist())
    external_failed = bool({"external_model_attempted_failed", "regional_proxy_external_model_failed"} & modes) or "failed" in source_blob

    if "full_anatomy_aware_allowed" in permissions or "external_model_qc_pass" in modes:
        return "full_anatomy_aware", "external_model_qc_pass", "full_anatomy_aware_allowed", "all external anatomy labels passed QC."
    if "lobe_aware_vessel_visual_allowed" in permissions or "external_lobe_vessel_partial" in modes:
        return "lobe_aware_vessel_visual", "external_lobe_vessel_partial", "lobe_aware_vessel_visual_allowed", "lobe labels passed QC; vessel candidates are visual/relation only."
    if "lobe_aware_allowed" in permissions or "external_lobe_qc_pass" in modes:
        return "lobe_aware", "external_lobe_qc_pass", "lobe_aware_allowed", "lobe labels passed QC; vessel and nodule supervision disabled."
    if has_regional_proxy:
        seg_mode = "regional_proxy_external_model_failed" if external_failed else "regional_proxy"
        permission = "regional_aware_allowed_lobe_model_failed" if external_failed else "regional_aware_allowed"
        reason = "external lung/lobe/vessel models did not pass QC; regional proxy was used as coarse anatomical constraint."
        return "regional_aware", seg_mode, permission, reason
    return "registration_only", "fallback_only", "registration_only_allowed", "validated external anatomy labels and regional proxy were unavailable; only whole-lung weak labels were used."


if __name__ == "__main__":
    gate = parse_gate_args(sys.argv[1:])
    workspace = Path.cwd().resolve()
    baseline_root = Path(gate.baseline_root)
    regional_root = Path(gate.regional_proxy_root)
    qc_table = Path(gate.qc_table)
    if not baseline_root.is_absolute():
        baseline_root = (workspace / baseline_root).resolve()
    if not regional_root.is_absolute():
        regional_root = (workspace / regional_root).resolve()
    if not qc_table.is_absolute():
        qc_table = (workspace / qc_table).resolve()

    qc = read_qc(qc_table)
    has_regional = regional_proxy_ok(regional_root, baseline_root)
    selected_mode, seg_mode, permission, reason = choose_mode(qc, has_regional)

    add_default("--out_root", ["DE_CollapseNet_Overnight/modular_anatomy_fulltrain_outputs"])
    add_default("--max_hours", ["0"])
    add_default("--min_hours", ["8"])
    add_default("--epochs", ["3000"])
    add_default("--model", ["decollapsenet_mid"])
    add_default("--diffeomorphic", [])
    add_default("--cache_npz", [])
    add_default("--channels", ["32", "64", "128", "256"])
    add_default("--image_size", ["160", "160", "160"])
    add_default("--batch_size", ["1"])
    add_default("--grad_accum", ["2"])
    add_default("--loss_ncc", ["1.0"])
    add_default("--loss_lung_dice", ["0.5"])
    add_default("--loss_smooth", ["0.10"])
    add_default("--loss_bending", ["0.05"])
    add_default("--loss_jacobian", ["0.05"])
    add_default("--loss_inverse", ["0.05"])
    add_default("--save_every", ["25"])
    add_default("--eval_every", ["25"])
    add_default("--export_figures_every", ["100"])
    add_default("--save_best_composite", [])
    add_default("--stop_if_nan", [])
    add_default("--selected_training_mode", [selected_mode])
    add_default("--segmentation_mode", [seg_mode])
    add_default("--fulltrain_permission", [permission])
    add_default("--reason_for_downgrade", [reason])

    if selected_mode == "regional_aware":
        add_default("--use_regional_proxy", [])
        add_default("--regional_proxy_root", [str(regional_root)])
        add_default("--loss_regional_dice", ["0.2"])
        add_default("--loss_lobe_dice", ["0.0"])
    elif selected_mode in {"lobe_aware", "lobe_aware_vessel_visual", "full_anatomy_aware"}:
        add_default("--loss_lobe_dice", ["0.2"])
    else:
        add_default("--loss_lobe_dice", ["0.0"])

    print(
        "Modular QC gate selected "
        f"selected_training_mode={selected_mode}, segmentation_mode={seg_mode}, "
        f"fulltrain_permission={permission}"
    )
    main()
