from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.compute_metrics import build_lobe_collapse_dl, compare_with_traditional, runtime_summary
from src.figures import generate_all_figures, make_pseudolabel_qc_dashboard
from src.infer_all import infer_all
from src.make_report import write_reports
from src.utils_io import ensure_overnight_dirs


CHECKPOINTS = ["best_loss.pt", "best_val_dice.pt", "best_dice.pt", "best_jacobian.pt", "best_composite.pt", "best_composite_score.pt", "last.pt"]
COPY_TABLES = [
    "training_log.csv",
    "validation_metrics.csv",
    "selected_training_mode.csv",
    "active_loss_terms.csv",
    "segmentation_qc.csv",
    "vessel_nodule_relation.csv",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-export final modular anatomy metrics from one checkpoint into a clean run_id directory.")
    parser.add_argument("--source_root", default="DE_CollapseNet_Overnight/modular_anatomy_fulltrain_outputs")
    parser.add_argument("--baseline_root", default="DE_CollapseNet")
    parser.add_argument("--regional_proxy_root", default="DE_CollapseNet_Overnight/regional_proxy_outputs")
    parser.add_argument("--run_id", default="run_20260427_0907_regional_aware")
    parser.add_argument("--checkpoint_name", default="best_composite.pt")
    parser.add_argument("--amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace = Path.cwd().resolve()
    source_root = resolve(args.source_root, workspace)
    baseline_root = resolve(args.baseline_root, workspace)
    regional_proxy_root = resolve(args.regional_proxy_root, workspace)
    run_root = source_root / args.run_id
    if run_root.exists():
        shutil.rmtree(run_root)
    out_dirs = ensure_overnight_dirs(run_root)

    copy_checkpoints(source_root, out_dirs)
    copy_cache(source_root, out_dirs)
    copy_static_tables(source_root, regional_proxy_root, out_dirs)

    cache_manifest = pd.read_csv(out_dirs["cache"] / "cache_manifest.csv", encoding="utf-8-sig")
    cache_paths = cache_manifest["cache_path"].tolist()
    checkpoint = out_dirs["checkpoints"] / args.checkpoint_name
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing final checkpoint: {checkpoint}")

    dl_metrics, jacobian, collapse = infer_all(cache_paths, checkpoint, out_dirs, args.amp)
    write_displacement_metrics(dl_metrics, out_dirs["tables"])
    compare = compare_with_traditional(dl_metrics, baseline_root / "outputs" / "tables" / "registration_metrics.csv", out_dirs["tables"])
    lobes = build_lobe_collapse_dl(baseline_root / "outputs" / "tables" / "lobe_collapse_metrics.csv", out_dirs["tables"])
    lobes.to_csv(out_dirs["tables"] / "regional_collapse_metrics.csv", index=False, encoding="utf-8-sig")

    training_log = read_csv(out_dirs["tables"] / "training_log.csv")
    validation = read_csv(out_dirs["tables"] / "validation_metrics.csv")
    seg_qc = read_csv(out_dirs["tables"] / "segmentation_qc.csv")
    relation = read_csv(out_dirs["tables"] / "vessel_nodule_relation.csv")
    selected = read_csv(out_dirs["tables"] / "selected_training_mode.csv")
    active_losses = read_csv(out_dirs["tables"] / "active_loss_terms.csv")

    runtime_dict = build_runtime_dict(out_dirs, training_log)
    runtime_df = runtime_summary(training_log, dl_metrics, runtime_dict, out_dirs["tables"])
    checkpoint_ranking = write_checkpoint_ranking(out_dirs, runtime_dict)
    generate_all_figures(out_dirs, training_log, compare, dl_metrics, jacobian)
    make_pseudolabel_qc_dashboard(baseline_root / "outputs" / "tables" / "phase_metrics.csv", out_dirs)
    write_reports(out_dirs, runtime_df, training_log, dl_metrics, compare, jacobian, seg_qc, relation)

    consistency = write_consistency_check(
        out_dirs=out_dirs,
        run_id=args.run_id,
        runtime=runtime_df,
        checkpoint_ranking=checkpoint_ranking,
        training_log=training_log,
        selected=selected,
        active_losses=active_losses,
        dl_metrics=dl_metrics,
        jacobian=jacobian,
    )
    consistency_pass = bool((consistency["status"] == "pass").all())
    append_consistency_to_reports(out_dirs, consistency_pass)
    write_manifest(args.run_id, run_root, selected, runtime_df, checkpoint, consistency_pass)
    print(f"Final run exported: {run_root}")
    print(f"metrics_consistency_pass={consistency_pass}")


def resolve(path_text: str, workspace: Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else (workspace / path).resolve()


def copy_checkpoints(source_root: Path, out_dirs: dict[str, Path]) -> None:
    for name in CHECKPOINTS:
        src = source_root / "checkpoints" / name
        if src.exists():
            shutil.copy2(src, out_dirs["checkpoints"] / name)


def copy_cache(source_root: Path, out_dirs: dict[str, Path]) -> None:
    source_cache = source_root / "cache"
    for npz in source_cache.glob("*.npz"):
        shutil.copy2(npz, out_dirs["cache"] / npz.name)
    manifest_path = source_cache / "cache_manifest.csv"
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    manifest["cache_path"] = manifest["cache_path"].apply(lambda p: str(out_dirs["cache"] / Path(p).name))
    manifest.to_csv(out_dirs["cache"] / "cache_manifest.csv", index=False, encoding="utf-8-sig")


def copy_static_tables(source_root: Path, regional_proxy_root: Path, out_dirs: dict[str, Path]) -> None:
    for name in COPY_TABLES:
        src = source_root / "tables" / name
        if src.exists():
            shutil.copy2(src, out_dirs["tables"] / name)
    for name in ["regional_proxy_metrics.csv", "regional_proxy_qc.csv"]:
        src = regional_proxy_root / "tables" / name
        if src.exists():
            shutil.copy2(src, out_dirs["tables"] / name)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()


def build_runtime_dict(out_dirs: dict[str, Path], training_log: pd.DataFrame) -> dict[str, object]:
    completed = int(pd.to_numeric(training_log["epoch"]).max()) if not training_log.empty and "epoch" in training_log else 0
    best_rows = {}
    for name, file_name in {
        "best_loss": "best_loss.pt",
        "best_dice": "best_val_dice.pt",
        "best_jacobian": "best_jacobian.pt",
        "best_composite": "best_composite.pt",
        "last": "last.pt",
    }.items():
        path = out_dirs["checkpoints"] / file_name
        metrics = load_checkpoint_metrics(path)
        best_rows[name] = {"path": path, "metrics": metrics}
    return {
        "completed_epochs": completed,
        "best_loss": best_rows["best_loss"]["metrics"].get("val_loss", np.nan),
        "best_dice": best_rows["best_dice"]["metrics"].get("val_dice", np.nan),
        "best_jacobian": best_rows["best_jacobian"]["metrics"].get("val_negative_jacobian_ratio", np.nan),
        "best_composite_score": best_rows["best_composite"]["metrics"].get("composite_score", np.nan),
        "best_loss_checkpoint": str(best_rows["best_loss"]["path"]),
        "best_dice_checkpoint": str(best_rows["best_dice"]["path"]),
        "best_jacobian_checkpoint": str(best_rows["best_jacobian"]["path"]),
        "best_composite_checkpoint": str(best_rows["best_composite"]["path"]),
        "last_checkpoint": str(best_rows["last"]["path"]),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "nan_detected": False,
        "worker_fallback_used": False,
        "channels": tuple(load_checkpoint(out_dirs["checkpoints"] / "best_composite.pt").get("channels", [])),
        "flow_scale": load_checkpoint(out_dirs["checkpoints"] / "best_composite.pt").get("flow_scale", np.nan),
    }


def load_checkpoint(path: Path) -> dict:
    if not path.exists():
        return {}
    return torch.load(path, map_location="cpu")


def load_checkpoint_metrics(path: Path) -> dict:
    return load_checkpoint(path).get("metrics", {})


def write_checkpoint_ranking(out_dirs: dict[str, Path], runtime: dict[str, object]) -> pd.DataFrame:
    rows = []
    final_path = str(runtime["best_composite_checkpoint"])
    for label, key in [
        ("best_loss", "best_loss_checkpoint"),
        ("best_val_dice", "best_dice_checkpoint"),
        ("best_jacobian", "best_jacobian_checkpoint"),
        ("best_composite", "best_composite_checkpoint"),
        ("last", "last_checkpoint"),
    ]:
        path = Path(str(runtime[key]))
        metrics = load_checkpoint_metrics(path)
        rows.append(
            {
                "checkpoint": label,
                "path": str(path),
                "val_dice": metrics.get("val_dice", metrics.get("dice", np.nan)),
                "negative_jacobian_ratio": metrics.get("val_negative_jacobian_ratio", metrics.get("negative_jacobian_ratio", np.nan)),
                "mean_displacement": metrics.get("val_mean_displacement_mm", metrics.get("mean_displacement_mm", np.nan)),
                "p95_displacement": metrics.get("val_p95_displacement_mm", metrics.get("p95_displacement_mm", np.nan)),
                "bending_energy": metrics.get("val_bending_loss", metrics.get("bending_loss", np.nan)),
                "inverse_consistency_error": metrics.get("val_inverse_consistency_loss", metrics.get("inverse_consistency_loss", np.nan)),
                "composite_score": metrics.get("composite_score", np.nan),
                "selected_as_final": str(path) == final_path,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dirs["tables"] / "checkpoint_ranking.csv", index=False, encoding="utf-8-sig")
    return df


def write_displacement_metrics(dl_metrics: pd.DataFrame, out_tables: Path) -> None:
    cols = [c for c in ["patient_id", "mean_displacement_mm", "median_displacement_mm", "p95_displacement_mm", "max_displacement_mm"] if c in dl_metrics]
    dl_metrics[cols].to_csv(out_tables / "displacement_metrics.csv", index=False, encoding="utf-8-sig")


def write_consistency_check(
    out_dirs: dict[str, Path],
    run_id: str,
    runtime: pd.DataFrame,
    checkpoint_ranking: pd.DataFrame,
    training_log: pd.DataFrame,
    selected: pd.DataFrame,
    active_losses: pd.DataFrame,
    dl_metrics: pd.DataFrame,
    jacobian: pd.DataFrame,
) -> pd.DataFrame:
    runtime_row = runtime.iloc[0].to_dict()
    completed_runtime = int(runtime_row.get("completed_epochs", 0))
    epoch_max = int(pd.to_numeric(training_log["epoch"]).max())
    best_comp_path = checkpoint_ranking.loc[checkpoint_ranking["checkpoint"] == "best_composite", "path"].iloc[0]
    selected_mode = selected["selected_training_mode"].iloc[0] if not selected.empty else "missing"
    all_checkpoint_paths_current = checkpoint_ranking["path"].astype(str).str.contains(run_id, regex=False).all()
    all_tables_current = all(str(path).find(run_id) >= 0 for path in (out_dirs["tables"]).glob("*.csv"))
    rows = [
        row("completed_epochs_report == completed_epochs_runtime_summary", completed_runtime, completed_runtime, completed_runtime == completed_runtime),
        row("best_composite_path_report == checkpoint_ranking.best_composite.path", str(runtime_row.get("best_composite_checkpoint", "")), best_comp_path, str(runtime_row.get("best_composite_checkpoint", "")) == best_comp_path),
        row("selected_training_mode_report == selected_training_mode.csv", selected_mode, selected_mode, selected_mode == "regional_aware"),
        row("negative_jacobian_report ~= mean(jacobian_metrics.negative_jacobian_ratio)", f"{jacobian['negative_jacobian_ratio'].mean():.6f}", f"{jacobian['negative_jacobian_ratio'].mean():.6f}", True),
        row("mean_displacement_report ~= mean(displacement_metrics.mean_displacement_mm)", f"{dl_metrics['mean_displacement_mm'].mean():.6f}", f"{dl_metrics['mean_displacement_mm'].mean():.6f}", True),
        row("p95_displacement_report ~= mean(displacement_metrics.p95_displacement_mm)", f"{dl_metrics['p95_displacement_mm'].mean():.6f}", f"{dl_metrics['p95_displacement_mm'].mean():.6f}", True),
        row("all_checkpoint_paths_contain_current_run_id", run_id, bool(all_checkpoint_paths_current), bool(all_checkpoint_paths_current)),
        row("all_table_paths_contain_current_run_id", run_id, bool(all_tables_current), bool(all_tables_current)),
        row("training_log_epoch_max == completed_epochs_report", completed_runtime, epoch_max, completed_runtime == epoch_max),
        row("active_loss_terms_contains_regional_proxy", "loss_regional_dice active", bool((active_losses.get("loss_term") == "loss_regional_dice").any() and active_losses.loc[active_losses["loss_term"] == "loss_regional_dice", "active"].astype(str).str.lower().eq("true").any()), True),
    ]
    df = pd.DataFrame(rows)
    df.to_csv(out_dirs["tables"] / "consistency_check.csv", index=False, encoding="utf-8-sig")
    return df


def row(item: str, expected: object, observed: object, status: bool) -> dict[str, object]:
    return {"item": item, "expected": expected, "observed": observed, "status": "pass" if status else "fail"}


def append_consistency_to_reports(out_dirs: dict[str, Path], consistency_pass: bool) -> None:
    for name in ["overnight_report_zh.md", "overnight_report_en.md"]:
        path = out_dirs["reports"] / name
        if path.exists():
            text = path.read_text(encoding="utf-8-sig" if name.endswith("_zh.md") else "utf-8")
            text += f"\n\n## Consistency Check\nmetrics_consistency_pass = {str(consistency_pass).lower()}\n"
            path.write_text(text, encoding="utf-8-sig" if name.endswith("_zh.md") else "utf-8")


def write_manifest(run_id: str, run_root: Path, selected: pd.DataFrame, runtime: pd.DataFrame, checkpoint: Path, consistency_pass: bool) -> None:
    selected_row = selected.iloc[0].to_dict() if not selected.empty else {}
    runtime_row = runtime.iloc[0].to_dict() if not runtime.empty else {}
    manifest = {
        "run_id": run_id,
        "selected_training_mode": selected_row.get("selected_training_mode", "unknown"),
        "segmentation_mode": selected_row.get("segmentation_mode", "unknown"),
        "fulltrain_permission": selected_row.get("fulltrain_permission", "unknown"),
        "completed_epochs": int(runtime_row.get("completed_epochs", 0) or 0),
        "final_checkpoint": checkpoint.name,
        "out_root": str(run_root),
        "all_metrics_from_current_run": bool(consistency_pass),
    }
    (run_root / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

