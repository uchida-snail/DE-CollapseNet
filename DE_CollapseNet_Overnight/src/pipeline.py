from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .cache import build_cache
from .compute_metrics import build_lobe_collapse_dl, compare_with_traditional, runtime_summary
from .figures import generate_all_figures, make_pseudolabel_qc_dashboard
from .infer_all import infer_all
from .make_report import write_reports
from .regional_proxy import build_regional_proxies
from .run_auto_segmentation import run_pseudo_segmentation
from .train_overnight import smoke_test, train_model
from .utils_io import append_error, ensure_overnight_dirs, now, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="8-hour overnight DE-CollapseNet-Lite training baseline.")
    parser.add_argument("--data_root", default="DE_CollapseNet/data")
    parser.add_argument("--baseline_root", default="DE_CollapseNet")
    parser.add_argument("--out_root", default="DE_CollapseNet_Overnight/overnight_outputs")
    parser.add_argument("--standard_series", default="Bl57_1.0_DET_AB_lung")
    parser.add_argument("--model", default="voxelmorph_lite")
    parser.add_argument("--diffeomorphic", action="store_true")
    parser.add_argument("--direction", default="insp_to_exp", choices=["insp_to_exp", "exp_to_insp", "bidirectional"])
    parser.add_argument("--image_size", nargs=3, type=int, default=[128, 128, 128])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--max_hours", type=float, default=8.0)
    parser.add_argument("--min_hours", type=float, default=0.0)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--cache_npz", action="store_true")
    parser.add_argument("--use_regional_proxy", action="store_true")
    parser.add_argument("--regional_proxy_dir", default="")
    parser.add_argument("--regional_proxy_root", default="")
    parser.add_argument("--qc_table", default="")
    parser.add_argument("--label_bank", default="")
    parser.add_argument("--modular_run_root", default="")
    parser.add_argument("--use_loss_router", action="store_true")
    parser.add_argument("--confidence_weighting", action="store_true")
    parser.add_argument("--partial_label_training", action="store_true")
    parser.add_argument("--curriculum", default="")
    parser.add_argument("--confidence_threshold", type=float, default=0.25)
    parser.add_argument("--selected_training_mode", default="")
    parser.add_argument("--segmentation_mode", default="")
    parser.add_argument("--fulltrain_permission", default="")
    parser.add_argument("--reason_for_downgrade", default="")
    parser.add_argument("--run_lung_lobe_seg", action="store_true")
    parser.add_argument("--run_lungmask", action="store_true")
    parser.add_argument("--run_totalseg_lobes", action="store_true")
    parser.add_argument("--run_lung_vessel_seg", action="store_true")
    parser.add_argument("--run_totalseg_vessels", action="store_true")
    parser.add_argument("--run_nodule_candidate", action="store_true")
    parser.add_argument("--run_monai_nodule", action="store_true")
    parser.add_argument("--use_manual_nodule_fallback", action="store_true")
    parser.add_argument("--manual_nodule_csv", default="")
    parser.add_argument("--seg_device", default="gpu")
    parser.add_argument("--seg_timeout_sec", type=int, default=3600)
    parser.add_argument("--export_3d_anatomy", action="store_true")
    parser.add_argument("--channels", nargs=4, type=int, default=[16, 32, 64, 128])
    parser.add_argument("--flow_scale", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--loss_ncc", type=float, default=1.0)
    parser.add_argument("--loss_lung_dice", type=float, default=0.5)
    parser.add_argument("--loss_lobe_dice", type=float, default=0.0)
    parser.add_argument("--loss_regional_dice", type=float, default=None)
    parser.add_argument("--loss_smooth", type=float, default=0.10)
    parser.add_argument("--loss_bending", type=float, default=0.05)
    parser.add_argument("--loss_jacobian", type=float, default=0.05)
    parser.add_argument("--loss_inverse", type=float, default=0.0)
    parser.add_argument("--resume", default="")
    parser.add_argument("--stop_if_nan", action="store_true")
    parser.add_argument("--save_best_composite", action="store_true")
    parser.add_argument("--export_figures_every", type=int, default=0)
    parser.add_argument("--patience", type=int, default=300)
    parser.add_argument("--minimum_delta", type=float, default=0.001)
    parser.add_argument("--target_mean_displacement", type=float, default=7.53)
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--eval_every", type=int, default=20)
    parser.add_argument("--export_figures", action="store_true")
    parser.add_argument("--export_report", action="store_true")
    parser.add_argument("--qc_only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = now()
    workspace = Path.cwd().resolve()
    out_root = (workspace / args.out_root).resolve() if not Path(args.out_root).is_absolute() else Path(args.out_root)
    out_dirs = ensure_overnight_dirs(out_root)
    error_report = out_dirs["reports"] / "error_report.txt"
    if error_report.exists():
        error_report.unlink()
    baseline = (workspace / args.baseline_root).resolve()
    phase_metrics = baseline / "outputs" / "tables" / "phase_metrics.csv"
    traditional_metrics = baseline / "outputs" / "tables" / "registration_metrics.csv"
    lobe_baseline = baseline / "outputs" / "tables" / "lobe_collapse_metrics.csv"
    try:
        if not phase_metrics.exists():
            raise FileNotFoundError(f"Missing phase metrics: {phase_metrics}")
        regional_proxy_dir = None
        if args.use_regional_proxy:
            regional_hint = args.regional_proxy_dir or args.regional_proxy_root
            if regional_hint:
                regional_proxy_dir = resolve_regional_proxy_dir(Path(regional_hint), workspace)
                if not regional_proxy_dir.exists():
                    root = regional_proxy_dir.parent.parent if regional_proxy_dir.name == "lung_lobes" else regional_proxy_dir
                    build_regional_proxies(phase_metrics, ensure_overnight_dirs(root))
                    regional_proxy_dir = resolve_regional_proxy_dir(root, workspace)
            else:
                build_regional_proxies(phase_metrics, out_dirs)
                regional_proxy_dir = out_dirs["masks_lung_lobes"]
        cache_manifest_path = out_dirs["cache"] / "cache_manifest.csv"
        if args.cache_npz or args.use_regional_proxy or not cache_manifest_path.exists():
            manifest = build_cache(phase_metrics, out_dirs["cache"], tuple(args.image_size), regional_proxy_dir=regional_proxy_dir)
        else:
            manifest = pd.read_csv(cache_manifest_path, encoding="utf-8-sig")
        cache_paths = manifest["cache_path"].tolist()
        if not cache_paths:
            raise RuntimeError("No cache files were created.")

        manual_csv = Path(args.manual_nodule_csv) if args.manual_nodule_csv else None
        seg_qc, relation = run_pseudo_segmentation(
            phase_metrics,
            out_dirs,
            manual_csv,
            export_meshes=args.export_3d_anatomy,
            run_lungmask=args.run_lungmask or args.run_lung_lobe_seg,
            run_totalseg_lobes=args.run_totalseg_lobes or args.run_lung_lobe_seg,
            run_totalseg_vessels=args.run_totalseg_vessels or args.run_lung_vessel_seg,
            run_monai_nodule=args.run_monai_nodule or args.run_nodule_candidate,
            use_regional_proxy=args.use_regional_proxy,
            segmentation_device=args.seg_device,
            segmentation_timeout_sec=args.seg_timeout_sec,
        )
        make_pseudolabel_qc_dashboard(phase_metrics, out_dirs)
        selected_training_mode = args.selected_training_mode or infer_selected_training_mode(seg_qc, args.use_regional_proxy)
        segmentation_mode = args.segmentation_mode or unique_or_unknown(seg_qc, "segmentation_mode")
        fulltrain_permission = args.fulltrain_permission or unique_or_unknown(seg_qc, "fulltrain_permission")
        reason_for_downgrade = args.reason_for_downgrade or default_downgrade_reason(selected_training_mode, segmentation_mode)
        if args.segmentation_mode:
            seg_qc["segmentation_mode"] = args.segmentation_mode
        if args.fulltrain_permission:
            seg_qc["fulltrain_permission"] = args.fulltrain_permission
        seg_qc.to_csv(out_dirs["tables"] / "segmentation_qc.csv", index=False, encoding="utf-8-sig")
        write_selected_training_mode(out_dirs, selected_training_mode, segmentation_mode, fulltrain_permission, reason_for_downgrade)
        if args.qc_only:
            qc_report = out_dirs["reports"] / "pseudo_label_qc_report.md"
            qc_report.write_text(
                "# Pseudo-label QC Report\n\n"
                f"- segmentation_qc rows: {len(seg_qc)}\n"
                f"- vessel_nodule_relation rows: {len(relation)}\n"
                f"- lobe sources: {', '.join(sorted(seg_qc['lobe_source'].dropna().astype(str).unique())) if not seg_qc.empty else 'NA'}\n"
                f"- vessel sources: {', '.join(sorted(seg_qc['vessel_source'].dropna().astype(str).unique())) if not seg_qc.empty else 'NA'}\n"
                f"- nodule sources: {', '.join(sorted(relation['nodule_source'].dropna().astype(str).unique())) if not relation.empty else 'NA'}\n\n"
                f"- segmentation_mode: {', '.join(sorted(seg_qc['segmentation_mode'].dropna().astype(str).unique())) if not seg_qc.empty and 'segmentation_mode' in seg_qc else 'NA'}\n"
                f"- fulltrain_permission: {', '.join(sorted(seg_qc['fulltrain_permission'].dropna().astype(str).unique())) if not seg_qc.empty and 'fulltrain_permission' in seg_qc else 'NA'}\n\n"
                "Candidate masks are weak anatomical priors and require visual QC before full training.\n",
                encoding="utf-8-sig",
            )
            append_error(error_report, "Pseudo-label QC completed successfully.")
            print(f"Pseudo-label QC complete: {out_root}")
            return

        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        smoke = smoke_test(
            cache_paths,
            tuple(args.image_size),
            device,
            args.amp,
            channels=tuple(args.channels),
            flow_scale=args.flow_scale,
            model_name=args.model,
            diffeomorphic=args.diffeomorphic,
        )
        write_json(smoke, out_dirs["logs"] / "smoke_test.json")

        loss_weights = {
            "image": args.loss_ncc,
            "lung_dice": args.loss_lung_dice,
            "lobe_dice": args.loss_regional_dice if args.use_regional_proxy and args.loss_regional_dice is not None else args.loss_lobe_dice,
            "smooth": args.loss_smooth,
            "bending": args.loss_bending,
            "jacobian": args.loss_jacobian,
            "inverse": args.loss_inverse,
        }
        write_active_loss_terms(out_dirs, loss_weights, use_regional_proxy=args.use_regional_proxy, selected_training_mode=selected_training_mode)
        resume = Path(args.resume) if args.resume else None
        checkpoint, training_log, validation, runtime = train_model(
            cache_paths=cache_paths,
            out_dirs=out_dirs,
            image_size=tuple(args.image_size),
            epochs=args.epochs,
            max_hours=args.max_hours,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            use_amp=args.amp,
            save_every=args.save_every,
            eval_every=args.eval_every,
            start_time=start,
            channels=tuple(args.channels),
            flow_scale=args.flow_scale,
            model_name=args.model,
            diffeomorphic=args.diffeomorphic,
            loss_weights=loss_weights,
            learning_rate=args.lr,
            grad_accum=args.grad_accum,
            resume=resume,
            patience=args.patience,
            minimum_delta=args.minimum_delta,
            target_mean_displacement=args.target_mean_displacement,
            export_figures_every=args.export_figures_every,
            min_hours=args.min_hours,
        )
        dl_metrics, jacobian, collapse = infer_all(cache_paths, checkpoint, out_dirs, args.amp)
        write_displacement_metrics(dl_metrics, out_dirs["tables"])
        compare = compare_with_traditional(dl_metrics, traditional_metrics, out_dirs["tables"])
        lobes = build_lobe_collapse_dl(lobe_baseline, out_dirs["tables"])
        write_regional_collapse_metrics(lobes, out_dirs["tables"])
        runtime_df = runtime_summary(training_log, dl_metrics, runtime, out_dirs["tables"])
        write_checkpoint_ranking(runtime, out_dirs["tables"])

        generate_all_figures(out_dirs, training_log, compare, dl_metrics, jacobian)
        write_reports(out_dirs, runtime_df, training_log, dl_metrics, compare, jacobian, seg_qc, relation)
        append_error(error_report, "Pipeline completed successfully.")
        print(f"Overnight DE-CollapseNet complete: {out_root}")
    except Exception as exc:
        append_error(error_report, "Fatal overnight pipeline failure", exc)
        print(f"FAILED. See {error_report}", file=sys.stderr)
        raise


def resolve_regional_proxy_dir(path: Path, workspace: Path) -> Path:
    path = path if path.is_absolute() else (workspace / path).resolve()
    if (path / "masks" / "lung_lobes").exists() or path.name not in {"lung_lobes", "masks_lung_lobes"}:
        candidate = path / "masks" / "lung_lobes"
        if candidate.exists() or (path / "tables").exists() or not path.suffix:
            return candidate
    return path


def unique_or_unknown(df: pd.DataFrame, col: str) -> str:
    if df.empty or col not in df:
        return "unknown"
    vals = sorted(df[col].dropna().astype(str).unique())
    return ",".join(vals) if vals else "unknown"


def infer_selected_training_mode(seg_qc: pd.DataFrame, use_regional_proxy: bool) -> str:
    permissions = set()
    modes = set()
    if not seg_qc.empty:
        permissions = set(seg_qc.get("fulltrain_permission", pd.Series(dtype=str)).dropna().astype(str))
        modes = set(seg_qc.get("segmentation_mode", pd.Series(dtype=str)).dropna().astype(str))
    if "full_anatomy_aware_allowed" in permissions:
        return "full_anatomy_aware"
    if "lobe_aware_vessel_visual_allowed" in permissions:
        return "lobe_aware_vessel_visual"
    if "lobe_aware_allowed" in permissions:
        return "lobe_aware"
    if use_regional_proxy or "regional_proxy" in modes or "regional_proxy_external_model_failed" in modes:
        return "regional_aware"
    return "registration_only"


def default_downgrade_reason(selected_mode: str, segmentation_mode: str) -> str:
    if selected_mode == "regional_aware":
        return "external lung/lobe/vessel models did not pass QC; regional proxy was used as coarse anatomical constraint."
    if selected_mode == "registration_only":
        return "validated external anatomy labels and regional proxy were unavailable; only whole-lung weak labels were used."
    if selected_mode == "lobe_aware_vessel_visual":
        return "lobe masks passed QC but vessel candidates are restricted to visualization/relation analysis."
    return "QC gate selected the highest available anatomy-aware mode."


def write_selected_training_mode(out_dirs: dict[str, Path], selected_mode: str, segmentation_mode: str, permission: str, reason: str) -> None:
    pd.DataFrame(
        [
            {
                "selected_training_mode": selected_mode,
                "segmentation_mode": segmentation_mode,
                "fulltrain_permission": permission,
                "reason_for_downgrade": reason,
            }
        ]
    ).to_csv(out_dirs["tables"] / "selected_training_mode.csv", index=False, encoding="utf-8-sig")


def write_active_loss_terms(out_dirs: dict[str, Path], weights: dict[str, float], use_regional_proxy: bool, selected_training_mode: str) -> None:
    rows = [
        {"loss_term": "loss_ncc", "weight": weights["image"], "active": weights["image"] > 0, "role": "image similarity"},
        {"loss_term": "loss_lung_dice", "weight": weights["lung_dice"], "active": weights["lung_dice"] > 0, "role": "whole-lung weak-mask overlap"},
        {
            "loss_term": "loss_regional_dice",
            "weight": weights["lobe_dice"] if use_regional_proxy else 0.0,
            "active": bool(use_regional_proxy and weights["lobe_dice"] > 0),
            "role": "regional proxy Dice; not validated lobe supervision",
        },
        {
            "loss_term": "loss_lobe_dice",
            "weight": 0.0 if use_regional_proxy else weights["lobe_dice"],
            "active": bool((not use_regional_proxy) and weights["lobe_dice"] > 0),
            "role": "true lobe Dice only when lobe QC passes",
        },
        {"loss_term": "loss_vessel", "weight": 0.0, "active": False, "role": "disabled until vessel QC passes"},
        {"loss_term": "loss_nodule", "weight": 0.0, "active": False, "role": "disabled; manual/sphere nodules are relation-only"},
        {"loss_term": "loss_smooth", "weight": weights["smooth"], "active": weights["smooth"] > 0, "role": "flow smoothness"},
        {"loss_term": "loss_bending", "weight": weights["bending"], "active": weights["bending"] > 0, "role": "second-order deformation regularity"},
        {"loss_term": "loss_jacobian", "weight": weights["jacobian"], "active": weights["jacobian"] > 0, "role": "folding penalty"},
        {"loss_term": "loss_inverse", "weight": weights["inverse"], "active": weights["inverse"] > 0, "role": "inverse/cycle consistency placeholder"},
    ]
    df = pd.DataFrame(rows)
    df["selected_training_mode"] = selected_training_mode
    df.to_csv(out_dirs["tables"] / "active_loss_terms.csv", index=False, encoding="utf-8-sig")


def write_checkpoint_ranking(runtime: dict[str, object], out_tables: Path) -> None:
    import torch

    candidates = [
        ("best_loss", runtime.get("best_loss_checkpoint", "")),
        ("best_val_dice", runtime.get("best_dice_checkpoint", "")),
        ("best_jacobian", runtime.get("best_jacobian_checkpoint", "")),
        ("best_composite", runtime.get("best_composite_checkpoint", "")),
        ("last", runtime.get("last_checkpoint", "")),
    ]
    rows = []
    selected = str(runtime.get("best_composite_checkpoint", ""))
    for name, raw_path in candidates:
        path = Path(str(raw_path))
        row = {
            "checkpoint": name,
            "path": str(path),
            "val_dice": pd.NA,
            "negative_jacobian_ratio": pd.NA,
            "mean_displacement": pd.NA,
            "p95_displacement": pd.NA,
            "bending_energy": pd.NA,
            "inverse_consistency_error": pd.NA,
            "composite_score": pd.NA,
            "selected_as_final": str(path) == selected,
        }
        if path.exists():
            ckpt = torch.load(path, map_location="cpu")
            metrics = ckpt.get("metrics", {})
            row.update(
                {
                    "val_dice": metrics.get("val_dice", metrics.get("dice", pd.NA)),
                    "negative_jacobian_ratio": metrics.get("val_negative_jacobian_ratio", metrics.get("negative_jacobian_ratio", pd.NA)),
                    "mean_displacement": metrics.get("val_mean_displacement_mm", metrics.get("mean_displacement_mm", pd.NA)),
                    "p95_displacement": metrics.get("val_p95_displacement_mm", metrics.get("p95_displacement_mm", pd.NA)),
                    "bending_energy": metrics.get("val_bending_loss", metrics.get("bending_loss", pd.NA)),
                    "inverse_consistency_error": metrics.get("val_inverse_consistency_loss", metrics.get("inverse_consistency_loss", pd.NA)),
                    "composite_score": metrics.get("composite_score", pd.NA),
                }
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_tables / "checkpoint_ranking.csv", index=False, encoding="utf-8-sig")


def write_displacement_metrics(dl_metrics: pd.DataFrame, out_tables: Path) -> None:
    cols = [c for c in ["patient_id", "mean_displacement_mm", "median_displacement_mm", "p95_displacement_mm", "max_displacement_mm"] if c in dl_metrics]
    if cols:
        dl_metrics[cols].to_csv(out_tables / "displacement_metrics.csv", index=False, encoding="utf-8-sig")


def write_regional_collapse_metrics(lobes: pd.DataFrame, out_tables: Path) -> None:
    if not lobes.empty:
        lobes.to_csv(out_tables / "regional_collapse_metrics.csv", index=False, encoding="utf-8-sig")
