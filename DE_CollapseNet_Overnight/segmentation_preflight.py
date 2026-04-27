from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.figures import make_pseudolabel_qc_dashboard
from src.run_auto_segmentation import run_pseudo_segmentation
from src.utils_io import ensure_overnight_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="External segmentation preflight. No training is run.")
    parser.add_argument("--baseline_root", default="DE_CollapseNet")
    parser.add_argument("--out_root", default="DE_CollapseNet_Overnight/segmentation_preflight_outputs")
    parser.add_argument("--level", choices=["level1", "level2", "level3"], default="level1")
    parser.add_argument("--patients", nargs="*", default=[])
    parser.add_argument("--run_lungmask", action="store_true")
    parser.add_argument("--run_totalseg_lobes", action="store_true")
    parser.add_argument("--run_totalseg_vessels", action="store_true")
    parser.add_argument("--manual_nodule_csv", default="")
    parser.add_argument("--seg_device", default="gpu")
    parser.add_argument("--seg_timeout_sec", type=int, default=900)
    parser.add_argument("--export_3d_anatomy", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace = Path.cwd().resolve()
    baseline = (workspace / args.baseline_root).resolve()
    phase_metrics = baseline / "outputs" / "tables" / "phase_metrics.csv"
    out_root = (workspace / args.out_root).resolve() if not Path(args.out_root).is_absolute() else Path(args.out_root)
    out_dirs = ensure_overnight_dirs(out_root)
    phase = pd.read_csv(phase_metrics, encoding="utf-8-sig")
    selected = select_cases(phase, args.level, args.patients)
    selected_path = out_dirs["tables"] / f"phase_metrics_{args.level}.csv"
    selected.to_csv(selected_path, index=False, encoding="utf-8-sig")
    manual_csv = Path(args.manual_nodule_csv) if args.manual_nodule_csv else None
    seg, rel = run_pseudo_segmentation(
        selected_path,
        out_dirs,
        manual_csv,
        export_meshes=args.export_3d_anatomy,
        run_lungmask=args.run_lungmask,
        run_totalseg_lobes=args.run_totalseg_lobes,
        run_totalseg_vessels=args.run_totalseg_vessels,
        run_monai_nodule=False,
        segmentation_device=args.seg_device,
        segmentation_timeout_sec=args.seg_timeout_sec,
    )
    make_pseudolabel_qc_dashboard(selected_path, out_dirs, max_cases=min(3, selected["patient_id"].nunique()))
    report = out_dirs["reports"] / "segmentation_preflight_report.md"
    report.write_text(
        "# Segmentation Preflight Report\n\n"
        f"- level: {args.level}\n"
        f"- patients: {', '.join(sorted(selected['patient_id'].astype(str).unique()))}\n"
        f"- phases: {len(selected)}\n"
        f"- segmentation_mode: {', '.join(sorted(seg['segmentation_mode'].dropna().astype(str).unique())) if not seg.empty else 'NA'}\n"
        f"- fulltrain_permission: {', '.join(sorted(seg['fulltrain_permission'].dropna().astype(str).unique())) if not seg.empty else 'NA'}\n"
        f"- lobe sources: {', '.join(sorted(seg['lobe_source'].dropna().astype(str).unique())) if not seg.empty else 'NA'}\n"
        f"- vessel sources: {', '.join(sorted(seg['vessel_source'].dropna().astype(str).unique())) if not seg.empty else 'NA'}\n"
        f"- nodule sources: {', '.join(sorted(rel['nodule_source'].dropna().astype(str).unique())) if not rel.empty else 'NA'}\n\n"
        "Level 1 requires P001 inspiration and expiration to finish without timeout or permission errors.\n"
        "Level 2 requires P001/P002/P003 inspiration and expiration to finish.\n"
        "Level 3 requires all 14 patients and 28 phases to finish.\n",
        encoding="utf-8-sig",
    )
    print(f"Segmentation preflight complete: {out_root}")


def select_cases(phase: pd.DataFrame, level: str, patients: list[str]) -> pd.DataFrame:
    if patients:
        keep = set(patients)
    elif level == "level1":
        keep = {"P001"}
    elif level == "level2":
        keep = {"P001", "P002", "P003"}
    else:
        return phase
    return phase[phase["patient_id"].astype(str).isin(keep)].copy()


if __name__ == "__main__":
    main()
