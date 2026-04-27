from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.anatomy_label_bank import build_anatomy_label_bank
from src.loss_router import summarize_label_bank, write_router_active_losses
from src.utils_io import ensure_overnight_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build DE-CollapseNet heterogeneous anatomy label bank.")
    parser.add_argument("--baseline_root", default="DE_CollapseNet")
    parser.add_argument("--regional_proxy_root", default="DE_CollapseNet_Overnight/regional_proxy_outputs")
    parser.add_argument("--modular_run_root", default="DE_CollapseNet_Overnight/modular_anatomy_fulltrain_outputs/run_20260427_0907_regional_aware")
    parser.add_argument("--out_root", default="DE_CollapseNet_Overnight/full_anatomy_label_bank")
    parser.add_argument("--confidence_threshold", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace = Path.cwd().resolve()
    baseline = resolve(args.baseline_root, workspace)
    regional = resolve(args.regional_proxy_root, workspace)
    modular = resolve(args.modular_run_root, workspace)
    out_root = resolve(args.out_root, workspace)
    out_dirs = ensure_overnight_dirs(out_root)
    bank = build_anatomy_label_bank(
        baseline / "outputs" / "tables" / "phase_metrics.csv",
        regional,
        out_root / "anatomy_label_bank.csv",
        segmentation_qc_path=modular / "tables" / "segmentation_qc.csv",
        vessel_relation_path=modular / "tables" / "vessel_nodule_relation.csv",
    )
    weights = summarize_label_bank(bank, out_dirs["tables"], confidence_threshold=args.confidence_threshold)
    write_router_active_losses(weights, out_dirs["tables"])
    print(f"Anatomy label bank written: {out_root / 'anatomy_label_bank.csv'}")


def resolve(path_text: str, workspace: Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else (workspace / path).resolve()


if __name__ == "__main__":
    main()

