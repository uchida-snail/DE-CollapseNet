from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.anatomy_label_bank import build_anatomy_label_bank
from src.loss_router import summarize_label_bank
from src.pipeline import main
from src.utils_io import ensure_overnight_dirs


def value_after(flag: str, argv: list[str]) -> str | None:
    if flag not in argv:
        return None
    idx = argv.index(flag)
    if idx + 1 >= len(argv):
        return None
    return argv[idx + 1]


def resolve(path_text: str, workspace: Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else (workspace / path).resolve()


def add_default(flag: str, values: list[str]) -> None:
    if flag not in sys.argv:
        sys.argv.extend([flag, *values])


def parse_router_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--baseline_root", default="DE_CollapseNet")
    parser.add_argument("--regional_proxy_root", default="DE_CollapseNet_Overnight/regional_proxy_outputs")
    parser.add_argument("--label_bank", default="DE_CollapseNet_Overnight/full_anatomy_label_bank/anatomy_label_bank.csv")
    parser.add_argument("--modular_run_root", default="DE_CollapseNet_Overnight/modular_anatomy_fulltrain_outputs/run_20260427_0907_regional_aware")
    parser.add_argument("--confidence_threshold", type=float, default=0.25)
    parser.add_argument("--use_loss_router", action="store_true")
    parser.add_argument("--confidence_weighting", action="store_true")
    parser.add_argument("--partial_label_training", action="store_true")
    parser.add_argument("--curriculum", default="lung,regional,anatomy_input,vessel_weak,nodule_relation")
    args, _ = parser.parse_known_args(argv)
    return args


if __name__ == "__main__":
    router_args = parse_router_args(sys.argv[1:])
    workspace = Path.cwd().resolve()
    baseline = resolve(router_args.baseline_root, workspace)
    regional = resolve(router_args.regional_proxy_root, workspace)
    modular = resolve(router_args.modular_run_root, workspace)
    label_bank_path = resolve(router_args.label_bank, workspace)
    out_root_arg = value_after("--out_root", sys.argv) or "DE_CollapseNet_Overnight/full_anatomy_aware_v0_outputs"
    out_root = resolve(out_root_arg, workspace)
    out_dirs = ensure_overnight_dirs(out_root)

    if not label_bank_path.exists():
        bank = build_anatomy_label_bank(
            baseline / "outputs" / "tables" / "phase_metrics.csv",
            regional,
            label_bank_path,
            segmentation_qc_path=modular / "tables" / "segmentation_qc.csv",
            vessel_relation_path=modular / "tables" / "vessel_nodule_relation.csv",
        )
    else:
        bank = pd.read_csv(label_bank_path, encoding="utf-8-sig")
    bank.to_csv(out_dirs["tables"] / "anatomy_label_bank.csv", index=False, encoding="utf-8-sig")
    weights = summarize_label_bank(bank, out_dirs["tables"], confidence_threshold=router_args.confidence_threshold)

    add_default("--out_root", ["DE_CollapseNet_Overnight/full_anatomy_aware_v0_outputs"])
    add_default("--max_hours", ["0"])
    add_default("--min_hours", ["8"])
    add_default("--epochs", ["3000"])
    add_default("--model", ["decollapsenet_mid"])
    add_default("--diffeomorphic", [])
    add_default("--cache_npz", [])
    add_default("--use_regional_proxy", [])
    add_default("--regional_proxy_root", [str(regional)])
    add_default("--channels", ["32", "64", "128", "256"])
    add_default("--image_size", ["160", "160", "160"])
    add_default("--batch_size", ["1"])
    add_default("--grad_accum", ["2"])
    add_default("--loss_ncc", [str(weights["image"])])
    add_default("--loss_lung_dice", [str(weights["lung_dice"])])
    add_default("--loss_regional_dice", [str(weights["lobe_dice"])])
    add_default("--loss_lobe_dice", ["0.0"])
    add_default("--loss_smooth", [str(weights["smooth"])])
    add_default("--loss_bending", [str(weights["bending"])])
    add_default("--loss_jacobian", [str(weights["jacobian"])])
    add_default("--loss_inverse", [str(weights["inverse"])])
    add_default("--save_every", ["25"])
    add_default("--eval_every", ["25"])
    add_default("--export_figures_every", ["100"])
    add_default("--save_best_composite", [])
    add_default("--stop_if_nan", [])
    add_default("--selected_training_mode", ["full_anatomy_aware_v0_heterogeneous"])
    add_default("--segmentation_mode", ["heterogeneous_label_bank_regional_proxy_external_model_failed"])
    add_default("--fulltrain_permission", ["full_anatomy_aware_v0_partial_label_training"])
    add_default(
        "--reason_for_downgrade",
        ["external anatomy labels are heterogeneous; only QC-permitted labels contribute to masked confidence-weighted loss."],
    )
    print("Full anatomy-aware v0 label bank active losses:")
    print(f"  image={weights['image']} lung={weights['lung_dice']} regional/lobe={weights['lobe_dice']}")
    main()
