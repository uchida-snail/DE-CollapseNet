from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import main


def add_default(flag: str, values: list[str]) -> None:
    if flag not in sys.argv:
        sys.argv.extend([flag, *values])


if __name__ == "__main__":
    add_default("--out_root", ["DE_CollapseNet_Overnight/regional_aware_outputs"])
    add_default("--max_hours", ["0"])
    add_default("--min_hours", ["8"])
    add_default("--epochs", ["3000"])
    add_default("--model", ["decollapsenet_mid"])
    add_default("--diffeomorphic", [])
    add_default("--use_regional_proxy", [])
    add_default("--cache_npz", [])
    add_default("--channels", ["32", "64", "128", "256"])
    add_default("--image_size", ["160", "160", "160"])
    add_default("--batch_size", ["1"])
    add_default("--grad_accum", ["2"])
    add_default("--loss_ncc", ["1.0"])
    add_default("--loss_lung_dice", ["0.5"])
    add_default("--loss_regional_dice", ["0.2"])
    add_default("--loss_lobe_dice", ["0.0"])
    add_default("--loss_smooth", ["0.10"])
    add_default("--loss_bending", ["0.05"])
    add_default("--loss_jacobian", ["0.05"])
    add_default("--loss_inverse", ["0.05"])
    add_default("--save_every", ["25"])
    add_default("--eval_every", ["25"])
    add_default("--export_figures_every", ["100"])
    add_default("--save_best_composite", [])
    add_default("--stop_if_nan", [])
    main()
