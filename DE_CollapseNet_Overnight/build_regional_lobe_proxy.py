from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.regional_proxy import build_regional_proxies
from src.utils_io import ensure_overnight_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build coarse regional lobe proxy masks from whole-lung masks.")
    parser.add_argument("--baseline_root", default="DE_CollapseNet")
    parser.add_argument("--phase_metrics", default="")
    parser.add_argument("--out_root", default="DE_CollapseNet_Overnight/regional_proxy_outputs")
    parser.add_argument("--max_patients", type=int, default=0)
    parser.add_argument("--patients", nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    workspace = Path.cwd().resolve()
    baseline = (workspace / args.baseline_root).resolve()
    phase_metrics = Path(args.phase_metrics) if args.phase_metrics else baseline / "outputs" / "tables" / "phase_metrics.csv"
    if not phase_metrics.is_absolute():
        phase_metrics = (workspace / phase_metrics).resolve()
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = (workspace / out_root).resolve()
    out_dirs = ensure_overnight_dirs(out_root)
    max_patients = args.max_patients if args.max_patients > 0 else None
    metrics, qc = build_regional_proxies(phase_metrics, out_dirs, max_patients=max_patients, patients=args.patients)
    report = out_dirs["reports"] / "regional_proxy_report.md"
    report.write_text(
        "# Regional Lobe Proxy Report\n\n"
        f"- phase rows: {len(metrics)}\n"
        f"- patients: {metrics['patient_id'].nunique() if not metrics.empty else 0}\n"
        f"- qc pass: {int((qc['qc_status'] == 'pass').sum()) if not qc.empty else 0}\n"
        f"- qc review: {int((qc['qc_status'] == 'review').sum()) if not qc.empty else 0}\n"
        f"- qc fail: {int((qc['qc_status'] == 'fail').sum()) if not qc.empty else 0}\n\n"
        "Regional lobe proxies were generated from whole-lung masks to provide coarse anatomical-region constraints when validated lobe segmentation was unavailable. "
        "They are not validated true lobe segmentations.\n",
        encoding="utf-8",
    )
    print(f"Regional proxy complete: {out_root}")


if __name__ == "__main__":
    main()

