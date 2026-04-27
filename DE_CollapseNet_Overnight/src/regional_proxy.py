from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .run_auto_segmentation import split_lung_regions
from .utils_io import load_nifti, save_nifti


REGION_NAMES = {
    1: "RUL_proxy",
    2: "RML_proxy",
    3: "RLL_proxy",
    4: "LUL_proxy",
    5: "LLL_proxy",
}


def build_regional_proxies(
    phase_metrics_path: Path,
    out_dirs: dict[str, Path],
    max_patients: int | None = None,
    patients: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    phase = pd.read_csv(phase_metrics_path, encoding="utf-8-sig")
    if patients:
        keep = set(str(x) for x in patients)
        phase = phase[phase["patient_id"].astype(str).isin(keep)].copy()
    elif max_patients is not None:
        keep = list(dict.fromkeys(phase["patient_id"].astype(str)))[:max_patients]
        phase = phase[phase["patient_id"].astype(str).isin(keep)].copy()

    rows: list[dict[str, object]] = []
    for _, row in phase.iterrows():
        patient_id = str(row["patient_id"])
        phase_name = str(row["phase"])
        lung, spacing, _ = load_nifti(row["mask_path"], dtype=np.float32)
        lung_mask = lung > 0.5
        proxy = split_lung_regions(lung_mask)
        out_path = out_dirs["masks_lung_lobes"] / f"{patient_id}_{phase_name}_regional_lobe_proxy.nii.gz"
        save_nifti(proxy.astype(np.uint8), out_path, spacing=spacing, dtype=np.uint8)
        label_counts = {f"{REGION_NAMES[label]}_voxels": int((proxy == label).sum()) for label in REGION_NAMES}
        nonempty = sum(count > 0 for count in label_counts.values())
        qc_status = "pass" if nonempty >= 4 and int(lung_mask.sum()) > 0 else ("review" if nonempty >= 2 else "fail")
        rows.append(
            {
                "patient_id": patient_id,
                "phase": phase_name,
                "regional_proxy_path": str(out_path),
                "source": "regional_lobe_proxy",
                "lung_voxels": int(lung_mask.sum()),
                "regional_proxy_voxels": int((proxy > 0).sum()),
                "nonempty_regions": int(nonempty),
                "qc_status": qc_status,
                **label_counts,
            }
        )
        make_regional_proxy_qc_figure(row["nifti_path"], lung_mask, proxy, out_dirs["figures"] / f"{patient_id}_{phase_name}_regional_proxy_qc.png")

    metrics = pd.DataFrame(rows)
    qc = metrics.copy()
    if not qc.empty:
        qc["segmentation_mode"] = "regional_proxy"
        qc["fulltrain_permission"] = "regional_aware_allowed"
        qc["interpretation"] = "Coarse regional anatomical proxy; not validated true lobe segmentation."
    metrics.to_csv(out_dirs["tables"] / "regional_proxy_metrics.csv", index=False, encoding="utf-8-sig")
    qc.to_csv(out_dirs["tables"] / "regional_proxy_qc.csv", index=False, encoding="utf-8-sig")
    return metrics, qc


def make_regional_proxy_qc_figure(image_path: str | Path, lung_mask: np.ndarray, proxy: np.ndarray, out_path: Path) -> None:
    image, _, _ = load_nifti(image_path)
    if lung_mask.sum() == 0:
        z = image.shape[2] // 2
    else:
        z = int(np.argmax(lung_mask.sum(axis=(0, 1))))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    panels = [
        ("CT + whole lung", lung_mask.astype(np.uint8)),
        ("Regional proxy labels", proxy),
        ("Proxy boundary check", proxy),
    ]
    for ax, (title, overlay) in zip(axes, panels):
        ax.imshow(image[:, :, z].T, cmap="gray", vmin=-1000, vmax=300, origin="lower")
        if np.nanmax(overlay) > 0:
            ax.imshow(np.ma.masked_where(overlay[:, :, z].T <= 0, overlay[:, :, z].T), cmap="turbo", alpha=0.48, origin="lower")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("Regional weak-label collapse proxy, not validated lobe segmentation", y=0.995)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

