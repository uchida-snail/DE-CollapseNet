from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np


def ensure_overnight_dirs(out_root: Path) -> dict[str, Path]:
    keys = {
        "root": out_root,
        "cache": out_root / "cache",
        "masks_lung_lobes": out_root / "masks" / "lung_lobes",
        "masks_vessels": out_root / "masks" / "vessels",
        "masks_nodules": out_root / "masks" / "nodules",
        "meshes_lung": out_root / "meshes" / "lung_surface",
        "meshes_artery": out_root / "meshes" / "artery",
        "meshes_vein": out_root / "meshes" / "vein",
        "meshes_airway": out_root / "meshes" / "airway",
        "meshes_nodule": out_root / "meshes" / "nodule",
        "deformation_field": out_root / "deformation" / "displacement_field",
        "jacobian": out_root / "deformation" / "jacobian_map",
        "collapse": out_root / "deformation" / "collapse_map",
        "checkpoints": out_root / "checkpoints",
        "tables": out_root / "tables",
        "figures": out_root / "figures",
        "reports": out_root / "reports",
        "logs": out_root / "logs",
    }
    for path in keys.values():
        path.mkdir(parents=True, exist_ok=True)
    return keys


def load_nifti(path: str | Path, dtype=np.float32) -> tuple[np.ndarray, tuple[float, float, float], np.ndarray]:
    img = nib.load(str(path))
    data = np.asarray(img.dataobj).astype(dtype)
    spacing = tuple(float(x) for x in img.header.get_zooms()[:3])
    return data, spacing, img.affine


def save_nifti(data: np.ndarray, path: str | Path, spacing=(1.0, 1.0, 1.0), dtype=np.float32) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.diag([float(spacing[0]), float(spacing[1]), float(spacing[2]), 1.0])
    nib.save(nib.Nifti1Image(data.astype(dtype), affine), str(path))


def write_json(obj: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def append_error(report_path: Path, title: str, exc: BaseException | None = None, extra: str = "") -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    parts = [f"[{stamp}] {title}"]
    if extra:
        parts.append(extra)
    if exc is not None:
        parts.append("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    with report_path.open("a", encoding="utf-8") as f:
        f.write("\n\n".join(parts) + "\n\n")


def now() -> float:
    return time.time()


def hours_elapsed(start_time: float) -> float:
    return (time.time() - start_time) / 3600.0
