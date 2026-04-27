from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage as ndi

from .utils_io import load_nifti


def normalize_ct(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, -1000.0, 600.0)
    return ((arr + 1000.0) / 1600.0 * 2.0 - 1.0).astype(np.float32)


def bbox_from_mask(mask: np.ndarray, margin: int = 12) -> tuple[slice, slice, slice]:
    pts = np.argwhere(mask > 0)
    if len(pts) == 0:
        return tuple(slice(0, s) for s in mask.shape)  # type: ignore[return-value]
    lo = np.maximum(pts.min(axis=0) - margin, 0)
    hi = np.minimum(pts.max(axis=0) + margin + 1, mask.shape)
    return tuple(slice(int(lo[i]), int(hi[i])) for i in range(3))  # type: ignore[return-value]


def resize(arr: np.ndarray, shape: tuple[int, int, int], order: int) -> np.ndarray:
    zoom = tuple(shape[i] / arr.shape[i] for i in range(3))
    return ndi.zoom(arr, zoom=zoom, order=order)


def effective_spacing(original_spacing: tuple[float, float, float], crop_shape: tuple[int, int, int], image_size: tuple[int, int, int]) -> np.ndarray:
    return np.asarray([original_spacing[i] * crop_shape[i] / image_size[i] for i in range(3)], dtype=np.float32)


def build_cache(
    source_phase_metrics: Path,
    cache_dir: Path,
    image_size: tuple[int, int, int],
    regional_proxy_dir: Path | None = None,
) -> pd.DataFrame:
    phase = pd.read_csv(source_phase_metrics, encoding="utf-8-sig")
    records: list[dict[str, object]] = []
    for patient_id, group in phase.groupby("patient_id"):
        g = group.set_index("phase")
        insp_img, insp_spacing, _ = load_nifti(g.loc["inspiration", "nifti_path"])
        exp_img, exp_spacing, _ = load_nifti(g.loc["expiration", "nifti_path"])
        insp_mask, _, _ = load_nifti(g.loc["inspiration", "mask_path"])
        exp_mask, _, _ = load_nifti(g.loc["expiration", "mask_path"])
        insp_region = load_regional_proxy(regional_proxy_dir, patient_id, "inspiration", insp_mask.shape)
        exp_region = load_regional_proxy(regional_proxy_dir, patient_id, "expiration", exp_mask.shape)
        union = (insp_mask > 0.5) | resize((exp_mask > 0.5).astype(np.float32), insp_mask.shape, 0).astype(bool)
        crop = bbox_from_mask(union, margin=16)

        insp_crop = insp_img[crop]
        insp_mask_crop = insp_mask[crop] > 0.5
        exp_img_resized = resize(exp_img, insp_img.shape, order=1)
        exp_mask_resized = resize((exp_mask > 0.5).astype(np.float32), insp_img.shape, order=0) > 0.5
        exp_region_resized = resize(exp_region.astype(np.float32), insp_img.shape, order=0).astype(np.uint8)
        exp_crop = exp_img_resized[crop]
        exp_mask_crop = exp_mask_resized[crop]
        insp_region_crop = insp_region[crop]
        exp_region_crop = exp_region_resized[crop]
        crop_shape = tuple(int(x) for x in insp_crop.shape)

        cache = {
            "patient_id": patient_id,
            "insp": resize(normalize_ct(insp_crop), image_size, order=1).astype(np.float16),
            "exp": resize(normalize_ct(exp_crop), image_size, order=1).astype(np.float16),
            "insp_mask": resize(insp_mask_crop.astype(np.float32), image_size, order=0).astype(np.uint8),
            "exp_mask": resize(exp_mask_crop.astype(np.float32), image_size, order=0).astype(np.uint8),
            "insp_region": resize(insp_region_crop.astype(np.float32), image_size, order=0).astype(np.uint8),
            "exp_region": resize(exp_region_crop.astype(np.float32), image_size, order=0).astype(np.uint8),
            "spacing": effective_spacing(insp_spacing, crop_shape, image_size),
            "crop_shape": np.asarray(crop_shape, dtype=np.int16),
        }
        out_path = cache_dir / f"{patient_id}.npz"
        np.savez_compressed(out_path, **cache)
        records.append({"patient_id": patient_id, "cache_path": str(out_path), "spacing_x": cache["spacing"][0], "spacing_y": cache["spacing"][1], "spacing_z": cache["spacing"][2]})
    manifest = pd.DataFrame(records)
    manifest.to_csv(cache_dir / "cache_manifest.csv", index=False, encoding="utf-8-sig")
    return manifest


def load_regional_proxy(regional_proxy_dir: Path | None, patient_id: str, phase: str, fallback_shape: tuple[int, ...]) -> np.ndarray:
    if regional_proxy_dir is None:
        return np.zeros(fallback_shape, dtype=np.uint8)
    candidates = [
        regional_proxy_dir / f"{patient_id}_{phase}_regional_lobe_proxy.nii.gz",
        regional_proxy_dir / f"{patient_id}_{phase}_consensus_lobe_mask.nii.gz",
    ]
    short_phase = "insp" if phase.startswith("insp") else "exp"
    candidates.extend(
        [
            regional_proxy_dir / f"{patient_id}_{short_phase}_regional_lobe_proxy.nii.gz",
            regional_proxy_dir / f"{patient_id}_{short_phase}_consensus_lobe_mask.nii.gz",
        ]
    )
    for path in candidates:
        if path.exists():
            region, _, _ = load_nifti(path, dtype=np.float32)
            if region.shape != tuple(fallback_shape):
                region = resize(region.astype(np.float32), tuple(int(x) for x in fallback_shape), order=0)
            return region.astype(np.uint8)
    return np.zeros(fallback_shape, dtype=np.uint8)
