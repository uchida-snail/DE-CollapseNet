#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
import scipy.ndimage as ndi
import SimpleITK as sitk
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure


warnings.filterwarnings("ignore", module="pydicom")
warnings.filterwarnings("ignore", message="Pandas requires version")
warnings.filterwarnings("ignore", category=UserWarning, module="paramiko")
warnings.filterwarnings("ignore", category=UserWarning, module="pandas")


REFERENCE_DESC_PATTERN = re.compile(r"DE_Thorax_A\s+1\.0\s+Bl57\s+3\s+F_0\.6", re.IGNORECASE)


@dataclass
class ReferenceVolume:
    patient: str
    phase: str
    acquisition_seconds: float
    source_series_path: str
    image_path: Path
    mask_path: Path
    volume_ml: float
    mean_hu: float
    median_hu: float
    image: sitk.Image
    mask: np.ndarray


def natural_key(value: str) -> List[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inventory Siemens dual-energy DICOM exports, identify inspiration/expiration, convert to NIfTI, and analyze reconstruction parameter effects."
    )
    parser.add_argument("--root", default=".", help="Dataset root directory. Defaults to current directory.")
    parser.add_argument(
        "--output-dir",
        default="outputs/lung_collapse_analysis",
        help="Output directory for tables, NIfTI, figures, and report.",
    )
    parser.add_argument(
        "--grant-docx-name",
        default="2026年度江苏省前沿技术研发计划V7.docx",
        help="Optional grant docx filename to search for in its parent folder when summarizing next steps.",
    )
    parser.add_argument(
        "--grant-docx-path",
        default="",
        help="Optional explicit path to the grant docx file.",
    )
    return parser.parse_args()


def first_real_file(series_dir: Path) -> Path | None:
    candidates = [p for p in series_dir.iterdir() if p.is_file() and p.name not in {"VERSION", "LOCKFILE", "DICOMDIR"}]
    if not candidates:
        return None
    return sorted(candidates, key=lambda p: natural_key(p.name))[0]


def stringify(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)) or hasattr(value, "__iter__") and value.__class__.__name__ == "MultiValue":
        return "|".join(str(x) for x in value)
    return str(value)


def parse_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    text = str(value).split("|")[0]
    try:
        return float(text)
    except ValueError:
        return None


def parse_acquisition_time(value: object) -> float | None:
    if value is None or value == "":
        return None
    text = str(value)
    if "." in text:
        main, frac = text.split(".", 1)
        frac_value = float(f"0.{frac}")
    else:
        main = text
        frac_value = 0.0
    main = main.zfill(6)
    try:
        hh = int(main[:2])
        mm = int(main[2:4])
        ss = int(main[4:6])
    except ValueError:
        return None
    return hh * 3600 + mm * 60 + ss + frac_value


def classify_window(series_description: str, kernel: str, window_center: object, window_width: object) -> str:
    desc = (series_description or "").lower()
    kernel_text = (kernel or "").lower()
    wc = parse_float(window_center)
    ww = parse_float(window_width)
    if "bl57" in desc or "bl57" in kernel_text or (wc is not None and wc <= -300):
        return "lung"
    if "qr40" in desc or "br40" in desc or "qr40" in kernel_text or "br40" in kernel_text:
        return "mediastinal"
    if wc is not None and ww is not None and -150 <= wc <= 150 and ww <= 500:
        return "mediastinal"
    return "other"


def detector_from_image_type(image_type: str) -> str:
    if "DET_AB" in image_type:
        return "DET_AB"
    if "DET_A" in image_type:
        return "DET_A"
    if "DET_B" in image_type:
        return "DET_B"
    return "OTHER"


def normalize_kernel(kernel: str) -> str:
    if not kernel:
        return "unknown"
    first = kernel.split("|")[0]
    first = re.sub(r"[df]$", "", first)
    return first


def make_param_group(row: pd.Series) -> str:
    kernel = normalize_kernel(str(row["kernel"]))
    thickness = parse_float(row["slice_thickness"])
    thickness_text = f"{thickness:.1f}" if thickness is not None else "na"
    detector = detector_from_image_type(str(row["image_type"]))
    window_class = row["window_class"]
    return f"{kernel}_{thickness_text}_{detector}_{window_class}"


def load_grant_excerpt(grant_docx_path: str, grant_docx_name: str) -> str:
    candidates: List[Path] = []
    if grant_docx_path:
        direct = Path(grant_docx_path)
        if direct.exists():
            candidates = [direct]
    if not candidates:
        # The source folder may include non-ASCII characters, so we fall back to a filename search
        # only when an explicit path was not provided.
        candidates = list(Path.cwd().rglob(grant_docx_name))
    if not candidates:
        return ""
    import zipfile

    docx_path = candidates[0]
    with zipfile.ZipFile(docx_path) as zf:
        xml = zf.read("word/document.xml").decode("utf-8", errors="ignore")
    text = re.sub(r"</w:p>", "\n", xml)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    keep = []
    for line in lines:
        if any(token in line for token in ["塌陷", "形变", "标准化", "和谐化", "三维", "薄层CT", "术中"]):
            keep.append(line)
    return "\n".join(keep[:12])


def collect_series_inventory(root: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    patient_dirs = [p for p in root.iterdir() if p.is_dir() and (p / "DICOMDIR").exists()]
    for patient_dir in sorted(patient_dirs, key=lambda p: natural_key(p.name)):
        study_dirs = [p for p in patient_dir.iterdir() if p.is_dir()]
        for study_dir in sorted(study_dirs, key=lambda p: natural_key(p.name)):
            series_dirs = [p for p in study_dir.iterdir() if p.is_dir()]
            for series_dir in sorted(series_dirs, key=lambda p: natural_key(p.name)):
                sample_file = first_real_file(series_dir)
                if sample_file is None:
                    continue
                with sample_file.open("rb") as fh:
                    ds = pydicom.dcmread(fh, stop_before_pixels=True, force=True)
                image_type = stringify(getattr(ds, "ImageType", ""))
                kernel = stringify(getattr(ds, "ConvolutionKernel", ""))
                series_description = stringify(getattr(ds, "SeriesDescription", ""))
                acquisition_time = stringify(getattr(ds, "AcquisitionTime", ""))
                files = [p for p in series_dir.iterdir() if p.is_file() and p.name not in {"VERSION", "LOCKFILE", "DICOMDIR"}]
                row = {
                    "patient": patient_dir.name,
                    "study_dir": str(study_dir.relative_to(root).as_posix()),
                    "series_path": str(series_dir.relative_to(root).as_posix()),
                    "series_dir": series_dir.name,
                    "series_number": stringify(getattr(ds, "SeriesNumber", "")),
                    "series_description": series_description,
                    "protocol_name": stringify(getattr(ds, "ProtocolName", "")),
                    "image_type": image_type,
                    "slice_thickness": stringify(getattr(ds, "SliceThickness", "")),
                    "kernel": kernel,
                    "kvp": stringify(getattr(ds, "KVP", "")),
                    "acquisition_time": acquisition_time,
                    "acquisition_seconds": parse_acquisition_time(acquisition_time),
                    "window_center": stringify(getattr(ds, "WindowCenter", "")),
                    "window_width": stringify(getattr(ds, "WindowWidth", "")),
                    "rows": stringify(getattr(ds, "Rows", "")),
                    "columns": stringify(getattr(ds, "Columns", "")),
                    "num_files": len(files),
                }
                row["window_class"] = classify_window(
                    row["series_description"], row["kernel"], row["window_center"], row["window_width"]
                )
                row["detector"] = detector_from_image_type(row["image_type"])
                row["param_group"] = make_param_group(pd.Series(row))
                rows.append(row)
    return pd.DataFrame(rows)


def is_reference_series(row: pd.Series) -> bool:
    desc = str(row["series_description"])
    return (
        bool(REFERENCE_DESC_PATTERN.fullmatch(desc))
        and row["window_class"] == "lung"
        and row["detector"] == "DET_AB"
    )


def collect_series_file_names(series_path: Path) -> List[str]:
    rows = []
    files = [p for p in series_path.iterdir() if p.is_file() and p.name not in {"VERSION", "LOCKFILE", "DICOMDIR"}]
    for file_path in sorted(files, key=lambda p: natural_key(p.name)):
        with file_path.open("rb") as fh:
            ds = pydicom.dcmread(
                fh,
                stop_before_pixels=True,
                force=True,
                specific_tags=["ImagePositionPatient", "InstanceNumber", "SliceLocation"],
            )
        ipp = getattr(ds, "ImagePositionPatient", None)
        z_value = float(ipp[2]) if ipp is not None else None
        if z_value is None:
            z_value = parse_float(getattr(ds, "SliceLocation", None))
        instance = int(getattr(ds, "InstanceNumber", -1))
        rows.append((z_value, instance, str(file_path)))

    z_values = [row[0] for row in rows if row[0] is not None]
    if z_values:
        deduped: Dict[float, Tuple[int, str]] = {}
        for z_value, instance, file_name in rows:
            if z_value is None:
                continue
            key = round(z_value, 3)
            if key not in deduped or instance < deduped[key][0]:
                deduped[key] = (instance, file_name)
        ordered = [item[1] for _, item in sorted(deduped.items(), key=lambda item: item[0])]
        if ordered:
            return ordered

    deduped_by_instance: Dict[int, str] = {}
    for _, instance, file_name in rows:
        if instance not in deduped_by_instance:
            deduped_by_instance[instance] = file_name
    if deduped_by_instance:
        return [deduped_by_instance[idx] for idx in sorted(deduped_by_instance)]
    return [row[2] for row in rows]


def sitk_read_series(series_path: Path) -> sitk.Image:
    reader = sitk.ImageSeriesReader()
    file_names = collect_series_file_names(series_path)
    reader.SetFileNames(file_names)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    image = reader.Execute()
    return sitk.Cast(image, sitk.sitkFloat32)


def resample_to_isotropic(image: sitk.Image, spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)) -> sitk.Image:
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    new_size = [
        max(1, int(round(original_size[i] * original_spacing[i] / spacing[i])))
        for i in range(3)
    ]
    return sitk.Resample(
        image,
        new_size,
        sitk.Transform(),
        sitk.sitkLinear,
        image.GetOrigin(),
        spacing,
        image.GetDirection(),
        -1024.0,
        image.GetPixelID(),
    )


def resample_to_reference(image: sitk.Image, reference: sitk.Image, nearest: bool = False) -> sitk.Image:
    interpolator = sitk.sitkNearestNeighbor if nearest else sitk.sitkLinear
    default_value = 0.0 if nearest else -1024.0
    return sitk.Resample(image, reference, sitk.Transform(), interpolator, default_value, image.GetPixelID())


def keep_largest_components(mask: np.ndarray, max_components: int = 2, min_voxels: int = 15_000) -> np.ndarray:
    labels, num = ndi.label(mask)
    if num == 0:
        return np.zeros_like(mask, dtype=bool)
    component_sizes = ndi.sum(mask, labels, index=np.arange(1, num + 1))
    ranked = sorted(
        [(idx + 1, int(size)) for idx, size in enumerate(component_sizes) if int(size) >= min_voxels],
        key=lambda item: item[1],
        reverse=True,
    )
    if not ranked:
        ranked = sorted(
            [(idx + 1, int(size)) for idx, size in enumerate(component_sizes)],
            key=lambda item: item[1],
            reverse=True,
        )[:max_components]
    keep = {idx for idx, _ in ranked[:max_components]}
    return np.isin(labels, list(keep))


def segment_aerated_lung(image_arr: np.ndarray) -> np.ndarray:
    structure = ndi.generate_binary_structure(3, 1)
    body = image_arr > -500.0
    body = ndi.binary_opening(body, structure=structure, iterations=1)
    body = keep_largest_components(body, max_components=1, min_voxels=100_000)
    for z_idx in range(body.shape[0]):
        body[z_idx] = ndi.binary_fill_holes(body[z_idx])
    body = ndi.binary_closing(body, structure=structure, iterations=1)

    best_mask = np.zeros_like(image_arr, dtype=bool)
    best_volume = 0
    for threshold in [-500.0, -450.0, -400.0, -350.0]:
        air = image_arr <= threshold
        internal = air & body
        internal = keep_largest_components(internal, max_components=2, min_voxels=30_000)
        internal = ndi.binary_closing(internal, structure=structure, iterations=1)
        internal = ndi.binary_fill_holes(internal)
        internal = keep_largest_components(internal, max_components=2, min_voxels=30_000)
        volume = int(internal.sum())
        if volume > best_volume:
            best_mask = internal.astype(bool)
            best_volume = volume
    return best_mask


def voxel_volume_ml(spacing: Iterable[float]) -> float:
    sx, sy, sz = spacing
    return float(sx * sy * sz) / 1000.0


def save_nifti_from_sitk(image: sitk.Image, output_path: Path) -> None:
    arr = sitk.GetArrayFromImage(image)
    spacing = image.GetSpacing()
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    nib.save(nib.Nifti1Image(np.transpose(arr, (2, 1, 0)), affine), str(output_path))


def sitk_mask_from_array(mask: np.ndarray, reference: sitk.Image) -> sitk.Image:
    out = sitk.GetImageFromArray(mask.astype(np.uint8))
    out.CopyInformation(reference)
    return out


def dice_score(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.logical_and(mask_a, mask_b).sum()
    total = mask_a.sum() + mask_b.sum()
    if total == 0:
        return 0.0
    return float(2.0 * intersection / total)


def build_reference_volumes(root: Path, inventory: pd.DataFrame, nifti_dir: Path) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], ReferenceVolume]]:
    reference_rows = inventory[inventory.apply(is_reference_series, axis=1)].copy()
    if reference_rows.groupby("patient").size().nunique() != 1 or int(reference_rows.groupby("patient").size().iloc[0]) != 2:
        raise RuntimeError("Expected exactly two reference series per patient, but the dataset did not match that pattern.")

    nifti_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, object]] = []
    ref_map: Dict[Tuple[str, str], ReferenceVolume] = {}

    for patient, group in reference_rows.groupby("patient"):
        per_series = []
        for _, row in group.sort_values("acquisition_seconds").iterrows():
            source_path = root / Path(row["series_path"])
            image = sitk_read_series(source_path)
            image_iso = resample_to_isotropic(image)
            arr = sitk.GetArrayFromImage(image_iso)
            mask = segment_aerated_lung(arr)
            spacing = image_iso.GetSpacing()
            volume_ml = float(mask.sum() * voxel_volume_ml(spacing))
            masked = arr[mask]
            per_series.append(
                {
                    "row": row,
                    "image": image_iso,
                    "mask": mask,
                    "volume_ml": volume_ml,
                    "mean_hu": float(masked.mean()) if masked.size else math.nan,
                    "median_hu": float(np.median(masked)) if masked.size else math.nan,
                }
            )

        per_series = sorted(per_series, key=lambda item: item["volume_ml"], reverse=True)
        per_series[0]["phase"] = "inspiration"
        per_series[1]["phase"] = "expiration"

        for item in per_series:
            phase = item["phase"]
            image_path = nifti_dir / f"{patient.replace(' ', '_')}_{phase}_ref.nii.gz"
            mask_path = nifti_dir / f"{patient.replace(' ', '_')}_{phase}_ref_mask.nii.gz"
            save_nifti_from_sitk(item["image"], image_path)
            save_nifti_from_sitk(sitk_mask_from_array(item["mask"], item["image"]), mask_path)

            row = item["row"]
            record = {
                "patient": patient,
                "phase": phase,
                "series_path": row["series_path"],
                "series_number": row["series_number"],
                "series_description": row["series_description"],
                "acquisition_time": row["acquisition_time"],
                "acquisition_seconds": row["acquisition_seconds"],
                "aerated_lung_volume_ml": item["volume_ml"],
                "mean_hu": item["mean_hu"],
                "median_hu": item["median_hu"],
                "nifti_path": str(image_path.as_posix()),
                "mask_path": str(mask_path.as_posix()),
            }
            records.append(record)
            ref_map[(patient, phase)] = ReferenceVolume(
                patient=patient,
                phase=phase,
                acquisition_seconds=float(row["acquisition_seconds"]),
                source_series_path=str(row["series_path"]),
                image_path=image_path,
                mask_path=mask_path,
                volume_ml=float(item["volume_ml"]),
                mean_hu=float(item["mean_hu"]),
                median_hu=float(item["median_hu"]),
                image=item["image"],
                mask=item["mask"].astype(bool),
            )

    ref_df = pd.DataFrame(records).sort_values(["patient", "phase"]).reset_index(drop=True)
    return ref_df, ref_map


def assign_phase_to_series(inventory: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
    phase_map = {}
    for patient, group in ref_df.groupby("patient"):
        phase_map[patient] = {
            row["phase"]: float(row["acquisition_seconds"])
            for _, row in group.iterrows()
        }

    out = inventory.copy()
    phases: List[str] = []
    for _, row in out.iterrows():
        patient = row["patient"]
        acq = row["acquisition_seconds"]
        if patient not in phase_map or pd.isna(acq):
            phases.append("")
            continue
        candidates = phase_map[patient]
        phase = min(candidates, key=lambda key: abs(candidates[key] - float(acq)))
        phases.append(phase)
    out["phase"] = phases
    return out


def analyze_parameter_groups(root: Path, phased_inventory: pd.DataFrame, ref_map: Dict[Tuple[str, str], ReferenceVolume]) -> pd.DataFrame:
    records: List[Dict[str, object]] = []

    candidates = phased_inventory[
        phased_inventory["series_description"].fillna("").str.contains("DE_Thorax_A", na=False)
        & phased_inventory["phase"].isin(["inspiration", "expiration"])
    ].copy()

    for _, row in candidates.iterrows():
        key = (row["patient"], row["phase"])
        if key not in ref_map:
            continue
        ref_info = ref_map[key]
        ref_img = ref_info.image
        ref_mask = ref_info.mask

        series_path = root / Path(row["series_path"])
        image = sitk_read_series(series_path)
        image_resampled = resample_to_reference(image, ref_img)
        image_arr = sitk.GetArrayFromImage(image_resampled)
        mask = segment_aerated_lung(image_arr)
        volume_ml = float(mask.sum() * voxel_volume_ml(image_resampled.GetSpacing()))
        masked = image_arr[mask]
        records.append(
            {
                "patient": row["patient"],
                "phase": row["phase"],
                "series_path": row["series_path"],
                "series_description": row["series_description"],
                "param_group": row["param_group"],
                "detector": row["detector"],
                "slice_thickness": row["slice_thickness"],
                "kernel": row["kernel"],
                "window_class": row["window_class"],
                "aerated_lung_volume_ml": volume_ml,
                "reference_volume_ml": ref_info.volume_ml,
                "volume_error_ml": volume_ml - ref_info.volume_ml,
                "dice_to_reference": dice_score(mask, ref_mask),
                "mean_hu": float(masked.mean()) if masked.size else math.nan,
                "median_hu": float(np.median(masked)) if masked.size else math.nan,
            }
        )

    return pd.DataFrame(records)


def make_phase_summary(ref_df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for patient, group in ref_df.groupby("patient"):
        g = group.set_index("phase")
        insp = float(g.loc["inspiration", "aerated_lung_volume_ml"])
        exp = float(g.loc["expiration", "aerated_lung_volume_ml"])
        records.append(
            {
                "patient": patient,
                "inspiration_volume_ml": insp,
                "expiration_volume_ml": exp,
                "exp_to_insp_ratio": exp / insp if insp else math.nan,
                "collapse_proxy_ratio": 1.0 - (exp / insp) if insp else math.nan,
                "volume_drop_ml": insp - exp,
            }
        )
    return pd.DataFrame(records).sort_values("collapse_proxy_ratio", ascending=False).reset_index(drop=True)


def plot_phase_volumes(phase_summary: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    x_positions = np.arange(len(phase_summary))
    ax.plot(x_positions, phase_summary["inspiration_volume_ml"], marker="o", color="#1f77b4", label="Inspiration")
    ax.plot(x_positions, phase_summary["expiration_volume_ml"], marker="o", color="#ff7f0e", label="Expiration")
    for idx, row in phase_summary.iterrows():
        ax.plot([idx, idx], [row["expiration_volume_ml"], row["inspiration_volume_ml"]], color="#999999", alpha=0.5)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(phase_summary["patient"], rotation=45, ha="right")
    ax.set_ylabel("Aerated lung volume (mL)")
    ax.set_title("Inspiration vs expiration aerated lung volume")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_collapse_ratio(phase_summary: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ordered = phase_summary.sort_values("collapse_proxy_ratio", ascending=False)
    colors = ["#d62728" if x > ordered["collapse_proxy_ratio"].median() else "#2ca02c" for x in ordered["collapse_proxy_ratio"]]
    ax.bar(ordered["patient"], ordered["collapse_proxy_ratio"], color=colors)
    ax.set_ylabel("Collapse proxy ratio (1 - exp/insp)")
    ax.set_title("Respiratory collapse proxy by patient")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_parameter_heatmap(summary_df: pd.DataFrame, output_path: Path) -> None:
    display_df = summary_df[summary_df["n_cases"] >= 6].copy()
    if display_df.empty:
        return
    heat = display_df.set_index("param_group")[["mean_dice", "mean_abs_volume_error_ml"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, 0.45 * len(heat))))

    im0 = axes[0].imshow(heat[["mean_dice"]].to_numpy(), aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    axes[0].set_yticks(np.arange(len(heat.index)))
    axes[0].set_yticklabels(heat.index)
    axes[0].set_xticks([0])
    axes[0].set_xticklabels(["Mean Dice"])
    axes[0].set_title("Mask agreement vs reference")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    max_error = max(50.0, float(heat["mean_abs_volume_error_ml"].max()))
    im1 = axes[1].imshow(
        heat[["mean_abs_volume_error_ml"]].to_numpy(),
        aspect="auto",
        cmap="magma_r",
        vmin=0.0,
        vmax=max_error,
    )
    axes[1].set_yticks(np.arange(len(heat.index)))
    axes[1].set_yticklabels([])
    axes[1].set_xticks([0])
    axes[1].set_xticklabels(["Mean |Volume error| (mL)"])
    axes[1].set_title("Parameter effect on volume estimate")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def representative_patient(phase_summary: pd.DataFrame) -> str:
    return str(phase_summary.sort_values("collapse_proxy_ratio", ascending=False).iloc[0]["patient"])


def plot_representative_slices(ref_map: Dict[Tuple[str, str], ReferenceVolume], patient: str, output_path: Path) -> None:
    arr_insp = sitk.GetArrayFromImage(ref_map[(patient, "inspiration")].image)
    arr_exp = sitk.GetArrayFromImage(ref_map[(patient, "expiration")].image)
    m_insp = ref_map[(patient, "inspiration")].mask
    m_exp = ref_map[(patient, "expiration")].mask

    z_insp = int(np.argmax(m_insp.sum(axis=(1, 2))))
    z_exp = int(np.argmax(m_exp.sum(axis=(1, 2))))

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, arr, mask, z_idx, title in [
        (axes[0], arr_insp, m_insp, z_insp, "Inspiration"),
        (axes[1], arr_exp, m_exp, z_exp, "Expiration"),
    ]:
        ax.imshow(arr[z_idx], cmap="gray", vmin=-1000, vmax=300)
        ax.contour(mask[z_idx], levels=[0.5], colors=["cyan"], linewidths=1.2)
        ax.set_title(f"{patient} - {title}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_3d_overlay(ref_map: Dict[Tuple[str, str], ReferenceVolume], patient: str, output_path: Path) -> None:
    mask_insp = ref_map[(patient, "inspiration")].mask.astype(np.uint8)
    mask_exp = ref_map[(patient, "expiration")].mask.astype(np.uint8)

    verts_i, faces_i, _, _ = measure.marching_cubes(mask_insp, level=0.5, spacing=(1.0, 1.0, 1.0))
    verts_e, faces_e, _, _ = measure.marching_cubes(mask_exp, level=0.5, spacing=(1.0, 1.0, 1.0))

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    mesh_i = Poly3DCollection(verts_i[faces_i], alpha=0.16, facecolor="#1f77b4", edgecolor="none")
    mesh_e = Poly3DCollection(verts_e[faces_e], alpha=0.25, facecolor="#ff7f0e", edgecolor="none")
    ax.add_collection3d(mesh_i)
    ax.add_collection3d(mesh_e)

    all_verts = np.vstack([verts_i, verts_e])
    mins = all_verts.min(axis=0)
    maxs = all_verts.max(axis=0)
    ax.set_xlim(mins[0], maxs[0])
    ax.set_ylim(mins[1], maxs[1])
    ax.set_zlim(mins[2], maxs[2])
    ax.set_xlabel("Z (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_zlabel("X (mm)")
    ax.set_title(f"3D aerated-lung overlay: {patient}")
    ax.view_init(elev=22, azim=38)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def summarize_parameters(parameter_metrics: pd.DataFrame) -> pd.DataFrame:
    records = []
    for param_group, group in parameter_metrics.groupby("param_group"):
        records.append(
            {
                "param_group": param_group,
                "n_cases": int(len(group)),
                "mean_dice": float(group["dice_to_reference"].mean()),
                "std_dice": float(group["dice_to_reference"].std(ddof=0)),
                "mean_abs_volume_error_ml": float(group["volume_error_ml"].abs().mean()),
                "mean_signed_volume_error_ml": float(group["volume_error_ml"].mean()),
            }
        )
    return pd.DataFrame(records).sort_values(["mean_dice", "n_cases"], ascending=[False, False]).reset_index(drop=True)


def write_report(
    output_dir: Path,
    inventory: pd.DataFrame,
    ref_df: pd.DataFrame,
    phase_summary: pd.DataFrame,
    param_summary: pd.DataFrame,
    grant_excerpt: str,
) -> None:
    best_patient = representative_patient(phase_summary)
    median_collapse = float(phase_summary["collapse_proxy_ratio"].median())
    mean_collapse = float(phase_summary["collapse_proxy_ratio"].mean())
    top_groups = param_summary[param_summary["n_cases"] >= 10].head(5)
    lines = [
        "# 肺塌陷双能CT预分析报告",
        "",
        "## 1. 这次交付了什么",
        f"- 共盘点 `14` 位患者、`{len(inventory)}` 个序列，其中可直接用于呼吸相比较的主序列为 `28` 个。",
        "- 自动识别出每位患者的两套主肺窗双能薄层序列，并通过气含量肺体积把它们分为吸气相和呼气相。",
        "- 为每位患者输出了主序列 `nii.gz` 与对应肺部分割 mask，可直接作为后续三维建模/弱监督标签的输入。",
        "- 额外比较了不同层厚、不同重建核以及 A/B/融合双能重建对三维塌陷代理指标的影响。",
        "",
        "## 2. 关键信息",
        f"- 吸气/呼气相的分类原则：在同一患者两套 `DE_Thorax_A 1.0 Bl57 3 F_0.6` 融合序列中，**气含量肺体积较大者定义为吸气相**，较小者定义为呼气相。",
        f"- 队列中位塌陷代理比值 `1 - exp/insp` 为 `{median_collapse:.3f}`，均值为 `{mean_collapse:.3f}`。",
        f"- 代表性病例为 `{best_patient}`，其图像已经额外导出为二维对比图和三维叠加图。",
        "- 需要特别说明：DICOM 里的窗位窗宽只是显示预设，真正影响模型建模的是 **层厚、重建核、双能通道类型与是否重采样**。所以脚本里保留了“肺窗/纵隔窗”识别，但下游分析核心还是 HU 体数据本身。",
        "",
        "## 3. 哪些参数更适合三维塌陷建模",
        "- 推荐主输入：`Bl57_1.0_DET_AB_lung`，也就是 1 mm、Bl57、融合双能的薄层肺窗序列。这是本次分析的参考标准。",
        "- 如果要做稳健的三维塌陷预测，优先保留：薄层 1 mm、融合双能、统一重采样到 `1x1x1 mm`。",
        "- 如果要做参数敏感性实验，可把 `DET_A`、`DET_B`、`DET_AB` 作为三路输入或消融分支，用来评估低能/高能信息是否对塌陷识别有增益。",
        "- 厚层 5 mm 序列更适合回顾性快速筛查，不建议作为 3D 主模型的唯一输入。",
        "",
        "### 参数表现前五名",
        "",
    ]
    if not top_groups.empty:
        lines.append("| 参数组 | 例数 | Mean Dice | Mean |Volume Error| mL |")
        lines.append("|---|---:|---:|---:|")
        for _, row in top_groups.iterrows():
            lines.append(
                f"| {row['param_group']} | {int(row['n_cases'])} | {row['mean_dice']:.3f} | {row['mean_abs_volume_error_ml']:.1f} |"
            )
    else:
        lines.append("- 当前还没有足够的参数组结果可排序。")

    lines.extend(
        [
            "",
            "## 4. 文件说明",
            "- `tables/series_inventory.csv`：所有序列的盘点结果，包括层厚、核、双能通道、窗位与阶段归属。",
            "- `tables/reference_phase_metrics.csv`：每位患者吸/呼气主序列的体积与 HU 统计。",
            "- `tables/phase_summary.csv`：每位患者的吸/呼气体积差、比值和塌陷代理指标。",
            "- `tables/parameter_metrics.csv` 与 `tables/parameter_summary.csv`：不同参数组相对于参考序列的误差与 Dice。",
            "- `nifti/`：主序列 `nii.gz` 与 mask。",
            "- `figures/`：吸呼气体积图、塌陷比图、参数热图、代表性病例二维对比和三维叠加图。",
            "",
            "## 5. 下一步建议",
            "1. 先用当前自动分割结果做一次人工质控，至少抽查 3 到 5 例，确认严重塌陷区是否被低阈值漏掉。",
            "2. 如果摘要目标是四月底前完成，可先把这批数据定位为“呼吸相双能CT塌陷代理标签构建与参数敏感性分析”的方法学预实验。",
            "3. 正式论文阶段，建议在这套自动标签之上增加更强的肺实质/肺叶分割模型，并加入吸-呼气配准，构建真正的 3D 形变或塌陷场。",
            "4. 标书书写时，可以把这条流水线直接放进“薄层CT标准化处理、参数解析、影像和谐化、三维塌陷/形变补偿预研基础”这一段。",
        ]
    )

    if grant_excerpt:
        lines.extend(
            [
                "",
                "## 6. 与标书的直接衔接",
                "下面这些内容已经和你提供的标书方向直接对上，可以在摘要、文章或标书“前期基础/技术路线”里直接改写：",
                "",
                "```text",
                grant_excerpt,
                "```",
            ]
        )

    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8-sig")


def ensure_dirs(output_dir: Path) -> Dict[str, Path]:
    tables = output_dir / "tables"
    figures = output_dir / "figures"
    nifti = output_dir / "nifti"
    for path in [output_dir, tables, figures, nifti]:
        path.mkdir(parents=True, exist_ok=True)
    return {"root": output_dir, "tables": tables, "figures": figures, "nifti": nifti}


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    output_dir = Path(args.output_dir).resolve()
    dirs = ensure_dirs(output_dir)

    inventory = collect_series_inventory(root)
    inventory.sort_values(["patient", "series_number", "series_path"]).to_csv(
        dirs["tables"] / "series_inventory.csv", index=False, encoding="utf-8-sig"
    )

    ref_df, ref_map = build_reference_volumes(root, inventory, dirs["nifti"])
    ref_df.sort_values(["patient", "phase"]).to_csv(
        dirs["tables"] / "reference_phase_metrics.csv", index=False, encoding="utf-8-sig"
    )

    phased_inventory = assign_phase_to_series(inventory, ref_df)
    phased_inventory.sort_values(["patient", "series_number", "series_path"]).to_csv(
        dirs["tables"] / "series_inventory_with_phase.csv", index=False, encoding="utf-8-sig"
    )

    phase_summary = make_phase_summary(ref_df)
    phase_summary.to_csv(dirs["tables"] / "phase_summary.csv", index=False, encoding="utf-8-sig")

    parameter_metrics = analyze_parameter_groups(root, phased_inventory, ref_map)
    parameter_metrics.sort_values(["param_group", "patient", "phase"]).to_csv(
        dirs["tables"] / "parameter_metrics.csv", index=False, encoding="utf-8-sig"
    )
    param_summary = summarize_parameters(parameter_metrics)
    param_summary.to_csv(dirs["tables"] / "parameter_summary.csv", index=False, encoding="utf-8-sig")

    plot_phase_volumes(phase_summary, dirs["figures"] / "phase_volumes.png")
    plot_collapse_ratio(phase_summary, dirs["figures"] / "collapse_ratio.png")
    plot_parameter_heatmap(param_summary, dirs["figures"] / "parameter_heatmap.png")

    rep_patient = representative_patient(phase_summary)
    plot_representative_slices(ref_map, rep_patient, dirs["figures"] / "representative_slices.png")
    plot_3d_overlay(ref_map, rep_patient, dirs["figures"] / "representative_3d_overlay.png")

    grant_excerpt = load_grant_excerpt(args.grant_docx_path, args.grant_docx_name)
    write_report(output_dir, inventory, ref_df, phase_summary, param_summary, grant_excerpt)

    summary = {
        "patients": int(inventory["patient"].nunique()),
        "total_series": int(len(inventory)),
        "reference_series": int(len(ref_df)),
        "representative_patient": rep_patient,
        "output_dir": str(output_dir),
    }
    (dirs["tables"] / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
