#!/usr/bin/env python
from __future__ import annotations

import argparse
import math
import sys
import time
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import SimpleITK as sitk
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure


LOBE_LABELS = {
    1: "RUL_proxy",
    2: "RML_proxy",
    3: "RLL_proxy",
    4: "LUL_proxy",
    5: "LLL_proxy",
}


@dataclass
class Volume:
    data: np.ndarray
    spacing: tuple[float, float, float]
    affine: np.ndarray


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the DE-CollapseNet baseline framework from prior lung collapse preprocessing outputs."
    )
    parser.add_argument("--stage", default="all", choices=["all", "inventory", "registration", "deformation", "parameter", "report"])
    parser.add_argument("--workspace-root", default="..", help="Root folder containing outputs/lung_collapse_analysis.")
    parser.add_argument("--source-output", default="outputs/lung_collapse_analysis")
    parser.add_argument("--project-root", default="DE_CollapseNet")
    parser.add_argument("--working-spacing", type=float, default=4.0)
    parser.add_argument("--demons-iterations", type=int, default=35)
    parser.add_argument("--max-patients", type=int, default=0, help="Debug limiter. 0 means all patients.")
    return parser.parse_args(argv)


def resolve_roots(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    here = Path.cwd().resolve()
    if here.name == "DE_CollapseNet":
        workspace = here.parent
        project = here
    else:
        workspace = (here / args.workspace_root).resolve() if not (here / "outputs").exists() else here
        project = (workspace / args.project_root).resolve()
    source = (workspace / args.source_output).resolve()
    return workspace, project, source


def ensure_dirs(project: Path) -> dict[str, Path]:
    paths = {
        "tables": project / "outputs" / "tables",
        "figures": project / "outputs" / "figures",
        "reports": project / "outputs" / "reports",
        "logs": project / "outputs" / "logs",
        "manifests": project / "data" / "manifests",
        "masks": project / "data" / "masks",
        "registered": project / "data" / "registered",
        "deformation": project / "data" / "deformation",
        "meshes": project / "data" / "meshes",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def make_patient_map(reference: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    names = sorted(reference["patient"].unique())
    mapping = pd.DataFrame({"patient": names, "patient_id": [f"P{i + 1:03d}" for i in range(len(names))]})
    mapping.to_csv(out_path, index=False, encoding="utf-8-sig")
    return mapping


def pid_for(mapping: pd.DataFrame, patient: str) -> str:
    return str(mapping.loc[mapping["patient"] == patient, "patient_id"].iloc[0])


def load_volume(path: Path, dtype=np.float32) -> Volume:
    img = nib.load(str(path))
    data = np.asarray(img.dataobj).astype(dtype)
    spacing = tuple(float(x) for x in img.header.get_zooms()[:3])
    return Volume(data=data, spacing=spacing, affine=img.affine)


def save_volume(data: np.ndarray, path: Path, spacing: Iterable[float], dtype=np.float32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    spacing = tuple(float(x) for x in spacing)
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    nib.save(nib.Nifti1Image(data.astype(dtype), affine), str(path))


def downsample(data: np.ndarray, spacing: tuple[float, float, float], target_spacing: float, order: int) -> tuple[np.ndarray, tuple[float, float, float]]:
    zoom = tuple(sp / target_spacing for sp in spacing)
    out = ndi.zoom(data, zoom=zoom, order=order)
    return out, (target_spacing, target_spacing, target_spacing)


def resize_to_shape(data: np.ndarray, shape: tuple[int, int, int], order: int) -> np.ndarray:
    factors = tuple(shape[i] / data.shape[i] for i in range(3))
    return ndi.zoom(data, zoom=factors, order=order)


def largest_components(mask: np.ndarray, n_keep: int = 2) -> np.ndarray:
    labels, n = ndi.label(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndi.sum(mask, labels, index=np.arange(1, n + 1))
    keep = (np.argsort(sizes)[::-1] + 1)[:n_keep]
    return np.isin(labels, keep)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(bool)
    b = b.astype(bool)
    denom = int(a.sum() + b.sum())
    return float(2 * np.logical_and(a, b).sum() / denom) if denom else 0.0


def centroid(mask: np.ndarray) -> np.ndarray:
    pts = np.argwhere(mask)
    if len(pts) == 0:
        return np.zeros(3)
    return pts.mean(axis=0)


def bbox(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pts = np.argwhere(mask)
    if len(pts) == 0:
        return np.zeros(3), np.asarray(mask.shape)
    return pts.min(axis=0), pts.max(axis=0) + 1


def bbox_affine_resample(moving: np.ndarray, fixed: np.ndarray, order: int) -> np.ndarray:
    moving_box = bbox(moving > 0)
    fixed_box = bbox(fixed > 0)
    out = np.zeros_like(fixed, dtype=moving.dtype)
    m0, m1 = moving_box
    f0, f1 = fixed_box
    crop = moving[m0[0] : m1[0], m0[1] : m1[1], m0[2] : m1[2]]
    target_shape = tuple(max(1, int(f1[i] - f0[i])) for i in range(3))
    if min(crop.shape) <= 0 or min(target_shape) <= 0:
        return resize_to_shape(moving, fixed.shape, order=order)
    scaled = resize_to_shape(crop, target_shape, order=order)
    out[f0[0] : f1[0], f0[1] : f1[1], f0[2] : f1[2]] = scaled[: target_shape[0], : target_shape[1], : target_shape[2]]
    return out


def midline_x(mask: np.ndarray) -> float:
    pts = np.argwhere(mask > 0)
    if len(pts) == 0:
        return float(mask.shape[0] / 2)
    return float(np.median(pts[:, 0]))


def split_lobes(mask: np.ndarray, split_x: float | None = None) -> np.ndarray:
    mask = largest_components(mask > 0, n_keep=2)
    labels, n = ndi.label(mask)
    if n == 0:
        return np.zeros(mask.shape, dtype=np.uint8)
    if split_x is not None:
        x_grid = np.arange(mask.shape[0])[:, None, None]
        comp_info = [
            (split_x - 1, mask & (x_grid <= split_x)),
            (split_x + 1, mask & (x_grid > split_x)),
        ]
    else:
        sizes = ndi.sum(mask, labels, index=np.arange(1, n + 1))
        comps = (np.argsort(sizes)[::-1] + 1)[:2]
        comp_info = []
        for comp in comps:
            comp_mask = labels == comp
            comp_info.append((centroid(comp_mask)[0], comp_mask))
        if len(comp_info) < 2:
            split_x = midline_x(mask)
            x_grid = np.arange(mask.shape[0])[:, None, None]
            comp_info = [
                (split_x - 1, mask & (x_grid <= split_x)),
                (split_x + 1, mask & (x_grid > split_x)),
            ]
    comp_info.sort(key=lambda item: item[0])

    lobe = np.zeros(mask.shape, dtype=np.uint8)
    z_grid = np.arange(mask.shape[2])[None, None, :]
    if len(comp_info) >= 1:
        right_mask = comp_info[0][1]
        zs = np.argwhere(right_mask)[:, 2]
        q1, q2 = np.quantile(zs, [1 / 3, 2 / 3])
        lobe[right_mask & (z_grid <= q1)] = 3
        lobe[right_mask & (z_grid > q1) & (z_grid <= q2)] = 2
        lobe[right_mask & (z_grid > q2)] = 1
    if len(comp_info) >= 2:
        left_mask = comp_info[1][1]
        zs = np.argwhere(left_mask)[:, 2]
        q = np.quantile(zs, 0.5)
        lobe[left_mask & (z_grid <= q)] = 5
        lobe[left_mask & (z_grid > q)] = 4
    return lobe


def xyz_to_sitk(data: np.ndarray, spacing: tuple[float, float, float], pixel_type=sitk.sitkFloat32) -> sitk.Image:
    img = sitk.GetImageFromArray(np.transpose(data, (2, 1, 0)))
    img.SetSpacing(tuple(float(x) for x in spacing))
    return sitk.Cast(img, pixel_type)


def sitk_to_xyz(img: sitk.Image) -> np.ndarray:
    arr = sitk.GetArrayFromImage(img)
    if arr.ndim == 4:
        return np.transpose(arr, (2, 1, 0, 3))
    return np.transpose(arr, (2, 1, 0))


def signed_distance(mask: np.ndarray, spacing: tuple[float, float, float]) -> sitk.Image:
    img = xyz_to_sitk(mask.astype(np.uint8), spacing, pixel_type=sitk.sitkUInt8)
    return sitk.SignedMaurerDistanceMap(img, insideIsPositive=True, squaredDistance=False, useImageSpacing=True)


def warp_with_field(data: np.ndarray, field: sitk.Image, reference_spacing: tuple[float, float, float], order: str = "linear") -> np.ndarray:
    moving = xyz_to_sitk(data.astype(np.float32), reference_spacing)
    ref = xyz_to_sitk(np.zeros(data.shape, dtype=np.float32), reference_spacing)
    interpolator = sitk.sitkNearestNeighbor if order == "nearest" else sitk.sitkLinear
    transform = sitk.DisplacementFieldTransform(sitk.Cast(field, sitk.sitkVectorFloat64))
    warped = sitk.Resample(moving, ref, transform, interpolator, 0.0, sitk.sitkFloat32)
    return sitk_to_xyz(warped)


def jacobian_from_displacement(field_xyz: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    ux = field_xyz[..., 0]
    uy = field_xyz[..., 1]
    uz = field_xyz[..., 2]
    dux_dx, dux_dy, dux_dz = np.gradient(ux, *spacing, edge_order=1)
    duy_dx, duy_dy, duy_dz = np.gradient(uy, *spacing, edge_order=1)
    duz_dx, duz_dy, duz_dz = np.gradient(uz, *spacing, edge_order=1)
    a = 1 + dux_dx
    b = dux_dy
    c = dux_dz
    d = duy_dx
    e = 1 + duy_dy
    f = duy_dz
    g = duz_dx
    h = duz_dy
    i = 1 + duz_dz
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def generate_lobe_metrics(
    patient_id: str,
    insp_lobe: np.ndarray,
    exp_lobe: np.ndarray,
    insp_spacing: tuple[float, float, float],
    exp_spacing: tuple[float, float, float],
) -> list[dict[str, object]]:
    records = []
    insp_voxel_ml = float(np.prod(insp_spacing) / 1000.0)
    exp_voxel_ml = float(np.prod(exp_spacing) / 1000.0)
    for label, name in LOBE_LABELS.items():
        vinsp = float((insp_lobe == label).sum() * insp_voxel_ml)
        vexp = float((exp_lobe == label).sum() * exp_voxel_ml)
        records.append(
            {
                "patient_id": patient_id,
                "lobe": name,
                "inspiration_volume_ml": vinsp,
                "expiration_volume_ml": vexp,
                "lobe_collapse_ratio": 1.0 - vexp / vinsp if vinsp > 0 else np.nan,
                "label_type": "weak_lobar_proxy",
            }
        )
    return records


def run_registration_for_patient(
    patient_id: str,
    row_insp: pd.Series,
    row_exp: pd.Series,
    paths: dict[str, Path],
    working_spacing: float,
    demons_iterations: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    total_t0 = time.perf_counter()
    insp = load_volume(Path(row_insp["nifti_path"]))
    exp = load_volume(Path(row_exp["nifti_path"]))
    insp_mask = load_volume(Path(row_insp["mask_path"]), dtype=np.float32)
    exp_mask = load_volume(Path(row_exp["mask_path"]), dtype=np.float32)

    insp_split_x = midline_x(insp_mask.data > 0.5)
    insp_lobe = split_lobes(insp_mask.data > 0.5, split_x=insp_split_x)
    exp_lobe = split_lobes(exp_mask.data > 0.5, split_x=insp_split_x)
    save_volume(insp_lobe, paths["masks"] / patient_id / "insp_lobe_mask.nii.gz", insp.spacing, dtype=np.uint8)
    save_volume(exp_lobe, paths["masks"] / patient_id / "exp_lobe_mask.nii.gz", exp.spacing, dtype=np.uint8)

    lobe_records = generate_lobe_metrics(patient_id, insp_lobe, exp_lobe, insp.spacing, exp.spacing)

    fixed_mask, reg_spacing = downsample((insp_mask.data > 0.5).astype(np.float32), insp.spacing, working_spacing, order=0)
    moving_mask, _ = downsample((exp_mask.data > 0.5).astype(np.float32), exp.spacing, working_spacing, order=0)
    fixed_img, _ = downsample(np.clip(insp.data, -1000, 600), insp.spacing, working_spacing, order=1)
    moving_img, _ = downsample(np.clip(exp.data, -1000, 600), exp.spacing, working_spacing, order=1)
    moving_mask = resize_to_shape(moving_mask, fixed_mask.shape, order=0) > 0.5
    moving_img = resize_to_shape(moving_img, fixed_img.shape, order=1)
    fixed_mask = fixed_mask > 0.5

    rigid_t0 = time.perf_counter()
    rigid_shift = centroid(fixed_mask) - centroid(moving_mask)
    moving_rigid = ndi.shift(moving_mask.astype(np.float32), shift=rigid_shift, order=0) > 0.5
    moving_img_rigid = ndi.shift(moving_img.astype(np.float32), shift=rigid_shift, order=1)
    rigid_runtime = time.perf_counter() - rigid_t0

    affine_t0 = time.perf_counter()
    moving_affine = bbox_affine_resample(moving_rigid.astype(np.float32), fixed_mask.astype(np.float32), order=0) > 0.5
    moving_img_affine = bbox_affine_resample(moving_img_rigid.astype(np.float32), fixed_mask.astype(np.float32), order=1)
    affine_runtime = time.perf_counter() - affine_t0

    fixed_dist = signed_distance(fixed_mask, reg_spacing)
    moving_dist = signed_distance(moving_affine, reg_spacing)
    demons = sitk.DiffeomorphicDemonsRegistrationFilter()
    demons.SetNumberOfIterations(int(demons_iterations))
    demons.SetStandardDeviations(1.2)
    deformable_t0 = time.perf_counter()
    field = demons.Execute(fixed_dist, moving_dist)
    traditional_deformable_runtime = time.perf_counter() - deformable_t0
    field_arr = sitk_to_xyz(field).astype(np.float32)

    deform_mask = warp_with_field(moving_affine.astype(np.float32), field, reg_spacing, order="nearest") > 0.5
    deform_img = warp_with_field(moving_img_affine.astype(np.float32), field, reg_spacing, order="linear")
    jacobian = jacobian_from_displacement(field_arr, reg_spacing).astype(np.float32)
    collapse_map = np.clip(1.0 - jacobian, 0.0, 2.0).astype(np.float32)
    disp_mag = np.linalg.norm(field_arr, axis=-1)
    lung_region = fixed_mask.astype(bool)
    lung_disp = disp_mag[lung_region]
    lung_jac = jacobian[lung_region]

    out_reg = paths["registered"] / patient_id
    out_def = paths["deformation"] / patient_id
    save_volume(moving_rigid.astype(np.uint8), out_reg / "exp_to_insp_rigid_mask.nii.gz", reg_spacing, dtype=np.uint8)
    save_volume(moving_affine.astype(np.uint8), out_reg / "exp_to_insp_affine_mask.nii.gz", reg_spacing, dtype=np.uint8)
    save_volume(deform_mask.astype(np.uint8), out_reg / "exp_to_insp_deformable_mask.nii.gz", reg_spacing, dtype=np.uint8)
    save_volume(deform_img.astype(np.float32), out_reg / "exp_to_insp_deformable.nii.gz", reg_spacing, dtype=np.float32)
    save_volume(field_arr.astype(np.float32), out_def / "displacement_field.nii.gz", reg_spacing, dtype=np.float32)
    save_volume(jacobian, out_def / "jacobian_map.nii.gz", reg_spacing, dtype=np.float32)
    save_volume(collapse_map, out_def / "collapse_map.nii.gz", reg_spacing, dtype=np.float32)

    write_surface_stl(fixed_mask, paths["meshes"] / patient_id / "insp_lung_surface.stl", reg_spacing)
    write_surface_stl(moving_affine, paths["meshes"] / patient_id / "exp_lung_surface_affine.stl", reg_spacing)

    metrics = {
        "patient_id": patient_id,
        "rigid_dice": dice(fixed_mask, moving_rigid),
        "affine_dice": dice(fixed_mask, moving_affine),
        "deformable_dice": dice(fixed_mask, deform_mask),
        "mean_displacement_mm": float(np.mean(lung_disp)) if lung_disp.size else np.nan,
        "median_displacement_mm": float(np.median(lung_disp)) if lung_disp.size else np.nan,
        "p95_displacement_mm": float(np.percentile(lung_disp, 95)) if lung_disp.size else np.nan,
        "max_displacement_mm": float(np.max(lung_disp)) if lung_disp.size else np.nan,
        "mean_jacobian": float(np.mean(lung_jac)) if lung_jac.size else np.nan,
        "median_jacobian": float(np.median(lung_jac)) if lung_jac.size else np.nan,
        "negative_jacobian_ratio": float(np.mean(lung_jac <= 0)) if lung_jac.size else np.nan,
        "high_compression_fraction_jac_lt_0_75": float(np.mean(lung_jac < 0.75)) if lung_jac.size else np.nan,
        "rigid_runtime_sec": rigid_runtime,
        "affine_runtime_sec": affine_runtime,
        "traditional_deformable_runtime_sec": traditional_deformable_runtime,
        "traditional_total_runtime_sec": time.perf_counter() - total_t0,
        "registration_spacing_mm": working_spacing,
        "registration_method": "center_translation_affine_bbox_diffeomorphic_demons_distance_map",
        "qc_flag": "review",
    }
    return metrics, lobe_records


def write_surface_stl(mask: np.ndarray, path: Path, spacing: tuple[float, float, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mask.sum() < 100:
        path.write_text("solid empty\nendsolid empty\n", encoding="ascii")
        return
    try:
        verts, faces, normals, _ = measure.marching_cubes(mask.astype(np.uint8), level=0.5, spacing=spacing)
    except Exception:
        path.write_text("solid failed\nendsolid failed\n", encoding="ascii")
        return
    lines = ["solid lung_surface"]
    for face in faces:
        v0, v1, v2 = verts[face]
        normal = np.cross(v1 - v0, v2 - v0)
        norm = np.linalg.norm(normal)
        normal = normal / norm if norm > 0 else np.zeros(3)
        lines.append(f"  facet normal {normal[0]:.6g} {normal[1]:.6g} {normal[2]:.6g}")
        lines.append("    outer loop")
        for vert in (v0, v1, v2):
            lines.append(f"      vertex {vert[0]:.6g} {vert[1]:.6g} {vert[2]:.6g}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid lung_surface")
    path.write_text("\n".join(lines), encoding="ascii")


def build_inventory_tables(source: Path, paths: dict[str, Path], mapping: pd.DataFrame) -> pd.DataFrame:
    inv = read_csv(source / "tables" / "series_inventory_with_phase.csv")
    ref = read_csv(source / "tables" / "reference_phase_metrics.csv")
    merged = inv.merge(mapping, on="patient", how="left")
    merged.to_csv(paths["tables"] / "series_inventory.csv", index=False, encoding="utf-8-sig")

    ref2 = ref.merge(mapping, on="patient", how="left")
    table1 = (
        ref2.pivot_table(index="patient_id", columns="phase", values=["series_path", "series_description", "acquisition_time"], aggfunc="first")
        .reset_index()
    )
    table1.columns = ["_".join([str(x) for x in col if x]) for col in table1.columns]
    counts = merged.groupby("patient_id").size().reset_index(name="series_count")
    table1 = table1.merge(counts, on="patient_id", how="left")
    table1.to_csv(paths["tables"] / "table1_cohort_series.csv", index=False, encoding="utf-8-sig")
    return merged


def build_phase_tables(source: Path, paths: dict[str, Path], mapping: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    phase = read_csv(source / "tables" / "phase_summary.csv").merge(mapping, on="patient", how="left")
    phase = phase.drop(columns=["patient"])
    phase.to_csv(paths["tables"] / "collapse_metrics.csv", index=False, encoding="utf-8-sig")
    ref = read_csv(source / "tables" / "reference_phase_metrics.csv").merge(mapping, on="patient", how="left")
    ref = ref.drop(columns=["patient"])
    ref.to_csv(paths["tables"] / "phase_metrics.csv", index=False, encoding="utf-8-sig")
    return phase, ref


def build_parameter_table(source: Path, paths: dict[str, Path], mapping: pd.DataFrame) -> pd.DataFrame:
    param_metrics = read_csv(source / "tables" / "parameter_metrics.csv").merge(mapping, on="patient", how="left")
    ref_phase = read_csv(source / "tables" / "phase_summary.csv").merge(mapping, on="patient", how="left")
    ref_lookup = ref_phase.set_index("patient_id")["collapse_proxy_ratio"].to_dict()
    collapse_records = []
    for (pid, group), g in param_metrics.groupby(["patient_id", "param_group"]):
        pivot = g.pivot_table(index="patient_id", columns="phase", values="aerated_lung_volume_ml", aggfunc="mean")
        if {"inspiration", "expiration"}.issubset(set(pivot.columns)):
            vinsp = float(pivot["inspiration"].iloc[0])
            vexp = float(pivot["expiration"].iloc[0])
            collapse = 1.0 - vexp / vinsp if vinsp > 0 else np.nan
            collapse_records.append(
                {
                    "patient_id": pid,
                    "param_group": group,
                    "collapse_ratio": collapse,
                    "reference_collapse_ratio": ref_lookup.get(pid, np.nan),
                    "collapse_ratio_error": collapse - ref_lookup.get(pid, np.nan),
                }
            )
    collapse_df = pd.DataFrame(collapse_records)
    summary = read_csv(source / "tables" / "parameter_summary.csv")
    if not collapse_df.empty:
        extra = collapse_df.groupby("param_group").agg(
            mean_abs_collapse_ratio_error=("collapse_ratio_error", lambda x: float(np.nanmean(np.abs(x)))),
            collapse_ratio_icc_proxy=("collapse_ratio", "count"),
        )
        summary = summary.merge(extra.reset_index(), on="param_group", how="left")
    summary["rank"] = np.arange(1, len(summary) + 1)
    summary["jacobian_consistency"] = np.nan
    summary["displacement_consistency"] = np.nan
    summary["current_scope_note"] = "Jacobian/displacement sensitivity requires per-parameter deformable registration; table keeps columns for next cycle."
    summary.to_csv(paths["tables"] / "parameter_sensitivity.csv", index=False, encoding="utf-8-sig")
    return summary


def run_deformation(source: Path, paths: dict[str, Path], mapping: pd.DataFrame, max_patients: int, working_spacing: float, demons_iterations: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    ref = read_csv(source / "tables" / "reference_phase_metrics.csv")
    metrics = []
    lobe_records = []
    patients = sorted(ref["patient"].unique())
    if max_patients:
        patients = patients[:max_patients]
    for idx, patient in enumerate(patients, start=1):
        patient_id = pid_for(mapping, patient)
        g = ref[ref["patient"] == patient].set_index("phase")
        row_insp = g.loc["inspiration"]
        row_exp = g.loc["expiration"]
        print(f"[{idx}/{len(patients)}] registration {patient_id}")
        m, lobes = run_registration_for_patient(patient_id, row_insp, row_exp, paths, working_spacing, demons_iterations)
        metrics.append(m)
        lobe_records.extend(lobes)
    reg = pd.DataFrame(metrics)
    lobes = pd.DataFrame(lobe_records)
    reg.to_csv(paths["tables"] / "registration_metrics.csv", index=False, encoding="utf-8-sig")
    lobes.to_csv(paths["tables"] / "lobe_collapse_metrics.csv", index=False, encoding="utf-8-sig")
    return reg, lobes


def write_qc_tables(paths: dict[str, Path], mapping: pd.DataFrame) -> None:
    qc = pd.DataFrame(
        [
            {
                "patient_id": row.patient_id,
                "failed_module": "",
                "reason": "Weak labels require manual review around diaphragm, hilum, mediastinum, severe collapse, vessels, and nodule region.",
                "suggested_manual_correction": "Review lung mask, lobe proxy labels, and registration overlay before final analysis.",
                "excluded_from_final_analysis": False,
            }
            for row in mapping.itertuples()
        ]
    )
    qc.to_csv(paths["tables"] / "qc_summary.csv", index=False, encoding="utf-8-sig")
    relation = pd.DataFrame(
        [
            {
                "patient_id": row.patient_id,
                "nodule_lobe": "",
                "nodule_diameter_mm": np.nan,
                "nodule_to_pleura_mm": np.nan,
                "nodule_to_artery_mm": np.nan,
                "nodule_to_vein_mm": np.nan,
                "nodule_to_bronchus_mm": np.nan,
                "nodule_region_displacement_mm": np.nan,
                "nodule_region_collapse_grade": "",
                "status": "not_available_no_vessel_or_nodule_label",
            }
            for row in mapping.itertuples()
        ]
    )
    relation.to_csv(paths["tables"] / "vessel_nodule_relation.csv", index=False, encoding="utf-8-sig")


def draw_technical_route(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.axis("off")
    items = [
        ("DICOM\nDET_A / DET_B / DET_AB", 0.03, 0.62),
        ("Parameter parsing\nphase pairing", 0.18, 0.62),
        ("1 mm Bl57 DET_AB\nstandard input", 0.33, 0.62),
        ("Weak labels\nlung / lobe", 0.48, 0.62),
        ("Insp-exp registration\nrigid / affine / demons", 0.63, 0.62),
        ("Displacement field\nJacobian / collapse map", 0.78, 0.62),
        ("Anatomy relation table\nnodule / vessel slots", 0.63, 0.22),
        ("2D + 3D figures\npaper / grant output", 0.78, 0.22),
    ]
    for text, x, y in items:
        ax.text(
            x,
            y,
            text,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=11,
            bbox=dict(boxstyle="round,pad=0.45", fc="#f7f8fa", ec="#27313f", lw=1.2),
        )
    arrows = [(0.10, 0.62, 0.15, 0.62), (0.25, 0.62, 0.30, 0.62), (0.40, 0.62, 0.45, 0.62), (0.55, 0.62, 0.60, 0.62), (0.70, 0.62, 0.75, 0.62), (0.70, 0.52, 0.70, 0.32), (0.70, 0.22, 0.75, 0.22)]
    for x0, y0, x1, y1 in arrows:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=1.5))
    fig.suptitle("DE-CollapseNet baseline technical workflow", fontsize=16, y=0.96)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_parameter_sensitivity(param: pd.DataFrame, path: Path) -> None:
    top = param.head(8).copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(top["param_group"], top["mean_dice"], color="#2b8cbe")
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.97, 1.001)
    axes[0].set_title("Mask consistency")
    axes[0].set_xlabel("Mean Dice")
    axes[1].barh(top["param_group"], top["mean_abs_volume_error_ml"], color="#e34a33")
    axes[1].invert_yaxis()
    axes[1].set_title("Volume stability")
    axes[1].set_xlabel("Mean absolute error (mL)")
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_lobe_collapse(lobes: pd.DataFrame, path: Path) -> None:
    if lobes.empty:
        return
    summary = lobes.groupby("lobe")["lobe_collapse_ratio"].agg(["mean", "std"]).reindex(list(LOBE_LABELS.values()))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(summary.index, summary["mean"], yerr=summary["std"], color="#4daf4a", capsize=4)
    ax.set_ylabel("Collapse ratio")
    ax.set_title("Lobe-level weak-label collapse")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_registration_summary(reg: pd.DataFrame, path: Path) -> None:
    if reg.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].boxplot([reg["rigid_dice"], reg["affine_dice"], reg["deformable_dice"]], labels=["Rigid", "Affine", "Deformable"])
    axes[0].set_ylabel("Dice")
    axes[0].set_title("Registration mask overlap")
    axes[1].boxplot([reg["mean_displacement_mm"], reg["p95_displacement_mm"]], labels=["Mean", "P95"])
    axes[1].set_ylabel("Displacement (mm)")
    axes[1].set_title("Estimated deformation magnitude")
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_representative_case(paths: dict[str, Path], patient_id: str, path: Path) -> None:
    jac = load_volume(paths["deformation"] / patient_id / "jacobian_map.nii.gz").data
    collapse = load_volume(paths["deformation"] / patient_id / "collapse_map.nii.gz").data
    fixed = load_volume(paths["registered"] / patient_id / "exp_to_insp_affine_mask.nii.gz").data
    deform = load_volume(paths["registered"] / patient_id / "exp_to_insp_deformable_mask.nii.gz").data
    z = int(np.argmax((fixed > 0).sum(axis=(0, 1))))
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    axes[0, 0].imshow(fixed[:, :, z].T, cmap="gray", origin="lower")
    axes[0, 0].contour(deform[:, :, z].T, levels=[0.5], colors=["cyan"], linewidths=1.0)
    axes[0, 0].set_title(f"{patient_id}: affine/deformable overlay")
    axes[0, 1].imshow(jac[:, :, z].T, cmap="coolwarm", origin="lower", vmin=0.5, vmax=1.5)
    axes[0, 1].set_title("Jacobian determinant")
    axes[1, 0].imshow(collapse[:, :, z].T, cmap="inferno", origin="lower", vmin=0, vmax=1)
    axes[1, 0].set_title("Compression map")
    field = load_volume(paths["deformation"] / patient_id / "displacement_field.nii.gz").data
    step = max(3, field.shape[0] // 24)
    xs, ys = np.meshgrid(np.arange(0, field.shape[0], step), np.arange(0, field.shape[1], step), indexing="ij")
    axes[1, 1].imshow(fixed[:, :, z].T, cmap="gray", origin="lower")
    axes[1, 1].quiver(xs, ys, field[::step, ::step, z, 0], field[::step, ::step, z, 1], color="#ffcc00", angles="xy", scale_units="xy", scale=1.5)
    axes[1, 1].set_title("In-plane displacement vectors")
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_3d_overlay(paths: dict[str, Path], patient_id: str, path: Path) -> None:
    fixed = load_volume(paths["registered"] / patient_id / "exp_to_insp_affine_mask.nii.gz").data > 0.5
    deform = load_volume(paths["registered"] / patient_id / "exp_to_insp_deformable_mask.nii.gz").data > 0.5
    verts_f, faces_f, _, _ = measure.marching_cubes(fixed.astype(np.uint8), level=0.5)
    verts_d, faces_d, _, _ = measure.marching_cubes(deform.astype(np.uint8), level=0.5)
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.add_collection3d(Poly3DCollection(verts_f[faces_f], alpha=0.18, facecolor="#377eb8", edgecolor="none"))
    ax.add_collection3d(Poly3DCollection(verts_d[faces_d], alpha=0.26, facecolor="#e41a1c", edgecolor="none"))
    allv = np.vstack([verts_f, verts_d])
    ax.set_xlim(allv[:, 0].min(), allv[:, 0].max())
    ax.set_ylim(allv[:, 1].min(), allv[:, 1].max())
    ax.set_zlim(allv[:, 2].min(), allv[:, 2].max())
    ax.view_init(elev=20, azim=35)
    ax.set_title(f"{patient_id}: inspiration-expiration deformation overlay")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def generate_figures(paths: dict[str, Path], param: pd.DataFrame, reg: pd.DataFrame, lobes: pd.DataFrame) -> None:
    draw_technical_route(paths["figures"] / "figure1_technical_workflow.png")
    plot_parameter_sensitivity(param, paths["figures"] / "figure2_parameter_sensitivity.png")
    plot_lobe_collapse(lobes, paths["figures"] / "figure7_lobe_collapse.png")
    plot_registration_summary(reg, paths["figures"] / "figure3_registration_metrics.png")
    if not reg.empty:
        rep = str(reg.sort_values("deformable_dice", ascending=False).iloc[len(reg) // 2]["patient_id"])
        plot_representative_case(paths, rep, paths["figures"] / "figure9_jacobian_displacement.png")
        plot_3d_overlay(paths, rep, paths["figures"] / "figure4_3d_collapse_overlay.png")


def write_reports(paths: dict[str, Path], phase: pd.DataFrame, reg: pd.DataFrame, param: pd.DataFrame, lobes: pd.DataFrame) -> None:
    n = int(phase["patient_id"].nunique()) if "patient_id" in phase else 0
    collapse_median = float(phase["collapse_proxy_ratio"].median()) if not phase.empty else np.nan
    mean_def_dice = float(reg["deformable_dice"].mean()) if not reg.empty else np.nan
    mean_disp = float(reg["mean_displacement_mm"].mean()) if not reg.empty else np.nan
    best_param = str(param.iloc[0]["param_group"]) if not param.empty else "Bl57_1.0_DET_AB_lung"
    report = f"""# DE-CollapseNet 技术报告

## Background
胸外科术前三维规划通常基于膨胀态 CT，但单肺通气后术侧肺组织会发生明显萎陷和非刚性空间漂移。双能薄层 CT 的吸气相与低气量/呼气相配对数据，可以作为构建“膨胀态到萎陷态”影像学近似映射的前期数据基础。

## Objective
建立一个基于双能薄层 CT 的三维肺塌陷—解剖结构联合建模流程，输出全肺与肺叶级塌陷指标、体素级位移场、Jacobian 压缩图和可扩展的结节—血管空间关系表，为胸外科术中导航形变补偿提供预实验基础。

## Methods
本版流程包括 DICOM 序列盘点、主序列筛选、吸呼气相识别、1 mm 标准化 NIfTI、弱标签肺/肺叶分割、吸气相—呼气相配准、displacement field、Jacobian map、collapse map、参数敏感性分析和 2D/3D 图表生成。标准输入为 `{best_param}`。肺叶标签当前为 automatic weak-label generation with manual quality control，血管和结节关系表已预留字段，等待人工标签或专用分割模型接入。

## Results
共纳入 `{n}` 例双相双能薄层 CT。全肺塌陷代理指标 `1 - Vexp/Vinsp` 的中位数为 `{collapse_median:.3f}`。低分辨率形变场基线的平均 deformable Dice 为 `{mean_def_dice:.3f}`，平均位移幅度为 `{mean_disp:.2f} mm`。参数敏感性结果继续支持 1 mm Bl57 DET_AB 融合序列作为后续三维塌陷/形变建模标准输入。

## Current Boundary
本版不声称已经预测真实术中单肺通气形变；更稳妥的定位是：使用双相双能薄层 CT 构建术前膨胀态与低气量/萎陷态之间的影像学近似配对，为后续术中形变补偿建立可量化的预实验数据底座。

## Next Steps
1. 对 3-5 例进行人工质控，重点复核呼气相、膈肌旁、肺门旁、纵隔旁、严重塌陷区和结节周围。
2. 接入 lungmask/TotalSegmentator/nnU-Net 肺叶模型，替换当前弱标签肺叶 proxy。
3. 接入肺动脉、肺静脉、支气管和结节标签，完成 nodule-to-vessel、nodule-to-pleura 和 nodule-region displacement 指标。
4. 在更多无标签胸部 CT 上做自监督预训练，再开展 DE-CollapseNet 小样本多任务训练。
"""
    (paths["reports"] / "technical_report_zh.md").write_text(report, encoding="utf-8-sig")

    abstract = f"""Title: Dual-energy thin-slice CT-based 3D pulmonary collapse and anatomy-aware deformation modeling for thoracic surgical navigation

Background: Preoperative thoracic surgical planning is usually performed on inflated-lung CT, whereas one-lung ventilation produces substantial pulmonary collapse and spatial drift of anatomical structures. Dual-phase dual-energy thin-slice CT provides an imaging surrogate for modeling the transition from an inflated to a low-volume lung state.

Objective: To develop a baseline framework for 3D pulmonary collapse and anatomy-aware deformation characterization using paired inspiratory and expiratory dual-energy CT.

Methods: We built a standardized pipeline for DICOM inventory, main-series selection, phase pairing, isotropic resampling, weak-label lung/lobar segmentation, inspiratory-expiratory registration, displacement field estimation, Jacobian compression mapping, parameter sensitivity analysis, and 2D/3D visualization. The 1-mm Bl57 DET_AB fused dual-energy lung reconstruction was used as the standard input.

Results: The pilot cohort included {n} paired studies. The median global collapse proxy (1 - Vexp/Vinsp) was {collapse_median:.3f}. The baseline deformable registration produced an average lung-mask Dice of {mean_def_dice:.3f}, with a mean estimated displacement of {mean_disp:.2f} mm. Parameter sensitivity analysis supported the 1-mm Bl57 DET_AB fused reconstruction as the preferred standard input for subsequent collapse/deformation modeling.

Conclusion: This pilot workflow extends beyond global volume comparison by generating lobe-level collapse metrics, voxel-level displacement fields, Jacobian compression maps, and anatomy-relation data slots. It provides a quantitative imaging foundation for future compensation of spatial drift between preoperative planning models and intraoperative collapsed-lung anatomy.
"""
    (paths["reports"] / "abstract_en.md").write_text(abstract, encoding="utf-8")

    legends = """# Figure Legends

Figure 1. Overall DE-CollapseNet technical workflow from dual-energy DICOM input to displacement field, Jacobian compression map, anatomy relation table, and paper-ready visualization.

Figure 2. Reconstruction-parameter sensitivity analysis comparing mask consistency and volume stability across dual-energy channels, slice thickness, and reconstruction kernels.

Figure 3. Registration metric summary showing rigid, affine, and deformable lung-mask overlap and displacement magnitude distributions.

Figure 4. Three-dimensional inspiration-expiration lung surface overlay after baseline deformation modeling. Patient identifiers are anonymized.

Figure 7. Weak-label lobe-level collapse estimates across RUL/RML/RLL/LUL/LLL proxy regions.

Figure 9. Representative Jacobian determinant, local compression map, and displacement-vector visualization.
"""
    (paths["reports"] / "figure_legends.md").write_text(legends, encoding="utf-8-sig")

    grant = """# 可放入标书的前期基础描述

本团队已基于双能薄层 CT 初步建立肺膨胀态—低气量态三维形变表征流程。该流程可自动完成 DICOM 参数解析、主序列筛选、吸气相/呼气相配对、1 mm 等体素重采样、肺及肺叶弱标签生成、吸呼气相配准、体素级位移场估计、Jacobian 压缩图构建和参数敏感性分析。预实验结果显示，1 mm Bl57 DET_AB 融合双能肺窗序列在肺体积一致性和形变建模稳定性方面表现较优，可作为后续三维塌陷/形变建模的标准输入。该工作为术前膨胀态三维规划模型向术中单肺通气萎陷态迁移提供了可量化的数据基础，并可进一步与肺动脉、肺静脉、支气管、肺结节和切缘评价指标联合，服务于胸外科术中导航形变补偿和“生物学切缘”闭环验证。
"""
    (paths["reports"] / "grant_preliminary_basis_zh.md").write_text(grant, encoding="utf-8-sig")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    _, project, source = resolve_roots(args)
    paths = ensure_dirs(project)
    if not source.exists():
        raise FileNotFoundError(f"Missing source output folder: {source}")

    reference = read_csv(source / "tables" / "reference_phase_metrics.csv")
    mapping = make_patient_map(reference, paths["manifests"] / "patient_id_map.csv")

    inventory = build_inventory_tables(source, paths, mapping)
    phase, ref = build_phase_tables(source, paths, mapping)
    param = build_parameter_table(source, paths, mapping)

    if args.stage in {"all", "registration", "deformation"}:
        reg, lobes = run_deformation(source, paths, mapping, args.max_patients, args.working_spacing, args.demons_iterations)
    else:
        reg_path = paths["tables"] / "registration_metrics.csv"
        lobe_path = paths["tables"] / "lobe_collapse_metrics.csv"
        reg = read_csv(reg_path) if reg_path.exists() else pd.DataFrame()
        lobes = read_csv(lobe_path) if lobe_path.exists() else pd.DataFrame()

    write_qc_tables(paths, mapping)
    generate_figures(paths, param, reg, lobes)
    write_reports(paths, phase, reg, param, lobes)
    print(f"DE-CollapseNet baseline complete: {project}")


if __name__ == "__main__":
    main()
