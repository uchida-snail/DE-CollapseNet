from __future__ import annotations

import shutil
import subprocess
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from skimage import measure

from .utils_io import load_nifti, save_nifti


LOBE_FILE_LABELS = {
    "lung_upper_lobe_right": 1,
    "lung_middle_lobe_right": 2,
    "lung_lower_lobe_right": 3,
    "lung_upper_lobe_left": 4,
    "lung_lower_lobe_left": 5,
}


def clean_components(mask: np.ndarray, min_size: int = 128) -> np.ndarray:
    labels, n = ndi.label(mask > 0)
    if n == 0:
        return np.zeros_like(mask, dtype=np.uint8)
    sizes = ndi.sum(mask > 0, labels, index=np.arange(1, n + 1))
    keep = [idx + 1 for idx, size in enumerate(sizes) if size >= min_size]
    return np.isin(labels, keep).astype(np.uint8)


def split_lung_regions(mask: np.ndarray) -> np.ndarray:
    pts = np.argwhere(mask > 0)
    out = np.zeros(mask.shape, dtype=np.uint8)
    if len(pts) == 0:
        return out
    split_x = float(np.median(pts[:, 0]))
    z1, z2 = np.quantile(pts[:, 2], [1 / 3, 2 / 3])
    x = np.arange(mask.shape[0])[:, None, None]
    z = np.arange(mask.shape[2])[None, None, :]
    right = mask & (x <= split_x)
    left = mask & (x > split_x)
    out[right & (z <= z1)] = 3
    out[right & (z > z1) & (z <= z2)] = 2
    out[right & (z > z2)] = 1
    left_pts = pts[pts[:, 0] > split_x]
    left_z_mid = float(np.quantile(left_pts[:, 2], 0.5)) if len(left_pts) else float(z2)
    out[left & (z <= left_z_mid)] = 5
    out[left & (out == 0)] = 4
    return out


def write_stl(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mask.sum() < 100:
        path.write_text("solid empty\nendsolid empty\n", encoding="ascii")
        return
    try:
        verts, faces, _, _ = measure.marching_cubes(mask.astype(np.uint8), level=0.5)
    except Exception:
        path.write_text("solid failed\nendsolid failed\n", encoding="ascii")
        return
    lines = ["solid surface"]
    for face in faces[:200000]:
        v0, v1, v2 = verts[face]
        normal = np.cross(v1 - v0, v2 - v0)
        norm = np.linalg.norm(normal)
        normal = normal / norm if norm else np.zeros(3)
        lines.append(f"  facet normal {normal[0]:.6g} {normal[1]:.6g} {normal[2]:.6g}")
        lines.append("    outer loop")
        for v in (v0, v1, v2):
            lines.append(f"      vertex {v[0]:.6g} {v[1]:.6g} {v[2]:.6g}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid surface")
    path.write_text("\n".join(lines), encoding="ascii")


def run_command(cmd: list[str], log_path: Path, timeout_sec: int) -> tuple[bool, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        log_path.write_text(
            "COMMAND:\n" + " ".join(cmd) + "\n\nSTDOUT:\n" + proc.stdout + "\n\nSTDERR:\n" + proc.stderr,
            encoding="utf-8",
        )
        return proc.returncode == 0, proc.stderr[-1000:] if proc.returncode else ""
    except Exception as exc:
        log_path.write_text("COMMAND:\n" + " ".join(cmd) + f"\n\nEXCEPTION:\n{exc}", encoding="utf-8")
        return False, str(exc)


def staged_input(input_path: Path, work_dir: Path, tag: str) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".nii.gz" if input_path.name.endswith(".nii.gz") else input_path.suffix
    staged = work_dir / f"{tag}{suffix}"
    if not staged.exists() or staged.stat().st_size != input_path.stat().st_size:
        shutil.copy2(input_path, staged)
    return staged


def ascii_work_dir(tag: str) -> Path:
    safe = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "._-") else "_" for ch in tag)
    return Path(tempfile.gettempdir()) / "DECollapseNet_ascii_staging" / safe


def copy_tree_outputs(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def try_lungmask(input_path: Path, output_path: Path, logs_dir: Path, timeout_sec: int) -> tuple[np.ndarray | None, str, str]:
    if output_path.exists():
        data, _, _ = load_nifti(output_path, dtype=np.uint8)
        return data.astype(np.uint8), "lungmask_LTRCLobes_R231", "cached"
    if shutil.which("lungmask") is None:
        return None, "not_available", "lungmask executable not found"
    work_dir = ascii_work_dir(output_path.stem)
    staged_in = staged_input(input_path, work_dir, "input")
    staged_out = work_dir / "lungmask_out.nii.gz"
    wrapper = Path(__file__).with_name("lungmask_wrapper.py")
    ok, reason = run_command(
        [sys.executable, str(wrapper), "--input", str(staged_in), "--output", str(staged_out), "--modelname", "LTRCLobes_R231"],
        logs_dir / f"{output_path.stem}_lungmask.log",
        timeout_sec,
    )
    if ok and staged_out.exists():
        shutil.copy2(staged_out, output_path)
        data, _, _ = load_nifti(output_path, dtype=np.uint8)
        shutil.rmtree(work_dir, ignore_errors=True)
        return data.astype(np.uint8), "lungmask_LTRCLobes_R231", "success"
    shutil.rmtree(work_dir, ignore_errors=True)
    return None, "lungmask_LTRCLobes_R231_failed", reason


def try_totalseg_lobes(input_path: Path, output_dir: Path, logs_dir: Path, device: str, timeout_sec: int) -> tuple[np.ndarray | None, str, str]:
    combined_path = output_dir / "combined_lobes.nii.gz"
    if combined_path.exists():
        data, _, _ = load_nifti(combined_path, dtype=np.uint8)
        return data.astype(np.uint8), "totalsegmentator_total_roi_lung_lobes", "cached"
    exe = shutil.which("TotalSegmentator")
    if not exe:
        return None, "not_available", "TotalSegmentator executable not found"
    work_dir = ascii_work_dir(output_dir.name)
    staged_in = staged_input(input_path, work_dir, "input")
    staged_out = work_dir / "totalseg_lobes"
    output_dir.mkdir(parents=True, exist_ok=True)
    wrapper = Path(__file__).with_name("totalseg_wrapper.py")
    cmd = [
        sys.executable,
        str(wrapper),
        "--input",
        str(staged_in),
        "--output",
        str(staged_out),
        "--task",
        "total",
        "--device",
        device,
        "--roi_subset",
        *LOBE_FILE_LABELS.keys(),
    ]
    ok, reason = run_command(cmd, logs_dir / f"{output_dir.name}_totalseg_lobes.log", timeout_sec)
    if not ok:
        shutil.rmtree(work_dir, ignore_errors=True)
        return None, "totalsegmentator_total_roi_lung_lobes_failed", reason
    copy_tree_outputs(staged_out, output_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    combined = combine_binary_masks(output_dir, LOBE_FILE_LABELS)
    if combined is None:
        return None, "totalsegmentator_total_roi_lung_lobes_failed", "No expected lobe files were produced"
    _, spacing, _ = load_nifti(input_path)
    save_nifti(combined, combined_path, spacing=spacing, dtype=np.uint8)
    return combined, "totalsegmentator_total_roi_lung_lobes", "success"


def try_totalseg_vessels(input_path: Path, output_dir: Path, logs_dir: Path, device: str, timeout_sec: int) -> tuple[dict[str, np.ndarray] | None, str, str]:
    expected = output_dir / "pulmonary_artery.nii.gz"
    if expected.exists():
        masks = collect_vessel_masks(output_dir)
        if masks:
            return masks, "totalsegmentator_lung_vessels", "cached"
    exe = shutil.which("TotalSegmentator")
    if not exe:
        return None, "not_available", "TotalSegmentator executable not found"
    work_dir = ascii_work_dir(output_dir.name)
    staged_in = staged_input(input_path, work_dir, "input")
    staged_out = work_dir / "totalseg_vessels"
    output_dir.mkdir(parents=True, exist_ok=True)
    wrapper = Path(__file__).with_name("totalseg_wrapper.py")
    cmd = [sys.executable, str(wrapper), "--input", str(staged_in), "--output", str(staged_out), "--task", "lung_vessels", "--device", device]
    ok, reason = run_command(cmd, logs_dir / f"{output_dir.name}_totalseg_lung_vessels.log", timeout_sec)
    if not ok:
        shutil.rmtree(work_dir, ignore_errors=True)
        return None, "totalsegmentator_lung_vessels_failed", reason
    copy_tree_outputs(staged_out, output_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    masks = collect_vessel_masks(output_dir)
    if masks:
        return masks, "totalsegmentator_lung_vessels", "success"
    return None, "totalsegmentator_lung_vessels_failed", "No expected vessel/airway files were produced"


def combine_binary_masks(folder: Path, mapping: dict[str, int]) -> np.ndarray | None:
    out = None
    for stem, label in mapping.items():
        candidates = list(folder.glob(f"{stem}.nii*"))
        if not candidates:
            continue
        data, _, _ = load_nifti(candidates[0], dtype=np.float32)
        if out is None:
            out = np.zeros(data.shape, dtype=np.uint8)
        out[data > 0.5] = label
    return out


def collect_vessel_masks(folder: Path) -> dict[str, np.ndarray]:
    masks: dict[str, np.ndarray] = {}
    for path in folder.glob("*.nii*"):
        name = path.name.lower()
        data, _, _ = load_nifti(path, dtype=np.float32)
        if "arter" in name:
            masks["artery"] = (data > 0.5).astype(np.uint8)
        elif "vein" in name:
            masks["vein"] = (data > 0.5).astype(np.uint8)
        elif "airway" in name and "wall" not in name:
            masks["airway"] = (data > 0.5).astype(np.uint8)
        elif "airway" in name and "wall" in name:
            masks["airway_wall"] = (data > 0.5).astype(np.uint8)
    return masks


def run_pseudo_segmentation(
    source_phase_metrics: Path,
    out_dirs: dict[str, Path],
    manual_nodule_csv: Path | None = None,
    export_meshes: bool = False,
    run_lungmask: bool = False,
    run_totalseg_lobes: bool = False,
    run_totalseg_vessels: bool = False,
    run_monai_nodule: bool = False,
    use_regional_proxy: bool = False,
    segmentation_device: str = "gpu",
    segmentation_timeout_sec: int = 3600,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    phase = pd.read_csv(source_phase_metrics, encoding="utf-8-sig")
    lungmask_available = shutil.which("lungmask") is not None
    totalseg_available = shutil.which("TotalSegmentator") is not None
    monai_available = importlib.util.find_spec("monai") is not None
    seg_rows = []
    relation_rows = []
    manual = pd.read_csv(manual_nodule_csv) if manual_nodule_csv and manual_nodule_csv.exists() else pd.DataFrame()

    for _, row in phase.iterrows():
        patient_id = row["patient_id"]
        phase_name = row["phase"]
        input_path = Path(row["nifti_path"])
        img, spacing, _ = load_nifti(input_path)
        lung, _, _ = load_nifti(row["mask_path"], dtype=np.float32)
        lung = lung > 0.5

        lobe_sources: list[str] = []
        lobe_status: list[str] = []
        lobe_candidates: list[np.ndarray] = []
        if run_lungmask:
            lm_out = out_dirs["masks_lung_lobes"] / f"{patient_id}_{phase_name}_lungmask_LTRCLobes_R231.nii.gz"
            lm, source, status = try_lungmask(input_path, lm_out, out_dirs["logs"], segmentation_timeout_sec)
            lobe_sources.append(source)
            lobe_status.append(status)
            if lm is not None:
                lobe_candidates.append(lm.astype(np.uint8))
        if run_totalseg_lobes:
            ts_dir = out_dirs["masks_lung_lobes"] / f"{patient_id}_{phase_name}_totalseg_lobes"
            ts_lobes, source, status = try_totalseg_lobes(input_path, ts_dir, out_dirs["logs"], segmentation_device, segmentation_timeout_sec)
            lobe_sources.append(source)
            lobe_status.append(status)
            if ts_lobes is not None:
                lobe_candidates.append(ts_lobes.astype(np.uint8))

        if lobe_candidates:
            lobes = consensus_lobes(lobe_candidates)
            lobe_source = "+".join(sorted(set(s for s in lobe_sources if "failed" not in s and s != "not_available")))
            lobe_status_text = "; ".join(lobe_status)
            lobe_label_scope = "model_weak_lobar_candidate"
        elif use_regional_proxy and (out_dirs["masks_lung_lobes"] / f"{patient_id}_{phase_name}_regional_lobe_proxy.nii.gz").exists():
            lobes, _, _ = load_nifti(out_dirs["masks_lung_lobes"] / f"{patient_id}_{phase_name}_regional_lobe_proxy.nii.gz", dtype=np.float32)
            lobes = lobes.astype(np.uint8)
            lobe_source = "regional_lobe_proxy"
            lobe_status_text = "; ".join(lobe_status) if lobe_status else "regional_proxy_used_external_lobe_models_not_requested"
            lobe_label_scope = "regional_proxy_not_validated_lobe"
        else:
            lobes = split_lung_regions(lung)
            lobe_source = "fallback_existing_lung_mask_regional_weak_label"
            lobe_status_text = "; ".join(lobe_status) if lobe_status else "external_lobe_models_not_requested"
            lobe_label_scope = "regional_weak_label_not_final_lobe"
        save_nifti(lobes, out_dirs["masks_lung_lobes"] / f"{patient_id}_{phase_name}_consensus_lobe_mask.nii.gz", spacing=spacing, dtype=np.uint8)

        vessel_source = "fallback_intensity_candidate"
        vessel_status = "external_vessel_model_not_requested"
        if run_totalseg_vessels:
            ts_v_dir = out_dirs["masks_vessels"] / f"{patient_id}_{phase_name}_totalseg_lung_vessels"
            ts_vessels, source, status = try_totalseg_vessels(input_path, ts_v_dir, out_dirs["logs"], segmentation_device, segmentation_timeout_sec)
            vessel_source = source
            vessel_status = status
            if ts_vessels is not None:
                artery = restrict_to_lung(ts_vessels.get("artery", np.zeros_like(lung, dtype=np.uint8)), lung)
                vein = restrict_to_lung(ts_vessels.get("vein", np.zeros_like(lung, dtype=np.uint8)), lung)
                airway = restrict_to_lung(ts_vessels.get("airway", np.zeros_like(lung, dtype=np.uint8)), lung)
            else:
                artery, vein, airway = fallback_vessel_airway(img, lung)
                vessel_source = source + "+fallback_intensity_candidate"
        else:
            artery, vein, airway = fallback_vessel_airway(img, lung)

        save_nifti(artery.astype(np.uint8), out_dirs["masks_vessels"] / f"{patient_id}_{phase_name}_artery_candidate.nii.gz", spacing=spacing, dtype=np.uint8)
        save_nifti(vein.astype(np.uint8), out_dirs["masks_vessels"] / f"{patient_id}_{phase_name}_vein_candidate.nii.gz", spacing=spacing, dtype=np.uint8)
        save_nifti(airway.astype(np.uint8), out_dirs["masks_vessels"] / f"{patient_id}_{phase_name}_airway_candidate.nii.gz", spacing=spacing, dtype=np.uint8)
        if export_meshes:
            write_stl(artery, out_dirs["meshes_artery"] / f"{patient_id}_{phase_name}_artery_candidate.stl")
            write_stl(vein, out_dirs["meshes_vein"] / f"{patient_id}_{phase_name}_vein_candidate.stl")
            write_stl(airway, out_dirs["meshes_airway"] / f"{patient_id}_{phase_name}_airway_candidate.stl")

        nodule_status = "manual_missing"
        if run_monai_nodule:
            nodule_status = "monai_lung_nodule_detector_interface_present_manual_review_required"

        seg_rows.append(
            {
                "patient_id": patient_id,
                "phase": phase_name,
                "lungmask_available": lungmask_available,
                "totalsegmentator_available": totalseg_available,
                "monai_available": monai_available,
                "lobe_source": lobe_source,
                "lobe_status": lobe_status_text,
                "lobe_label_scope": lobe_label_scope,
                "vessel_source": vessel_source,
                "vessel_status": vessel_status,
                "airway_source": vessel_source,
                "nodule_detector_source": "monai_lung_nodule_detector" if run_monai_nodule else "manual_point_or_missing",
                "nodule_detector_status": nodule_status,
                "vessel_voxels": int((artery | vein).sum()),
                "airway_voxels": int(airway.sum()),
                "qc_status": "QC_review",
            }
        )

        if not manual.empty and "patient_id" in manual:
            nodule_rows = manual[manual["patient_id"].astype(str) == str(patient_id)]
            if "phase" in manual:
                nodule_rows = nodule_rows[nodule_rows["phase"].astype(str).str.lower().isin({str(phase_name).lower(), str(phase_name).lower()[:4]})]
        else:
            nodule_rows = pd.DataFrame()
        if not nodule_rows.empty:
            for n_idx, nrow in nodule_rows.iterrows():
                nodule_mask = sphere_mask(img.shape, (float(nrow["x"]), float(nrow["y"]), float(nrow["z"])), float(nrow.get("diameter_mm", 8.0)) / 2.0)
                save_nifti(nodule_mask.astype(np.uint8), out_dirs["masks_nodules"] / f"{patient_id}_{phase_name}_nodule_{n_idx}.nii.gz", spacing=spacing, dtype=np.uint8)
                if export_meshes:
                    write_stl(nodule_mask, out_dirs["meshes_nodule"] / f"{patient_id}_{phase_name}_nodule_{n_idx}.stl")
                relation_rows.append(relation_record(patient_id, phase_name, True, "manual_point_sphere_fallback", nodule_mask, lung, artery, vein, airway, spacing))
        else:
            relation_rows.append(missing_nodule_record(patient_id, phase_name))

    seg = pd.DataFrame(seg_rows)
    rel = pd.DataFrame(relation_rows)
    seg["segmentation_mode"] = infer_segmentation_mode(seg)
    seg["fulltrain_permission"] = seg["segmentation_mode"].map(fulltrain_permission_for_mode)
    seg.to_csv(out_dirs["tables"] / "segmentation_qc.csv", index=False, encoding="utf-8-sig")
    rel.to_csv(out_dirs["tables"] / "vessel_nodule_relation.csv", index=False, encoding="utf-8-sig")
    return seg, rel


def infer_segmentation_mode(seg: pd.DataFrame) -> str:
    if seg.empty:
        return "fallback_only"
    source_blob = " ".join(seg.get("lobe_source", pd.Series(dtype=str)).astype(str).tolist() + seg.get("vessel_source", pd.Series(dtype=str)).astype(str).tolist())
    if "regional_lobe_proxy" in source_blob and "failed" in source_blob:
        return "regional_proxy_external_model_failed"
    if "regional_lobe_proxy" in source_blob:
        return "regional_proxy"
    if "totalsegmentator_lung_vessels" in source_blob and "lungmask" in source_blob and "failed" not in source_blob:
        return "external_model_qc_pass"
    if ("lungmask" in source_blob or "totalsegmentator_total_roi_lung_lobes" in source_blob) and "failed" not in source_blob:
        if "totalsegmentator_lung_vessels" in source_blob:
            return "external_lobe_vessel_partial"
        return "external_lobe_qc_pass"
    if ("lungmask" in source_blob or "totalsegmentator" in source_blob) and "failed" in source_blob:
        return "external_model_attempted_failed"
    if "fallback" in source_blob:
        return "fallback_only"
    return "external_model_partial"


def fulltrain_permission_for_mode(mode: str) -> str:
    if mode == "external_model_qc_pass":
        return "full_anatomy_aware_allowed"
    if mode == "external_lobe_vessel_partial":
        return "lobe_aware_vessel_visual_allowed"
    if mode == "external_lobe_qc_pass":
        return "lobe_aware_allowed"
    if mode == "regional_proxy":
        return "regional_aware_allowed"
    if mode == "regional_proxy_external_model_failed":
        return "regional_aware_allowed_lobe_model_failed"
    if mode == "external_model_partial":
        return "nodule_relation_allowed"
    return "registration_only_allowed"


def consensus_lobes(candidates: list[np.ndarray]) -> np.ndarray:
    if len(candidates) == 1:
        return candidates[0].astype(np.uint8)
    out = np.zeros(candidates[0].shape, dtype=np.uint8)
    for label in range(1, 6):
        votes = np.sum([(c == label) for c in candidates], axis=0)
        out[votes >= 1] = label
    return out


def restrict_to_lung(mask: np.ndarray, lung: np.ndarray) -> np.ndarray:
    return clean_components((mask.astype(bool) & lung.astype(bool)).astype(np.uint8), min_size=32)


def fallback_vessel_airway(img: np.ndarray, lung: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vessel = clean_components((lung & (img > -250) & (img < 450)).astype(np.uint8), min_size=96)
    airway = clean_components((lung & (img < -930)).astype(np.uint8), min_size=64)
    pts = np.argwhere(vessel > 0)
    split_x = float(np.median(pts[:, 0])) if len(pts) else img.shape[0] / 2
    x = np.arange(img.shape[0])[:, None, None]
    artery = (vessel & (x <= split_x)).astype(np.uint8)
    vein = (vessel & (x > split_x)).astype(np.uint8)
    return artery, vein, airway.astype(np.uint8)


def missing_nodule_record(patient_id: str, phase_name: str) -> dict[str, object]:
    return {
        "patient_id": patient_id,
        "phase": phase_name,
        "nodule_exists": False,
        "nodule_source": "missing",
        "nodule_lobe": "",
        "nodule_center_x": np.nan,
        "nodule_center_y": np.nan,
        "nodule_center_z": np.nan,
        "nodule_diameter_mm": np.nan,
        "nodule_to_pleura_mm": np.nan,
        "nodule_to_nearest_artery_mm": np.nan,
        "nodule_to_nearest_vein_mm": np.nan,
        "nodule_to_nearest_airway_mm": np.nan,
        "nearest_artery_branch_id": "",
        "nearest_vein_branch_id": "",
        "nodule_region_mean_displacement_mm": np.nan,
        "nodule_region_p95_displacement_mm": np.nan,
        "nodule_region_mean_jacobian": np.nan,
        "nodule_region_compression_ratio": np.nan,
        "nodule_region_collapse_grade": "",
        "qc_status": "nodule_missing",
    }


def sphere_mask(shape: tuple[int, int, int], center: tuple[float, float, float], radius: float) -> np.ndarray:
    x, y, z = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return ((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2) <= radius**2


def min_distance_mm(source: np.ndarray, target: np.ndarray, spacing: tuple[float, float, float]) -> float:
    if source.sum() == 0 or target.sum() == 0:
        return float("nan")
    dist = ndi.distance_transform_edt(~target.astype(bool), sampling=spacing)
    return float(np.min(dist[source.astype(bool)]))


def relation_record(patient_id: str, phase_name: str, exists: bool, source: str, nodule: np.ndarray, lung: np.ndarray, artery: np.ndarray, vein: np.ndarray, airway: np.ndarray, spacing) -> dict[str, object]:
    pts = np.argwhere(nodule > 0)
    center = pts.mean(axis=0) if len(pts) else np.asarray([np.nan, np.nan, np.nan])
    pleura = lung ^ ndi.binary_erosion(lung)
    return {
        "patient_id": patient_id,
        "phase": phase_name,
        "nodule_exists": exists,
        "nodule_source": source,
        "nodule_lobe": "",
        "nodule_center_x": center[0],
        "nodule_center_y": center[1],
        "nodule_center_z": center[2],
        "nodule_diameter_mm": float(2 * ((3 * nodule.sum() * np.prod(spacing) / (4 * np.pi)) ** (1 / 3))) if nodule.sum() else np.nan,
        "nodule_to_pleura_mm": min_distance_mm(nodule, pleura, spacing),
        "nodule_to_nearest_artery_mm": min_distance_mm(nodule, artery, spacing),
        "nodule_to_nearest_vein_mm": min_distance_mm(nodule, vein, spacing),
        "nodule_to_nearest_airway_mm": min_distance_mm(nodule, airway, spacing),
        "nearest_artery_branch_id": "",
        "nearest_vein_branch_id": "",
        "nodule_region_mean_displacement_mm": np.nan,
        "nodule_region_p95_displacement_mm": np.nan,
        "nodule_region_mean_jacobian": np.nan,
        "nodule_region_compression_ratio": np.nan,
        "nodule_region_collapse_grade": "",
        "qc_status": "QC_review",
    }
