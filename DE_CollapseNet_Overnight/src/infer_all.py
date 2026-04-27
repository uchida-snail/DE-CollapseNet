from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .dataset import CollapseCacheDataset
from .losses import dice_coeff, jacobian_determinant
from .model_voxelmorph_lite import DECollapseNetDiffeomorphic, DECollapseNetLite
from .spatial_transformer import SpatialTransformer
from .utils_io import save_nifti


def infer_all(cache_paths: list[str | Path], checkpoint: Path, out_dirs: dict[str, Path], use_amp: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint, map_location=device)
    channels = tuple(ckpt.get("channels", (16, 32, 64, 128)))
    flow_scale = float(ckpt.get("flow_scale", 1.0))
    model_name = str(ckpt.get("model_name", "voxelmorph_lite"))
    diffeomorphic = bool(ckpt.get("diffeomorphic", False))
    if diffeomorphic or model_name == "decollapsenet_diffeomorphic":
        model = DECollapseNetDiffeomorphic(channels=channels, flow_scale=flow_scale).to(device)
    else:
        model = DECollapseNetLite(channels=channels, flow_scale=flow_scale).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    st = SpatialTransformer().to(device)

    dl_rows = []
    jac_rows = []
    collapse_rows = []
    ds = CollapseCacheDataset(cache_paths)
    with torch.no_grad():
        for item in ds:
            patient_id = str(item["patient_id"])
            x = item["x"][None].to(device)
            moving = item["moving"][None].to(device)
            moving_mask = item["moving_mask"][None].to(device)
            fixed_mask = item["fixed_mask"][None].to(device)
            spacing = item["spacing"].numpy()
            t0 = time.time()
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                flow = model(x)
                warped_mask = st(moving_mask, flow)
                warped = st(moving, flow)
            inference_time = time.time() - t0
            jac = jacobian_determinant(flow.float()).detach().cpu().numpy()[0]
            flow_np = flow.detach().cpu().numpy()[0].transpose(1, 2, 3, 0)
            disp_mag_vox = np.linalg.norm(flow_np, axis=-1)
            spacing_mean = float(np.mean(spacing))
            disp_mag_mm = disp_mag_vox * spacing_mean
            fixed_np = fixed_mask.detach().cpu().numpy()[0, 0] > 0.5
            warped_np = warped_mask.detach().cpu().numpy()[0, 0] > 0.5
            jac_lung = jac[fixed_np]
            disp_lung = disp_mag_mm[fixed_np]
            compression = np.clip(1.0 - jac, 0.0, 2.0)

            save_nifti(flow_np.astype(np.float32), out_dirs["deformation_field"] / f"{patient_id}_DL_displacement_field.nii.gz", spacing=spacing, dtype=np.float32)
            save_nifti(jac.astype(np.float32), out_dirs["jacobian"] / f"{patient_id}_DL_jacobian_map.nii.gz", spacing=spacing, dtype=np.float32)
            save_nifti(compression.astype(np.float32), out_dirs["collapse"] / f"{patient_id}_DL_collapse_map.nii.gz", spacing=spacing, dtype=np.float32)
            save_nifti(warped.detach().cpu().numpy()[0, 0].astype(np.float32), out_dirs["deformation_field"] / f"{patient_id}_DL_warped_inspiration_CT.nii.gz", spacing=spacing, dtype=np.float32)
            save_nifti(warped_np.astype(np.uint8), out_dirs["deformation_field"] / f"{patient_id}_DL_warped_inspiration_lung_mask.nii.gz", spacing=spacing, dtype=np.uint8)

            dl_rows.append(
                {
                    "patient_id": patient_id,
                    "dl_deformable_dice": float(dice_coeff(warped_mask, fixed_mask).cpu()),
                    "dl_inference_runtime_network_only_sec": inference_time,
                    "dl_inference_runtime_sec": inference_time,
                    "mean_displacement_mm": float(np.mean(disp_lung)) if disp_lung.size else np.nan,
                    "median_displacement_mm": float(np.median(disp_lung)) if disp_lung.size else np.nan,
                    "p95_displacement_mm": float(np.percentile(disp_lung, 95)) if disp_lung.size else np.nan,
                    "max_displacement_mm": float(np.max(disp_lung)) if disp_lung.size else np.nan,
                }
            )
            jac_rows.append(
                {
                    "patient_id": patient_id,
                    "mean_jacobian": float(np.mean(jac_lung)) if jac_lung.size else np.nan,
                    "median_jacobian": float(np.median(jac_lung)) if jac_lung.size else np.nan,
                    "jacobian_lt_1_fraction": float(np.mean(jac_lung < 1.0)) if jac_lung.size else np.nan,
                    "jacobian_lt_0_5_fraction": float(np.mean(jac_lung < 0.5)) if jac_lung.size else np.nan,
                    "jacobian_gt_2_fraction": float(np.mean(jac_lung > 2.0)) if jac_lung.size else np.nan,
                    "negative_jacobian_ratio": float(np.mean(jac_lung <= 0.0)) if jac_lung.size else np.nan,
                }
            )
            collapse_rows.append(
                {
                    "patient_id": patient_id,
                    "dl_high_compression_fraction_jac_lt_0_75": float(np.mean(jac_lung < 0.75)) if jac_lung.size else np.nan,
                    "dl_mean_compression": float(np.mean(compression[fixed_np])) if fixed_np.any() else np.nan,
                }
            )
    dl_df = pd.DataFrame(dl_rows)
    jac_df = pd.DataFrame(jac_rows)
    collapse_df = pd.DataFrame(collapse_rows)
    dl_df.to_csv(out_dirs["tables"] / "dl_registration_metrics.csv", index=False, encoding="utf-8-sig")
    jac_df.to_csv(out_dirs["tables"] / "jacobian_metrics.csv", index=False, encoding="utf-8-sig")
    collapse_df.to_csv(out_dirs["tables"] / "collapse_metrics_dl.csv", index=False, encoding="utf-8-sig")
    return dl_df, jac_df, collapse_df
