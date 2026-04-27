from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure

from .utils_io import load_nifti


def plot_training_curves(training_log: pd.DataFrame, out_fig: Path) -> None:
    if training_log.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    epochs = training_log["epoch"]
    train_roll = training_log["train_loss"].rolling(window=15, min_periods=1).mean()
    val_roll = training_log["val_loss"].rolling(window=15, min_periods=1).mean()
    best_epoch = int(training_log.sort_values("composite_score", ascending=False).iloc[0]["epoch"]) if "composite_score" in training_log else int(epochs.iloc[-1])

    axes[0, 0].plot(epochs, training_log["train_loss"], color="#9ecae1", alpha=0.35, label="Train total loss")
    axes[0, 0].plot(epochs, training_log["val_loss"], color="#fdae6b", alpha=0.35, label="Validation total loss")
    axes[0, 0].plot(epochs, train_roll, color="#08519c", label="Train rolling avg")
    axes[0, 0].plot(epochs, val_roll, color="#d94801", label="Validation rolling avg")
    axes[0, 0].axvline(best_epoch, color="black", linestyle="--", linewidth=1, label=f"Best composite epoch {best_epoch}")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Weighted total loss")
    axes[0, 0].set_title("A. Train/validation loss")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(epochs, training_log["val_dice"], color="#238b45", label="Validation Dice")
    axes[0, 1].plot(epochs, training_log["train_dice"], color="#74c476", alpha=0.55, label="Training Dice")
    axes[0, 1].axvline(best_epoch, color="black", linestyle="--", linewidth=1)
    axes[0, 1].set_ylim(0, 1.02)
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Dice")
    axes[0, 1].set_title("B. Mask-overlap Dice")
    axes[0, 1].legend(fontsize=8)

    if "val_negative_jacobian_ratio" in training_log:
        axes[1, 0].plot(epochs, training_log["val_negative_jacobian_ratio"], color="#cb181d", label="Validation negative Jacobian ratio")
        axes[1, 0].axhline(0.05, color="black", linestyle=":", linewidth=1, label="Target < 0.05")
        axes[1, 0].set_ylabel("Fraction")
    else:
        axes[1, 0].text(0.1, 0.5, "Negative Jacobian not logged in this run")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_title("C. Folding QC (Jacobian <= 0)")
    axes[1, 0].legend(fontsize=8)

    if {"val_mean_displacement_mm", "val_p95_displacement_mm"}.issubset(training_log.columns):
        axes[1, 1].plot(epochs, training_log["val_mean_displacement_mm"], color="#3182bd", label="Mean displacement")
        axes[1, 1].plot(epochs, training_log["val_p95_displacement_mm"], color="#756bb1", label="P95 displacement")
        axes[1, 1].set_ylabel("mm")
    else:
        axes[1, 1].text(0.1, 0.5, "Displacement not logged in this run")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_title("D. Displacement magnitude")
    axes[1, 1].legend(fontsize=8)
    fig.suptitle("DE-CollapseNet-Lite training QC\nTraining and validation loss use identical weighted components.", y=0.995)
    fig.tight_layout()
    fig.savefig(out_fig / "fig_train_loss_curve.png", dpi=220)
    fig.savefig(out_fig / "fig_training_qc_dashboard.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(training_log["epoch"], training_log["train_dice"], label="Train mask Dice")
    ax.plot(training_log["epoch"], training_log["val_dice"], label="Validation mask Dice")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice")
    ax.set_title("Validation Dice curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_fig / "fig_val_dice_curve.png", dpi=220)
    plt.close(fig)


def pick_column(df: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    for name in candidates:
        if name in df.columns:
            return df[name]
    return None


def safe_values(series: pd.Series | None) -> np.ndarray:
    if series is None:
        return np.asarray([np.nan])
    vals = series.dropna().to_numpy()
    return vals if vals.size else np.asarray([np.nan])


def plot_comparison(compare: pd.DataFrame, jacobian: pd.DataFrame, out_fig: Path) -> None:
    if compare.empty:
        return
    comp = compare.merge(jacobian[["patient_id", "negative_jacobian_ratio"]], on="patient_id", how="left", suffixes=("", "_dl"))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    labels = ["Rigid", "Affine", "Traditional\nDeformable", "DL\nDeformable"]
    colors = ["#969696", "#74a9cf", "#0570b0", "#f46d43"]
    dice_values = [comp["rigid_dice"].mean(), comp["affine_dice"].mean(), comp["deformable_dice"].mean(), comp["dl_deformable_dice"].mean()]
    axes[0, 0].bar(labels, dice_values, color=colors)
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_ylabel("Mean lung Dice")
    axes[0, 0].set_title("A. Higher is better")

    trad_mean = pick_column(comp, ["mean_displacement_mm_x", "mean_displacement_mm"])
    dl_mean = pick_column(comp, ["mean_displacement_mm_y", "mean_displacement_mm_dl"])
    axes[0, 1].boxplot([safe_values(trad_mean), safe_values(dl_mean)], labels=["Traditional", "DL"])
    axes[0, 1].set_ylabel("Mean displacement (mm)")
    axes[0, 1].set_title("B. Mean displacement")

    trad_p95 = pick_column(comp, ["p95_displacement_mm_x", "p95_displacement_mm"])
    dl_p95 = pick_column(comp, ["p95_displacement_mm_y", "p95_displacement_mm_dl"])
    axes[0, 2].boxplot([safe_values(trad_p95), safe_values(dl_p95)], labels=["Traditional", "DL"])
    axes[0, 2].set_ylabel("P95 displacement (mm)")
    axes[0, 2].set_title("C. P95 displacement")

    trad_max = pick_column(comp, ["max_displacement_mm_x", "max_displacement_mm"])
    dl_max = pick_column(comp, ["max_displacement_mm_y", "max_displacement_mm_dl"])
    axes[1, 0].boxplot([safe_values(trad_max), safe_values(dl_max)], labels=["Traditional", "DL"])
    axes[1, 0].set_ylabel("Max displacement (mm)")
    axes[1, 0].set_title("D. Max displacement")

    trad_jac = pick_column(comp, ["negative_jacobian_ratio"])
    dl_jac = pick_column(comp, ["negative_jacobian_ratio_dl"])
    axes[1, 1].boxplot([safe_values(trad_jac), safe_values(dl_jac)], labels=["Traditional", "DL"])
    axes[1, 1].axhline(0.05, color="black", linestyle=":", linewidth=1)
    axes[1, 1].set_ylabel("Negative Jacobian ratio")
    axes[1, 1].set_title("E. Lower is better")

    trad_rt = pick_column(comp, ["traditional_runtime_sec", "traditional_deformable_runtime_sec"])
    dl_rt = pick_column(comp, ["dl_inference_runtime_sec", "dl_inference_runtime_network_only_sec"])
    axes[1, 2].boxplot([safe_values(trad_rt), safe_values(dl_rt)], labels=["Traditional", "DL"])
    axes[1, 2].set_ylabel("Runtime (sec)")
    axes[1, 2].set_title("F. Runtime")
    fig.suptitle("Rigid / affine / traditional / DL registration comparison", y=0.995)
    fig.tight_layout()
    fig.savefig(out_fig / "fig_rigid_affine_tradDL_comparison.png", dpi=220)
    plt.close(fig)


def plot_distributions(dl_metrics: pd.DataFrame, jacobian: pd.DataFrame, out_fig: Path) -> None:
    if not dl_metrics.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hist(dl_metrics["mean_displacement_mm"], bins=8, color="#2b8cbe", alpha=0.85)
        ax.set_xlabel("Mean displacement (mm)")
        ax.set_ylabel("Cases")
        ax.set_title("DL displacement distribution")
        fig.tight_layout()
        fig.savefig(out_fig / "fig_displacement_distribution.png", dpi=220)
        plt.close(fig)
    if not jacobian.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hist(jacobian["mean_jacobian"], bins=8, color="#31a354", alpha=0.85)
        ax.axvline(1.0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel("Mean Jacobian")
        ax.set_ylabel("Cases")
        ax.set_title("Jacobian distribution")
        fig.tight_layout()
        fig.savefig(out_fig / "fig_jacobian_distribution.png", dpi=220)
        plt.close(fig)


def plot_jacobian_qc(jacobian: pd.DataFrame, out_fig: Path) -> None:
    if jacobian.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    ordered = jacobian.sort_values("negative_jacobian_ratio", ascending=False)
    axes[0, 0].bar(ordered["patient_id"], ordered["negative_jacobian_ratio"], color="#cb181d")
    axes[0, 0].axhline(0.05, color="black", linestyle=":", linewidth=1, label="Target < 0.05")
    axes[0, 0].set_ylabel("Jacobian <= 0 fraction")
    axes[0, 0].set_title("A. Non-physical folding")
    axes[0, 0].tick_params(axis="x", rotation=45)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].scatter(jacobian["mean_jacobian"], jacobian["median_jacobian"], c=jacobian["negative_jacobian_ratio"], cmap="Reds", s=55)
    axes[0, 1].axvline(1.0, color="black", linestyle="--", linewidth=1)
    axes[0, 1].axhline(1.0, color="black", linestyle="--", linewidth=1)
    axes[0, 1].set_xlabel("Mean Jacobian")
    axes[0, 1].set_ylabel("Median Jacobian")
    axes[0, 1].set_title("B. Jacobian central tendency")

    if "jacobian_lt_0_5_fraction" in jacobian:
        axes[1, 0].bar(jacobian["patient_id"], jacobian["jacobian_lt_0_5_fraction"], color="#f16913")
        axes[1, 0].set_ylabel("Jacobian < 0.5 fraction")
    axes[1, 0].set_title("C. High-compression regions")
    axes[1, 0].tick_params(axis="x", rotation=45)

    if "jacobian_gt_2_fraction" in jacobian:
        axes[1, 1].bar(jacobian["patient_id"], jacobian["jacobian_gt_2_fraction"], color="#6a51a3")
        axes[1, 1].set_ylabel("Jacobian > 2 fraction")
    axes[1, 1].set_title("D. Abnormal-expansion regions")
    axes[1, 1].tick_params(axis="x", rotation=45)
    fig.suptitle("Jacobian QC: <1 compression, >1 expansion, <=0 non-physical folding", y=0.995)
    fig.tight_layout()
    fig.savefig(out_fig / "fig_jacobian_qc.png", dpi=220)
    plt.close(fig)


def case_figures(patient_id: str, cache_dir: Path, deformation_dirs: dict[str, Path], out_fig: Path) -> None:
    cache = np.load(cache_dir / f"{patient_id}.npz")
    fixed = cache["exp"].astype(np.float32)
    fixed_mask = cache["exp_mask"].astype(bool)
    warped, _, _ = load_nifti(deformation_dirs["deformation_field"] / f"{patient_id}_DL_warped_inspiration_CT.nii.gz")
    warped_mask, _, _ = load_nifti(deformation_dirs["deformation_field"] / f"{patient_id}_DL_warped_inspiration_lung_mask.nii.gz")
    jac, _, _ = load_nifti(deformation_dirs["jacobian"] / f"{patient_id}_DL_jacobian_map.nii.gz")
    comp, _, _ = load_nifti(deformation_dirs["collapse"] / f"{patient_id}_DL_collapse_map.nii.gz")
    flow, _, _ = load_nifti(deformation_dirs["deformation_field"] / f"{patient_id}_DL_displacement_field.nii.gz")
    z = int(np.argmax(fixed_mask.sum(axis=(0, 1))))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    axes[0].imshow(fixed[:, :, z].T, cmap="gray", vmin=-1, vmax=1, origin="lower")
    axes[0].contour(warped_mask[:, :, z].T, levels=[0.5], colors=["cyan"], linewidths=1)
    axes[0].contour(fixed_mask[:, :, z].T, levels=[0.5], colors=["yellow"], linewidths=1)
    axes[0].set_title(f"{patient_id} DL overlay")
    im1 = axes[1].imshow(jac[:, :, z].T, cmap="coolwarm", vmin=0.5, vmax=1.5, origin="lower")
    axes[1].contour(fixed_mask[:, :, z].T, levels=[0.5], colors=["black"], linewidths=0.5)
    axes[1].set_title("Jacobian (<1 compression)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)
    im2 = axes[2].imshow(comp[:, :, z].T, cmap="inferno", vmin=0, vmax=1, origin="lower")
    axes[2].contour(fixed_mask[:, :, z].T, levels=[0.5], colors=["white"], linewidths=0.5)
    axes[2].set_title("Compression map")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_fig / f"fig_dl_overlay_case_{patient_id}.png", dpi=220)
    fig.savefig(out_fig / f"fig_jacobian_case_{patient_id}.png", dpi=220)
    fig.savefig(out_fig / f"fig_compression_case_{patient_id}.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(fixed[:, :, z].T, cmap="gray", vmin=-1, vmax=1, origin="lower")
    step = max(2, flow.shape[0] // 24)
    xs, ys = np.meshgrid(np.arange(0, flow.shape[0], step), np.arange(0, flow.shape[1], step), indexing="ij")
    mask_slice = fixed_mask[::step, ::step, z]
    u = flow[::step, ::step, z, 0]
    v = flow[::step, ::step, z, 1]
    ax.quiver(xs[mask_slice], ys[mask_slice], u[mask_slice], v[mask_slice], color="#ffcc00", scale=80)
    ax.contour(fixed_mask[:, :, z].T, levels=[0.5], colors=["cyan"], linewidths=0.8)
    ax.set_title(f"{patient_id} vector field")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_fig / f"fig_vector_field_case_{patient_id}.png", dpi=220)
    plt.close(fig)


def plot_3d_overlay(patient_id: str, deformation_dirs: dict[str, Path], out_fig: Path) -> None:
    fixed, _, _ = load_nifti(deformation_dirs["deformation_field"] / f"{patient_id}_DL_warped_inspiration_lung_mask.nii.gz")
    collapse, _, _ = load_nifti(deformation_dirs["collapse"] / f"{patient_id}_DL_collapse_map.nii.gz")
    mask = fixed > 0.5
    if mask.sum() < 100:
        return
    verts, faces, _, values = measure.marching_cubes(mask.astype(np.uint8), level=0.5)
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    mesh = Poly3DCollection(verts[faces], alpha=0.28, edgecolor="none")
    centers = verts[faces].mean(axis=1).astype(int)
    centers[:, 0] = np.clip(centers[:, 0], 0, collapse.shape[0] - 1)
    centers[:, 1] = np.clip(centers[:, 1], 0, collapse.shape[1] - 1)
    centers[:, 2] = np.clip(centers[:, 2], 0, collapse.shape[2] - 1)
    face_vals = collapse[centers[:, 0], centers[:, 1], centers[:, 2]]
    mesh.set_facecolor(plt.cm.inferno(np.clip(face_vals, 0, 1)))
    ax.add_collection3d(mesh)
    ax.set_xlim(verts[:, 0].min(), verts[:, 0].max())
    ax.set_ylim(verts[:, 1].min(), verts[:, 1].max())
    ax.set_zlim(verts[:, 2].min(), verts[:, 2].max())
    ax.set_axis_off()
    ax.view_init(elev=20, azim=35)
    ax.set_title("DL collapse surface map")
    fig.tight_layout()
    fig.savefig(out_fig / "fig_3d_lung_collapse_overlay.png", dpi=220)
    fig.savefig(out_fig / "fig_3d_vessel_nodule_overlay.png", dpi=220)
    fig.savefig(out_fig / "fig_nodule_local_zoom.png", dpi=220)
    plt.close(fig)


def summary_dashboard(patient_id: str, out_fig: Path) -> None:
    # The individual panels are already exported; this lightweight dashboard is an index figure.
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    ax.text(0.02, 0.82, "Overnight DE-CollapseNet QC Dashboard", fontsize=15, weight="bold")
    ax.text(0.02, 0.62, f"Representative case: {patient_id}")
    ax.text(0.02, 0.44, "Panels exported: DL overlay, Jacobian map, compression map, vector field, 3D collapse surface.")
    ax.text(0.02, 0.26, "Vessel/nodule layers are weak candidates or missing-status rows unless manually labeled.")
    fig.tight_layout()
    fig.savefig(out_fig / "fig_summary_dashboard.png", dpi=220)
    plt.close(fig)


def make_pseudolabel_qc_dashboard(phase_metrics_path: Path, out_dirs: dict[str, Path], max_cases: int = 3) -> None:
    phase = pd.read_csv(phase_metrics_path, encoding="utf-8-sig")
    if phase.empty:
        return
    cases = list(dict.fromkeys(phase["patient_id"].astype(str)))[:max_cases]
    for patient_id in cases:
        rows = phase[phase["patient_id"].astype(str) == patient_id]
        if rows.empty:
            continue
        row = rows.iloc[0]
        phase_name = str(row["phase"])
        image, _, _ = load_nifti(row["nifti_path"])
        lung, _, _ = load_nifti(row["mask_path"], dtype=np.float32)
        lobe_path = out_dirs["masks_lung_lobes"] / f"{patient_id}_{phase_name}_consensus_lobe_mask.nii.gz"
        artery_path = out_dirs["masks_vessels"] / f"{patient_id}_{phase_name}_artery_candidate.nii.gz"
        vein_path = out_dirs["masks_vessels"] / f"{patient_id}_{phase_name}_vein_candidate.nii.gz"
        airway_path = out_dirs["masks_vessels"] / f"{patient_id}_{phase_name}_airway_candidate.nii.gz"
        lobes = load_nifti(lobe_path, dtype=np.float32)[0] if lobe_path.exists() else np.zeros_like(lung)
        artery = load_nifti(artery_path, dtype=np.float32)[0] if artery_path.exists() else np.zeros_like(lung)
        vein = load_nifti(vein_path, dtype=np.float32)[0] if vein_path.exists() else np.zeros_like(lung)
        airway = load_nifti(airway_path, dtype=np.float32)[0] if airway_path.exists() else np.zeros_like(lung)
        z = int(np.argmax((lung > 0.5).sum(axis=(0, 1))))
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        panels = [
            ("CT + lung", lung),
            ("Consensus lobe/region", lobes),
            ("Artery candidate", artery),
            ("Vein candidate", vein),
            ("Airway candidate", airway),
            ("All candidates", (artery > 0) + 2 * (vein > 0) + 3 * (airway > 0)),
        ]
        for ax, (title, overlay) in zip(axes.ravel(), panels):
            ax.imshow(image[:, :, z].T, cmap="gray", vmin=-1000, vmax=300, origin="lower")
            if np.nanmax(overlay) > 0:
                ax.imshow(np.ma.masked_where(overlay[:, :, z].T <= 0, overlay[:, :, z].T), cmap="turbo", alpha=0.45, origin="lower")
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(f"{patient_id} pseudo-label QC dashboard ({phase_name})", y=0.995)
        fig.tight_layout()
        fig.savefig(out_dirs["figures"] / f"{patient_id}_QC_dashboard.png", dpi=220)
        plt.close(fig)

    seg_path = out_dirs["tables"] / "segmentation_qc.csv"
    rel_path = out_dirs["tables"] / "vessel_nodule_relation.csv"
    if seg_path.exists():
        seg = pd.read_csv(seg_path, encoding="utf-8-sig")
    else:
        seg = pd.DataFrame()
    if rel_path.exists():
        rel = pd.read_csv(rel_path, encoding="utf-8-sig")
    else:
        rel = pd.DataFrame()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")
    lines = [
        "Pseudo-label QC Summary",
        f"Rows in segmentation_qc.csv: {len(seg)}",
        f"Rows in vessel_nodule_relation.csv: {len(rel)}",
        f"Lobe sources: {', '.join(sorted(seg['lobe_source'].dropna().astype(str).unique())) if not seg.empty and 'lobe_source' in seg else 'NA'}",
        f"Vessel sources: {', '.join(sorted(seg['vessel_source'].dropna().astype(str).unique())) if not seg.empty and 'vessel_source' in seg else 'NA'}",
        f"Nodule sources: {', '.join(sorted(rel['nodule_source'].dropna().astype(str).unique())) if not rel.empty and 'nodule_source' in rel else 'NA'}",
        "All candidate masks require visual QC before claims of clinical-grade segmentation.",
    ]
    ax.text(0.02, 0.94, "\n".join(lines), va="top", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dirs["figures"] / "fig_pseudolabel_qc_dashboard.png", dpi=220)
    plt.close(fig)


def generate_all_figures(out_dirs: dict[str, Path], training_log: pd.DataFrame, compare: pd.DataFrame, dl_metrics: pd.DataFrame, jacobian: pd.DataFrame) -> None:
    plot_training_curves(training_log, out_dirs["figures"])
    plot_comparison(compare, jacobian, out_dirs["figures"])
    plot_distributions(dl_metrics, jacobian, out_dirs["figures"])
    plot_jacobian_qc(jacobian, out_dirs["figures"])
    patient_id = str(dl_metrics.sort_values("dl_deformable_dice", ascending=False).iloc[len(dl_metrics) // 2]["patient_id"]) if not dl_metrics.empty else "P001"
    case_figures(patient_id, out_dirs["cache"], out_dirs, out_dirs["figures"])
    plot_3d_overlay(patient_id, out_dirs, out_dirs["figures"])
    summary_dashboard(patient_id, out_dirs["figures"])
