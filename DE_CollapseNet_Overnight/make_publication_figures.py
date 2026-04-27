from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure

from src.utils_io import load_nifti


COLORS = {
    "lung": "#00B8D9",
    "regional": "#36B37E",
    "airway": "#57D9A3",
    "artery": "#FF8B00",
    "vein": "#C6538C",
    "nodule": "#FF5630",
    "deform": "#6554C0",
    "collapse": "#FFAB00",
    "qc": "#42526E",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate paper-style DE-CollapseNet figures.")
    parser.add_argument("--run_root", default="DE_CollapseNet_Overnight/modular_anatomy_fulltrain_outputs/run_20260427_0907_regional_aware")
    parser.add_argument("--patient_id", default="P014")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    fig_dir = run_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_pseudolabel_dashboard(run_root, args.patient_id, fig_dir)
    make_representative_case(run_root, args.patient_id, fig_dir)
    print(f"Publication figures written to: {fig_dir}")


def make_pseudolabel_dashboard(run_root: Path, patient_id: str, fig_dir: Path) -> None:
    phase = "expiration"
    cache = np.load(run_root / "cache" / f"{patient_id}.npz")
    ct = cache["exp"].astype(np.float32)
    lung = cache["exp_mask"].astype(bool)
    region = cache["exp_region"].astype(np.float32)
    z = int(np.argmax(lung.sum(axis=(0, 1))))
    artery = load_optional(run_root / "masks" / "vessels" / f"{patient_id}_{phase}_artery_candidate.nii.gz", ct.shape)
    vein = load_optional(run_root / "masks" / "vessels" / f"{patient_id}_{phase}_vein_candidate.nii.gz", ct.shape)
    airway = load_optional(run_root / "masks" / "vessels" / f"{patient_id}_{phase}_airway_candidate.nii.gz", ct.shape)
    seg = read_csv(run_root / "tables" / "selected_training_mode.csv")
    rel = read_csv(run_root / "tables" / "vessel_nodule_relation.csv")
    nodule_sources = ", ".join(sorted(rel.get("nodule_source", pd.Series(dtype=str)).dropna().astype(str).unique())) if not rel.empty else "missing"
    fig = plt.figure(figsize=(15, 7), dpi=220)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.2, 1.2, 1.2, 1.0])
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    panels = [
        ("A. CT + lung mask", lung.astype(float), "winter"),
        ("B. Regional / lobe proxy", region, "Greens"),
        ("C. Anatomy candidates overlay", (artery > 0) + 2 * (vein > 0) + 3 * (airway > 0), "turbo"),
    ]
    for ax, (title, overlay, cmap) in zip(axes, panels):
        ax.imshow(ct[:, :, z].T, cmap="gray", vmin=-1, vmax=1, origin="lower")
        if np.nanmax(overlay) > 0:
            ax.imshow(np.ma.masked_where(overlay[:, :, z].T <= 0, overlay[:, :, z].T), cmap=cmap, alpha=0.45, origin="lower")
        ax.set_title(title, fontsize=11, loc="left", weight="bold")
        ax.axis("off")
    ax = fig.add_subplot(gs[0, 3])
    ax.axis("off")
    row = seg.iloc[0].to_dict() if not seg.empty else {}
    lines = [
        "QC summary",
        "",
        "Lung mask: available / weak-pass",
        "Regional proxy: weak label, loss-enabled",
        "Vessel candidate: visual-only",
        "Airway candidate: visual-only",
        f"Nodule source: {nodule_sources}",
        "",
        f"Training permission: {row.get('selected_training_mode', 'regional_aware')}",
        "Conclusion: not clinical-grade anatomy labels",
    ]
    ax.text(0.02, 0.96, "\n".join(lines), va="top", fontsize=10.5, color="#172B4D")
    fig.suptitle("Pseudo-label QC dashboard: QC-gated heterogeneous anatomy supervision", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_pseudolabel_qc_dashboard_publication.png", bbox_inches="tight")
    plt.close(fig)


def make_representative_case(run_root: Path, patient_id: str, fig_dir: Path) -> None:
    cache = np.load(run_root / "cache" / f"{patient_id}.npz")
    fixed = cache["exp"].astype(np.float32)
    fixed_mask = cache["exp_mask"].astype(bool)
    region = cache["exp_region"].astype(np.float32)
    warped_mask, _, _ = load_nifti(run_root / "deformation" / "displacement_field" / f"{patient_id}_DL_warped_inspiration_lung_mask.nii.gz")
    jac, _, _ = load_nifti(run_root / "deformation" / "jacobian_map" / f"{patient_id}_DL_jacobian_map.nii.gz")
    comp, _, _ = load_nifti(run_root / "deformation" / "collapse_map" / f"{patient_id}_DL_collapse_map.nii.gz")
    flow, _, _ = load_nifti(run_root / "deformation" / "displacement_field" / f"{patient_id}_DL_displacement_field.nii.gz")
    dl = read_csv(run_root / "tables" / "dl_registration_metrics.csv")
    jac_tbl = read_csv(run_root / "tables" / "jacobian_metrics.csv")
    m = dl[dl["patient_id"].astype(str) == patient_id].iloc[0].to_dict()
    j = jac_tbl[jac_tbl["patient_id"].astype(str) == patient_id].iloc[0].to_dict()
    z = int(np.argmax(fixed_mask.sum(axis=(0, 1))))
    fig = plt.figure(figsize=(17, 9), dpi=220)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.35])
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(fixed[:, :, z].T, cmap="gray", vmin=-1, vmax=1, origin="lower")
    ax1.contour(fixed_mask[:, :, z].T, levels=[0.5], colors=[COLORS["lung"]], linewidths=1)
    ax1.contour(warped_mask[:, :, z].T, levels=[0.5], colors=["#FFAB00"], linewidths=1)
    ax1.set_title("A. CT overlay + lung contour", loc="left", fontsize=10, weight="bold")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(fixed[:, :, z].T, cmap="gray", vmin=-1, vmax=1, origin="lower")
    step = max(3, flow.shape[0] // 20)
    xs, ys = np.meshgrid(np.arange(0, flow.shape[0], step), np.arange(0, flow.shape[1], step), indexing="ij")
    valid = fixed_mask[::step, ::step, z]
    ax2.quiver(xs[valid], ys[valid], flow[::step, ::step, z, 0][valid], flow[::step, ::step, z, 1][valid], color=COLORS["deform"], scale=95, width=0.004)
    ax2.set_title("B. Vector field", loc="left", fontsize=10, weight="bold")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(np.ma.masked_where(~fixed_mask[:, :, z].T, jac[:, :, z].T), cmap="coolwarm", vmin=0.5, vmax=1.5, origin="lower")
    ax3.set_title("C. Jacobian map", loc="left", fontsize=10, weight="bold")
    ax3.axis("off")
    plt.colorbar(im3, ax=ax3, fraction=0.046, label="<1 compression, >1 expansion")

    ax4 = fig.add_subplot(gs[1, 0])
    im4 = ax4.imshow(np.ma.masked_where(~fixed_mask[:, :, z].T, comp[:, :, z].T), cmap="inferno", vmin=0, vmax=1, origin="lower")
    ax4.contour(region[:, :, z].T, levels=[1, 2, 3, 4, 5], colors=["white"], linewidths=0.35, alpha=0.7)
    ax4.set_title("D. Compression map", loc="left", fontsize=10, weight="bold")
    ax4.axis("off")
    plt.colorbar(im4, ax=ax4, fraction=0.046)

    ax5 = fig.add_subplot(gs[1, 1:3], projection="3d")
    surface_plot(ax5, fixed_mask, comp)
    ax5.set_title("E. 3D regional collapse surface", fontsize=10, weight="bold")

    ax6 = fig.add_subplot(gs[:, 3])
    ax6.axis("off")
    lines = [
        f"Representative regional-aware result: {patient_id}",
        "",
        f"Dice: {float(m['dl_deformable_dice']):.3f}",
        f"Mean displacement: {float(m['mean_displacement_mm']):.2f} mm",
        f"P95 displacement: {float(m['p95_displacement_mm']):.2f} mm",
        f"Negative Jacobian: {float(j['negative_jacobian_ratio']):.4f}",
        "",
        "Jacobian interpretation:",
        "Blue: compression (<1)",
        "Red: expansion (>1)",
        "Jacobian <= 0: non-physical folding",
        "",
        "Training mode:",
        "regional-aware anatomy-stage",
        "not validated lobe/full anatomy-aware",
    ]
    ax6.text(0.03, 0.96, "\n".join(lines), va="top", fontsize=11, color="#172B4D")
    fig.suptitle("Representative regional-aware deformation result", fontsize=16, weight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / f"fig_representative_case_{patient_id}_publication.png", bbox_inches="tight")
    plt.close(fig)


def surface_plot(ax, mask: np.ndarray, comp: np.ndarray) -> None:
    if mask.sum() < 100:
        ax.axis("off")
        return
    verts, faces, _, _ = measure.marching_cubes(mask.astype(np.uint8), level=0.5)
    centers = verts[faces].mean(axis=1).astype(int)
    centers[:, 0] = np.clip(centers[:, 0], 0, comp.shape[0] - 1)
    centers[:, 1] = np.clip(centers[:, 1], 0, comp.shape[1] - 1)
    centers[:, 2] = np.clip(centers[:, 2], 0, comp.shape[2] - 1)
    vals = np.clip(comp[centers[:, 0], centers[:, 1], centers[:, 2]], 0, 1)
    mesh = Poly3DCollection(verts[faces], alpha=0.72, linewidth=0)
    mesh.set_facecolor(plt.cm.inferno(vals))
    ax.add_collection3d(mesh)
    ax.set_xlim(verts[:, 0].min(), verts[:, 0].max())
    ax.set_ylim(verts[:, 1].min(), verts[:, 1].max())
    ax.set_zlim(verts[:, 2].min(), verts[:, 2].max())
    ax.view_init(elev=20, azim=35)
    ax.set_axis_off()


def load_optional(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    if not path.exists():
        return np.zeros(shape, dtype=np.uint8)
    data, _, _ = load_nifti(path, dtype=np.float32)
    return (data > 0.5).astype(np.uint8)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()


if __name__ == "__main__":
    main()

