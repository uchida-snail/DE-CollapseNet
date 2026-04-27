from __future__ import annotations

from pathlib import Path

import pandas as pd


DEFAULT_CONFIDENCE = {
    "manual": 1.0,
    "medsam_refined": 0.9,
    "lung_mask_existing": 0.85,
    "external_model_qc_pass": 0.8,
    "regional_proxy": 0.4,
    "manual_point_sphere": 0.5,
    "fallback_intensity": 0.05,
    "missing": 0.0,
}


def build_anatomy_label_bank(
    phase_metrics_path: Path,
    regional_proxy_root: Path,
    out_csv: Path,
    segmentation_qc_path: Path | None = None,
    vessel_relation_path: Path | None = None,
) -> pd.DataFrame:
    phase = pd.read_csv(phase_metrics_path, encoding="utf-8-sig")
    seg_qc = read_optional(segmentation_qc_path)
    relation = read_optional(vessel_relation_path)
    rows: list[dict[str, object]] = []
    for _, row in phase.iterrows():
        patient_id = str(row["patient_id"])
        phase_name = str(row["phase"])
        rows.append(
            label_row(
                patient_id,
                phase_name,
                "lung",
                row["mask_path"],
                "lung_mask_existing",
                "weak_pass",
                DEFAULT_CONFIDENCE["lung_mask_existing"],
                True,
                True,
                "dice",
                0.5,
                "Existing whole-lung mask; accepted as weak supervision for deformable registration.",
            )
        )
        proxy_path = regional_proxy_root / "masks" / "lung_lobes" / f"{patient_id}_{phase_name}_regional_lobe_proxy.nii.gz"
        if proxy_path.exists():
            rows.append(
                label_row(
                    patient_id,
                    phase_name,
                    "regional_proxy",
                    proxy_path,
                    "regional_proxy",
                    "weak_pass",
                    DEFAULT_CONFIDENCE["regional_proxy"],
                    True,
                    True,
                    "regional_dice",
                    0.2,
                    "Coarse regional anatomical proxy, not true validated lobe segmentation.",
                )
            )
        else:
            rows.append(missing_row(patient_id, phase_name, "regional_proxy", "Regional proxy missing."))

        seg_row = match_phase(seg_qc, patient_id, phase_name)
        add_visual_candidate_rows(rows, patient_id, phase_name, seg_row)
        add_nodule_rows(rows, patient_id, phase_name, relation)
    bank = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    bank.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return bank


def label_row(
    patient_id: str,
    phase: str,
    structure: str,
    mask_path: object,
    source: str,
    qc_status: str,
    confidence: float,
    allowed_as_input: bool,
    allowed_for_loss: bool,
    loss_type: str,
    loss_weight: float,
    notes: str,
) -> dict[str, object]:
    return {
        "patient_id": patient_id,
        "phase": phase,
        "structure": structure,
        "mask_path": str(mask_path),
        "source": source,
        "qc_status": qc_status,
        "confidence": float(confidence),
        "allowed_as_input": bool(allowed_as_input),
        "allowed_for_loss": bool(allowed_for_loss),
        "loss_type": loss_type,
        "loss_weight": float(loss_weight),
        "notes": notes,
    }


def missing_row(patient_id: str, phase: str, structure: str, notes: str) -> dict[str, object]:
    return label_row(patient_id, phase, structure, "", "missing", "missing", 0.0, False, False, "none", 0.0, notes)


def read_optional(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def match_phase(df: pd.DataFrame, patient_id: str, phase: str) -> pd.Series | None:
    if df.empty or "patient_id" not in df or "phase" not in df:
        return None
    matched = df[(df["patient_id"].astype(str) == patient_id) & (df["phase"].astype(str) == phase)]
    return matched.iloc[0] if not matched.empty else None


def add_visual_candidate_rows(rows: list[dict[str, object]], patient_id: str, phase: str, seg_row: pd.Series | None) -> None:
    if seg_row is None:
        for structure in ["lobe", "artery", "vein", "airway"]:
            rows.append(missing_row(patient_id, phase, structure, "No segmentation QC row available."))
        return
    lobe_source = str(seg_row.get("lobe_source", "missing"))
    if "lungmask" in lobe_source or "totalsegmentator_total_roi_lung_lobes" in lobe_source:
        rows.append(
            label_row(patient_id, phase, "lobe", "", lobe_source, "review", 0.6, True, False, "lobe_dice", 0.2, "External lobe candidate exists but is not marked QC-pass in this run.")
        )
    else:
        rows.append(missing_row(patient_id, phase, "lobe", "Validated lobe mask unavailable; regional proxy should be used instead."))

    vessel_source = str(seg_row.get("vessel_source", "missing"))
    vessel_visual = "fallback_intensity" in vessel_source or "totalsegmentator_lung_vessels" in vessel_source
    vessel_conf = DEFAULT_CONFIDENCE["fallback_intensity"] if "fallback" in vessel_source else 0.35
    vessel_qc = "visual_only" if vessel_visual else "missing"
    for structure in ["artery", "vein", "airway"]:
        rows.append(
            label_row(
                patient_id,
                phase,
                structure,
                "",
                vessel_source if vessel_visual else "missing",
                vessel_qc,
                vessel_conf if vessel_visual else 0.0,
                vessel_visual,
                False,
                "distance_visual_only",
                0.0,
                "Candidate can be visualized or measured, but is not permitted as loss supervision before QC.",
            )
        )


def add_nodule_rows(rows: list[dict[str, object]], patient_id: str, phase: str, relation: pd.DataFrame) -> None:
    rel = match_phase(relation, patient_id, phase)
    if rel is None or str(rel.get("nodule_source", "missing")) == "missing":
        rows.append(missing_row(patient_id, phase, "nodule_point", "Nodule source missing; relation analysis disabled for this phase."))
        return
    rows.append(
        label_row(
            patient_id,
            phase,
            "nodule_point",
            "",
            str(rel.get("nodule_source", "manual_point_sphere")),
            "weak_pass",
            DEFAULT_CONFIDENCE["manual_point_sphere"],
            False,
            False,
            "relation_only",
            0.0,
            "Manual/sphere nodule is allowed for relation/local displacement summaries, not Dice supervision.",
        )
    )

