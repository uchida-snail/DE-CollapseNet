# DE-CollapseNet Overnight / FullTrain

This folder contains the lightweight deep-learning add-on for the existing `DE_CollapseNet` baseline.

The pipeline keeps the traditional registration outputs as the comparison baseline and adds:

- NPZ cache from paired inspiration/expiration NIfTI files
- weak lung/lobe labels and optional anatomy candidate labels
- VoxelMorph-like and diffeomorphic `DE-CollapseNet` variants
- time-limited overnight training and unlimited full training
- decomposed train/validation losses with identical components
- negative-Jacobian and displacement QC curves
- best loss, best validation Dice, best Jacobian, and best composite checkpoints
- optional lungmask / TotalSegmentator / manual-nodule fallback integration
- DL displacement, Jacobian, and compression maps
- DL vs rigid/affine/traditional deformable comparison tables
- figures, reports, and error report on failure

The model is intended as a small-sample training baseline, not as a final clinical-grade registration or anatomical segmentation system.

## Clinical / Engineering Positioning

`DE-CollapseNet` is framed as a staged anatomy-aware pulmonary collapse modeling system for thoracic surgical navigation and dynamic biological margin analysis. The goal is not only to compare inspiration and expiration lung volume, but to map a preoperative inflated 3D model into a low-volume/collapsed anatomical space and convert that deformation into surgical variables:

- displacement field and Jacobian compression map
- regional or lobe-level collapse estimates
- vessel, airway, pleura, and nodule relation tables
- nodule-region displacement and compression
- candidate dynamic biological margin figures

Do not describe fallback masks as validated anatomy labels. Vessel and nodule candidates are visualization and relation-analysis priors unless QC explicitly passes.

## Smoke Test

```powershell
python -X utf8 .\DE_CollapseNet_Overnight\overnight_train_decollapse.py `
  --max_hours 0.05 `
  --epochs 2 `
  --num_workers 0 `
  --image_size 64 64 64 `
  --out_root .\DE_CollapseNet_Overnight\overnight_outputs_smoke
```

## Full Overnight Run

```powershell
python -X utf8 .\DE_CollapseNet_Overnight\overnight_train_decollapse.py `
  --max_hours 8 `
  --epochs 500 `
  --image_size 128 128 128 `
  --batch_size 1 `
  --num_workers 0 `
  --amp `
  --cache_npz `
  --export_figures `
  --export_report
```

## Step 1: Pseudo-label + QC Only

Run external-model preflight before anatomy-aware full training. It creates `segmentation_qc.csv`, `vessel_nodule_relation.csv`, and pseudo-label QC dashboards, then stops before training.

Level 1, single patient:

```powershell
python -X utf8 .\DE_CollapseNet_Overnight\segmentation_preflight.py `
  --baseline_root .\DE_CollapseNet `
  --out_root .\DE_CollapseNet_Overnight\segmentation_preflight_level1 `
  --level level1 `
  --run_lungmask `
  --run_totalseg_lobes `
  --run_totalseg_vessels `
  --manual_nodule_csv .\DE_CollapseNet_Overnight\manual_nodules.csv `
  --seg_device gpu `
  --seg_timeout_sec 900
```

Only after Level 1 and Level 2 pass should the same modules be enabled in `full_train_decollapse.py`.

```powershell
python -X utf8 .\DE_CollapseNet_Overnight\full_train_decollapse.py `
  --data_root .\DE_CollapseNet\data `
  --baseline_root .\DE_CollapseNet `
  --out_root .\DE_CollapseNet_Overnight\fulltrain_qc_outputs `
  --standard_series Bl57_1.0_DET_AB_lung `
  --run_lungmask `
  --run_totalseg_lobes `
  --run_totalseg_vessels `
  --use_manual_nodule_fallback `
  --manual_nodule_csv .\DE_CollapseNet_Overnight\manual_nodules.csv `
  --seg_device gpu `
  --cache_npz `
  --qc_only
```

If `manual_nodules.csv` is absent, the nodule module records `nodule_source=missing` in `vessel_nodule_relation.csv` and continues.

Current status fields:

- `segmentation_mode=fallback_only`: fallback candidates only.
- `segmentation_mode=regional_proxy`: coarse regional anatomical proxy is available.
- `segmentation_mode=regional_proxy_external_model_failed`: external lobe/vessel models failed, but regional proxy allows regional-aware engineering training.
- `segmentation_mode=external_model_attempted_failed`: external models were attempted but failed; anatomy-aware fulltrain is blocked.
- `segmentation_mode=external_model_partial`: external labels are partial and need review.
- `segmentation_mode=external_lobe_qc_pass`: lobe labels are available after QC.
- `segmentation_mode=external_lobe_vessel_partial`: lobe labels are available and vessel candidates may be visualized, but vessels are not loss supervision.
- `segmentation_mode=external_model_qc_pass`: external pseudo-labels are available for anatomy-aware fulltrain after visual QC.
- `fulltrain_permission=registration_only_allowed`: registration-only engineering fulltrain is allowed.
- `fulltrain_permission=regional_aware_allowed`: regional proxy Dice can be used as a coarse anatomical-region constraint.
- `fulltrain_permission=regional_aware_allowed_lobe_model_failed`: regional-aware engineering training is allowed, but true lobe-aware claims are blocked.
- `fulltrain_permission=lobe_aware_allowed`: validated lobe labels can supervise lobe Dice.
- `fulltrain_permission=lobe_aware_vessel_visual_allowed`: vessel candidates can be shown and measured, but not used as training loss.
- `fulltrain_permission=nodule_relation_allowed`: nodule relation analysis is allowed; nodule segmentation loss remains disabled.
- `fulltrain_permission=full_anatomy_aware_allowed`: full anatomy-aware training may be considered after visual QC.

## Regional Proxy Stage

When lungmask or TotalSegmentator are blocked, build coarse regional proxies from the existing whole-lung masks. These are not true lobe segmentations; they are engineering weak labels for regional anatomical constraints.

```powershell
python -X utf8 .\DE_CollapseNet_Overnight\build_regional_lobe_proxy.py `
  --baseline_root .\DE_CollapseNet `
  --out_root .\DE_CollapseNet_Overnight\regional_proxy_outputs
```

The script writes:

- `tables/regional_proxy_metrics.csv`
- `tables/regional_proxy_qc.csv`
- `figures/*_regional_proxy_qc.png`

Regional-aware training can then be run without waiting for external segmentation:

```powershell
python -X utf8 .\DE_CollapseNet_Overnight\regional_aware_fulltrain.py `
  --num_workers 0 `
  --amp `
  --export_figures `
  --export_report
```

This run uses `NCC + whole lung Dice + regional proxy Dice + smoothness + bending + Jacobian penalty + inverse consistency`. Report it as regional-aware engineering fulltrain, not validated lobe-aware training.

## Modular Anatomy Gate

Use the modular entry when you want the script to read QC status and automatically downgrade to the safest permitted training level.

```powershell
python -X utf8 .\DE_CollapseNet_Overnight\modular_anatomy_fulltrain.py `
  --qc_table .\DE_CollapseNet_Overnight\fulltrain_qc_outputs\tables\segmentation_qc.csv `
  --num_workers 0 `
  --amp `
  --export_figures `
  --export_report
```

The intended progression is:

```text
registration-only
-> regional-aware
-> lobe-aware
-> lobe-aware + vessel visual
-> nodule-relation
-> full anatomy-aware
```

## Step 2: FullTrain Candidate

After QC review, use a full-train command with explicit loss weights. The goal is not Dice alone; the composite checkpoint penalizes folding and unrealistic displacement.

```powershell
python -X utf8 .\DE_CollapseNet_Overnight\full_train_decollapse.py `
  --data_root .\DE_CollapseNet\data `
  --baseline_root .\DE_CollapseNet `
  --out_root .\DE_CollapseNet_Overnight\fulltrain_outputs `
  --standard_series Bl57_1.0_DET_AB_lung `
  --run_lungmask `
  --run_totalseg_lobes `
  --run_totalseg_vessels `
  --use_manual_nodule_fallback `
  --model decollapsenet_mid `
  --diffeomorphic `
  --direction insp_to_exp `
  --image_size 160 160 160 `
  --batch_size 1 `
  --grad_accum 2 `
  --num_workers 2 `
  --amp `
  --cache_npz `
  --loss_ncc 1.0 `
  --loss_lung_dice 0.5 `
  --loss_lobe_dice 0.2 `
  --loss_smooth 0.10 `
  --loss_bending 0.05 `
  --loss_jacobian 0.05 `
  --loss_inverse 0.05 `
  --save_every 25 `
  --eval_every 25 `
  --export_figures_every 100 `
  --save_best_composite `
  --stop_if_nan `
  --export_figures `
  --export_report
```

If `num_workers=2` still fails with `WinError 5`, rerun with `--num_workers 0`.

## Registration-Only FullTrain

Use this while external segmentation is blocked. It does not enable lungmask, TotalSegmentator, lobe loss, vessel consistency, or nodule supervision.

```powershell
python -X utf8 .\DE_CollapseNet_Overnight\registration_only_fulltrain.py `
  --num_workers 0 `
  --amp `
  --cache_npz `
  --export_figures `
  --export_report
```

Report wording: this is a registration-only engineering full-train using fallback lung masks, not an anatomy-aware full-train with validated open-source pseudo-labels.

Resume example:

```powershell
python -X utf8 .\DE_CollapseNet_Overnight\full_train_decollapse.py `
  --out_root .\DE_CollapseNet_Overnight\fulltrain_outputs `
  --resume .\DE_CollapseNet_Overnight\fulltrain_outputs\checkpoints\last.pt
```
