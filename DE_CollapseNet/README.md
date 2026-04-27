# DE-CollapseNet baseline

This project upgrades the initial dual-energy CT lung-collapse pre-analysis into a baseline framework for 3D pulmonary collapse and anatomy-aware deformation modeling.

## Scope

- Standard input: `Bl57_1.0_DET_AB_lung`
- Phase pairing: inspiration vs expiration from aerated lung volume
- Weak labels: whole lung and lobe proxy masks
- Registration: center translation, bounding-box affine proxy, and demons deformable registration on signed-distance maps
- Outputs: displacement field, Jacobian map, collapse map, lobe-level collapse metrics, parameter sensitivity tables, STL lung surfaces, paper-style figures, and report drafts

## Run

From `E:\肺塌陷`:

```powershell
python -X utf8 .\DE_CollapseNet\run_all.py --demons-iterations 35
```

For a quick smoke test:

```powershell
python -X utf8 .\DE_CollapseNet\run_all.py --max-patients 1 --demons-iterations 5
```

## Important Boundary

This baseline does not claim direct prediction of intraoperative one-lung ventilation deformation. It uses paired dual-phase dual-energy CT as an imaging surrogate to quantify inflated-to-low-volume lung deformation.

The lobe labels are weak proxy labels and must be manually reviewed before any final manuscript analysis. Vessel, bronchus, and nodule relation tables are scaffolded and ready for labels or a dedicated segmentation model.
