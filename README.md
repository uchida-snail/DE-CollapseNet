# DE-CollapseNet

Dual-energy CT-based anatomy-aware pulmonary collapse modeling for thoracic surgical navigation and dynamic biological margin analysis.

This repository contains the engineering framework for:

- paired inspiratory/expiratory CT inventory and preprocessing;
- regional-aware and heterogeneous anatomy-aware deformable registration training;
- QC-gated anatomy label banking;
- confidence-weighted loss routing;
- displacement, Jacobian, compression/collapse map generation;
- paper-style figures and reports for the DE-CollapseNet workflow.

## Privacy Boundary

This repository is code-first. Raw DICOM/NIfTI volumes, patient folders, derived caches, checkpoints, generated masks, and clinical output artifacts are intentionally excluded by `.gitignore`.

The current validated training stage should be described as regional-aware / heterogeneous v0 unless external lobe, vessel, airway, and nodule labels have passed QC.

## Key Entry Points

- `DE_CollapseNet_Overnight/overnight_train_decollapse.py`
- `DE_CollapseNet_Overnight/modular_anatomy_fulltrain.py`
- `DE_CollapseNet_Overnight/full_anatomy_aware_fulltrain.py`
- `DE_CollapseNet_Overnight/build_anatomy_label_bank.py`
- `DE_CollapseNet_Overnight/create_graphical_abstract.py`
- `DE_CollapseNet_Overnight/make_publication_figures.py`

## Current Concept Figure

The graphical abstract source is stored at:

- `DE_CollapseNet_Overnight/publication_figures/DE-CollapseNet_graphical_abstract.drawio`

