from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class CollapseCacheDataset(Dataset):
    def __init__(self, cache_paths: list[str | Path]):
        self.cache_paths = [Path(p) for p in cache_paths]

    def __len__(self) -> int:
        return len(self.cache_paths)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        data = np.load(self.cache_paths[idx], allow_pickle=False)
        insp = torch.from_numpy(data["insp"].astype(np.float32))[None]
        exp = torch.from_numpy(data["exp"].astype(np.float32))[None]
        insp_mask = torch.from_numpy(data["insp_mask"].astype(np.float32))[None]
        exp_mask = torch.from_numpy(data["exp_mask"].astype(np.float32))[None]
        if "insp_region" in data and "exp_region" in data:
            insp_region = torch.from_numpy(data["insp_region"].astype(np.float32))[None]
            exp_region = torch.from_numpy(data["exp_region"].astype(np.float32))[None]
        else:
            insp_region = torch.zeros_like(insp_mask)
            exp_region = torch.zeros_like(exp_mask)
        x = torch.cat([insp, exp, insp_mask, exp_mask], dim=0)
        return {
            "x": x,
            "moving": insp,
            "fixed": exp,
            "moving_mask": insp_mask,
            "fixed_mask": exp_mask,
            "moving_region": insp_region,
            "fixed_region": exp_region,
            "spacing": torch.from_numpy(data["spacing"].astype(np.float32)),
            "patient_id": str(data["patient_id"]),
        }
