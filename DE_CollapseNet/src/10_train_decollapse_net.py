#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path


def main() -> None:
    out = Path(__file__).resolve().parents[1] / "outputs" / "reports" / "training_scope_note.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "DE-CollapseNet training skeleton is present under models/. Full training is deferred until lobe/vessel/nodule labels pass manual QC.\n",
        encoding="utf-8",
    )
    print(out)


if __name__ == "__main__":
    main()
