from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compatibility wrapper for TotalSegmentator.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--roi_subset", nargs="*", default=None)
    args = parser.parse_args()

    import matplotlib
    import matplotlib.cm as cm

    if not hasattr(cm, "register_cmap") and hasattr(matplotlib, "colormaps"):
        def register_cmap(name=None, cmap=None, **kwargs):
            return matplotlib.colormaps.register(cmap, name=name, force=kwargs.get("override_builtin", False))

        cm.register_cmap = register_cmap

    from totalsegmentator.python_api import totalsegmentator

    totalsegmentator(
        input=Path(args.input),
        output=Path(args.output),
        task=args.task,
        roi_subset=args.roi_subset,
        device=args.device,
        quiet=True,
    )


if __name__ == "__main__":
    main()
