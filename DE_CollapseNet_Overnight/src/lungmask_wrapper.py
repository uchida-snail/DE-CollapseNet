from __future__ import annotations

import argparse
from pathlib import Path


def patch_matplotlib() -> None:
    import matplotlib
    import matplotlib.cm as cm

    if not hasattr(cm, "register_cmap") and hasattr(matplotlib, "colormaps"):
        def register_cmap(name=None, cmap=None, **kwargs):
            return matplotlib.colormaps.register(cmap, name=name, force=kwargs.get("override_builtin", False))

        cm.register_cmap = register_cmap


def main() -> None:
    parser = argparse.ArgumentParser(description="Compatibility wrapper for lungmask.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--modelname", default="LTRCLobes_R231")
    parser.add_argument("--batchsize", type=int, default=20)
    args = parser.parse_args()
    patch_matplotlib()

    import SimpleITK as sitk
    from lungmask import mask

    image = sitk.ReadImage(str(Path(args.input)))
    if args.modelname == "LTRCLobes_R231":
        segmentation = mask.apply_fused(
            image,
            basemodel="LTRCLobes",
            fillmodel="R231",
            batch_size=args.batchsize,
            tqdm_disable=True,
        )
    else:
        model = mask.get_model(args.modelname)
        segmentation = mask.apply(image, model=model, batch_size=args.batchsize, tqdm_disable=True)
    out = sitk.GetImageFromArray(segmentation.transpose(2, 1, 0).astype("uint8"))
    out.CopyInformation(image)
    sitk.WriteImage(out, str(Path(args.output)))


if __name__ == "__main__":
    main()
