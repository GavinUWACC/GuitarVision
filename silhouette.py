import argparse
import numpy as np
from pathlib import Path
from skimage.io import imread, imsave
from skimage.color import rgb2hsv, rgb2gray
from skimage.filters import gaussian
from skimage.morphology import remove_small_objects, remove_small_holes, closing, square, opening, rectangle
from skimage.feature import canny
from skimage import img_as_ubyte


def segment_hand(img_rgb, blur_sigma=1.0):
    """
    Basic skin-color segmentation using HSV.
    Returns a boolean mask where True ≈ skin.
    """
    hsv = rgb2hsv(img_rgb)
    h, s, v = hsv[...,0], hsv[...,1], hsv[...,2]

    # crude skin-color range in HSV (tune for your lighting)
    skin_mask = (
        (h > 0.01) & (h < 0.1) &   # reddish–orange hues
        (s > 0.23) & (s < 0.75) &
        (v > 0.35) & (v < 0.95)
    )

    # morphological cleanup
    mask = closing(skin_mask, square(5))
    mask = remove_small_holes(mask, area_threshold=150)
    mask = remove_small_objects(mask, min_size=300)

    # remove long horizontal features
    mask = opening(mask, rectangle(1, 50))  

    if blur_sigma > 0:
        mask = gaussian(mask.astype(float), sigma=blur_sigma) > 0.5
    return mask


def main():
    ap = argparse.ArgumentParser(description="Pipeline B: hand silhouette → edges")
    ap.add_argument("input", help="input image (with hand)")
    ap.add_argument("--outdir", default=".", help="output directory")
    ap.add_argument("--sigma", type=float, default=1.4, help="Canny sigma")
    args = ap.parse_args()

    in_path = Path(args.input)
    outdir  = Path(args.outdir)
    outdir.mkdir(exist_ok=True, parents=True)

    rgb = imread(str(in_path))
    # --- Step 1: segment hand
    mask = segment_hand(rgb)

    imsave(outdir / f"{in_path.stem}_hand_mask.png", img_as_ubyte(mask))

    # --- Step 2: edge mapping on the mask silhouette
    edges = canny(mask.astype(float), sigma=args.sigma)
    imsave(outdir / f"{in_path.stem}_hand_edges.png", img_as_ubyte(edges))

    print("Saved:")
    print(f"  → {outdir / (in_path.stem + '_hand_mask.png')}")
    print(f"  → {outdir / (in_path.stem + '_hand_edges.png')}")


if __name__ == "__main__":
    main()
