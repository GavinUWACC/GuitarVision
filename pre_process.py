import argparse
import numpy as np
from pathlib import Path

from skimage.io import imread, imsave
from skimage.color import rgb2gray
from skimage.feature import canny
from skimage import img_as_ubyte
from skimage.filters import gaussian


def auto_thresholds(gray, p_low=20, p_high=80):
    """
    Canny in scikit-image expects thresholds in [0,1].
    We pick percentiles as a simple, robust default.
    """
    lo = np.percentile(gray, p_low)
    hi = np.percentile(gray, p_high)
    # ensure lo < hi and both in [0,1]
    lo = float(np.clip(lo, 0.0, 1.0))
    hi = float(np.clip(max(hi, lo + 1e-6), 0.0, 1.0))
    return lo, hi


def main():
    ap = argparse.ArgumentParser(description="Step 01: Canny edge image")
    ap.add_argument("input", help="path to input image (jpg/png)")
    ap.add_argument("--out", default=None, help="path to save edge image (PNG). default: <input>_canny.png")
    ap.add_argument("--sigma", type=float, default=1.4, help="Gaussian blur sigma for Canny (default: 1.4)")
    ap.add_argument("--low", type=float, default=None, help="low threshold in [0,1] (default: auto)")
    ap.add_argument("--high", type=float, default=None, help="high threshold in [0,1] (default: auto)")
    ap.add_argument("--denoise", type=float, default=0.8, help="extra gaussian denoise before Canny (default: 0.8, 0=off)")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.out) if args.out else in_path.with_name(in_path.stem + "_canny.png")

    # 1) load and convert to grayscale in [0,1]
    rgb = imread(str(in_path))                  # skimage loads as RGB
    gray = rgb2gray(rgb).astype(np.float32)     # [0,1]

    # optional gentle denoise to reduce wood grain/finger texture
    if args.denoise > 0:
        gray = gaussian(gray, sigma=args.denoise, preserve_range=True)

    # thresholds
    low, high = (args.low, args.high)
    if low is None or high is None:
        low, high = auto_thresholds(gray, p_low=20, p_high=80)

    # 2) Canny
    edges = canny(gray, sigma=args.sigma, low_threshold=low, high_threshold=high)

    # save as 8-bit PNG (white edges on black)
    imsave(str(out_path), img_as_ubyte(edges))

    print(f"saved canny edge image -> {out_path}")
    print(f"params: sigma={args.sigma}, low={low:.4f}, high={high:.4f}, denoise={args.denoise}")


if __name__ == "__main__":
    main()
