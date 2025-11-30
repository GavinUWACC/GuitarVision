import argparse
import numpy as np
from skimage.io import imread, imsave
from skimage.color import rgb2gray
from skimage.filters import gaussian
from skimage.feature import canny
from skimage.morphology import remove_small_objects, remove_small_holes, closing, opening, square
from skimage import img_as_ubyte, exposure

def background_subtraction(img_with, img_bg, diff_thresh=0.07, smooth_sigma=1.0):
    """
    Return mask of regions that changed between background and with-hand frames.
    """
    img_with = img_with.astype(float) / 255.0
    img_bg   = img_bg.astype(float) / 255.0
    if img_with.shape != img_bg.shape:
        raise ValueError("Images must be same shape and aligned")

    # Absolute difference over color channels
    diff = np.abs(img_with - img_bg)
    diff_gray = np.mean(diff, axis=2)

    # Smooth to remove noise
    diff_blur = gaussian(diff_gray, sigma=smooth_sigma, preserve_range=True)

    # Threshold
    mask = diff_blur > diff_thresh
    return mask

def main():
    ap = argparse.ArgumentParser(description="Hand segmentation via background subtraction")
    ap.add_argument("with_hand", help="image with hand present")
    ap.add_argument("empty_fretboard", help="reference image without hand")
    ap.add_argument("--thresh", type=float, default=0.07, help="difference threshold (default 0.07)")
    ap.add_argument("--sigma", type=float, default=1.0, help="gaussian blur sigma for diff map")
    args = ap.parse_args()

    img_with = imread(args.with_hand)
    img_bg   = imread(args.empty_fretboard)

    mask = background_subtraction(img_with, img_bg,
                                  diff_thresh=args.thresh,
                                  smooth_sigma=args.sigma)

    # cleanup
    mask = closing(mask, square(3))
    mask = remove_small_holes(mask, area_threshold=300)
    mask = remove_small_objects(mask, min_size=500)
    mask = opening(mask, square(5))  # remove thin leftover strings

    # save mask
    mask_u8 = img_as_ubyte(mask)
    imsave("hand_mask.png", mask_u8)

    # edges for fingertip detection
    edges = canny(mask.astype(float), sigma=1.4)
    edges_u8 = img_as_ubyte(edges)
    edges_u8 = exposure.rescale_intensity(edges_u8, out_range="uint8")
    imsave("hand_edges.png", edges_u8)

    print("Saved hand_mask.png and hand_edges.png")

if __name__ == "__main__":
    main()
