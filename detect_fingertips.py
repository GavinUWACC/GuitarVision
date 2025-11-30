import numpy as np
from skimage import color, feature, transform

def detect_fingertips(image_gray, min_r=5, max_r=15):
    """Detect fingertip-like circles using circular Hough transform."""
    # Step 1. Canny edge detection
    edges = feature.canny(image_gray, sigma=2.0)

    # Step 2. Compute Hough accumulator for all radii
    hough_radii = np.arange(min_r, max_r, 2)
    hough_res = transform.hough_circle(edges, hough_radii)

    # Step 3. Extract peaks across all radii
    accums, cx, cy, radii = transform.hough_circle_peaks(
        hough_res, hough_radii, total_num_peaks=10
    )

    centers = [(x, y, r) for x, y, r in zip(cx, cy, radii)]
    return centers, edges
