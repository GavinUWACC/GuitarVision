import numpy as np
from skimage import filters, transform

# ------------------------------------------------------------
# Robust line clipping (keeps drawn lines within image bounds)
# ------------------------------------------------------------
def line_to_segment(theta, rho, width, height, eps=1e-9):
    """Convert (theta, rho) to two endpoints clipped to the image box."""
    w, h = float(width), float(height)
    c, s = np.cos(theta), np.sin(theta)
    pts = []

    # Intersect with vertical borders x = 0, x = w-1
    if abs(s) > eps:
        y = (rho - 0.0 * c) / s
        if 0.0 <= y <= h - 1:
            pts.append((0.0, y))
        y = (rho - (w - 1) * c) / s
        if 0.0 <= y <= h - 1:
            pts.append((w - 1, y))

    # Intersect with horizontal borders y = 0, y = h-1
    if abs(c) > eps:
        x = (rho - 0.0 * s) / c
        if 0.0 <= x <= w - 1:
            pts.append((x, 0.0))
        x = (rho - (h - 1) * s) / c
        if 0.0 <= x <= w - 1:
            pts.append((x, h - 1))

    # Deduplicate and choose the two farthest points
    uniq, seen = [], set()
    for x, y in pts:
        key = (round(x, 3), round(y, 3))
        if key not in seen:
            seen.add(key)
            uniq.append((x, y))

    if len(uniq) < 2:
        return None
    if len(uniq) > 2:
        dmax, best = -1, None
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                dx = uniq[i][0] - uniq[j][0]
                dy = uniq[i][1] - uniq[j][1]
                d = dx * dx + dy * dy
                if d > dmax:
                    dmax, best = d, (uniq[i], uniq[j])
        return best
    return uniq[0], uniq[1]


# ------------------------------------------------------------
# Main detection function
# ------------------------------------------------------------
def detect_frets_and_strings(image_gray):
    """Detect fret and string lines using linear Hough transform."""
    blurred = filters.gaussian(image_gray, sigma=1.0)
    sobel_v = filters.sobel_v(blurred)
    sobel_h = filters.sobel_h(blurred)

    # Hough transforms
    h_v, t_v, d_v = transform.hough_line(sobel_v)
    h_h, t_h, d_h = transform.hough_line(sobel_h)

    # Dynamic thresholds based on accumulator maxima
    thr_v = 0.5 * np.max(h_v)
    thr_h = 0.5 * np.max(h_h)

    # Limit peaks for stability
    lines_v = transform.hough_line_peaks(h_v, t_v, d_v, threshold=thr_v, num_peaks=6)
    lines_h = transform.hough_line_peaks(h_h, t_h, d_h, threshold=thr_h, num_peaks=12)

    frets = list(zip(lines_v[1], lines_v[2]))     # (theta, rho)
    strings = list(zip(lines_h[1], lines_h[2]))   # (theta, rho)
    return frets, strings
