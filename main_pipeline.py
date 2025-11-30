import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import color, img_as_float

from detect_lines import detect_frets_and_strings, line_to_segment
from detect_fingertips import detect_fingertips

# --- Load and preprocess ---
img = cv2.imread("imgs/e_maj_clear.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = img_as_float(color.rgb2gray(img))

# --- Detect frets and strings ---
frets, strings = detect_frets_and_strings(gray)

# --- Detect fingertips ---
fingertips, edges = detect_fingertips(gray)

# --- Visualization ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.imshow(img)
ax.set_xlim(0, img.shape[1] - 1)
ax.set_ylim(img.shape[0] - 1, 0)  # origin at top-left

# Draw clipped line segments
for theta, rho in frets + strings:
    seg = line_to_segment(theta, rho, img.shape[1], img.shape[0])
    if seg:
        (x1, y1), (x2, y2) = seg
        ax.plot([x1, x2], [y1, y2], lw=1.5, color='y')

# Draw fingertip circles
for (x, y, r) in fingertips:
    circ = plt.Circle((x, y), r, color='red', fill=False, lw=2)
    ax.add_patch(circ)

ax.set_title("Detected frets, strings, and fingertips (clipped lines)")
plt.axis("off")
plt.show()
