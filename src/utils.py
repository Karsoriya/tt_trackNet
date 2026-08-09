"""
Shared utility functions:
  - Gaussian heatmap generation (for training labels)
  - Heatmap -> (x, y, confidence) decoding (for inference)
  - Pixel <-> real-world coordinate calibration (homography)
  - Simple trajectory smoothing / gap interpolation
"""

import numpy as np
import cv2

# --------------------------------------------------------------------------
# Heatmap generation (training)
# --------------------------------------------------------------------------
def generate_gaussian_heatmap(height, width, cx, cy, sigma=5, visible=True):
    """Create a single-channel Gaussian heatmap centered at (cx, cy)."""
    heatmap = np.zeros((height, width), dtype=np.float32)
    if not visible or cx is None or cy is None:
        return heatmap
    if not (0 <= cx < width and 0 <= cy < height):
        return heatmap

    x = np.arange(0, width, 1, np.float32)
    y = np.arange(0, height, 1, np.float32)[:, None]
    heatmap = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2))
    return heatmap.astype(np.float32)


# --------------------------------------------------------------------------
# Heatmap decoding (inference)
# --------------------------------------------------------------------------
def heatmap_to_coord(heatmap, conf_threshold=0.5):
    """
    Decode a single-channel probability heatmap into a ball coordinate.
    Returns (x, y, confidence) or (None, None, 0.0) if no detection above
    threshold.
    """
    heatmap = np.asarray(heatmap, dtype=np.float32)
    max_val = float(heatmap.max())
    if max_val < conf_threshold:
        return None, None, max_val

    # Binarize and find largest connected blob (reduces noise from multiple
    # local maxima on frame with a bright background, etc.)
    binary = (heatmap * 255 >= conf_threshold * 255).astype(np.uint8)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels <= 1:
        # fallback to simple argmax
        y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        return float(x), float(y), max_val

    # pick the blob (excluding background label 0) with highest peak value
    best_label, best_peak = None, -1
    for lbl in range(1, n_labels):
        mask = labels == lbl
        peak = heatmap[mask].max()
        if peak > best_peak:
            best_peak = peak
            best_label = lbl

    cx, cy = centroids[best_label]
    return float(cx), float(cy), float(best_peak)

# --------------------------------------------------------------------------
# Calibration: pixel space -> real-world (meters) via homography
# --------------------------------------------------------------------------
class CourtCalibrator:
    """
    Maps pixel coordinates to real-world table coordinates (in meters) using
    a homography computed from >=4 known table reference points.

    Standard ITTF table dimensions: 2.74m (length) x 1.525m (width).
    Provide the 4 corners of the table as seen in the video (pixel coords,
    clockwise from top-left) to calibrate.
    """
    
    TABLE_LENGTH_M = 2.74
    TABLE_WIDTH_M = 1.525

    def __init__(self, pixel_corners=None):
        self.H = None
        if pixel_corners is not None:
            self.calibrate(pixel_corners)

    def calibrate(self, pixel_corners):
        """
        pixel_corners: list of 4 (x, y) points in the image corresponding to
        the table corners in order: top-left, top-right, bottom-right,
        bottom-left (as viewed in the frame).
        """
        src = np.array(pixel_corners, dtype=np.float32)
        dst = np.array(
            [
                [0, 0],
                [self.TABLE_LENGTH_M, 0],
                [self.TABLE_LENGTH_M, self.TABLE_WIDTH_M],
                [0, self.TABLE_WIDTH_M],
            ],
            dtype=np.float32,
        )
        self.H, _ = cv2.findHomography(src, dst, method=0)
        return self.H

    def pixel_to_world(self, x, y):
        """Convert a pixel coordinate to real-world meters using the homography."""
        if self.H is None:
            return None, None
        pt = np.array([[x, y]], dtype=np.float32).reshape(-1, 1, 2)
        world = cv2.perspectiveTransform(pt, self.H)
        return float(world[0, 0, 0]), float(world[0, 0, 1])

class SimpleScaleCalibrator:
    """
    Fallback calibrator when only a single pixels-per-meter scale factor is
    known (e.g. approximate, no full homography). Assumes a roughly
    fronto-parallel camera view; less accurate than CourtCalibrator for
    depth-varying motion, but requires no manual corner picking.
    """

    def __init__(self, pixels_per_meter):
        self.ppm = pixels_per_meter

    def pixel_to_world(self, x, y):
        return x / self.ppm, y / self.ppm


# --------------------------------------------------------------------------
# Trajectory post-processing
# --------------------------------------------------------------------------
def interpolate_gaps(frame_idxs, xs, ys, max_gap=5):
    """
    Linearly interpolate short gaps (missed detections) in a trajectory.
    frame_idxs, xs, ys: lists/arrays of equal length; xs[i]/ys[i] may be NaN.
    max_gap: maximum consecutive missing frames to interpolate across.
    Returns new arrays with short gaps filled (long gaps left as NaN).
    """
    xs = np.array(xs, dtype=np.float64)
    ys = np.array(ys, dtype=np.float64)
    n = len(xs)
    valid = ~np.isnan(xs)

    if valid.sum() < 2:
        return xs, ys

    valid_idx = np.where(valid)[0]
    for i in range(len(valid_idx) - 1):
        a, b = valid_idx[i], valid_idx[i + 1]
        gap = b - a
        if 1 < gap <= max_gap + 1:
            for k in range(a + 1, b):
                t = (k - a) / gap
                xs[k] = xs[a] * (1 - t) + xs[b] * t
                ys[k] = ys[a] * (1 - t) + ys[b] * t
    return xs, ys


def moving_average_smooth(values, window=3):
    """Simple centered moving-average smoothing that keeps array length and
    ignores NaNs."""
    values = np.array(values, dtype=np.float64)
    n = len(values)
    out = np.copy(values)
    half = window // 2
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        window_vals = values[lo:hi]
        window_vals = window_vals[~np.isnan(window_vals)]
        if len(window_vals) > 0:
            out[i] = np.mean(window_vals)
    return out
