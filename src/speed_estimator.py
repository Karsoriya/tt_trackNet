"""
SpeedEstimator: converts a sequence of detected ball pixel positions into 
instantaneous and smoothed real-world speed (m/s and km/h), using a
calibrator to map pixels -> meters.
"""

import numpy as np

from .utils import interpolate_gaps, moving_average_smooth


class SpeedEstimator:
    def __init__(self, calibrator, fps, smoothing_window=5, max_gap_interp=5):
        """
        calibrator: object with .pixel_to_world(x, y) -> (X_m, Y_m), e.g.
                    utils.CourtCalibrator or utils.SimpleScaleCalibrator.
                    If None, speed is reported in pixels/second only.
        fps: video frame rate.
        smoothing_window: moving-average window (frames) applied to speed.
        """
        self.calibrator = calibrator
        self.fps = fps
        self.smoothing_window = smoothing_window
        self.max_gap_interp = max_gap_interp

    def compute(self, detections):
        """
        detections: list of dicts from BallDetector.process_video(), each with
                    frame_idx, x, y, detected.
        Returns the same list of dicts, extended in-place with:
            x_interp, y_interp   (pixel coords with short gaps filled)
            world_x_m, world_y_m (real-world meters, if calibrator provided)
            speed_mps, speed_kmh (instantaneous speed between consecutive frames)
            speed_kmh_smoothed
        """
        n = len(detections)
        xs = np.array([d["x"] if d["x"] is not None else np.nan for d in detections])
        ys = np.array([d["y"] if d["y"] is not None else np.nan for d in detections])

        xs_i, ys_i = interpolate_gaps(range(n), xs, ys, max_gap=self.max_gap_interp)

        world_xs = np.full(n, np.nan)
        world_ys = np.full(n, np.nan)
        for i in range(n):
            if not np.isnan(xs_i[i]) and self.calibrator is not None:
                wx, wy = self.calibrator.pixel_to_world(xs_i[i], ys_i[i])
                world_xs[i] = wx
                world_ys[i] = wy

        speed_mps = np.full(n, np.nan)
        speed_pxps = np.full(n, np.nan)
        dt = 1.0 / self.fps

        for i in range(1, n):
            if not np.isnan(xs_i[i]) and not np.isnan(xs_i[i - 1]):
                dpx = np.hypot(xs_i[i] - xs_i[i - 1], ys_i[i] - ys_i[i - 1])
                speed_pxps[i] = dpx / dt
                if self.calibrator is not None and not np.isnan(world_xs[i]) and not np.isnan(world_xs[i - 1]):
                    dm = np.hypot(world_xs[i] - world_xs[i - 1], world_ys[i] - world_ys[i - 1])
                    speed_mps[i] = dm / dt

        speed_mps_smoothed = moving_average_smooth(speed_mps, window=self.smoothing_window)
        speed_pxps_smoothed = moving_average_smooth(speed_pxps, window=self.smoothing_window)

        for i, d in enumerate(detections):
            d["x_interp"] = None if np.isnan(xs_i[i]) else float(xs_i[i])
            d["y_interp"] = None if np.isnan(ys_i[i]) else float(ys_i[i])
            d["world_x_m"] = None if np.isnan(world_xs[i]) else float(world_xs[i])
            d["world_y_m"] = None if np.isnan(world_ys[i]) else float(world_ys[i])

            d["speed_pxps"] = None if np.isnan(speed_pxps[i]) else float(speed_pxps[i])
            d["speed_pxps_smoothed"] = None if np.isnan(speed_pxps_smoothed[i]) else float(speed_pxps_smoothed[i])

            if self.calibrator is not None:
                d["speed_mps"] = None if np.isnan(speed_mps[i]) else float(speed_mps[i])
                d["speed_kmh"] = None if np.isnan(speed_mps[i]) else float(speed_mps[i] * 3.6)
                sm = speed_mps_smoothed[i]
                d["speed_mps_smoothed"] = None if np.isnan(sm) else float(sm)
                d["speed_kmh_smoothed"] = None if np.isnan(sm) else float(sm * 3.6)
            else:
                d["speed_mps"] = None
                d["speed_kmh"] = None
                d["speed_mps_smoothed"] = None
                d["speed_kmh_smoothed"] = None

        return detections
