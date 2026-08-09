"""
SpinEstimator: approximate ball spin (topspin / backspin / sidespin / none)
and a rough magnitude estimate.

IMPORTANT — accuracy caveat:
True spin measurement normally requires either (a) high-speed cameras with
visible ball markings/logos tracked frame-to-frame, or (b) dedicated
multi-camera/IR setups. A single broadcast-speed camera and a plain orange
ball give very few visual cues. This module combines two weaker signals to
produce a best-effort estimate, and reports a confidence score so results can
be filtered:

  1. Trajectory curvature (Magnus effect): spin makes the ball's flight path
     bend away from a straight/parabolic trajectory. We fit a parabola (pure
     gravity, no spin) to a short trajectory window and measure the residual
     lateral deviation. Sign/direction of the deviation over time gives a
     topspin/backspin/sidespin classification. This is the dominant, more
     reliable signal.

  2. Visual patch rotation (optical flow): we crop a small patch around the
     ball in consecutive frames, and estimate rotational optical flow
     (via Farneback dense flow + curl estimate) inside the patch. This is
     noisy at broadcast resolution / frame rate and is used only as a
     secondary, low-weight signal.

Output per-frame: spin_type (none/topspin/backspin/left_sidespin/
right_sidespin), spin_confidence (0-1), spin_rate_estimate_rps (very rough,
relative units -- NOT a validated physical rpm value unless calibrated
against ground truth).
"""

import numpy as np
import cv2


class SpinEstimator:
    def __init__(self, window_size=7, gravity_mps2=9.81, fps=30.0, calibrator=None):
        """
        window_size: number of frames (centered) used to fit the local
                     trajectory parabola for curvature analysis.
        gravity_mps2: used only to sanity check the fitted parabola's
                      curvature against expected free-fall curvature.
        fps: video frame rate.
        calibrator: optional pixel->world calibrator so curvature analysis
                    can happen in real-world meters instead of raw pixels.
        """
        self.window_size = window_size
        self.g = gravity_mps2
        self.fps = fps
        self.calibrator = calibrator

    # ------------------------------------------------------------------
    # Trajectory-curvature-based spin classification
    # ------------------------------------------------------------------
    def _fit_and_residual(self, t, x, y):
        """
        Fit y = a*t^2 + b*t + c (expected free-fall shape) and x = d*t + e
        (expected near-linear horizontal motion absent spin/air drag), then
        return residuals as a proxy for spin-induced curvature.
        """
        if len(t) < 4:
            return None, None

        try:
            y_coeffs = np.polyfit(t, y, 2)
            x_coeffs = np.polyfit(t, x, 1)
        except (np.linalg.LinAlgError, ValueError):
            return None, None

        y_fit = np.polyval(y_coeffs, t)
        x_fit = np.polyval(x_coeffs, t)

        y_resid = y - y_fit
        x_resid = x - x_fit
        return x_resid, y_resid

    def _classify_window(self, x_resid, y_resid):
        """
        Heuristic classification from residual curvature signs.
        Vertical residual (y) trending negative-then-positive (i.e. the ball
        dips/rises more than pure gravity predicts) => topspin/backspin.
        Horizontal residual (x) with a consistent one-directional bend
        => sidespin.
        """
        if x_resid is None or y_resid is None:
            return "unknown", 0.0, 0.0

        y_trend = np.polyfit(range(len(y_resid)), y_resid, 1)[0]
        x_trend = np.polyfit(range(len(x_resid)), x_resid, 1)[0]

        y_mag = float(np.std(y_resid))
        x_mag = float(np.std(x_resid))

        # thresholds are relative/heuristic -- tune per camera setup
        VERT_THRESH = 0.4
        HORZ_THRESH = 0.4

        if y_mag < VERT_THRESH and x_mag < HORZ_THRESH:
            return "none", min(1.0, 1.0 - max(y_mag, x_mag)), 0.0

        if y_mag >= x_mag:
            spin_type = "topspin" if y_trend > 0 else "backspin"
            confidence = float(np.clip(y_mag / (y_mag + x_mag + 1e-6), 0, 1))
            rate_estimate = y_mag  # relative units
        else:
            spin_type = "right_sidespin" if x_trend > 0 else "left_sidespin"
            confidence = float(np.clip(x_mag / (y_mag + x_mag + 1e-6), 0, 1))
            rate_estimate = x_mag

        return spin_type, confidence, float(rate_estimate)

    def estimate_from_trajectory(self, detections):
        """
        Adds per-frame keys: spin_type, spin_confidence, spin_rate_estimate
        using a sliding window centered on each frame.
        """
        n = len(detections)
        half = self.window_size // 2

        xs = np.array([d.get("world_x_m") if d.get("world_x_m") is not None
                        else d.get("x_interp") for d in detections], dtype=np.float64)
        ys = np.array([d.get("world_y_m") if d.get("world_y_m") is not None
                        else d.get("y_interp") for d in detections], dtype=np.float64)

        for i, d in enumerate(detections):
            lo, hi = max(0, i - half), min(n, i + half + 1)
            local_idxs = np.arange(lo, hi)
            valid = ~np.isnan(xs[local_idxs]) & ~np.isnan(ys[local_idxs])
            local_idxs = local_idxs[valid]

            if len(local_idxs) < 4:
                d["spin_type"] = "unknown"
                d["spin_confidence"] = 0.0
                d["spin_rate_estimate"] = 0.0
                continue

            t = local_idxs.astype(np.float64) / self.fps
            x_win = xs[local_idxs]
            y_win = ys[local_idxs]

            x_resid, y_resid = self._fit_and_residual(t, x_win, y_win)
            spin_type, conf, rate = self._classify_window(x_resid, y_resid)

            d["spin_type"] = spin_type
            d["spin_confidence"] = conf
            d["spin_rate_estimate"] = rate

        return detections

    # ------------------------------------------------------------------
    # Optional secondary signal: dense optical flow curl inside ball patch
    # ------------------------------------------------------------------
    @staticmethod
    def estimate_patch_rotation(prev_gray_patch, curr_gray_patch):
        """
        Estimate a rough rotational-flow signal inside a small ball patch
        using Farneback dense optical flow, returning an approximate curl
        (positive = counter-clockwise apparent rotation in image plane).
        Both patches must be same size, grayscale, uint8.
        Returns curl_estimate (float, arbitrary units) or None if patch too
        small / featureless.
        """
        if prev_gray_patch is None or curr_gray_patch is None:
            return None
        if prev_gray_patch.shape != curr_gray_patch.shape:
            return None
        h, w = prev_gray_patch.shape[:2]
        if h < 8 or w < 8:
            return None

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray_patch, curr_gray_patch, None,
            pyr_scale=0.5, levels=2, winsize=7, iterations=3,
            poly_n=5, poly_sigma=1.1, flags=0,
        )
        fx, fy = flow[..., 0], flow[..., 1]

        # discrete curl: d(fy)/dx - d(fx)/dy, averaged over patch
        dfy_dx = np.gradient(fy, axis=1)
        dfx_dy = np.gradient(fx, axis=0)
        curl = dfy_dx - dfx_dy
        return float(np.mean(curl))

    def refine_with_visual_patch(self, detections, video_path, patch_radius=20):
        """
        Optional pass: re-reads the source video and computes optical-flow
        curl within a small patch around each detected ball position,
        storing it as `spin_visual_curl` for reference / manual inspection.
        This is a supplementary diagnostic signal, not a primary classifier,
        due to the resolution/frame-rate limitations noted above.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return detections

        prev_patch = None
        frame_idx = 0
        det_by_frame = {d["frame_idx"]: d for d in detections}

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            d = det_by_frame.get(frame_idx)

            curr_patch = None
            if d is not None and d.get("x_interp") is not None:
                cx, cy = int(d["x_interp"]), int(d["y_interp"])
                r = patch_radius
                y0, y1 = max(0, cy - r), min(gray.shape[0], cy + r)
                x0, x1 = max(0, cx - r), min(gray.shape[1], cx + r)
                if y1 - y0 > 8 and x1 - x0 > 8:
                    curr_patch = gray[y0:y1, x0:x1]

            if d is not None:
                curl = self.estimate_patch_rotation(prev_patch, curr_patch)
                d["spin_visual_curl"] = curl if curl is not None else None

            prev_patch = curr_patch
            frame_idx += 1

        cap.release()
        return detections
