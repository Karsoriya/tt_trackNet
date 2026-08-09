"""
TrailVisualizer: renders an annotated output video showing:
  - the detected ball position each frame
  - a fading trail of recent positions
  - live speed (km/h) and spin-type text overlay
"""

from collections import deque

import cv2
import numpy as np


class TrailVisualizer:
    def __init__(self, trail_length=20, ball_color=(0, 165, 255), trail_color=(0, 255, 255)):
        self.trail_length = trail_length
        self.ball_color = ball_color   # BGR
        self.trail_color = trail_color  # BGR

    def render(self, video_path, detections, output_path, fps=None, show_speed=True, show_spin=True):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Could not open video: {video_path}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = fps or (cap.get(cv2.CAP_PROP_FPS) or 30.0)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, src_fps, (width, height))

        det_by_frame = {d["frame_idx"]: d for d in detections}
        trail = deque(maxlen=self.trail_length)

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            d = det_by_frame.get(frame_idx)
            x = d.get("x_interp") if d else None
            y = d.get("y_interp") if d else None

            if x is not None and y is not None:
                trail.append((int(x), int(y)))
            else:
                trail.append(None)

            # draw fading trail
            pts = [p for p in trail if p is not None]
            for i in range(1, len(pts)):
                alpha = i / max(1, len(pts))
                thickness = max(1, int(4 * alpha))
                cv2.line(frame, pts[i - 1], pts[i], self.trail_color, thickness, cv2.LINE_AA)

            if x is not None and y is not None:
                cv2.circle(frame, (int(x), int(y)), 8, self.ball_color, -1, cv2.LINE_AA)
                cv2.circle(frame, (int(x), int(y)), 10, (255, 255, 255), 1, cv2.LINE_AA)

            # text overlay
            lines = []
            if d is not None:
                if show_speed and d.get("speed_kmh_smoothed") is not None:
                    lines.append(f"Speed: {d['speed_kmh_smoothed']:.1f} km/h")
                elif show_speed and d.get("speed_pxps_smoothed") is not None:
                    lines.append(f"Speed: {d['speed_pxps_smoothed']:.0f} px/s")
                if show_spin and d.get("spin_type") not in (None, "unknown"):
                    conf = d.get("spin_confidence", 0.0) or 0.0
                    lines.append(f"Spin: {d['spin_type']} ({conf:.2f})")

            y0 = 30
            for line in lines:
                cv2.putText(frame, line, (15, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, line, (15, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (255, 255, 255), 2, cv2.LINE_AA)
                y0 += 30

            writer.write(frame)
            frame_idx += 1

        cap.release()
        writer.release()
        return output_path
