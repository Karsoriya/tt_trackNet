"""
Example (no calibration -> speed reported only in px/s, spin uses pixel-space
curvature which is less physically meaningful but still directionally useful):

    python -m src.main --video input.mp4 --weights weights/tracknet_tt.pth \
        --out_csv output/metrics.csv --out_video output/annotated.mp4

Example with full table-corner calibration (recommended for real m/s and
km/h speeds):

    python -m src.main --video input.mp4 --weights weights/tracknet_tt.pth \
        --out_csv output/metrics.csv --out_video output/annotated.mp4 \
        --table_corners "120,300 980,290 1040,650 60,660"

--table_corners takes 4 "x,y" pixel points (top-left, top-right,
bottom-right, bottom-left of the table as seen in the frame), space
separated.
"""

import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ball_detector import BallDetector
from src.speed_estimator import SpeedEstimator
from src.spin_estimator import SpinEstimator
from src.trail_visualizer import TrailVisualizer
from src.csv_exporter import export_to_csv
from src.utils import CourtCalibrator, SimpleScaleCalibrator


def parse_corners(s):
    pts = []
    for tok in s.strip().split():
        x_str, y_str = tok.split(",")
        pts.append((float(x_str), float(y_str)))
    if len(pts) != 4:
        raise ValueError("--table_corners must specify exactly 4 points: TL TR BR BL")
    return pts


def parse_args():
    p = argparse.ArgumentParser(description="Table tennis ball detection, speed, trail & spin pipeline (TrackNetV2)")
    p.add_argument("--video", type=str, required=True, help="Path to input video")
    p.add_argument("--weights", type=str, default="weights/tracknet_tt.pth",
                    help="Path to trained TrackNetV2 checkpoint")
    p.add_argument("--seq_len", type=int, default=3)
    p.add_argument("--model_height", type=int, default=288)
    p.add_argument("--model_width", type=int, default=512)
    p.add_argument("--conf_threshold", type=float, default=0.5)

    p.add_argument("--table_corners", type=str, default=None,
                    help='4 pixel points "x,y x,y x,y x,y" (TL TR BR BL) for real-world calibration')
    p.add_argument("--pixels_per_meter", type=float, default=None,
                    help="Alternative simple calibration if table corners are not available")

    p.add_argument("--speed_smoothing_window", type=int, default=5)
    p.add_argument("--spin_window", type=int, default=7)
    p.add_argument("--refine_spin_visual", action="store_true",
                    help="Also compute optical-flow patch curl as a secondary spin diagnostic (slower)")

    p.add_argument("--trail_length", type=int, default=20)
    p.add_argument("--out_csv", type=str, default="output/metrics.csv")
    p.add_argument("--out_video", type=str, default="output/annotated.mp4")
    p.add_argument("--no_video", action="store_true", help="Skip rendering the annotated output video")

    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    if not args.no_video:
        os.makedirs(os.path.dirname(args.out_video) or ".", exist_ok=True)

    # ---------------- 1. Ball detection via TrackNetV2 ----------------
    print("Running TrackNetV2 ball detection...")
    detector = BallDetector(
        weights_path=args.weights,
        seq_len=args.seq_len,
        height=args.model_height,
        width=args.model_width,
        conf_threshold=args.conf_threshold,
    )

    def progress(cur, total):
        if total and cur % 30 == 0:
            print(f"  frame {cur}/{total}", end="\r")

    detections, fps, orig_size = detector.process_video(args.video, progress_callback=progress)
    print(f"\n  Processed {len(detections)} frames at {fps:.2f} fps, resolution {orig_size}")
    n_detected = sum(1 for d in detections if d["detected"])
    print(f"  Ball detected in {n_detected}/{len(detections)} frames "
          f"({100.0 * n_detected / max(1, len(detections)):.1f}%)")

    # ---------------- 2. Calibration ----------------
    calibrator = None
    if args.table_corners:
        corners = parse_corners(args.table_corners)
        calibrator = CourtCalibrator(corners)
        print("Using table-corner homography calibration for real-world speed (m/s, km/h).")
    elif args.pixels_per_meter:
        calibrator = SimpleScaleCalibrator(args.pixels_per_meter)
        print("Using simple pixels-per-meter calibration for real-world speed.")
    else:
        print("No calibration provided -- speed will be reported in pixels/second only. "
              "Pass --table_corners or --pixels_per_meter for real-world units.")

    # ---------------- 3. Speed estimation ----------------
    print("Estimating speed...")
    speed_estimator = SpeedEstimator(calibrator, fps, smoothing_window=args.speed_smoothing_window)
    detections = speed_estimator.compute(detections)

    valid_speeds = [d["speed_kmh_smoothed"] for d in detections if d.get("speed_kmh_smoothed") is not None]
    if valid_speeds:
        print(f"  Max speed: {max(valid_speeds):.1f} km/h | Avg speed: {sum(valid_speeds)/len(valid_speeds):.1f} km/h")

    # ---------------- 4. Spin estimation ----------------
    print("Estimating spin (trajectory-curvature based)...")
    spin_estimator = SpinEstimator(window_size=args.spin_window, fps=fps, calibrator=calibrator)
    detections = spin_estimator.estimate_from_trajectory(detections)
    if args.refine_spin_visual:
        print("  Refining with optical-flow patch curl (secondary diagnostic)...")
        detections = spin_estimator.refine_with_visual_patch(detections, args.video)

    # ---------------- 5. CSV export + trail video ----------------
    print("Exporting CSV and annotated video...")
    csv_path = export_to_csv(detections, args.out_csv)
    print(f"  CSV saved to: {csv_path}")

    if not args.no_video:
        visualizer = TrailVisualizer(trail_length=args.trail_length)
        video_path = visualizer.render(args.video, detections, args.out_video, fps=fps)
        print(f"  Annotated video saved to: {video_path}")

    print("Done.")


if __name__ == "__main__":
    main()
