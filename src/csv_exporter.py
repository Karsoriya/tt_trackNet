"""
Exports the full per-frame metrics table (detection, speed, spin) to CSV.
"""

import pandas as pd

CSV_COLUMNS = [
    "frame_idx",
    "timestamp_s",
    "detected",
    "confidence",
    "x_px",
    "y_px",
    "x_interp_px",
    "y_interp_px",
    "world_x_m",
    "world_y_m",
    "speed_pxps",
    "speed_pxps_smoothed",
    "speed_mps",
    "speed_mps_smoothed",
    "speed_kmh",
    "speed_kmh_smoothed",
    "spin_type",
    "spin_confidence",
    "spin_rate_estimate",
    "spin_visual_curl",
]


def export_to_csv(detections, output_path):
    rows = []
    for d in detections:
        rows.append({
            "frame_idx": d.get("frame_idx"),
            "timestamp_s": round(d.get("timestamp_s", 0.0), 4) if d.get("timestamp_s") is not None else None,
            "detected": d.get("detected", False),
            "confidence": round(d["confidence"], 4) if d.get("confidence") is not None else None,
            "x_px": round(d["x"], 2) if d.get("x") is not None else None,
            "y_px": round(d["y"], 2) if d.get("y") is not None else None,
            "x_interp_px": round(d["x_interp"], 2) if d.get("x_interp") is not None else None,
            "y_interp_px": round(d["y_interp"], 2) if d.get("y_interp") is not None else None,
            "world_x_m": round(d["world_x_m"], 4) if d.get("world_x_m") is not None else None,
            "world_y_m": round(d["world_y_m"], 4) if d.get("world_y_m") is not None else None,
            "speed_pxps": round(d["speed_pxps"], 2) if d.get("speed_pxps") is not None else None,
            "speed_pxps_smoothed": round(d["speed_pxps_smoothed"], 2) if d.get("speed_pxps_smoothed") is not None else None,
            "speed_mps": round(d["speed_mps"], 3) if d.get("speed_mps") is not None else None,
            "speed_mps_smoothed": round(d["speed_mps_smoothed"], 3) if d.get("speed_mps_smoothed") is not None else None,
            "speed_kmh": round(d["speed_kmh"], 2) if d.get("speed_kmh") is not None else None,
            "speed_kmh_smoothed": round(d["speed_kmh_smoothed"], 2) if d.get("speed_kmh_smoothed") is not None else None,
            "spin_type": d.get("spin_type"),
            "spin_confidence": round(d["spin_confidence"], 3) if d.get("spin_confidence") is not None else None,
            "spin_rate_estimate": round(d["spin_rate_estimate"], 4) if d.get("spin_rate_estimate") is not None else None,
            "spin_visual_curl": round(d["spin_visual_curl"], 4) if d.get("spin_visual_curl") is not None else None,
        })

    df = pd.DataFrame(rows, columns=CSV_COLUMNS)
    df.to_csv(output_path, index=False)
    return output_path
