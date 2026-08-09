"""
BallDetector: runs a trained TrackNetV2 model over a video using a sliding
window of `seq_len` frames and decodes per-frame ball (x, y, confidence).
"""
import os
import sys
from collections import deque

import cv2
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.tracknet import TrackNetV2
from src.utils import heatmap_to_coord


class BallDetector:
    def __init__(self, weights_path, seq_len=3, height=288, width=512, conf_threshold=0.5, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seq_len = seq_len
        self.height = height
        self.width = width
        self.conf_threshold = conf_threshold

        self.model = TrackNetV2(seq_len=seq_len).to(self.device)

        if weights_path and os.path.isfile(weights_path):
            ckpt = torch.load(weights_path, map_location=self.device)
            state_dict = ckpt.get("model_state_dict", ckpt)
            self.model.load_state_dict(state_dict)
            self.seq_len = ckpt.get("seq_len", seq_len)
            self.height = ckpt.get("height", height)
            self.width = ckpt.get("width", width)
            print(f"Loaded TrackNetV2 weights from {weights_path}")
        else:
            print("WARNING: No weights file found -- using randomly initialized "
                  "TrackNetV2. Detections will be meaningless until you train "
                  "the model (see src/train.py). Provide --weights to load a "
                  "trained checkpoint.")

        self.model.eval()
        self._frame_buffer = deque(maxlen=self.seq_len)

    def _preprocess(self, frame_bgr):
        orig_h, orig_w = frame_bgr.shape[:2]
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.width, self.height))
        img = img.astype(np.float32) / 255.0
        return img, (orig_w, orig_h)

    @torch.no_grad()
    def process_video(self, video_path, progress_callback=None):
        """
        Runs detection over an entire video.
        Returns a list of dicts, one per frame:
            {frame_idx, timestamp_s, x, y, confidence, detected}
        Coordinates are in ORIGINAL video pixel space.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Could not open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        results = [None] * max(total_frames, 1)
        raw_frames = []
        orig_size = None

        frame_idx = 0
        buffer_imgs = deque(maxlen=self.seq_len)
        buffer_orig_idxs = deque(maxlen=self.seq_len)

        all_results = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            img, orig_size = self._preprocess(frame)
            buffer_imgs.append(img)
            buffer_orig_idxs.append(frame_idx)

            if len(buffer_imgs) == self.seq_len:
                stacked = np.concatenate([im.transpose(2, 0, 1) for im in buffer_imgs], axis=0)
                tensor = torch.from_numpy(stacked).float().unsqueeze(0).to(self.device)
                heatmaps = self.model(tensor)[0].cpu().numpy()  # (seq_len, H, W)

                # Only emit the CENTER frame of the window to avoid
                # re-processing frames multiple times with stale context;
                # first window emits all seq_len results to cover the start.
                if frame_idx == self.seq_len - 1:
                    emit_range = range(self.seq_len)
                else:
                    emit_range = [self.seq_len - 1]

                for i in emit_range:
                    hm = heatmaps[i]
                    x, y, conf = heatmap_to_coord(hm, self.conf_threshold)
                    orig_frame_idx = buffer_orig_idxs[i]
                    if x is not None:
                        x_orig = x * (orig_size[0] / self.width)
                        y_orig = y * (orig_size[1] / self.height)
                    else:
                        x_orig, y_orig = None, None
                    all_results.append({
                        "frame_idx": orig_frame_idx,
                        "timestamp_s": orig_frame_idx / fps,
                        "x": x_orig,
                        "y": y_orig,
                        "confidence": conf,
                        "detected": x is not None,
                    })

            frame_idx += 1
            if progress_callback:
                progress_callback(frame_idx, total_frames)

        cap.release()

        all_results.sort(key=lambda r: r["frame_idx"])
        self._fps = fps
        self._orig_size = orig_size
        return all_results, fps, orig_size
