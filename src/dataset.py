"""
Dataset loader for training TrackNetV2 on labeled table-tennis ball videos.

Expected data layout:

    data_root/
        match_01/
            frames/
                0001.jpg
                0002.jpg
                ...
            labels.csv      # columns: frame,x,y,visible  (x,y in pixels; visible 0/1)
        match_02/
            ...

`labels.csv` should have one row per frame file (matched by the numeric part
of the filename). x,y are the ball center in pixels; visible=0 if the ball
is not visible/occluded in that frame (x,y can be blank).

This mirrors the standard format used to train TrackNetV2-style models.
"""

import os
import glob
import numpy as np
import pandas as pd
import cv2
import torch
from torch.utils.data import Dataset

from .utils import generate_gaussian_heatmap


class TrackNetDataset(Dataset):
    def __init__(self, data_root, seq_len=3, height=288, width=512, sigma=5, stride=1):
        """
        data_root: directory containing one subfolder per rally/match (see
                   layout above).
        seq_len:   number of consecutive frames per training sample.
        height/width: resize target (model input resolution).
        sigma:     Gaussian heatmap std-dev in pixels (at resized resolution).
        stride:    step between consecutive sequence start frames -- use >1
                   to subsample overlapping windows for large datasets.
        """
        self.seq_len = seq_len
        self.height = height
        self.width = width
        self.sigma = sigma
        self.samples = []  # list of dicts: {frame_paths: [...], labels: [(x,y,vis), ...], orig_size: (w,h)}

        match_dirs = sorted(glob.glob(os.path.join(data_root, "*")))
        for match_dir in match_dirs:
            frames_dir = os.path.join(match_dir, "frames")
            labels_csv = os.path.join(match_dir, "labels.csv")
            if not (os.path.isdir(frames_dir) and os.path.isfile(labels_csv)):
                continue

            df = pd.read_csv(labels_csv).sort_values("frame").reset_index(drop=True)
            frame_files = sorted(glob.glob(os.path.join(frames_dir, "*.jpg")) +
                                  glob.glob(os.path.join(frames_dir, "*.png")))
            if len(frame_files) == 0 or len(df) == 0:
                continue

            # Build a lookup: frame index (int) -> (path, x, y, visible)
            frame_lookup = {}
            for fp in frame_files:
                base = os.path.splitext(os.path.basename(fp))[0]
                try:
                    idx = int(base)
                except ValueError:
                    continue
                frame_lookup[idx] = fp

            df = df.set_index("frame")
            sorted_idxs = sorted(frame_lookup.keys())

            for start in range(0, len(sorted_idxs) - seq_len + 1, stride):
                window_idxs = sorted_idxs[start:start + seq_len]
                if window_idxs[-1] - window_idxs[0] != seq_len - 1:
                    continue  # non-contiguous frames, skip
                paths, labels = [], []
                ok = True
                for fi in window_idxs:
                    paths.append(frame_lookup[fi])
                    if fi in df.index:
                        row = df.loc[fi]
                        vis = int(row.get("visible", 1))
                        x = row.get("x", np.nan)
                        y = row.get("y", np.nan)
                        labels.append((x, y, vis))
                    else:
                        ok = False
                        break
                if ok:
                    self.samples.append({"frame_paths": paths, "labels": labels})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        imgs = []
        heatmaps = []
        orig_w, orig_h = None, None

        for path, (x, y, vis) in zip(sample["frame_paths"], sample["labels"]):
            img = cv2.imread(path)
            if img is None:
                raise FileNotFoundError(path)
            if orig_w is None:
                orig_h, orig_w = img.shape[:2]
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.width, self.height))
            imgs.append(img.astype(np.float32) / 255.0)

            if vis and not (np.isnan(x) or np.isnan(y)):
                rx = x * (self.width / orig_w)
                ry = y * (self.height / orig_h)
                hm = generate_gaussian_heatmap(self.height, self.width, rx, ry, sigma=self.sigma)
            else:
                hm = np.zeros((self.height, self.width), dtype=np.float32)
            heatmaps.append(hm)

        # (seq_len, H, W, 3) -> (seq_len*3, H, W)
        stacked_img = np.concatenate([im.transpose(2, 0, 1) for im in imgs], axis=0)
        stacked_heatmap = np.stack(heatmaps, axis=0)  # (seq_len, H, W)

        return (
            torch.from_numpy(stacked_img).float(),
            torch.from_numpy(stacked_heatmap).float(),
        )
