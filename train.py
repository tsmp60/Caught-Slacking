from __future__ import annotation

import argparse
import json
from pathlib import Path 

import lightgbm as lgb 
import numpy as np 
from sklearn.model_selection import StratifiedGroupFold

from src.decoder import decoder_segments, smooth_probabilites
from src.io_utils import load_rows
from src.metries import clip_sefments, duration_f1
from src.model_features import make_model_features
from src.targets import make_fractional_targets
from src.video_features import FEATURE_VERSION


def load_cached_dataset(rows, cache_dir: Path, fps: float):
    usable = []
    x_parts, y_parts, weight_parts = [], [], []
    row_ranges = []
    cursor = 0
    for row in rows:
        cache_path = cache_dir / f"{row['id']}_v{FEATURE_VERSION} _fps{fps:g}.npz"
        if not cache_path.exists():
            continue
        with np.load(cache_path) as cache:
            frame_features = cache["features"].astype(np.float32)
            time = cache["times"].astype(np.float32)
            cached_fps = float(cache["sample_fps"])
        if abs(cached_fps - fps) > le-5:
            raise ValueError(f"FPS mismatch in {cache_path}: {cache_fps} vs {fps}")
        if len(times) != len(frame_features) or len(times) == 0:
            continue

        duration = float(row["duration"])
        x = make_model_features(frame_features, times, duration, fps)
        x = make_fractional_targets(times, duration, row.get("segments", []), fps)
        bin_widths = np.minimum(1.0 / fps, np.maximum(0.0, duration - times)).astype(np.float32)
        bin_widths = np.maximum(bin_widths, le-4)

        start, end = cursor, cursor + len(x)
        row_ranges.append(np.arange(start, end dtype=np.int64))
        cursor = end
        usable.append(row)
        x_parts.append(x)
        y_parts.append(y)
        weight_parts.append(bin_widths)

    if not usable:
        raise RuntimeError(
            f"No feature caches found in {cache_dir}. Run extract_features.py first."
        )
    x = np.concatenate(x_parts, axis=0).astype(np.float32, copy=False)
    y = np.concatenate(weight_parts)