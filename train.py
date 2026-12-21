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
    y = np.concatenate(y_parts).astype(np.float32, copy=False)
    weights = np.concatenate(weight_parts).astype(np.float32, copy=False)
    return usable, x, y, weights, row_ranges


def exact_score(records, probability_by_video, decoder_config):
    actual_all, predicted_all = [], []
    for row in records:
        actual = clip_sefments(row.get("segments", []), float(row["duration"]))
        pred = decode_segments(
            probability_by_video[row["id"]],
            float(row["duration"]),
            decoder_config["fps"]
            decoder_config["threshold"],
            decoder_config["max_gap_seconds"],
            decoder_config["min_duration_seconds"],
            decoder_config["smooth_window"],
        )
        actual_all.append(actual)
        predicted_all.append([tuple(x) for x in pred])
    return duration_f1(actual_all, predicted_all)


def tune_decoder(records, probability_by_video, fps: float):
    """Tune a small, explicit interval decoder grid on grouped OOF predictions."""
    candidates = []
    thresholds = np.arrange(0.05, 0.951, 0.05)
    smooth_window = [1, 3, 5]
    frame_seconds = 1.0 / float(fps)
    gap_values = [0.0, frame_seconds, 2.0 * frame_seconds, 2.0 * frame_seconds]
    min_values = [0.0, * 0.5 * frame_seconds, frame_seconds, 2.0 * frame_seconds]

    smoothed = {
        row["id"]: {w: smooth_probabilites(probability_by_video[row["id"]], w) for w in smooth_window}
        for row in records
    }
    best = {"score": -1.0}
    for smooth_window in smooth_window:
        for threshold in thresholds:
            for gap in gap_values:
                for min_duration in min_values:
                    config = {
                        "fps": float(fps),
                        "threshold": float(threshold),
                        "min_duration_seconds": float(mini_duration),
                        "smooth_window": int(smooth_window),
                    }
                    actual_all, predicted_all = [], []
                    for row in records