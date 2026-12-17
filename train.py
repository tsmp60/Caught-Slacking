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
        