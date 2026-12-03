"""Compose the data, training, evaluation, and storage stages."""

import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from .config import TrialConfig
from .data import PREPROCESSING_VERSION, clean_data, encode_features, validate_columns
from .evaluation import evaluate_model, summarize_records
from .storage import read_dataset, read_trials
from .training import fit_model, split_holdout


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series, dict]:
    raw, metadata = read_dataset(path)
    raw = validate_columns(raw)
    clean = clean_data(raw)
    features, labels = encode_features(clean)
    audit = {
        **metadata,
        "raw_rows": len(raw),
        "clean_rows": len(clean),
        "dropped_rows": len(raw) - len(clean),
        "missing_values": raw.isna().sum().to_dict(),
    }
    return features, labels, audit


def run_trial(
    data_path: Path, *, depth: int, min_samples_split: int,
    outer_seed: int, inner_seed: int, model_seed: int,
) -> dict:
    config = TrialConfig(
        max_depth=depth, min_samples_split=min_samples_split,
        outer_seed=outer_seed, inner_seed=inner_seed, model_seed=model_seed,
    )
    features, labels, audit = load_data(data_path)
    split = split_holdout(features, labels, config)
    model = fit_model(split, config)
    metrics = evaluate_model(model, split)
    return {
        "data": audit,
        "settings": {**asdict(config), "preprocessing": PREPROCESSING_VERSION},
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "counts": {
            "outer_train": split.outer_train_rows,
            "train": len(split.train_x),
            "validation": len(split.valid_x),
            "test": split.test_rows,
        },
        "metrics": metrics,
    }


def summarize_trials(directory: Path, inner_seeds: list[int]) -> pd.DataFrame:
    records = read_trials(directory)
    return summarize_records(records, inner_seeds)
