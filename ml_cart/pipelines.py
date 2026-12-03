"""Explicit orchestration: I/O at the edges, transformations in the middle."""

import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from .config import TrialConfig
from .data import CONTRACT_VERSION, QualityReport, normalize_passengers, validate_passengers
from .evaluation import evaluate_model, summarize_records
from .features import PREPROCESSING_VERSION, encode_features
from .sampling import SamplePolicy, SampleSelection, select_samples
from .storage import SourceSnapshot, implementation_digest, read_dataset, read_trials
from .training import fit_model, split_holdout


@dataclass(frozen=True)
class PreparedDataset:
    source: SourceSnapshot
    normalized: pd.DataFrame
    quality: QualityReport
    selection: SampleSelection | None


def prepare_dataset(path: Path, policy: SamplePolicy = SamplePolicy()) -> PreparedDataset:
    """Read one snapshot, inspect all rows, and select only after validation."""
    raw, source = read_dataset(path)
    normalized = normalize_passengers(raw)
    quality = validate_passengers(normalized)
    selection = select_samples(normalized, policy) if quality.is_valid else None
    return PreparedDataset(source, normalized, quality, selection)


def preparation_report(prepared: PreparedDataset) -> dict:
    """Serialize metadata and row-level reasons; omit passenger values."""
    report = {
        "source": asdict(prepared.source),
        "contract_version": CONTRACT_VERSION,
        "quality": {**asdict(prepared.quality), "is_valid": prepared.quality.is_valid},
        "selection": None,
    }
    if prepared.selection is not None:
        selection = prepared.selection
        report["selection"] = {
            "policy": asdict(selection.policy),
            "accepted_rows": len(selection.accepted),
            "excluded_rows": len(selection.excluded),
            "exclusions": [asdict(exclusion) for exclusion in selection.exclusions],
        }
    return report


def run_trial(
    data_path: Path, *, depth: int, min_samples_split: int,
    outer_seed: int, inner_seed: int, model_seed: int,
) -> dict:
    config = TrialConfig(
        max_depth=depth, min_samples_split=min_samples_split,
        outer_seed=outer_seed, inner_seed=inner_seed, model_seed=model_seed,
    )
    prepared = prepare_dataset(data_path)
    prepared.quality.require_valid()
    selection = prepared.selection
    assert selection is not None  # The quality gate established this invariant.
    inputs = encode_features(selection.accepted)
    split = split_holdout(inputs.features, inputs.labels, config)
    model = fit_model(split, config)
    metrics = evaluate_model(model, split)
    return {
        "data": {
            **asdict(prepared.source),
            "raw_rows": prepared.quality.row_count,
            "accepted_rows": len(selection.accepted),
            "excluded_rows": len(selection.excluded),
        },
        "preparation": preparation_report(prepared),
        "settings": {**asdict(config), "preprocessing": PREPROCESSING_VERSION},
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "implementation_sha256": implementation_digest(),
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
