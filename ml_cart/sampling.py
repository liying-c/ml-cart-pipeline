"""Select an experiment population independently of source-data validity."""

from dataclasses import dataclass

import pandas as pd

from .data import COLUMNS


@dataclass(frozen=True)
class SamplePolicy:
    name: str = "complete_cases_v1"
    required_columns: tuple[str, ...] = COLUMNS


@dataclass(frozen=True)
class Exclusion:
    # Zero-based record position within the source snapshot, not a passenger ID.
    row_position: int
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class SampleSelection:
    # frozen prevents rebinding; these frames are still mutable Python objects.
    accepted: pd.DataFrame
    excluded: pd.DataFrame
    exclusions: tuple[Exclusion, ...]
    policy: SamplePolicy


def select_samples(data: pd.DataFrame, policy: SamplePolicy) -> SampleSelection:
    """Partition validated data, return owned copies, and preserve row order."""
    missing_columns = set(policy.required_columns) - set(data.columns)
    if missing_columns:
        raise ValueError(f"樣本政策引用不存在的欄位 {sorted(missing_columns)}")
    nulls = data.loc[:, list(policy.required_columns)].isna()
    excluded_mask = nulls.any(axis=1)
    exclusions = tuple(
        Exclusion(position, tuple(f"missing:{column}" for column, absent in zip(policy.required_columns, row) if absent))
        for position, row in enumerate(nulls.itertuples(index=False, name=None))
        if any(row)
    )
    return SampleSelection(
        accepted=data.loc[~excluded_mask].copy(deep=True),
        excluded=data.loc[excluded_mask].copy(deep=True),
        exclusions=exclusions,
        policy=policy,
    )
