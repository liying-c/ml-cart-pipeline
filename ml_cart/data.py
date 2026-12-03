"""Normalize and inspect passengers without selecting experiment samples.

Functions borrow their inputs and never mutate the caller's DataFrame.
This contract covers scalar Titanic columns, not nested Python objects.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd


CONTRACT_VERSION = "titanic_passengers_v1"
COLUMNS = ("Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "Survived")
NULLABLE_COLUMNS = ("Age", "Fare")
NUMERIC_COLUMNS = ("Age", "SibSp", "Parch", "Fare")
CATEGORIES = MappingProxyType({
    "Pclass": ("1", "2", "3"),
    "Sex": ("female", "male"),
    "Embarked": ("C", "Q", "S"),
    "Survived": ("no", "yes"),
})


@dataclass(frozen=True)
class QualityIssue:
    column: str
    rule: str
    row_positions: tuple[int, ...]


@dataclass(frozen=True)
class QualityReport:
    row_count: int
    missing_columns: tuple[str, ...]
    duplicate_columns: tuple[str, ...]
    missing_values: dict[str, int]
    issues: tuple[QualityIssue, ...]

    @property
    def is_valid(self) -> bool:
        return bool(self.row_count) and not (
            self.missing_columns or self.duplicate_columns or self.issues
        )

    def require_valid(self) -> None:
        """Let the caller explicitly decide when quality becomes a gate."""
        if self.is_valid:
            return
        details = []
        if not self.row_count:
            details.append("資料沒有任何列")
        if self.missing_columns:
            details.append(f"缺少欄位 {list(self.missing_columns)}")
        if self.duplicate_columns:
            details.append(f"重複欄位 {list(self.duplicate_columns)}")
        details.extend(
            f"{issue.column}: {issue.rule} ({len(issue.row_positions)} 列)"
            for issue in self.issues
        )
        raise ValueError("資料契約不符合：" + "; ".join(details))


def normalize_passengers(raw: pd.DataFrame) -> pd.DataFrame:
    """Standardize values, preserving rows, nulls and invalid tokens.

    Invalid tokens stay visible to validation; they must not silently turn
    into missing values and disappear during sample selection.
    """
    normalized = raw.copy(deep=True)
    if not normalized.columns.is_unique:
        return normalized  # Validation reports the structural problem.

    for column in CATEGORIES:
        if column not in normalized:
            continue
        values = normalized[column].astype("string").str.strip().replace("", pd.NA)
        if column in ("Sex", "Survived"):
            values = values.str.lower()
        elif column == "Embarked":
            values = values.str.upper()
        elif column == "Pclass":
            values = values.replace({"1.0": "1", "2.0": "2", "3.0": "3"})
        normalized[column] = values

    for column in NUMERIC_COLUMNS:
        if column not in normalized:
            continue
        values = normalized[column]
        if pd.api.types.is_object_dtype(values.dtype) or pd.api.types.is_string_dtype(values.dtype):
            values = values.astype("string").str.strip().replace("", pd.NA)
        numbers = pd.to_numeric(values, errors="coerce")
        invalid = values.notna() & numbers.isna()
        normalized[column] = values if invalid.any() else numbers
    return normalized


def validate_passengers(data: pd.DataFrame) -> QualityReport:
    """Report contract violations without deleting or changing any row."""
    missing = tuple(column for column in COLUMNS if column not in data)
    duplicates = tuple(str(column) for column in data.columns[data.columns.duplicated()].unique())
    if duplicates:
        return QualityReport(len(data), missing, duplicates, {}, ())

    issues = []

    def report(column: str, rule: str, mask: pd.Series) -> None:
        positions = tuple(int(position) for position in np.flatnonzero(mask.fillna(False).to_numpy(dtype=bool)))
        if positions:
            issues.append(QualityIssue(column, rule, positions))

    for column in COLUMNS:
        if column not in data:
            continue
        values = data[column]
        if column not in NULLABLE_COLUMNS:
            report(column, "required", values.isna())
        if column in CATEGORIES:
            report(column, "unknown_category", values.notna() & ~values.isin(CATEGORIES[column]))
        if column in NUMERIC_COLUMNS:
            numbers = pd.to_numeric(values, errors="coerce")
            report(column, "not_numeric", values.notna() & numbers.isna())
            finite = pd.Series(np.isfinite(numbers.to_numpy(dtype=float, na_value=np.nan)), index=data.index)
            report(column, "not_finite", numbers.notna() & ~finite)
            report(column, "negative", numbers.notna() & (numbers < 0))
            if column in ("SibSp", "Parch"):
                report(column, "not_integer", finite & (numbers.where(finite) % 1 != 0))

    missing_values = {column: int(data[column].isna().sum()) for column in COLUMNS if column in data}
    return QualityReport(len(data), missing, (), missing_values, tuple(issues))
