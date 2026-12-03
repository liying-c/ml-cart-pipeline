"""Validate the Titanic schema, clean rows, and encode model inputs."""

import pandas as pd


COLUMNS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "Survived"]
CATEGORIES = {
    "Pclass": {"1", "2", "3"},
    "Sex": {"male", "female"},
    "Embarked": {"S", "C", "Q"},
    "Survived": {"yes", "no"},
}
PREPROCESSING_VERSION = "drop_missing_one_hot_v1"


def validate_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Select the input columns in the same order as the notebook."""
    missing_columns = set(COLUMNS) - set(raw.columns)
    if missing_columns:
        raise ValueError(f"CSV 缺少欄位 {sorted(missing_columns)}")
    return raw[COLUMNS].copy()


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing values and validate the remaining categories."""
    clean = raw.dropna().copy()
    if clean.empty:
        raise ValueError("刪除缺值後沒有可用資料")
    if not clean["Pclass"].isin([1, 2, 3]).all():
        raise ValueError("Pclass 必須為 1、2 或 3")
    clean["Pclass"] = clean["Pclass"].astype(int).astype(str)

    for column, allowed in CATEGORIES.items():
        unexpected = set(clean[column]) - allowed
        if unexpected:
            raise ValueError(f"{column} 出現未定義的值 {sorted(unexpected)}")
    if clean["Survived"].nunique() != 2:
        raise ValueError("資料需包含生還和未生還兩種類別")
    return clean


def encode_features(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return features and labels from cleaned rows."""
    # Feature order also affects tied tree splits, so preserve notebook order.
    encoded = pd.get_dummies(clean, columns=list(CATEGORIES), dtype=int)
    features = encoded.drop(columns=["Survived_no", "Survived_yes"])
    labels = encoded["Survived_yes"]
    return features, labels
