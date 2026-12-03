"""Represent selected passengers as fixed-schema model inputs."""

from dataclasses import dataclass

import pandas as pd

from .data import CATEGORIES, COLUMNS


PREPROCESSING_VERSION = "contract_complete_cases_fixed_categories_v2"


@dataclass(frozen=True)
class ModelInputs:
    features: pd.DataFrame
    labels: pd.Series


def encode_features(passengers: pd.DataFrame) -> ModelInputs:
    """Encode a declared vocabulary; no categories are learned from held-out rows."""
    if passengers.empty:
        raise ValueError("樣本政策沒有留下可用的訓練資料")
    if set(passengers["Survived"].dropna()) != {"no", "yes"}:
        raise ValueError("本次分類實驗的樣本需包含生還與未生還兩種類別")
    feature_columns = [column for column in COLUMNS if column != "Survived"]
    features = passengers.loc[:, feature_columns].copy(deep=True)
    categorical_columns = ("Pclass", "Sex", "Embarked")
    for column in categorical_columns:
        features[column] = pd.Categorical(features[column], categories=CATEGORIES[column])
    features = pd.get_dummies(features, columns=list(categorical_columns), dtype=int)
    labels = passengers["Survived"].map({"no": 0, "yes": 1}).astype(int).rename("Survived_yes")
    return ModelInputs(features, labels)
