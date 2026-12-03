"""Split model inputs and fit one CART model on the inner training set."""

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from .config import TrialConfig


@dataclass
class HoldoutData:
    train_x: pd.DataFrame
    train_y: pd.Series
    valid_x: pd.DataFrame
    valid_y: pd.Series
    outer_train_rows: int
    test_rows: int


def split_holdout(
    features: pd.DataFrame, labels: pd.Series, config: TrialConfig
) -> HoldoutData:
    outer_train_x, test_x, outer_train_y, _ = train_test_split(
        features, labels, test_size=config.test_size, random_state=config.outer_seed
    )
    train_x, valid_x, train_y, valid_y = train_test_split(
        outer_train_x, outer_train_y,
        test_size=config.validation_size, random_state=config.inner_seed,
    )
    return HoldoutData(
        train_x=train_x, train_y=train_y, valid_x=valid_x, valid_y=valid_y,
        outer_train_rows=len(outer_train_x), test_rows=len(test_x),
    )


def fit_model(data: HoldoutData, config: TrialConfig) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(
        criterion=config.criterion,
        max_depth=config.max_depth,
        min_samples_split=config.min_samples_split,
        random_state=config.model_seed,
    )
    model.fit(data.train_x, data.train_y)
    return model
