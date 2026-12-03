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


@dataclass(frozen=True)
class OuterHoldout:
    train_x: pd.DataFrame
    train_y: pd.Series
    test_x: pd.DataFrame
    test_y: pd.Series


def split_outer_holdout(
    features: pd.DataFrame, labels: pd.Series, config: TrialConfig
) -> OuterHoldout:
    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=config.test_size, random_state=config.outer_seed
    )
    return OuterHoldout(train_x, train_y, test_x, test_y)


def split_holdout(
    features: pd.DataFrame, labels: pd.Series, config: TrialConfig
) -> HoldoutData:
    outer = split_outer_holdout(features, labels, config)
    train_x, valid_x, train_y, valid_y = train_test_split(
        outer.train_x, outer.train_y,
        test_size=config.validation_size, random_state=config.inner_seed,
    )
    return HoldoutData(
        train_x=train_x, train_y=train_y, valid_x=valid_x, valid_y=valid_y,
        outer_train_rows=len(outer.train_x), test_rows=len(outer.test_x),
    )


def fit_model(data: HoldoutData, config: TrialConfig) -> DecisionTreeClassifier:
    return fit_cart(data.train_x, data.train_y, config)


def fit_cart(features: pd.DataFrame, labels: pd.Series, config: TrialConfig) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(
        criterion=config.criterion,
        max_depth=config.max_depth,
        min_samples_split=config.min_samples_split,
        random_state=config.model_seed,
    )
    model.fit(features, labels)
    return model
