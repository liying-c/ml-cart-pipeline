"""Calculate model scores and aggregate compatible experiment records."""

import json

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from .training import HoldoutData


def evaluate_model(model: DecisionTreeClassifier, data: HoldoutData) -> dict:
    train_acc = accuracy_score(data.train_y, model.predict(data.train_x)) * 100
    valid_acc = accuracy_score(data.valid_y, model.predict(data.valid_x)) * 100
    return {
        "train_acc_pct": train_acc,
        "train_error_pct": 100 - train_acc,
        "validation_acc_pct": valid_acc,
        "validation_error_pct": 100 - valid_acc,
        "actual_depth": int(model.get_depth()),
        "leaf_count": int(model.get_n_leaves()),
    }


def summarize_records(records: list[dict], inner_seeds: list[int]) -> pd.DataFrame:
    """Aggregate records with equal inputs, fixed settings, and environments."""
    if not records:
        raise ValueError("沒有 trial 結果，請先執行 run")
    if len(set(inner_seeds)) != len(inner_seeds):
        raise ValueError("--inner-seeds 中的 seed 需互不重複")

    contexts = set()
    rows = []
    for record in records:
        settings = record["settings"]
        fixed_settings = {
            key: value for key, value in settings.items()
            if key not in ("max_depth", "min_samples_split", "inner_seed")
        }
        contexts.add(json.dumps({
            "data_sha256": record["data"]["sha256"],
            "fixed_settings": fixed_settings,
            "versions": record["versions"],
        }, sort_keys=True))
        rows.append({
            "max_depth": settings["max_depth"],
            "min_samples_split": settings["min_samples_split"],
            "inner_seed": settings["inner_seed"],
            "validation_acc_pct": record["metrics"]["validation_acc_pct"],
        })
    if len(contexts) != 1:
        raise ValueError("結果混有不同資料、切分設定、模型 seed、程式版本或環境，請用不同 --output-dir 存放各實驗")

    frame = pd.DataFrame(rows).drop_duplicates()
    frame = frame[frame["inner_seed"].isin(inner_seeds)]
    if frame.empty:
        raise ValueError("結果裡沒有指定的 inner seeds")
    table = frame.pivot(
        index=["max_depth", "min_samples_split"],
        columns="inner_seed", values="validation_acc_pct",
    ).reindex(columns=inner_seeds)
    table.columns = [f"seed_{seed}_acc_pct" for seed in inner_seeds]
    table["completed_seeds"] = table.notna().sum(axis=1)
    score_columns = [f"seed_{seed}_acc_pct" for seed in inner_seeds]
    # An incomplete combination has no comparable mean or SD yet.
    table["mean_acc_pct"] = table[score_columns].mean(axis=1, skipna=False)
    table["sd_percentage_points"] = table[score_columns].std(axis=1, ddof=0, skipna=False)
    return table.reset_index()
