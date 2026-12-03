"""Compute report tables and chart data without rendering or file access."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.tree import DecisionTreeClassifier

from .data import CATEGORIES, NUMERIC_COLUMNS
from .evaluation import summarize_records


def describe_passengers(before: pd.DataFrame, after: pd.DataFrame) -> dict:
    numeric, categorical, histograms = [], [], {}
    for stage, frame in (("before", before), ("after", after)):
        for column in NUMERIC_COLUMNS:
            values = frame[column].dropna().astype(float)
            statistics = values.describe()
            record = {"stage": stage, "variable": column, "missing": int(frame[column].isna().sum())}
            record.update({name: None if pd.isna(value) else float(value) for name, value in statistics.items()})
            numeric.append(record)
        for column, categories in CATEGORIES.items():
            counts = frame[column].value_counts().reindex(categories, fill_value=0)
            denominator = int(counts.sum())
            for category, count in counts.items():
                categorical.append({
                    "stage": stage, "variable": column, "category": category,
                    "count": int(count), "observed_rows": denominator,
                    "percentage": 100 * int(count) / denominator if denominator else 0.0,
                })
    for column in NUMERIC_COLUMNS:
        original = before[column].dropna().to_numpy(dtype=float)
        retained = after[column].dropna().to_numpy(dtype=float)
        if column in ("SibSp", "Parch"):
            edges = np.arange(-0.5, max(float(original.max()), 0) + 1.5, 1)
        else:
            edges = np.histogram_bin_edges(original, bins=12)
        histograms[column] = {
            "edges": edges.tolist(),
            "before_counts": np.histogram(original, bins=edges)[0].tolist(),
            "after_counts": np.histogram(retained, bins=edges)[0].tolist(),
            "before_n": len(original), "after_n": len(retained),
        }
    return {"numeric": numeric, "categorical": categorical, "histograms": histograms}


def compare_trials(records: list[dict], seeds: list[int]) -> pd.DataFrame:
    table = summarize_records(records, seeds)
    if not table["completed_seeds"].eq(len(seeds)).all():
        raise ValueError("所有候選參數都必須完成指定 seeds，才能選定最終模型")
    details = pd.DataFrame([
        {"max_depth": record["settings"]["max_depth"],
         "min_samples_split": record["settings"]["min_samples_split"],
         **record["metrics"]}
        for record in records
    ])
    grouped = details.groupby(["max_depth", "min_samples_split"], sort=True)
    table = table.merge(grouped["train_error_pct"].mean().rename("mean_train_error_pct"), on=["max_depth", "min_samples_split"])
    table = table.merge(grouped["train_error_pct"].std(ddof=0).rename("sd_train_error_pp"), on=["max_depth", "min_samples_split"])
    table = table.merge(grouped["actual_depth"].mean().rename("mean_actual_depth"), on=["max_depth", "min_samples_split"])
    table["mean_validation_error_pct"] = 100 - table["mean_acc_pct"]
    return table


def choose_parameters(comparison: pd.DataFrame) -> tuple[int, int]:
    """Select solely by validation; ties prefer smaller depth, then larger split."""
    if comparison.empty or comparison["mean_acc_pct"].isna().any():
        raise ValueError("沒有完整的候選參數成績")
    best = comparison.sort_values(
        ["mean_acc_pct", "max_depth", "min_samples_split"],
        ascending=[False, True, False], kind="stable",
    ).iloc[0]
    return int(best["max_depth"]), int(best["min_samples_split"])


def classification_results(labels, predictions, probabilities) -> dict:
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("ROC/AUC 評估資料需同時包含 0 與 1 兩類")
    acc = float(accuracy_score(labels, predictions) * 100)
    fpr, tpr, _ = roc_curve(labels, probabilities, pos_label=1)
    return {
        "rows": len(labels),
        "metrics": {
            "accuracy_pct": acc, "error_pct": 100 - acc,
            "f1_pct": float(f1_score(labels, predictions, zero_division=0) * 100),
            "precision_pct": float(precision_score(labels, predictions, zero_division=0) * 100),
            "sensitivity_pct": float(recall_score(labels, predictions, pos_label=1, zero_division=0) * 100),
            "specificity_pct": float(recall_score(labels, predictions, pos_label=0, zero_division=0) * 100),
            "auc": float(roc_auc_score(labels, probabilities)),
        },
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
    }


def snapshot_tree(model: DecisionTreeClassifier, feature_names: list[str], max_depth: int = 2) -> dict:
    """Serialize only the visible tree levels so plotting requires no model refit."""
    tree = model.tree_
    nodes = []

    def visit(node: int, depth: int, position: float, span: float) -> None:
        left, right = int(tree.children_left[node]), int(tree.children_right[node])
        leaf = left == right
        classes = tree.value[node][0]
        prediction = int(model.classes_[int(np.argmax(classes))])
        nodes.append({
            "id": node, "depth": depth, "x": position,
            "feature": None if leaf else feature_names[int(tree.feature[node])],
            "threshold": None if leaf else float(tree.threshold[node]),
            "samples": int(tree.n_node_samples[node]),
            "gini": float(tree.impurity[node]), "prediction": prediction,
            "children": [] if leaf or depth == max_depth else [left, right],
            "truncated": not leaf and depth == max_depth,
        })
        if not leaf and depth < max_depth:
            visit(left, depth + 1, position - span, span / 2)
            visit(right, depth + 1, position + span, span / 2)

    visit(0, 0, 0.5, 0.25)
    return {"nodes": nodes, "actual_depth": int(model.get_depth()), "leaf_count": int(model.get_n_leaves()), "visible_depth": max_depth}
