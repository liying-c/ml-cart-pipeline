"""Run a declared search, lock its choice, then evaluate the outer test set."""

from dataclasses import asdict
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn

from .config import PROJECT_ROOT, TrialConfig
from .features import encode_features
from .pipelines import preparation_report, prepare_dataset, run_trial
from .report_data import choose_parameters, classification_results, compare_trials, describe_passengers, snapshot_tree
from .storage import implementation_digest, save_trial, write_text_atomic
from .training import fit_cart, split_outer_holdout


def run_experiment(
    data_path: Path, *, depths: tuple[int, ...] = (5, 15, 25),
    min_samples_splits: tuple[int, ...] = (5, 25, 45),
    inner_seeds: tuple[int, ...] = (10, 100, 1000),
    outer_seed: int = 10, model_seed: int = 4, output_dir: Path | None = None,
) -> Path:
    for name, values, minimum in (("depths", depths, 1), ("min_samples_splits", min_samples_splits, 2), ("inner_seeds", inner_seeds, 0)):
        if not values or len(set(values)) != len(values) or any(value < minimum for value in values):
            raise ValueError(f"{name} 必須非空、互不重複，且每個值至少為 {minimum}")
    prepared = prepare_dataset(data_path)
    prepared.quality.require_valid()
    assert prepared.selection is not None
    inputs = encode_features(prepared.selection.accepted)
    plan = {
        "depths": depths, "min_samples_splits": min_samples_splits,
        "inner_seeds": inner_seeds, "outer_seed": outer_seed, "model_seed": model_seed,
        "test_size": 0.2, "validation_size": 0.2,
    }
    versions = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                "scikit_learn": sklearn.__version__, "implementation_sha256": implementation_digest()}
    identity = {"source_sha256": prepared.source.sha256, "plan": plan, "versions": versions}
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    directory = output_dir or PROJECT_ROOT / "results" / data_path.stem / "experiments" / run_id
    existing = directory / "report.json"
    if existing.exists() and json.loads(existing.read_text())["experiment_id"] != run_id:
        raise ValueError("輸出目錄已含另一個實驗，請指定新的 --output-dir")

    records = []
    for depth, minimum_split, seed in product(depths, min_samples_splits, inner_seeds):
        record = run_trial(data_path, depth=depth, min_samples_split=minimum_split,
                           inner_seed=seed, outer_seed=outer_seed, model_seed=model_seed)
        if record["data"]["sha256"] != prepared.source.sha256:
            raise ValueError("來源在實驗途中改變，停止以免混合不同資料快照")
        records.append(record)
        save_trial(record, directory / "trials")

    comparison = compare_trials(records, list(inner_seeds))
    depth, minimum_split = choose_parameters(comparison)
    # The choice above cannot access any test predictions or performance.
    final_config = TrialConfig(depth, minimum_split, inner_seeds[0], outer_seed, model_seed)
    outer = split_outer_holdout(inputs.features, inputs.labels, final_config)
    if set(outer.train_y.unique()) != {0, 1} or set(outer.test_y.unique()) != {0, 1}:
        raise ValueError("外層 Training 與 Test 都必須包含兩類，才能完成此次 ROC/AUC 評估")
    final_model = fit_cart(outer.train_x, outer.train_y, final_config)
    positive_index = list(final_model.classes_).index(1)
    final = {}
    for name, features, labels in (("train", outer.train_x, outer.train_y), ("test", outer.test_x, outer.test_y)):
        final[name] = classification_results(labels, final_model.predict(features), final_model.predict_proba(features)[:, positive_index])
    bundle = {
        "schema_version": 1, "experiment_id": run_id,
        "source": asdict(prepared.source), "versions": records[0]["versions"], "plan": plan,
        "preparation": preparation_report(prepared),
        "profile": describe_passengers(prepared.normalized, prepared.selection.accepted),
        "comparison": comparison.to_dict(orient="records"),
        "selected": {"max_depth": depth, "min_samples_split": minimum_split,
                     "rule": "highest_mean_validation_accuracy_then_smaller_depth_then_larger_min_samples_split"},
        "counts": records[0]["counts"], "final": final,
        "tree": snapshot_tree(final_model, inputs.features.columns.tolist()),
        "feature_names": inputs.features.columns.tolist(),
    }
    write_text_atomic(directory / "report.json", json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    write_text_atomic(directory / "comparison.csv", comparison.to_csv(index=False))
    for table in ("numeric", "categorical"):
        write_text_atomic(directory / f"descriptive_{table}.csv", pd.DataFrame(bundle["profile"][table]).to_csv(index=False))
    write_text_atomic(directory / "final_metrics.csv", pd.DataFrame([
        {"dataset": name, "rows": result["rows"], **result["metrics"]} for name, result in final.items()
    ]).to_csv(index=False))
    if output_dir is None:
        write_text_atomic(PROJECT_ROOT / "results" / data_path.stem / "latest-experiment.txt", str(directory.resolve()) + "\n")
    return directory
