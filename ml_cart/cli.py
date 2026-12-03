"""Parse command-line arguments and display experiment results."""

import argparse
from pathlib import Path

from .config import DEFAULT_DATA, DEFAULT_RESULTS, PROJECT_ROOT, RESULTS_VERSION
from .pipelines import preparation_report, prepare_dataset, run_trial, summarize_trials
from .storage import save_preparation, save_summary, save_trial


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Titanic CART 手動調參，Holdout + Holdout")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="檢查資料契約與樣本選擇，保存品質報告")
    prepare.add_argument("--data", type=Path, default=DEFAULT_DATA)
    prepare.add_argument("--output-dir", type=Path)
    run = commands.add_parser("run", help="執行一組設定並保存訓練與驗證成績")
    run.add_argument("--data", type=Path, default=DEFAULT_DATA)
    run.add_argument("--depth", type=int, required=True, help="max_depth，例如 5、15、25")
    run.add_argument("--min-samples-split", type=int, required=True, help="例如 5、25、45")
    run.add_argument("--inner-seed", type=int, required=True)
    run.add_argument("--outer-seed", type=int, default=10)
    run.add_argument("--model-seed", type=int, default=4)
    run.add_argument("--output-dir", type=Path)
    summary = commands.add_parser("summary", help="讀取已存結果並產生平均與標準差表")
    summary.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    summary.add_argument("--inner-seeds", type=int, nargs="+", default=[10, 100, 1000])
    return parser


def print_trial(result: dict, path: Path) -> None:
    audit, counts, metrics = result["data"], result["counts"], result["metrics"]
    settings = result["settings"]
    print(f"資料 {audit['path']}")
    print(f"原始 {audit['raw_rows']} 筆，政策排除 {audit['excluded_rows']} 筆，納入實驗 {audit['accepted_rows']} 筆")
    print(f"外層 Training {counts['outer_train']} 筆，保留 Test {counts['test']} 筆")
    print(f"本輪 Training {counts['train']} 筆，Validation {counts['validation']} 筆")
    print(
        f"outer_seed={settings['outer_seed']}, inner_seed={settings['inner_seed']}, "
        f"model_seed={settings['model_seed']}"
    )
    print(f"max_depth={settings['max_depth']}, min_samples_split={settings['min_samples_split']}")
    print(f"Training ACC {metrics['train_acc_pct']:.2f}%，Error {metrics['train_error_pct']:.2f}%")
    print(f"Validation ACC {metrics['validation_acc_pct']:.2f}%，Error {metrics['validation_error_pct']:.2f}%")
    print(f"實際樹深度 {metrics['actual_depth']}，葉節點數 {metrics['leaf_count']}")
    print(f"結果已儲存於 {path}")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepared = prepare_dataset(args.data)
            output_dir = args.output_dir or PROJECT_ROOT / "results" / args.data.stem / RESULTS_VERSION
            path = save_preparation(preparation_report(prepared), output_dir)
            print(f"品質與樣本選擇報告已儲存於 {path}")
            prepared.quality.require_valid()
            selection = prepared.selection
            assert selection is not None
            print(f"契約通過：{prepared.quality.row_count} 列；納入 {len(selection.accepted)} 列，排除 {len(selection.excluded)} 列")
            return
        if args.command == "summary":
            table = summarize_trials(args.results_dir, args.inner_seeds)
            path = save_summary(table, args.results_dir)
            print(table.to_string(index=False, float_format=lambda value: f"{value:.2f}", na_rep="待執行"))
            print(f"\n指定 seeds 全部完成後才計算平均與標準差。表格已儲存於 {path}")
            return

        result = run_trial(
            args.data, depth=args.depth, min_samples_split=args.min_samples_split,
            outer_seed=args.outer_seed, inner_seed=args.inner_seed, model_seed=args.model_seed,
        )
        output_dir = args.output_dir or PROJECT_ROOT / "results" / args.data.stem / RESULTS_VERSION
        path = save_trial(result, output_dir)
        print_trial(result, path)
    except (OSError, ValueError) as error:
        parser.error(str(error))
