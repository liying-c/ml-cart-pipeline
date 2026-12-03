"""Render saved aggregate evidence for reports; never read raw CSVs or fit models."""

from dataclasses import dataclass
import html
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
import numpy as np

from .storage import write_text_atomic


NAVY, TEAL, ORANGE, GRAY = "#193B56", "#167C80", "#D37538", "#697986"
LABELS = {"Pclass": "艙等 Pclass", "Sex": "性別 Sex", "Age": "年齡 Age",
          "SibSp": "兄弟姊妹／配偶數 SibSp", "Parch": "父母／子女數 Parch",
          "Fare": "票價 Fare", "Embarked": "登船港口 Embarked", "Survived": "生還結果 Survived"}


@dataclass(frozen=True)
class Chart:
    name: str
    title: str
    explanation: str


def _font(requested: str | None) -> str:
    for name in ([requested] if requested else ["Noto Sans CJK TC", "Heiti TC", "Microsoft JhengHei", "Arial Unicode MS"]):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    raise ValueError("找不到中文字型，請安裝 Noto Sans CJK TC，或以 --font 指定已安裝的字型")


def _figure(title: str, subtitle: str, footer: str = "") -> Figure:
    figure = Figure(figsize=(13.333, 7.5), facecolor="white")
    FigureCanvasAgg(figure)
    figure.text(0.065, 0.945, title, fontsize=24, weight="bold", color=NAVY, va="top")
    figure.text(0.065, 0.875, subtitle, fontsize=12.5, color=GRAY, va="top")
    figure.text(0.065, 0.055, footer, fontsize=10.5, color=GRAY, va="bottom")
    figure.subplots_adjust(left=0.09, right=0.955, top=0.79, bottom=0.18, wspace=0.35, hspace=0.65)
    return figure


def _axes_style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#D3DDE3")
    ax.tick_params(colors=GRAY, length=0, pad=7)
    ax.grid(axis="y", color="#E9EEF1", linewidth=0.7)
    ax.set_axisbelow(True)


def _quality(data: dict) -> Figure:
    quality, selection = data["preparation"]["quality"], data["preparation"]["selection"]
    total, retained, excluded = quality["row_count"], selection["accepted_rows"], selection["excluded_rows"]
    figure = _figure("缺值與樣本選擇", f"原始 {total:,} 列；完整樣本政策保留 {retained:,} 列",
                     "Age、Fare 缺值符合來源契約；實驗政策才排除缺值列。同一列可有多個缺值，排除時只計一次。")
    left, right = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 1]})
    names, values = list(quality["missing_values"]), list(quality["missing_values"].values())
    bars = left.barh(names, values, color=TEAL, height=0.6)
    left.bar_label(bars, labels=[f"{value:,}  ({value / total * 100:.2f}%)" for value in values], padding=6, fontsize=11)
    left.set_xlim(0, max(max(values) * 1.6, 1))
    left.invert_yaxis()
    left.set_xlabel("缺值列數")
    left.set_title("各欄位缺值", loc="left", color=NAVY, fontsize=15, pad=14)
    _axes_style(left)
    right.bar([0], [retained], color=TEAL, width=0.55, label="納入實驗")
    right.bar([0], [excluded], bottom=[retained], color=ORANGE, width=0.55, label="政策排除")
    right.text(0, retained / 2, f"納入 {retained:,}\n{retained / total * 100:.2f}%", color="white", ha="center", va="center", fontsize=18)
    if excluded:
        right.text(0, retained + excluded / 2, f"排除 {excluded:,}\n{excluded / total * 100:.2f}%", color="white", ha="center", va="center", fontsize=16)
    right.set_ylim(0, total * 1.08)
    right.set_xlim(-0.7, 0.7)
    right.set_xticks([])
    right.set_ylabel("資料列數")
    right.set_title("樣本政策的結果", loc="left", color=NAVY, fontsize=15, pad=14)
    _axes_style(right)
    return figure


def _categorical(data: dict) -> Figure:
    figure = _figure("四個類別欄位的分布", "比較樣本選擇前後的比例，觀察保留樣本是否改變資料組成",
                     "比例的分母為各階段該欄位的非缺值列數。Pclass、Sex、Embarked 為特徵，Survived 為預測目標。")
    for ax, column in zip(figure.subplots(2, 2).flat, ("Pclass", "Sex", "Embarked", "Survived")):
        rows = [row for row in data["profile"]["categorical"] if row["variable"] == column]
        before, after = [row for row in rows if row["stage"] == "before"], [row for row in rows if row["stage"] == "after"]
        x = np.arange(len(before))
        for offset, values, color, label in ((-0.19, before, TEAL, "選樣前"), (0.19, after, ORANGE, "選樣後")):
            bars = ax.bar(x + offset, [row["percentage"] for row in values], width=0.36, color=color, label=label)
            ax.bar_label(bars, labels=[f"{row['percentage']:.1f}%" for row in values], padding=3, fontsize=10)
        ax.set_xticks(x, [row["category"] for row in before])
        ax.set_ylim(0, 100)
        ax.set_ylabel("比例 (%)", fontsize=11)
        ax.set_title(LABELS[column], loc="left", color=NAVY, fontsize=14, pad=8)
        _axes_style(ax)
    figure.legend(*figure.axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.09), ncols=2, frameon=False)
    return figure


def _numeric(data: dict) -> Figure:
    figure = _figure("四個數值欄位的分布", "選樣前後使用相同組距與百分比，避免筆數不同造成視覺誤判",
                     "缺值不納入各欄位分母；每個階段的柱高合計為 100%。完整平均數、標準差與分位數另存 CSV。")
    for ax, column in zip(figure.subplots(2, 2).flat, ("Age", "Fare", "SibSp", "Parch")):
        histogram = data["profile"]["histograms"][column]
        for stage, color, label in (("before", TEAL, "選樣前"), ("after", ORANGE, "選樣後")):
            percentages = np.array(histogram[f"{stage}_counts"]) / histogram[f"{stage}_n"] * 100
            ax.stairs(percentages, histogram["edges"], color=color, label=label, linewidth=2.3, fill=stage == "before", alpha=0.4 if stage == "before" else 1)
        ax.set_title(f"{LABELS[column]}  (n={histogram['before_n']}/{histogram['after_n']})", loc="left", color=NAVY, fontsize=13, pad=8)
        ax.set_ylabel("比例 (%)", fontsize=11)
        if column in ("SibSp", "Parch"):
            ax.set_xticks(np.arange(0, histogram["edges"][-1], 1))
        _axes_style(ax)
    figure.legend(*figure.axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.09), ncols=2, frameon=False)
    return figure


def _holdout(data: dict) -> Figure:
    counts, plan = data["counts"], data["plan"]
    accepted = data["preparation"]["selection"]["accepted_rows"]
    figure = _figure("Holdout + Holdout 的資料用途", f"內層 seeds：{', '.join(map(str, plan['inner_seeds']))}；所有參數共用同樣的切分",
                     "以 Validation 平均準確率選參數，再用完整外層 Training 重訓。Test 指標不參與參數選擇。")
    ax = figure.subplots()
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    boxes = {
        "source": (0.05, 0.39, 0.23, 0.23, f"納入實驗\n{accepted:,} 列", NAVY),
        "outer": (0.39, 0.62, 0.25, 0.23, f"外層 Training 80%\n{counts['outer_train']:,} 列", TEAL),
        "test": (0.39, 0.13, 0.25, 0.23, f"外層 Test 20%\n{counts['test']:,} 列", ORANGE),
        "train": (0.76, 0.72, 0.23, 0.23, f"內層 Training 80%\n{counts['train']:,} 列", TEAL),
        "valid": (0.76, 0.39, 0.23, 0.23, f"Validation 20%\n{counts['validation']:,} 列", TEAL),
    }
    for x, y, width, height, label, color in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.012", facecolor=color, edgecolor="none"))
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", color="white", fontsize=15, linespacing=1.7)
    for source, target in (("source", "outer"), ("source", "test"), ("outer", "train"), ("outer", "valid")):
        sx, sy, sw, sh, *_ = boxes[source]
        tx, ty, tw, th, *_ = boxes[target]
        ax.annotate("", (tx - 0.02, ty + th / 2), (sx + sw + 0.02, sy + sh / 2), arrowprops={"arrowstyle": "->", "color": GRAY, "linewidth": 1.7})
    ax.text(0.79, 0.17, f"同一組參數重複\n{len(plan['inner_seeds'])} 次內層切分", color=NAVY, fontsize=15, ha="center", va="center", linespacing=1.6)
    return figure


def _heatmap(data: dict) -> Figure:
    depths, splits = sorted(data["plan"]["depths"]), sorted(data["plan"]["min_samples_splits"])
    lookup = {(row["max_depth"], row["min_samples_split"]): row for row in data["comparison"]}
    scores = np.array([[lookup[(depth, split)]["mean_acc_pct"] for split in splits] for depth in depths])
    figure = _figure(f"{len(data['comparison'])} 組超參數的驗證準確率", f"每格為 {len(data['plan']['inner_seeds'])} 次切分的平均 ACC 與標準差；參數選擇只使用這張表",
                     "標準差採 ddof=0，單位為百分點，表示切分間的波動；不是信賴區間或顯著性檢定。")
    ax = figure.subplots()
    image = ax.imshow(scores, cmap="YlGnBu", aspect="auto", vmin=max(0, scores.min() - 0.5), vmax=min(100, scores.max() + 0.5))
    for row, depth in enumerate(depths):
        for col, split in enumerate(splits):
            item = lookup[(depth, split)]
            selected = (depth, split) == (data["selected"]["max_depth"], data["selected"]["min_samples_split"])
            label = f"{item['mean_acc_pct']:.2f}%\n± {item['sd_percentage_points']:.2f} pp" + ("\n選定" if selected else "")
            ax.text(col, row, label, ha="center", va="center", fontsize=17, color="white" if scores[row, col] > (scores.min() + scores.max()) / 2 else NAVY)
    ax.set_xticks(range(len(splits)), splits)
    ax.set_yticks(range(len(depths)), depths)
    ax.set_xlabel("min_samples_split", labelpad=12)
    ax.set_ylabel("max_depth", labelpad=12)
    figure.colorbar(image, ax=ax, fraction=0.035, pad=0.04, label="平均 ACC (%)")
    return figure


def _errors(data: dict) -> Figure:
    rows = data["comparison"]
    figure = _figure("訓練誤差與驗證誤差", "較低的 Training error，需要與 Validation error 一起判讀",
                     f"柱高為 {len(data['plan']['inner_seeds'])} 次平均，誤差棒為 ±1 標準差。這裡使用內層 Training；最終模型會用完整外層 Training 重訓。")
    ax = figure.subplots()
    x = np.arange(len(rows))
    for offset, field, sd, color, label in ((-0.18, "mean_train_error_pct", "sd_train_error_pp", TEAL, "Training"), (0.18, "mean_validation_error_pct", "sd_percentage_points", ORANGE, "Validation")):
        ax.bar(x + offset, [row[field] for row in rows], width=0.34, color=color, label=label,
               yerr=[row[sd] for row in rows], capsize=4, error_kw={"ecolor": NAVY, "linewidth": 1})
    ax.set_xticks(x, [f"{row['max_depth']} / {row['min_samples_split']}" for row in rows], fontsize=11)
    ax.set_xlabel("max_depth / min_samples_split", labelpad=12)
    ax.set_ylabel("錯誤率 (%)")
    ax.legend(frameon=False, ncols=2, loc="upper left")
    _axes_style(ax)
    return figure


def _stability(data: dict) -> Figure:
    rows, seeds = data["comparison"], data["plan"]["inner_seeds"]
    figure = _figure("切分種子造成的分數波動", f"同一組超參數的 {len(seeds)} 個點，來自不同的 Training / Validation 切分",
                     "深色橫線與誤差棒為平均 ±1 標準差。不同切分可能共享乘客，不可視為獨立樣本的信賴區間。")
    ax = figure.subplots()
    x = np.arange(len(rows))
    colors = (TEAL, ORANGE, "#6860A8")
    for index, seed in enumerate(seeds):
        offset = (index - (len(seeds) - 1) / 2) * 0.11
        ax.scatter(x + offset, [row[f"seed_{seed}_acc_pct"] for row in rows], color=colors[index % len(colors)], s=55, label=f"seed {seed}", zorder=4)
    ax.errorbar(x, [row["mean_acc_pct"] for row in rows], yerr=[row["sd_percentage_points"] for row in rows], fmt="_", color=NAVY, capsize=5, linewidth=1.3, label="平均 ± SD", zorder=3)
    ax.set_xticks(x, [f"{row['max_depth']} / {row['min_samples_split']}" for row in rows], fontsize=11)
    ax.set_xlabel("max_depth / min_samples_split", labelpad=12)
    ax.set_ylabel("Validation ACC (%)")
    ax.margins(y=0.25)
    ax.legend(frameon=False, ncols=4, loc="upper center", fontsize=11)
    _axes_style(ax)
    return figure


def _confusion(data: dict) -> Figure:
    figure = _figure("最終模型的混淆矩陣", "正類為生還者；列為實際、欄為預測；數字為筆數，色深為各列內比例",
                     "TN：未生還且預測未生還；FP：未生還但預測生還；FN：生還但預測未生還；TP：生還且預測生還。")
    for ax, key, label in zip(figure.subplots(1, 2), ("train", "test"), ("完整外層 Training", "保留的 Test")):
        result = data["final"][key]
        matrix = np.array(result["confusion_matrix"])
        ax.imshow(matrix / matrix.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for row in range(2):
            for col in range(2):
                cell = (("TN", "FP"), ("FN", "TP"))[row][col]
                ax.text(col, row, f"{cell}\n{matrix[row, col]:,}", ha="center", va="center", fontsize=23,
                        color="white" if matrix[row, col] / matrix[row].sum() > 0.55 else NAVY)
        ax.set_xticks([0, 1], ["未生還", "生還"])
        ax.set_yticks([0, 1], ["未生還", "生還"])
        ax.set_xlabel("預測", labelpad=8)
        ax.set_ylabel("實際", labelpad=8)
        ax.set_title(f"{label}  (n={result['rows']})", color=NAVY, fontsize=16, pad=15)
    return figure


def _roc(data: dict) -> Figure:
    figure = _figure("最終模型的 ROC 曲線", "使用生還機率比較不同判斷門檻下的找出率與誤報率",
                     "AUC 的範圍為 0 到 1。曲線使用同一個已選定模型；沒有利用 Test 挑選分類門檻。")
    ax = figure.subplots()
    ax.plot([0, 1], [0, 1], color="#A7B2BB", linestyle="--", linewidth=1.4, label="無區辨能力的參考線")
    for key, label, color in (("train", "Training", TEAL), ("test", "Test", ORANGE)):
        result = data["final"][key]
        ax.plot(result["roc"]["fpr"], result["roc"]["tpr"], color=color, linewidth=2.8,
                label=f"{label}  AUC = {result['metrics']['auc']:.3f}")
    ax.set(xlim=(0, 1), ylim=(0, 1.04), xlabel="False positive rate：未生還者被誤報為生還的比例", ylabel="True positive rate：生還者被找出的比例")
    ax.legend(frameon=False, loc="lower right", fontsize=13)
    _axes_style(ax)
    return figure


def _metrics(data: dict) -> Figure:
    figure = _figure("最終模型的七項指標", f"選定 max_depth={data['selected']['max_depth']}，min_samples_split={data['selected']['min_samples_split']}，在完整外層 Training 重訓",
                     "前六項以百分比表示；AUC 以 0 到 1 表示。分類指標使用模型 predict()，ROC/AUC 使用生還機率。")
    ax = figure.subplots()
    ax.axis("off")
    fields = (("accuracy_pct", "Accuracy 準確率"), ("error_pct", "Error 錯誤率"), ("f1_pct", "F1 score"),
              ("precision_pct", "Precision 精確率"), ("sensitivity_pct", "Sensitivity 生還者找出率"),
              ("specificity_pct", "Specificity 未生還者找出率"), ("auc", "ROC AUC"))
    cells = [[label] + [f"{data['final'][key]['metrics'][field]:.3f}" if field == "auc" else f"{data['final'][key]['metrics'][field]:.2f}%" for key in ("train", "test")] for field, label in fields]
    table = ax.table(cellText=cells, colLabels=["指標", f"Training (n={data['final']['train']['rows']})", f"Test (n={data['final']['test']['rows']})"],
                     colWidths=[0.52, 0.24, 0.24], cellLoc="center", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(15)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#EFF5F5" if row % 2 else "#F8FAFB")
            cell.set_text_props(color=NAVY)
            if column == 0:
                cell.set_text_props(ha="left")
    return figure


def _tree(data: dict) -> Figure:
    snapshot = data["tree"]
    figure = _figure("決策樹如何做判斷", f"顯示前 {snapshot['visible_depth'] + 1} 層；完整模型深度 {snapshot['actual_depth']}，葉節點 {snapshot['leaf_count']} 個",
                     "類別特徵採 one-hot 編碼，例如 Sex_male ≤ 0.5 代表非 male。節點規則描述模型關聯，不能解釋為因果。")
    ax = figure.subplots()
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.08, 1.16))
    ax.axis("off")
    nodes = {node["id"]: node for node in snapshot["nodes"]}
    for node in nodes.values():
        x, y = node["x"], 1 - node["depth"] * 0.42
        for index, child_id in enumerate(node["children"]):
            child = nodes[child_id]
            child_y = 1 - child["depth"] * 0.42
            ax.annotate("", (child["x"], child_y + 0.13), (x, y - 0.13), arrowprops={"arrowstyle": "->", "color": GRAY, "linewidth": 1.3})
            ax.text((x + child["x"]) / 2, (y + child_y) / 2, "≤" if index == 0 else ">", color=GRAY, fontsize=12, ha="center")
        ax.add_patch(FancyBboxPatch((x - 0.107, y - 0.125), 0.214, 0.25, boxstyle="round,pad=0.009", facecolor="#D8ECEB" if node["prediction"] == 1 else "#FAE9DB", edgecolor="white"))
        rule = "葉節點" if node["feature"] is None else f"{node['feature']} ≤ {node['threshold']:.3f}"
        text = f"{rule}\nn={node['samples']}  gini={node['gini']:.3f}\n預測：{'生還' if node['prediction'] else '未生還'}"
        if node["truncated"]:
            text += "\n下方還有分支"
        ax.text(x, y, text, ha="center", va="center", color=NAVY, fontsize=11, linespacing=1.4)
    return figure


def _narrative(data: dict) -> list[Chart]:
    chosen = data["selected"]
    best = next(row for row in data["comparison"] if (row["max_depth"], row["min_samples_split"]) == (chosen["max_depth"], chosen["min_samples_split"]))
    test = data["final"]["test"]["metrics"]
    gap = max(data["comparison"], key=lambda row: row["mean_validation_error_pct"] - row["mean_train_error_pct"])
    return [
        Chart("01_quality", "資料品質與樣本選擇", "先區分來源契約與實驗政策：未知年齡可以是合法資料，但這次採完整樣本政策。缺值原因數不能直接相加當作排除人數。"),
        Chart("02_categorical", "類別欄位的前後比較", "比較比例而非只比較人數，觀察完整樣本政策是否改變艙等、性別、登船港與生還組成。這是樣本變化，不能直接解讀為模型改善。"),
        Chart("03_numeric", "數值欄位的前後比較", "先看 Age 與 Fare 的分布形狀，再看 SibSp、Parch 的離散次數。票價極端值未自動刪除；數值是否異常需要領域判斷。"),
        Chart("04_holdout", "實驗切分與資料用途", f"外層保留 Test。{len(data['comparison'])} 組參數各使用相同 {len(data['plan']['inner_seeds'])} 個內層 seeds，比較的是相同切分條件下的表現。選定參數後才使用完整外層 Training 重訓。"),
        Chart("05_validation", "參數比較與選擇", f"依 {len(data['plan']['inner_seeds'])} 次平均 Validation ACC 選定 depth={chosen['max_depth']}、min_samples_split={chosen['min_samples_split']}，平均 {best['mean_acc_pct']:.2f}%，SD {best['sd_percentage_points']:.2f} 個百分點。若同分，先選較淺的樹，再選較大的 min_samples_split。"),
        Chart("06_errors", "觀察訓練與驗證差距", f"最大平均誤差差距出現在 depth={gap['max_depth']}、min_samples_split={gap['min_samples_split']}，約 {gap['mean_validation_error_pct'] - gap['mean_train_error_pct']:.2f} 個百分點。Training error 較低不保證未見資料表現更好。"),
        Chart("07_stability", "不同 seeds 的波動", "點代表單次驗證成績。標準差描述指定切分的波動，並非信賴區間；不同切分可能重複使用乘客。"),
        Chart("08_confusion", "最終分類錯誤的種類", "先辨識 Test 的 FN 與 FP。Sensitivity 使用實際生還者作分母，Specificity 使用實際未生還者作分母，因此兩者回答不同問題。"),
        Chart("09_roc", "最終模型的區辨能力", f"Test AUC 為 {test['auc']:.3f}。ROC 使用生還機率觀察不同門檻；這次沒有用 Test 最佳化門檻。"),
        Chart("10_metrics", "最終績效與解讀", f"Test ACC {test['accuracy_pct']:.2f}%，Sensitivity {test['sensitivity_pct']:.2f}%，Specificity {test['specificity_pct']:.2f}%。三者一起說明整體正確率與兩類乘客的找出率。"),
        Chart("11_tree", "模型判斷規則", "讀一條由根節點往下的路徑，把 one-hot 條件翻回欄位意義。圖只顯示前三層，完整模型的實際深度與葉數另列。"),
    ]


def render_report(experiment_dir: Path, output_dir: Path | None = None, font: str | None = None) -> Path:
    """Render only a saved report bundle; repeat this after changing chart styles."""
    data = json.loads((experiment_dir / "report.json").read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("不支援的 report.json 版本")
    destination = output_dir or experiment_dir / "report"
    figures = destination / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    charts = _narrative(data)
    builders = (_quality, _categorical, _numeric, _holdout, _heatmap, _errors, _stability, _confusion, _roc, _metrics, _tree)
    with mpl.rc_context({"font.family": _font(font), "font.size": 12, "axes.unicode_minus": False,
                         "axes.labelcolor": NAVY, "text.color": NAVY, "svg.fonttype": "path"}):
        for chart, builder in zip(charts, builders):
            figure = builder(data)
            figure.savefig(figures / f"{chart.name}.png", dpi=200, facecolor="white")
            figure.savefig(figures / f"{chart.name}.svg", facecolor="white")
            figure.clear()

    sections = "\n".join(
        f'<section><h2>{html.escape(chart.title)}</h2><img src="figures/{chart.name}.png" alt="{html.escape(chart.title)}"><p>{html.escape(chart.explanation)}</p><p><a href="figures/{chart.name}.png">PNG</a> · <a href="figures/{chart.name}.svg">SVG</a></p></section>'
        for chart in charts
    )
    document = f'''<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Titanic CART 實驗圖表</title><style>body{{font:17px/1.7 system-ui,sans-serif;margin:0;background:#f3f6f8;color:{NAVY}}}main{{max-width:1150px;margin:auto;padding:36px 24px}}section{{background:white;padding:24px;margin:28px 0}}img{{width:100%;height:auto}}a{{color:{TEAL}}}h1,h2{{line-height:1.3}}@media print{{section{{break-before:page;margin:0;padding:0}}body{{background:white}}}}</style>
<main><h1>Titanic CART 實驗圖表</h1><p>實驗 {html.escape(data['experiment_id'])}；圖表由保存結果產生，重畫不會重新訓練。</p>
<p>資料：{html.escape(Path(data['source']['path']).name)}。<a href="slides.md">PPT 編排與講解筆記</a></p>{sections}</main></html>'''
    write_text_atomic(destination / "index.html", document)
    notes = ["# PPT 編排與講解筆記", "", "建議 5–7 分鐘主報告：研究問題與資料、前處理、實驗設計、調參比較、最終績效、結論。各變數完整敘述統計、seed 波動與決策樹可作附錄。", "", "前處理選擇：缺值的完整樣本政策，以及類別欄位的 one-hot 編碼。7 個原始特徵轉為 12 個數值特徵；Survived 另編碼為 0/1 目標。", ""]
    notes.extend(["| 欄位 | 定義 |", "| --- | --- |", "| Pclass | 艙等，1、2、3 |", "| Sex | 資料記錄的性別類別 |", "| Age | 年齡，允許未知 |", "| SibSp | 同行兄弟姊妹與配偶人數 |", "| Parch | 同行父母與子女人數 |", "| Fare | 資料提供的票價值 |", "| Embarked | 登船港口代碼 C、Q、S |", "| Survived | 是否生還，yes=1、no=0 |", ""])
    for chart in charts:
        notes.extend([f"## {chart.title}", "", f"圖片：`figures/{chart.name}.png`，向量版：`.svg`。", "", chart.explanation, ""])
    notes.extend(["## 解讀限制", "", "結果適用於這份資料與完整樣本政策保留的乘客。排除缺值可能改變樣本組成；三次切分的 SD 不代表母體信賴區間。決策樹的特徵規則描述關聯，不建立因果。", "", "分類使用模型 predict() 的預設規則；二元機率恰好相同時選擇 classes_ 的第一類（本例為 0）。沒有以 Test 指標再選參數或判斷門檻。", ""])
    write_text_atomic(destination / "slides.md", "\n".join(notes))
    return destination
