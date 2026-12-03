# 從 Notebook 到可追蹤的資料處理流程

這個專案的起點是一份完整的 Jupyter Notebook，將資料準備、切分、CART 訓練與評估放在同一份文件裡。現在以一般 Python 模組與 uv 執行，練習把資料契約、樣本政策、物件修改權責與實驗流程寫清楚。

原始 Notebook、課程資料、講義與作業文件沒有取得公開授權，因此不作為公開 repo 的內容。測試與可執行的追蹤範例使用自行編造的資料，不需要課程原檔。

## 先追一次程式

```bash
uv sync --locked
uv run --no-sync python -m examples.trace_data_flow
uv run --no-sync python -m unittest discover -s tests -v
```

已有 `.venv` 時可直接使用後兩個命令。範例依序示範名稱與物件參照、標準化、品質檢查、兩種樣本政策、特徵編碼，以及修改輸出是否影響其他結果。

VS Code 已提供 `Trace FP data flow (invented records)` 啟動設定。具體斷點與觀察項目見 [追蹤指南](architecture/TRACE.md)，設計取捨見 [架構演進紀錄](architecture/README.md)。

## 程式責任

```text
ml_cart/
  cli.py          命令列參數、執行命令、顯示結果
  config.py       單輪設定與預設路徑
  pipelines.py    讀取來源 → 標準化 → 驗證 → 選樣 → 模型流程
  data.py         來源契約、標準化、品質報告；不選擇訓練樣本
  sampling.py     樣本政策、接受與排除的資料、逐列排除原因
  features.py     固定類別詞彙的編碼與 ModelInputs
  training.py     兩次 Holdout 切分與每輪獨立建立的模型
  evaluation.py   評分與可比較實驗的彙整
  storage.py      來源快照、程式內容雜湊、結果讀寫
```

轉換函式不修改呼叫者傳入的 DataFrame。dataclass 表達階段結果與設定；`frozen=True` 限制欄位重新賦值，並不讓其中的 DataFrame 深層不可變。檔案讀寫留在外層，學到參數的模型仍使用 scikit-learn 物件。

來源契約允許 `Age` 與 `Fare` 為未知；實驗的 `complete_cases_v1` 政策才排除這些列。不合法類別、非數字、負數等問題會出現在品質報告，流程在選樣前停止。

## 使用本機資料進行作業

本機作業只使用 `PythonDemo/Titanic_assignment_data_1.csv`，每組超參數分別用 inner seeds `10、100、1000` 執行。外層 seed 固定為 `10`，模型 seed 固定為 `4`。公開下載的 repo 不附帶這份檔案；可透過 `--data` 指向自行取得且符合契約的 CSV。

先檢查資料，不訓練模型：

```bash
uv run --no-sync python -m ml_cart prepare
```

命令保存 `preparation.json`，包含來源雜湊、品質問題、缺值數與逐列排除原因。品質不合格時仍會保存報告並以非零狀態結束。`row_position` 是來源快照內從 0 開始的資料列位置，不是乘客業務主鍵，也不是含標頭的 CSV 實體行號。

跑一組超參數的三次切分：

```bash
uv run --no-sync python -m ml_cart run --depth 5 --min-samples-split 5 --inner-seed 10
uv run --no-sync python -m ml_cart run --depth 5 --min-samples-split 5 --inner-seed 100
uv run --no-sync python -m ml_cart run --depth 5 --min-samples-split 5 --inner-seed 1000
uv run --no-sync python -m ml_cart summary
```

兩個調整對象是 `max_depth` 與 `min_samples_split`。若各比較三個候選值，總共是 9 組 × 3 個 seeds = 27 次訓練，全部使用同一份 `_1`。

`run` 每次從 CSV 建立自己的資料與模型；`prepare` 的 JSON 是檢查報告，並非訓練快取。`summary` 只讀取既有結果，會在指定 seeds 齊全後計算平均與標準差。標準差沿用 `ddof=0`，ACC 單位為百分比，標準差單位為百分點。

這一版預設輸出到 `results/Titanic_assignment_data_1/contract-v2/`，與舊版結果分開。實驗結果包含資料雜湊、設定、套件版本及 Python 原始碼內容雜湊；混合不同程式版本的結果會拒絕彙整。同一輸入、設定與程式版本重跑會更新同一份結果快照。

`Age` 等數值直接使用原值；類別編碼採契約宣告的固定詞彙，沒有從整份資料學習類別。未來若加入補值或標準化等需要學習參數的操作，須在當輪 Training 上 fit，再套用到 Validation／Test。
