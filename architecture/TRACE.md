# 在 VS Code 追蹤資料流與物件生命週期

先使用五筆自行編造的資料。每個結果都很小，方便在 Variables 或 Debug Console 直接觀察，也不需要課程檔案。

## 第一次只看資料轉換

1. 開啟 `examples/trace_data_flow.py`，在 `raw = passengers()` 設斷點。
2. 選擇 Run and Debug 的 `Trace FP data flow (invented records)`，按 F5。
3. 用 Step Over 觀察本層變數，需要看實作時再 Step Into。
4. `.vscode/launch.json` 指向本機 `.venv/bin/python`；若換到 Windows，改用該環境的 interpreter 路徑。

啟動設定使用 `module` 對應 `python -m`，`justMyCode` 讓單步預設停留在專案程式。[VS Code 官方說明](https://code.visualstudio.com/docs/python/debugging)

| 停下來的位置 | Debug Console 可查看 | 應觀察到的事情 |
| --- | --- | --- |
| `alias = raw` 之後 | `alias is raw` | `True`，賦值沒有複製 instance |
| `normalized = ...` 之後 | `normalized is raw`、`raw.iloc[0]`、`normalized.iloc[0]` | 新物件，標準化大小寫與空白，原始內容保留 |
| `quality = ...` 之後 | `quality.is_valid`、`quality.missing_values`、`len(normalized)` | 年齡與票價有缺值，契約仍通過，資料仍有五列 |
| `selection = ...` 之後 | `selection.accepted.index.tolist()` | 接受第 0、4 列 |
| 同上 | `selection.exclusions` | 排除第 1、2、3 列；第 3 列同時缺 Age 與 Fare |
| `alternative = ...` 之後 | `alternative.accepted.index.tolist()` | 只要求 Fare 的政策接受第 0、1、4 列 |
| `inputs = ...` 之後 | `inputs.features.columns.tolist()` | 模型輸入有固定欄位，即使某類別沒出現在樣本中 |
| 修改 `selection.accepted` 之後 | `normalized.loc[0, 'Age']`、`alternative.accepted.loc[0, 'Age']` | 仍為 34，其他結果沒有被污染 |
| `del raw` 之後 | `len(alias)` | 仍能使用原始五列，原本物件仍由 alias 持有 |

## 三種生命週期分開看

名稱 `raw` 的作用域、DataFrame instance 的存活時間，以及資料的處理階段，是三件事。函式內建立的結果只要被回傳並由呼叫者持有，就能繼續存在。`del raw` 移除名稱綁定，不會讓仍被 `alias` 持有的物件失效。

物件無法再被存取後才可能被回收；程式不依賴確切回收時機。檔案用明確的開關邊界管理，並非依靠析構方法完成寫入。[Python 物件模型](https://docs.python.org/3/reference/datamodel.html)

轉換函式的契約是「借用輸入，回傳自己的結果」。Python 沒有替這個專案強制所有權系統；規則由實作與測試維持。`frozen` 也不代表 DataFrame 深層不可變。

## 第二次看實際的外層流程

如果本機已有 `_1`，在 `ml_cart/pipelines.py` 的 `prepare_dataset()` 設斷點，選擇 `Trace preparation (local _1)`。

依序觀察：

```text
read_dataset       -> raw, SourceSnapshot
normalize_passengers -> normalized
validate_passengers  -> QualityReport
quality.is_valid     -> 決定是否選樣
select_samples       -> SampleSelection 或完全不執行
PreparedDataset      -> 回傳給 CLI
preparation_report   -> 可序列化的報告
save_preparation     -> 唯一在這條路徑寫入報告的位置
```

`storage.read_dataset()` 對同一份讀入的 bytes 計算雜湊並解析 CSV，避免讀檔兩次時來源改變。品質報告中有來源位置與規則，沒有複製乘客資料值。

接著才到 `run_trial()` 看 `prepared → inputs → split → model → metrics`。`fit_model()` 每次建立新模型，`TrialConfig` 也由本輪參數建立；函式結束後，只有回傳結果或其他仍持有的物件繼續存活。

## 用測試重走設計理由

```bash
uv run --no-sync python -m unittest tests.test_data_flow.SampleOwnershipTests -v
uv run --no-sync python -m unittest tests.test_data_flow.DataContractTests -v
uv run --no-sync python -m unittest tests.test_data_flow.WorkflowTests -v
```

先讀測試的輸入與斷言，再回實作追一次。尤其注意「缺年齡且性別不合法」的例子：現在驗證會看到性別問題，資料不會因為先被刪掉而讓錯誤消失。

需要看修改前的程式時，使用 `git show code-baseline:ml_cart/data.py`。舊版的 `clean_data()` 與新版四個步驟，適合並排閱讀。
