# 資料處理架構演進紀錄

這裡記錄如何從熟悉的後端與 OO 設計，逐步建立可追蹤的批次資料流程。每一步包含實際程式、責任邊界、驗證方式與閱讀順序，方便隔一段時間重新 trace，也方便日後整理成文章。

原始教學範例是一份完整的 Jupyter Notebook。這個資料夾只討論自行撰寫的程式與設計，不包含原始教材、資料列或 Notebook 內容。

## 演進順序

| 階段 | 處理的問題 | 回看方式 |
| --- | --- | --- |
| Notebook 工作流程 | 資料準備、訓練與報表集中於文件，執行狀態不容易追蹤 | README 的文字背景；原檔不公開 |
| Python 模組基準 | 移除互動式 runtime 依賴，建立 CLI、訓練、評估與儲存模組 | `code-baseline` |
| 資料契約與修改權責 | 拆開標準化、驗證與選樣，明確表達資料流與共享狀態邊界 | [001 設計決策](001-data-contract-and-ownership.md) 與 [TRACE](TRACE.md) |
| 實驗與繪圖分離 | 明確決定何時選參數、何時使用 Test，讓繪圖可獨立重跑 | [002 設計決策](002-experiment-and-report-boundary.md) |

用下列命令比較我們自己程式的兩個階段：

```bash
git log --oneline --decorate
git diff code-baseline -- ml_cart/data.py ml_cart/sampling.py ml_cart/features.py ml_cart/pipelines.py
git show code-baseline:ml_cart/data.py
```

## 建議閱讀順序

1. 執行 `python -m examples.trace_data_flow`，先理解五筆編造資料的行為。
2. 依 TRACE 逐步看參照、資料內容、品質報告與兩種選樣結果。
3. 讀 001，對照為什麼要建立這些邊界。
4. 讀 `pipelines.run_trial()`，確認模型流程如何消費選樣結果。
5. 讀 002，從 `experiments.run_experiment()` 追到 `plotting.render_report()`，觀察命令間如何以檔案交接。
6. 執行測試，觀察哪些約束是由程式驗證、哪些仍是呼叫契約。

## 後續沿用方式

每次架構調整新增一份遞增編號的紀錄，使用 [決策範本](DECISION_TEMPLATE.md)。一筆紀錄只處理一個主要設計問題；說明可觀察的前後差異與驗證，不以新增多少 class 或資料夾作為成果。

先定義輸入、輸出、錯誤與可修改範圍，再決定用函式或物件表達。當某個步驟需要外部資源或學習狀態，將它放在明確的執行邊界。新的驗證規則與樣本政策各自改版，避免把資料定義與實驗選擇混在一起。

目前已有最終 Test 評估，以及由輸入與設定決定的 experiment ID；它識別結果快照，不代表每一次執行事件。訓練專用的補值 Pipeline、執行狀態與失敗後續跑仍是後續需求。
