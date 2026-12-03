# 002：以結果快照分開實驗與繪圖

日期：2026-12-03。範圍：參數比較、最終模型評估，以及可獨立重跑的圖表產生流程。

## 可觀察的問題

原本 `run` 完成一組參數與一個 seed 的訓練，`summary` 彙整驗證分數。它們足以填寫調參表，但還缺少完整的選參數流程、最終 Test 評估，以及報告圖表。

如果把繪圖直接接在模型訓練後，每次改字型或配色都得重新執行訓練，也容易誤用仍留在互動式 runtime 裡的模型。需要建立一個可以跨 Python 程序使用的結果邊界。

## 決定與理由

`experiments.run_experiment()` 負責有副作用的流程：讀取來源、執行宣告的參數組合、選定參數、建立最終模型並保存結果。既有 `pipelines.run_trial()` 繼續負責單輪實驗，每輪都建立自己的資料與模型。

`report_data.py` 負責計算：敘述統計、成績比較、選參數規則、分類指標與樹的摘要。函式不讀寫檔案，也不修改傳入的 DataFrame。`choose_parameters()` 只接收驗證比較表，沒有 Test 成績可用。

`plotting.render_report()` 只讀 `report.json`，將其中的數值轉成圖表、HTML 導覽與講解筆記。它不需要原始 CSV 或可執行的模型物件。Figure 在每張圖完成後清理；字型設定放在 Matplotlib 的區域設定範圍內。

```text
experiment 命令
  來源 → 標準化 → 契約驗證 → 樣本選擇
  → 每組參數 × 每個 inner seed 的 Training / Validation
  → 依 Validation 平均準確率選參數
  → 新模型以完整外層 Training 重訓 → Test 評估
  → report.json 與 CSV

report 命令（獨立 Python 程序）
  report.json → PNG / SVG / index.html / slides.md
```

外層切分共用同一個函式與 seed，讓調參階段與最終評估使用相同的保留 Test。最終模型是新的 scikit-learn instance，不沿用某一次內層切分的模型。這些 instance 只在實驗函式裡使用，沒有存成全域變數或 pickle；跨命令交接的是序列化結果。

## 行為差異

新增 `experiment` 與 `report` 命令，既有 `prepare`、`run`、`summary` 的用途保持不變。預設比較兩個超參數各三個值，使用三個 inner seeds；其他參數組合可由命令列指定。

選擇規則為平均 Validation ACC 最高；同分時先選較小的 `max_depth`，再選較大的 `min_samples_split`。選定後才計算最終模型的 Test 指標。正類為生還者，混淆矩陣固定使用 `[0, 1]` 順序；ROC/AUC 使用生還機率，其他分類指標使用模型的 `predict()`。

`report.json` 標示 `schema_version=1`。資料內容雜湊、參數計畫、程式內容雜湊與套件版本共同決定 experiment ID。相同輸入再次執行會更新同一份快照；它不是執行次數或完成時間的紀錄。輸出目錄已有不同 ID 的結果時會拒絕覆寫。

描述統計比較樣本選擇前後的分布；沒有把這個比較宣稱為模型績效改善。這次也沒有實作不同前處理政策的對照實驗。

## 如何 trace 與驗證

先以編造資料執行不依賴課程原檔的測試：

```bash
uv run --no-sync python -m unittest tests.test_reporting -v
```

追蹤順序：

1. `run_experiment()` 中的 `records`：每輪設定與成績均是獨立結果。
2. `compare_trials()` 與 `choose_parameters()`：確認 seed 齊全、平均與標準差，以及選擇依據。
3. `split_outer_holdout()` 與 `fit_cart()`：確認 Test 未混入訓練，且最終模型使用完整外層 Training。
4. `classification_results()`：對照混淆矩陣、各指標分母與 ROC 曲線資料。
5. `render_report()`：從 JSON 開始追蹤；不需要回到模型或資料準備階段。

測試以可手算的四筆標籤驗證七項指標，確認不同 inner seeds 的 Training／Validation 都與外層 Test 不相交，也確認敘述統計不修改來源。整合測試先執行實驗，接著刪除編造 CSV、禁止訓練函式再被呼叫，仍須成功產生 11 張 PNG 與 11 張 SVG。

## 成本與下一步

目前每輪實驗重新讀取與驗證 CSV，換取獨立、容易追蹤的執行狀態；每輪也檢查來源雜湊，避免混合實驗途中改變的資料。這份小型資料可接受這個成本。若未來資料變大，可改成傳遞已驗證的不可修改快照，再處理快取與生命週期。

目前的程式雜湊包含繪圖模組，因此修改繪圖程式後再執行 `experiment` 會得到新的 ID；對既有結果執行 `report` 不會重新訓練，也不會改寫原始實驗紀錄。繪圖版本尚未獨立保存。

三次切分的標準差描述指定切分間的波動，不是信賴區間。若已查看 Test 後再修改實驗設計，之後的 Test 成績就不能當作全新的獨立驗證；程式的呼叫順序無法取代實驗紀律。

## 版本對照

以 `git log --oneline -- ml_cart/experiments.py ml_cart/plotting.py` 尋找新增此邊界的提交，再比較該提交與其父提交。單輪訓練仍保留原有切分設定，新增功能集中於完整實驗與報告模組。
