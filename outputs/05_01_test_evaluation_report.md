# 階段 5 (05-01) 獨立測試集解封與一次性最終評估自動報告

> 本報告由 `src/evaluate_test.py` 依循「單次解封推論協議」唯讀載入 `data/processed/test_sealed/test.parquet` (`n = 3,402`) 與階段 4 定案產物 `artifacts/best_model.joblib` 自動產出；全程套用鎖定門檻 `decision_threshold = 0.165`，未執行任何反向調校或參數重擬合。

## 1. 獨立測試集隔離複驗與泛化穩定性總表

- 測試集樣本數 / 獨立房東數：`3,402` 筆 / `2,160` 位 (與訓練集跨集交集：`0` 位房東、`0` 筆房源，`PASS`)
- 測試集真實正類筆數 / 佔比：`476` 筆 (`13.99%`)
- 批次端到端推論耗時：`182.7` 毫秒 (`3,402` 筆)
- 泛化穩定性判定：**`STABLE (Within or Above Stage 4 CV 95% CI)`** (相較 `04-01` 線性底線 `0.2707` 之增益：`+0.0006`)

| Metric | Stage4_CV_OOF | Independent_Test | Delta_Test_vs_CV |
| --- | --- | --- | --- |
| PR-AUC (Primary) | 0.2892 +/- 0.0506 (CI95: [0.2264, 0.3520]) | 0.2713 (Boot CI95: [0.2394, 0.3074]) | -0.0179 |
| ROC-AUC (Auxiliary) | 0.7011 | 0.7169 (Boot CI95: [0.6938, 0.7392]) | +0.0158 |
| Brier Score (Lower Better) | 0.11223 | 0.11218 | -0.00005 |
| ECE 10-bins (Lower Better) | 0.00736 | 0.01818 | +0.01082 |
| Mean Pred Prob vs. True Prior | 0.1370 vs. 0.1400 | 0.1385 vs. 0.1399 | -0.0014 (Test Bias) |

## 2. 固定鎖定門檻 (`tau = 0.165`) 分類績效與混淆矩陣

| Threshold_Policy | Tau | Recall | Precision | F1 | F1.5 | F2.0 | FPR | Specificity | Alert_Rate_% | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Locked Stage 4 Tau | 0.165 | 0.542 | 0.2627 | 0.3539 | 0.4084 | 0.447 | 0.2474 | 0.7526 | 28.87 | 258 | 724 | 218 | 2202 |
| Default 0.50 (Ref) | 0.5 | 0.0084 | 0.5 | 0.0165 | 0.012 | 0.0105 | 0.0014 | 0.9986 | 0.24 | 4 | 4 | 472 | 2922 |

## 3. 分布外 (OOD) 與極端邊界壓力測試切片 (選配唯讀檢視)

| Stress_Slice | N | Pos_Rate_% | PR_AUC | PR_Lift_vs_Prior | ROC_AUC | Brier | Recall_at_Tau | Delta_PR_vs_All |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All Test Set (Reference) | 3402 | 13.99 | 0.2713 | 1.94 | 0.7169 | 0.1122 | 0.542 | 0.0 |
| Unseen Neighbourhoods (OOD Geo) | 8 | 0.0 | N/A | N/A | N/A | N/A | N/A | N/A |
| Long-Term Rule (>=30 nights) | 2917 | 12.99 | 0.2172 | 1.67 | 0.6804 | 0.1091 | 0.4749 | -0.0541 |
| Commercial Hosts (>=10 listings) | 473 | 27.27 | 0.3403 | 1.25 | 0.6101 | 0.1956 | 0.9225 | 0.069 |
| High Price Tail (>Train P90=$300) | 325 | 12.31 | 0.3198 | 2.6 | 0.7286 | 0.0998 | 0.35 | 0.0485 |

## 4. 產出檔案與視覺化圖表

- `outputs/05_01_test_evaluation_metrics.json` — 最終盲測結構化指標與壓力切片數據
- `outputs/figures/05_01_fig1_test_roc_pr_confusion.png` — 測試集 PR 曲線、ROC 曲線與鎖定門檻混淆矩陣
- `outputs/figures/05_01_fig2_test_calibration_generalization.png` — 測試集唯讀可靠性曲線與泛化穩定性對照圖
