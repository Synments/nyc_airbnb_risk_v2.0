# 階段 4 (04-02) 候選演算法訓練與系統性比較自動報告

> 本報告由 `src/model_comparison.py` 於與 `04-01` 完全相同之 5 折 `StratifiedGroupKFold` (`n = 13,604`, `seed = 42`) 上產出，全體 8 個候選模型皆採預設／輕量標準超參數與對應前處理管線，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。

## 1. 五大演算法家族 5 折 CV 綜合排行榜 (依主指標 `PR-AUC` 排序)

- 階段 4 (`04-01`) 鎖定效能底線 (線性基準最高)：`PR-AUC = 0.2707`

| Rank | Model | Family | PR_AUC_Mean | PR_AUC_SD | PR_AUC_CI95 | Brier_Mean | ROC_AUC_Mean | Fit_Sec_Mean | Infer_Ms_Mean | Artifact_KB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | LogisticRegression | Linear & GLM | 0.27 | 0.0431 | [0.2165, 0.3236] | 0.1134 | 0.6848 | 0.45 | 86.0 | 9.5 |
| 2 | HistGradientBoosting | Boosting Trees | 0.2684 | 0.0267 | [0.2352, 0.3015] | 0.1139 | 0.6941 | 0.88 | 83.3 | 97.3 |
| 3 | XGBoost | Boosting Trees | 0.2681 | 0.0105 | [0.2550, 0.2811] | 0.1149 | 0.6864 | 1.0 | 79.9 | 228.6 |
| 4 | RandomForest | Bagging Trees | 0.2653 | 0.0252 | [0.2340, 0.2965] | 0.1159 | 0.6771 | 3.05 | 175.8 | 8886.0 |
| 5 | LightGBM | Boosting Trees | 0.2639 | 0.0138 | [0.2468, 0.2811] | 0.1156 | 0.6843 | 0.74 | 96.3 | 296.4 |
| 6 | MLP (64,32) | Tabular DNN | 0.2527 | 0.0224 | [0.2248, 0.2805] | 0.1157 | 0.6682 | 1.55 | 77.6 | 116.1 |
| 7 | ExtraTrees | Bagging Trees | 0.2344 | 0.0182 | [0.2118, 0.2570] | 0.122 | 0.6506 | 2.16 | 195.3 | 21688.2 |
| 8 | KNN (k=15) | Instance & Kernel | 0.2276 | 0.024 | [0.1977, 0.2574] | 0.1215 | 0.6313 | 0.28 | 248.9 | 893.3 |

## 2. 配對統計顯著性檢定 (第 1 名 vs. 其餘候選模型，5 折配對 `PR-AUC`)

| Comparison | Delta_PR_AUC | Paired_t_Stat | Paired_t_p | Wilcoxon_p | Sig_t_0.05 |
| --- | --- | --- | --- | --- | --- |
| LogisticRegression vs. HistGradientBoosting | 0.0017 | 0.153 | 0.8861 | 0.8125 | NO (Close) |
| LogisticRegression vs. XGBoost | 0.002 | 0.124 | 0.9077 | 0.625 | NO (Close) |
| LogisticRegression vs. RandomForest | 0.0048 | 0.381 | 0.7224 | 1.0 | NO (Close) |
| LogisticRegression vs. LightGBM | 0.0061 | 0.349 | 0.7449 | 0.625 | NO (Close) |
| LogisticRegression vs. MLP (64,32) | 0.0174 | 1.028 | 0.362 | 0.3125 | NO (Close) |
| LogisticRegression vs. ExtraTrees | 0.0356 | 1.595 | 0.1859 | 0.3125 | NO (Close) |
| LogisticRegression vs. KNN (k=15) | 0.0425 | 1.909 | 0.1289 | 0.0625 | NO (Close) |

*(註：5 折交叉驗證下，雙尾 Wilcoxon 符號秩檢定之理論最小可能 p 值為 `0.0625`，故建議同時參考 Paired t-test p 值與跨折效應量 `Delta_PR_AUC`。)*

## 3. 產出檔案與視覺化圖表

- `outputs/04_02_model_comparison_metrics.json` — 候選模型跨折指標與成本紀錄
- `outputs/figures/04_02_fig1_model_leaderboard_pr_auc.png` — 五大演算法家族 `PR-AUC` 與 `Brier Score` 排行榜
- `outputs/figures/04_02_fig2_efficiency_tradeoff.png` — 效能 vs. 訓練耗時與 Streamlit 產物大小權衡圖
