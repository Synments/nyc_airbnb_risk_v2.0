# 階段 5 (05-02) 誤差分析與次群體表現檢視自動報告

> 本報告由 `src/error_and_subgroup_analysis.py` 於獨立測試集 (`n = 3,402`) 固定門檻 `tau = 0.165` 之唯讀推論結果上自動產出，嚴守零反向調校原則。

## 1. 敏感屬性演算法公平性量化摘要 (僅統計 N >= 30 且 Pos_N >= 5 之穩定群組)

| Sensitive_Dimension | Evaluated_Groups | Dem_Parity_Diff_% | Equal_Opp_TPR_Diff_% | FPR_Diff_% | Equalized_Odds_Diff_% |
| --- | --- | --- | --- | --- | --- |
| Borough (neighbourhood_group) | Manhattan, Brooklyn, Queens, Bronx | 32.52 | 44.2 | 27.47 | 44.2 |
| Price Tier (Train Quartiles) | Budget (<=$82), Mid-Low ($82-$125), Mid-High ($125-$195), Premium (>$195) | 30.8 | 13.29 | 32.7 | 32.7 |

- 行政區排除之極小樣本群組：`['Staten Island']`

## 2. 次群體切片明細表

### 2.1 行政區切片 (`neighbourhood_group`)

| Subgroup | N | Pos_N | Pos_Rate_% | PR_AUC | ROC_AUC | Brier | Alert_Rate_% | TPR_Recall_% | FPR_% | Precision_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Manhattan | 1236 | 245 | 19.82 | 0.3725 | 0.7276 | 0.1441 | 44.82 | 71.84 | 38.14 | 31.77 |
| Brooklyn | 1285 | 123 | 9.57 | 0.218 | 0.7123 | 0.0822 | 12.3 | 27.64 | 10.67 | 21.52 |
| Queens | 674 | 84 | 12.46 | 0.1592 | 0.6358 | 0.114 | 30.12 | 45.24 | 27.97 | 18.72 |
| Bronx | 154 | 21 | 13.64 | 0.2284 | 0.5815 | 0.1165 | 35.71 | 42.86 | 34.59 | 16.36 |
| Staten Island | 53 | 3 | 5.66 | 0.0866 | 0.56 | 0.0597 | 22.64 | 33.33 | 22.0 | 8.33 |

### 2.2 定價區間切片 (`Price Tier`，嚴格採用訓練集四分位數切點)

| Subgroup | N | Pos_N | Pos_Rate_% | PR_AUC | ROC_AUC | Brier | Alert_Rate_% | TPR_Recall_% | FPR_% | Precision_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Budget (<=$82) | 848 | 143 | 16.86 | 0.2001 | 0.5965 | 0.1439 | 48.94 | 58.74 | 46.95 | 20.24 |
| Mid-Low ($82-$125) | 849 | 104 | 12.25 | 0.303 | 0.7245 | 0.0986 | 23.79 | 55.77 | 19.33 | 28.71 |
| Mid-High ($125-$195) | 823 | 119 | 14.46 | 0.3451 | 0.7534 | 0.1112 | 24.91 | 55.46 | 19.74 | 32.2 |
| Premium (>$195) | 882 | 110 | 12.47 | 0.4321 | 0.759 | 0.0957 | 18.14 | 45.45 | 14.25 | 31.25 |

### 2.3 房型切片 (`room_type`)

| Subgroup | N | Pos_N | Pos_Rate_% | PR_AUC | ROC_AUC | Brier | Alert_Rate_% | TPR_Recall_% | FPR_% | Precision_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Entire home/apt | 1960 | 249 | 12.7 | 0.2673 | 0.7135 | 0.1032 | 24.74 | 51.0 | 20.92 | 26.19 |
| Private room | 1392 | 220 | 15.8 | 0.2845 | 0.7132 | 0.1248 | 34.12 | 57.27 | 29.78 | 26.53 |
| Shared room | 50 | 7 | 14.0 | 0.432 | 0.6811 | 0.1119 | 44.0 | 71.43 | 39.53 | 22.73 |

### 2.4 執照狀態切片 (`license`)

| Subgroup | N | Pos_N | Pos_Rate_% | PR_AUC | ROC_AUC | Brier | Alert_Rate_% | TPR_Recall_% | FPR_% | Precision_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Exempt | 309 | 104 | 33.66 | 0.5501 | 0.7193 | 0.2092 | 67.64 | 83.65 | 59.51 | 41.63 |
| No License | 2894 | 367 | 12.68 | 0.2021 | 0.6722 | 0.1079 | 26.57 | 46.05 | 23.74 | 21.98 |
| Registered | 199 | 5 | 2.51 | 0.3891 | 0.8691 | 0.0233 | 2.01 | 40.0 | 1.03 | 50.0 |

## 3. 混淆矩陣四象限特徵輪廓與結構性錯誤歸因

| Quadrant | N | Mean_Prob | Median_Price | Med_Host_Cnt | Comm_Host_% | Exempt_Lic_% | Med_Avail_365 | Near_4.5_Band_% | Low_Rev_<=5_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TP (Correct High) | 258 | 0.2688 | 119.0 | 9.0 | 46.1 | 33.7 | 270.0 | 20.9 | 29.8 |
| FP (False Alarm) | 724 | 0.2471 | 90.5 | 7.0 | 41.0 | 16.9 | 323.0 | 13.0 | 21.1 |
| FN (Missed High) | 218 | 0.1116 | 128.5 | 1.0 | 4.6 | 7.8 | 179.0 | 32.6 | 20.2 |
| TN (Correct Low) | 2202 | 0.0902 | 140.0 | 1.0 | 2.1 | 3.8 | 178.5 | 6.8 | 11.3 |

- 漏報樣本 (`FN`, `n=218`) 中落於門檻邊界 `[4.4, 4.5)` 佔比：**`32.57%`**；低評論數 (`<= 5` 則) 佔比：**`20.18%`**
- 誤報樣本 (`FP`, `n=724`) 中落於門檻邊界 `[4.5, 4.6)` 佔比：**`12.98%`**；具商業代管 (`>=10` 間) 或執照豁免 (`Exempt`) 屬性佔比：**`50.69%`**

### 3.1 高信心偽陽性個案抽檢 (Top-10 Highest-Risk FP，去識別化)

| Case_ID | pred_prob | orig_rating | orig_reviews | Borough | room_type | license | price | minimum_nights | Host_Listings | Avail_365 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP_01 | 0.5482 | 4.6 | 5 | Manhattan | Private room | No License | 80 | 30 | 25 | 365 |
| FP_02 | 0.5396 | 4.75 | 4 | Queens | Private room | No License | 34 | 30 | 93 | 364 |
| FP_03 | 0.5369 | 4.67 | 3 | Manhattan | Private room | Exempt | 136 | 1 | 28 | 270 |
| FP_04 | 0.5354 | 5.0 | 6 | Manhattan | Entire home/apt | No License | 52 | 30 | 37 | 358 |
| FP_05 | 0.4981 | 4.71 | 7 | Manhattan | Entire home/apt | No License | 69 | 30 | 30 | 362 |
| FP_06 | 0.4904 | 4.89 | 9 | Queens | Private room | No License | 24 | 30 | 93 | 344 |
| FP_07 | 0.4889 | 4.81 | 16 | Manhattan | Private room | No License | 75 | 30 | 25 | 309 |
| FP_08 | 0.4874 | 4.83 | 6 | Manhattan | Entire home/apt | No License | 79 | 60 | 30 | 249 |
| FP_09 | 0.485 | 4.9 | 10 | Queens | Private room | No License | 26 | 30 | 93 | 318 |
| FP_10 | 0.4837 | 4.71 | 7 | Queens | Private room | No License | 32 | 30 | 93 | 310 |

### 3.2 高信心偽陰性個案抽檢 (Top-10 Lowest-Risk FN，去識別化)

| Case_ID | pred_prob | orig_rating | orig_reviews | Borough | room_type | license | price | minimum_nights | Host_Listings | Avail_365 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FN_01 | 0.0362 | 4.48 | 24 | Brooklyn | Entire home/apt | No License | 150 | 30 | 1 | 64 |
| FN_02 | 0.0405 | 4.32 | 163 | Brooklyn | Private room | No License | 112 | 30 | 1 | 179 |
| FN_03 | 0.042 | 4.45 | 29 | Brooklyn | Entire home/apt | No License | 280 | 30 | 1 | 233 |
| FN_04 | 0.0443 | 4.17 | 6 | Brooklyn | Entire home/apt | No License | 450 | 31 | 1 | 340 |
| FN_05 | 0.0481 | 4.33 | 12 | Brooklyn | Entire home/apt | No License | 110 | 50 | 2 | 30 |
| FN_06 | 0.0498 | 4.23 | 57 | Brooklyn | Private room | No License | 148 | 30 | 1 | 339 |
| FN_07 | 0.0505 | 3.33 | 3 | Brooklyn | Entire home/apt | No License | 293 | 30 | 1 | 88 |
| FN_08 | 0.051 | 4.48 | 23 | Manhattan | Entire home/apt | No License | 1275 | 30 | 1 | 269 |
| FN_09 | 0.0519 | 4.43 | 28 | Brooklyn | Entire home/apt | No License | 143 | 30 | 2 | 173 |
| FN_10 | 0.0544 | 4.14 | 14 | Brooklyn | Entire home/apt | No License | 300 | 30 | 1 | 363 |

## 4. 冷啟動選擇偏誤審計 (建模訓練母體 vs. 無評分冷啟動池)

| Metric_Dimension | Modeling_Train_Pool | Cold_Start_Pool | Shift_Observation |
| --- | --- | --- | --- |
| Sample Size (N) | 13,604 | 3,752 | 冷啟動母體佔全資料 18.07% |
| Median Price (USD) | $125.0 | $129.0 | 差值 +4.0 USD |
| Commercial Host (>=10 listings) % | 13.39% | 33.66% | 商業多房源於冷啟動池佔比差異 |
| License = Exempt % | 10.63% | 10.13% | 執照豁免房源結構偏移 |
| Long-Term (>=30 nights) % | 83.92% | 88.91% | 長租法規型態佔比變化 |
| Mean Predicted Risk Prob | 0.1400 | 0.1814 | 差值 +0.0414 |
| Flagged High-Risk Rate (tau=0.165) | 28.23% | 45.74% | 冷啟動預警率差值 +17.51% |

## 5. 產出視覺化圖表

- `outputs/figures/05_02_fig1_subgroup_fairness_audit.png` — 行政區與定價區間之公平性切片對照圖
- `outputs/figures/05_02_fig2_error_decomposition_audit.png` — 誤差四象限特徵輪廓與門檻邊界雜訊歸因圖
