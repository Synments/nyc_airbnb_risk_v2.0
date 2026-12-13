# 階段 5 (05-03) 模型可解釋性審查自動報告

> 本報告由 `src/explainability.py` 於獨立測試集 (`n = 3,402`) 唯讀計算產出。所有歸因指標衡量模型內部之預測關聯與敏感度，不等同於真實世界因果關係 (`Attribution != Causality`)。

## 1. TreeSHAP 數學效率性公理與殘留外洩複查摘要

- 機率空間基準期望值 (`Base Value`)：`0.13333`
- Shapley 效率性公理最大誤差 (`max |Base + sum(SHAP) - Prob|`)：**`0.000643`** (`PASS`)
- 單一最大貢獻特徵：`calculated_host_listings_count` (`15.71%`，未出現 `> 50%` 壓倒性異常捷徑或殘留外洩)
- 階段 3 (`03-04`) 12 項領域衍生特徵之總 SHAP 貢獻佔比：**`34.24%`**

## 2. 全域置換特徵重要性 (Permutation Importance, 13 項原始輸入，主指標 `PR-AUC`)

| Raw_Feature | PR_AUC_Drop_Mean | PR_AUC_Drop_SD |
| --- | --- | --- |
| neighbourhood | 0.0252 | 0.00506 |
| license | 0.02388 | 0.00215 |
| availability_365 | 0.02341 | 0.00508 |
| longitude | 0.02033 | 0.00479 |
| price | 0.01761 | 0.0119 |
| calculated_host_listings_count | 0.01632 | 0.0075 |
| room_type | 0.01149 | 0.00185 |
| latitude | 0.01065 | 0.00352 |
| neighbourhood_group | 0.00848 | 0.00184 |
| minimum_nights | 0.00772 | 0.00067 |
| bedrooms | 0.0043 | 0.00219 |
| beds | -0.00329 | 0.0024 |
| baths | -0.00433 | 0.00151 |

## 3. 全域 TreeSHAP 貢獻排序與內建樹增益對照 (Top 20)

| Feature | Source | Mean_Abs_SHAP | SHAP_Share_% | Native_Gain_Share_% | Corr_Feat_SHAP | Effect_Direction |
| --- | --- | --- | --- | --- | --- | --- |
| calculated_host_listings_count | Base/Encoded | 0.02446 | 15.71 | 9.69 | 0.535 | Higher -> Higher Risk (+) |
| availability_365 | Base/Encoded | 0.01909 | 12.26 | 8.43 | 0.38 | Higher -> Higher Risk (+) |
| neighbourhood | Base/Encoded | 0.018 | 11.56 | 5.67 | 0.852 | Higher -> Higher Risk (+) |
| price_to_group_median_ratio | Engineered | 0.00872 | 5.6 | 3.23 | -0.195 | Higher -> Lower Risk (-) |
| price | Base/Encoded | 0.00846 | 5.43 | 2.77 | -0.218 | Higher -> Lower Risk (-) |
| price_per_bedroom | Engineered | 0.00759 | 4.87 | 3.4 | -0.397 | Higher -> Lower Risk (-) |
| price_per_bed | Engineered | 0.0073 | 4.69 | 4.24 | -0.385 | Higher -> Lower Risk (-) |
| availability_ratio | Engineered | 0.00708 | 4.55 | 3.88 | 0.279 | Higher -> Higher Risk (+) |
| license_Exempt | Base/Encoded | 0.00586 | 3.77 | 2.66 | 0.961 | Higher -> Higher Risk (+) |
| longitude | Base/Encoded | 0.00575 | 3.69 | 3.62 | -0.151 | Higher -> Lower Risk (-) |
| dist_to_midtown_km | Engineered | 0.00543 | 3.49 | 3.36 | -0.669 | Higher -> Lower Risk (-) |
| is_commercial_host | Engineered | 0.00474 | 3.04 | 14.83 | 0.97 | Higher -> Higher Risk (+) |
| neighbourhood_group_Brooklyn | Base/Encoded | 0.00421 | 2.7 | 2.16 | -0.961 | Higher -> Lower Risk (-) |
| latitude | Base/Encoded | 0.00419 | 2.69 | 2.93 | 0.398 | Higher -> Higher Risk (+) |
| is_multi_host | Engineered | 0.00402 | 2.58 | 7.79 | 0.945 | Higher -> Higher Risk (+) |
| price_diff_from_group_median | Engineered | 0.0035 | 2.25 | 3.75 | -0.171 | Higher -> Lower Risk (-) |
| room_type_Entire home/apt | Base/Encoded | 0.00346 | 2.22 | 2.88 | -0.813 | Higher -> Lower Risk (-) |
| baths_per_bedroom | Engineered | 0.00319 | 2.05 | 1.99 | -0.866 | Higher -> Lower Risk (-) |
| license_Registered | Base/Encoded | 0.00315 | 2.02 | 2.35 | -0.973 | Higher -> Lower Risk (-) |
| neighbourhood_group_Manhattan | Base/Encoded | 0.00187 | 1.2 | 2.64 | 0.923 | Higher -> Higher Risk (+) |

## 4. 關鍵連續特徵部分相依效應摘要 (1D PDP)

| Feature | Grid_Min | Pred_at_Min | Grid_Max | Pred_at_Max | Pred_Span | Direction |
| --- | --- | --- | --- | --- | --- | --- |
| calculated_host_listings_count | 1.0 | 0.1047 | 100.0 | 0.2107 | 0.1061 | Increasing |
| availability_365 | 0.0 | 0.1623 | 365.0 | 0.1843 | 0.0877 | Increasing |
| price | 40.0 | 0.2531 | 600.0 | 0.1004 | 0.1528 | Decreasing |
| minimum_nights | 1.0 | 0.1461 | 90.0 | 0.1408 | 0.0186 | Decreasing |

## 5. 代表性單筆個案局部 TreeSHAP 歸因摘要

| Case | True_y | Pred_Prob | Top_Risk_Pushers (+) | Top_Risk_Reducers (-) |
| --- | --- | --- | --- | --- |
| Case A | 1 | 0.5369 | calculated_host_listings_count(+0.096), license_Exempt(+0.076), neighbourhood(+0.072) | price(-0.010), price_to_group_median_ratio(-0.008), price_per_bed(-0.005) |
| Case B | 0 | 0.0207 | room_type_Private room(+0.000), beds_per_bedroom(+0.000), neighbourhood_is_rare(+0.000) | availability_365(-0.017), license_Registered(-0.015), calculated_host_listings_count(-0.013) |
| Case C | 0 | 0.5482 | calculated_host_listings_count(+0.099), neighbourhood(+0.057), availability_365(+0.051) | price_to_group_median_ratio(-0.005), license_Exempt(-0.003), beds_per_bedroom(-0.003) |
| Case D | 1 | 0.0362 | license_Registered(+0.001), room_type_Private room(+0.000), latitude(+0.000) | availability_365(-0.021), calculated_host_listings_count(-0.016), neighbourhood(-0.013) |

## 6. 產出發表級視覺化圖表

1. `outputs/figures/05_03_fig1_global_importance_and_shap_beeswarm.png` — 置換重要性與 Top-15 TreeSHAP Beeswarm 摘要圖
2. `outputs/figures/05_03_fig2_partial_dependence_plots.png` — 4 項核心領域特徵之 1D 部分相依圖 (PDP)
3. `outputs/figures/05_03_fig3_local_shap_cases.png` — 4 類代表個案 (TP / TN / FP_01 / FN_01) 之局部 TreeSHAP 推拉瀑布圖
