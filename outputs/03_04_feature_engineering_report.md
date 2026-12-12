# 階段 3 (03-04) 特徵建構、選取與降維效度評估報告

> 本報告由 `src/feature_engineering.py` 嚴格限定於訓練／驗證集 (`n = 13,604`) 透過 5 折 `StratifiedGroupKFold` 自動產出，所有群組統計量、選取器與 PCA 矩陣皆僅於各訓練折內獨立擬合，全程零觸碰獨立封存測試集。

## 1. 12 項領域衍生特徵清單 (依據 03-02 五大假說)

| 假說類別 | 衍生特徵名稱 | 計算公式與防外洩機制 |
| --- | --- | --- |
| H2 法規與營運 | `is_long_term_30d` | `minimum_nights >= 30` (捕捉紐約短租法規雙峰) |
| H2 法規與營運 | `is_multi_host` | `calculated_host_listings_count >= 2` |
| H2 法規與營運 | `is_commercial_host` | `calculated_host_listings_count >= 10` |
| H2 法規與營運 | `availability_ratio` | `availability_365 / 365.0` |
| H2 法規與營運 | `is_year_round_avail` | `availability_365 >= 300` |
| H3 群組定價 | `price_to_group_median_ratio` | `price / median_train(neighbourhood_group, room_type)` (僅訓練折擬合) |
| H3 群組定價 | `price_diff_from_group_median` | `price - median_train(neighbourhood_group, room_type)` (僅訓練折擬合) |
| H4 規格商數 | `price_per_bed` | `price / (beds + 1)` |
| H4 規格商數 | `price_per_bedroom` | `price / (bedrooms + 1)` |
| H4 規格商數 | `beds_per_bedroom` | `beds / (bedrooms + 1)` |
| H4 規格商數 | `baths_per_bedroom` | `baths / (bedrooms + 1)` (缺失暫補訓練折中位數) |
| H5 空間距離 | `dist_to_midtown_km` | 至曼哈頓中城核心 (`40.7580, -73.9855`) 之 Haversine 球面距離 (km) |

- **時間衍生特徵適用性說明**：本資料為 2024 年單一橫斷面快照且 `last_review` 屬事後外洩黑名單，故週期性三角編碼、滯後與滾動視窗統計特徵不適用。

## 2. 5 折 StratifiedGroupKFold 效度對照表 (主要指標：PR-AUC)

| Experiment | Mean_Dims | CV_PR_AUC_Mean | CV_PR_AUC_Std | CV_ROC_AUC_Mean | CV_ROC_AUC_Std |
| --- | --- | --- | --- | --- | --- |
| LR_1_Base (03-03) | 25.0 | 0.2701 | 0.044 | 0.681 | 0.0125 |
| LR_2_Base+FE (Full) | 37.0 | 0.2689 | 0.0392 | 0.6858 | 0.0097 |
| LR_3_FE+L1_Select | 19.0 | 0.2686 | 0.0391 | 0.6847 | 0.01 |
| LR_4_FE+PCA(90%) | 28.0 | 0.2649 | 0.0324 | 0.6833 | 0.0092 |
| RF_1_Base (03-03) | 25.0 | 0.2525 | 0.0136 | 0.6843 | 0.0111 |
| RF_2_Base+FE (Full) | 37.0 | 0.27 | 0.0228 | 0.6904 | 0.0129 |
| RF_3_FE+RF_Select | 19.0 | 0.2652 | 0.0217 | 0.6858 | 0.0129 |

## 3. 過濾法診斷：衍生後連續數值特徵共線性 (|Spearman rho| > 0.85)

- 零變異特徵數：`0` 個
- 達 `90%` 累積解釋變異所需 PCA 主成分數：`8` 個 (原連續數值特徵共 `17` 項)

| Feature_1 | Feature_2 | Spearman_rho | Note |
| --- | --- | --- | --- |
| price | price_per_bedroom | 0.8555 | 高度單調共線 (線性模型建議正則化或選取；樹模型可自然分裂) |
| availability_365 | availability_ratio | 1.0 | 高度單調共線 (線性模型建議正則化或選取；樹模型可自然分裂) |
| price_to_group_median_ratio | price_diff_from_group_median | 0.978 | 高度單調共線 (線性模型建議正則化或選取；樹模型可自然分裂) |
| price_per_bed | price_per_bedroom | 0.8701 | 高度單調共線 (線性模型建議正則化或選取；樹模型可自然分裂) |

## 4. 5 折平均嵌入式樹模型特徵重要性前 20 名

| Feature | Source | RF_Importance_Mean | RF_Importance_Std |
| --- | --- | --- | --- |
| calculated_host_listings_count | Base | 0.0819 | 0.00291 |
| neighbourhood | Base | 0.07749 | 0.00555 |
| dist_to_midtown_km | Engineered | 0.0681 | 0.00174 |
| latitude | Base | 0.0678 | 0.0022 |
| longitude | Base | 0.06179 | 0.00261 |
| price_per_bed | Engineered | 0.06025 | 0.00443 |
| price_to_group_median_ratio | Engineered | 0.05835 | 0.00204 |
| availability_365 | Base | 0.05643 | 0.00203 |
| availability_ratio | Engineered | 0.05637 | 0.00131 |
| price | Base | 0.05498 | 0.00222 |
| price_per_bedroom | Engineered | 0.0547 | 0.00291 |
| price_diff_from_group_median | Engineered | 0.04945 | 0.00197 |
| is_multi_host | Engineered | 0.03562 | 0.00248 |
| neighbourhood_freq | Base | 0.03455 | 0.00133 |
| is_commercial_host | Engineered | 0.0272 | 0.00384 |
| minimum_nights | Base | 0.01666 | 0.0032 |
| baths_per_bedroom | Engineered | 0.01519 | 0.0009 |
| beds_per_bedroom | Engineered | 0.01369 | 0.00071 |
| license_Exempt | Base | 0.01345 | 0.00265 |
| neighbourhood_group_Brooklyn | Base | 0.01198 | 0.00131 |

## 5. 產出視覺化圖表

1. `outputs/figures/03_04_fig1_fe_selection_pca_efficacy.png` — 特徵建構、選取與 PCA 效度對照及解釋變異曲線
2. `outputs/figures/03_04_fig2_top_feature_importance.png` — 前 15 大特徵重要性 (區分原始 vs. 衍生特徵)
