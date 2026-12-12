# 階段 2 (02-02) 切分前結構與品質健檢自動報告

> 本報告由 `src/pre_split_audit.py` 唯讀掃描自動產出，嚴格遵守切分前防資料外洩鐵律 (零數值統計分佈、零 X--y 關聯探索)。

## 1. 核心結構與切分策略偵察摘要

| 審計維度 | 實測結果 |
| --- | --- |
| 總樣本數 x 欄位數 | `20,758` 筆 x `22` 欄 |
| 常數欄位 (nunique <= 1) | `0` 個 ([]) |
| 完全重複資料列 | `0` 筆 |
| 主鍵 (`id`) 重複筆數 / 真矛盾衝突 | `0` 筆 / `0` 筆 |
| 相同白名單靜態特徵但不同標籤群組 (不可約雜訊) | `6` 組 (不可刪除) |
| `last_review` 年度覆蓋範圍 / 無效日期數 | `2011 - 2024` / `0` 筆 |
| 獨立房東數 (`host_id`) / 多房源房東數 | `12,449` 位 / `2,824` 位 |
| 隸屬多房源房東之房源筆數 (佔比) | `11,133` 筆 (`53.63%`) |
| 有評分建模母體 / 無評分冷啟動母體 | `17,006` 筆 (`81.93%`) / `3,752` 筆 (`18.07%`) |
| 建模母體正類 (`rating < 4.5`) 筆數 (佔比) | `2,380` 筆 (**`14.0%`**) |
| 建模母體負類 (`rating >= 4.5`) 筆數 (佔比) | `14,626` 筆 (**`86.0%`**) |

## 2. 逐欄品質組成與缺失／硬邊界總表

| Column | Dtype | Nunique | Explicit_NaN | Hidden_Missing | Hard_Bound_Err | Valid_% | Explicit_NaN_% | Hidden_Missing_% | Hard_Bound_Err_% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| id | int64 | 20758 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| name | str | 9836 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| host_id | int64 | 12449 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| host_name | str | 5815 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| neighbourhood_group | str | 5 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| neighbourhood | str | 221 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| latitude | float64 | 15382 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| longitude | float64 | 14477 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| room_type | str | 4 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| price | float64 | 785 | 0 | 0 | 2 | 99.99 | 0.0 | 0.0 | 0.01 |
| minimum_nights | int64 | 69 | 0 | 0 | 17 | 99.92 | 0.0 | 0.0 | 0.08 |
| number_of_reviews | int64 | 470 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| last_review | str | 1878 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| reviews_per_month | float64 | 783 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| calculated_host_listings_count | int64 | 68 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| availability_365 | int64 | 366 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| number_of_reviews_ltm | int64 | 153 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| license | str | 879 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| rating | str | 162 | 0 | 3752 | 0 | 81.93 | 0.0 | 18.07 | 0.0 |
| bedrooms | str | 12 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| beds | int64 | 17 | 0 | 0 | 0 | 100.0 | 0.0 | 0.0 | 0.0 |
| baths | str | 17 | 0 | 13 | 0 | 99.94 | 0.0 | 0.06 | 0.0 |

## 3. 硬邊界異常細項計數 (Hard Domain Bounds)

| Hard_Bound_Rule | Violation_Count |
| --- | --- |
| price <= 0 | 0 |
| price > 10000 (領域極端高價旗標) | 2 |
| minimum_nights < 1 | 0 |
| minimum_nights > 365 | 17 |
| availability_365 越界 (<0 或 >365) | 0 |
| latitude 越界 (<40.45 或 >40.95) | 0 |
| longitude 越界 (<-74.30 或 >-73.65) | 0 |
| rating 有效數值越界 (<0 或 >5) | 0 |

## 4. 字串前後空白格式掃描

| Column | Leading_Trailing_WS_Count |
| --- | --- |
| rating | 17165 |

## 5. 特殊混合編碼欄位唯一值盤點

### 5.1 `rating` 非數值標記清單

| Non_Numeric_Rating_Token | Count |
| --- | --- |
| No rating | 3593 |
| New  | 159 |

### 5.2 `bedrooms` 唯一值清單

| bedrooms_value | Count |
| --- | --- |
| 1 | 13439 |
| 2 | 3602 |
| Studio | 1815 |
| 3 | 1394 |
| 4 | 345 |
| 5 | 112 |
| 6 | 29 |
| 7 | 9 |
| 9 | 6 |
| 8 | 5 |
| 15 | 1 |
| 14 | 1 |

### 5.3 `baths` 唯一值清單

| baths_value | Count |
| --- | --- |
| 1 | 17015 |
| 2 | 2082 |
| 1.5 | 1001 |
| 2.5 | 240 |
| 3 | 171 |
| 0 | 82 |
| 4 | 69 |
| 3.5 | 50 |
| 4.5 | 18 |
| Not specified | 13 |
| 5 | 6 |
| 6 | 4 |
| 5.5 | 2 |
| 6.5 | 2 |
| 11.5 | 1 |
| 7 | 1 |
| 15.5 | 1 |

### 5.4 `license` 狀態歸類概況

| license_category | Count | Ratio_% |
| --- | --- | --- |
| No License | 17569 | 84.64 |
| Exempt | 2135 | 10.29 |
| Registered_License_Code | 1054 | 5.08 |

## 6. 產出之 5+1 合規品管圖表清單

1. `outputs/figures/02_02_fig1_column_quality.png` — 欄位品質組成堆疊長條圖
2. `outputs/figures/02_02_fig2_missingness_matrix.png` — 遺漏位置矩陣條碼圖
3. `outputs/figures/02_02_fig3_categorical_cardinality.png` — 類別欄位基數對照圖
4. `outputs/figures/02_02_fig4_temporal_coverage.png` — 時間軸紀錄筆數覆蓋圖
5. `outputs/figures/02_02_fig5_host_multiplicity.png` — 實體群組重疊結構圖
6. `outputs/figures/02_02_fig6_target_balance.png` — 目標類別佔比長條圖
