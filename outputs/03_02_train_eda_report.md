# 階段 3 (03-02) 訓練集深度探索性資料分析自動報告

> 本報告由 `src/train_deep_eda.py` 嚴格限定於 `data/processed/train_val.parquet` (`n = 13,604`) 執行產出，未觸碰任何獨立測試集資料。

## 1. 訓練集母體與缺失機制診斷摘要

| 項目 | 訓練集實測數值 |
| --- | --- |
| 訓練集樣本數 | `13,604` 筆 |
| 訓練集正類 (`is_high_risk = 1`) 筆數 (佔比) | `1,904` 筆 (`14.00%`) |
| 訓練集 `baths` 缺失筆數 (佔比) | `7` 筆 (`0.051%`) |
| `baths` 缺失組 vs. 非缺失組高風險率 | `14.29%` vs. `14.00%` |
| `baths` 缺失樣本房型分佈 | `{'Private room': 7}` |

## 2. 連續數值特徵單變量診斷 (五數摘要、偏態、峰度與 1.5xIQR 離群統計)

| Feature | Missing | Mean | Std | Min | Q1 | Median | Q3 | Max | IQR | Skew | Kurt | IQR_Outliers | Outlier_% | Suggested_Transform | Impute_Ref |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| latitude | 0 | 40.725 | 0.061 | 40.5 | 40.683 | 40.72 | 40.763 | 40.911 | 0.08 | 0.22 | -0.02 | 105 | 0.77 | StandardScaler | Mean (40.73) |
| longitude | 0 | -73.938 | 0.062 | -74.25 | -73.98 | -73.949 | -73.916 | -73.714 | 0.064 | 0.88 | 2.22 | 1095 | 8.05 | RobustScaler / Tree-native | Median (-73.95) |
| price | 0 | 189.424 | 1241.98 | 10.0 | 82.0 | 125.0 | 195.0 | 100000.0 | 113.0 | 76.54 | 6133.77 | 907 | 6.67 | log1p / Power + Robust/Std | Median (125.00) |
| minimum_nights | 0 | 27.916 | 29.706 | 1.0 | 30.0 | 30.0 | 30.0 | 1000.0 | 0.0 | 16.51 | 416.77 | 2637 | 19.38 | log1p / Power + Robust/Std | Median (30.00) |
| calculated_host_listings_count | 0 | 10.209 | 32.129 | 1.0 | 1.0 | 2.0 | 4.0 | 589.0 | 3.0 | 5.88 | 41.7 | 1977 | 14.53 | log1p / Power + Robust/Std | Median (2.00) |
| availability_365 | 0 | 203.894 | 134.038 | 0.0 | 87.0 | 202.0 | 351.0 | 365.0 | 264.0 | -0.17 | -1.45 | 0 | 0.0 | StandardScaler | Mean (203.89) |
| bedrooms | 0 | 1.301 | 0.869 | 0.0 | 1.0 | 1.0 | 2.0 | 14.0 | 1.0 | 2.02 | 9.79 | 301 | 2.21 | log1p / Power + Robust/Std | Median (1.00) |
| beds | 0 | 1.746 | 1.243 | 1.0 | 1.0 | 1.0 | 2.0 | 42.0 | 1.0 | 4.84 | 90.48 | 1050 | 7.72 | log1p / Power + Robust/Std | Median (1.00) |
| baths | 7 | 1.171 | 0.486 | 0.0 | 1.0 | 1.0 | 1.0 | 15.5 | 0.0 | 5.62 | 85.3 | 2331 | 17.14 | log1p / Power + Robust/Std | Median (1.00) |

## 3. 離散類別特徵基數與稀有類別 (<1%) 診斷

| Feature | Nunique_Train | Top_Category | Rare_Cats_<1% | Rare_Rows_% | Encoding_Plan |
| --- | --- | --- | --- | --- | --- |
| neighbourhood_group | 5 | Brooklyn (38.3%) | 0 | 0.0 | One-Hot (<=10) |
| neighbourhood | 214 | Bedford-Stuyvesant (7.8%) | 191 | 39.74 | Rare->Other + Freq/Target Enc (>10) |
| room_type | 4 | Entire home/apt (55.1%) | 1 | 0.64 | One-Hot (<=10) |
| license | 3 | No License (83.5%) | 0 | 0.0 | One-Hot (<=10) |
| is_studio | 2 | 0 (91.0%) | 0 | 0.0 | One-Hot (<=10) |

## 4. 多重共線性與特徵相依性檢定

### 4.1 數值特徵高相關特徵對 (|r| > 0.50 或警戒 > 0.85)

| Feature_1 | Feature_2 | Pearson_r | Spearman_rho | Collinear_Flag |
| --- | --- | --- | --- | --- |
| bedrooms | beds | 0.7 | 0.621 | Moderate |

### 4.2 數值特徵變異數膨脹因子 (VIF，警戒門檻 > 10)

| Feature | R2_with_Others | VIF | High_VIF_Flag |
| --- | --- | --- | --- |
| bedrooms | 0.538 | 2.16 | OK |
| beds | 0.5017 | 2.01 | OK |
| baths | 0.2366 | 1.31 | OK |
| calculated_host_listings_count | 0.0363 | 1.04 | OK |
| longitude | 0.0295 | 1.03 | OK |
| latitude | 0.023 | 1.02 | OK |
| availability_365 | 0.0179 | 1.02 | OK |
| price | 0.0052 | 1.01 | OK |
| minimum_nights | 0.0041 | 1.0 | OK |

### 4.3 類別特徵相依性 (卡方檢定與 Cramér's V)

| Cat_1 | Cat_2 | Cramers_V | Chi2_p_value |
| --- | --- | --- | --- |
| neighbourhood_group | is_studio | 0.2103 | 6.04e-129 |
| neighbourhood_group | license | 0.206 | 4.90e-244 |
| room_type | is_studio | 0.1956 | 1.59e-112 |
| room_type | license | 0.1762 | 3.73e-179 |
| license | is_studio | 0.1621 | 2.15e-78 |
| neighbourhood_group | room_type | 0.1078 | 6.89e-94 |

## 5. 特徵與目標變數 (X--y) 關聯挖掘

### 5.1 數值特徵依目標分組比較 (Welch t-test & Mann-Whitney U)

| Feature | Median_y0 | Median_y1 | Mean_y0 | Mean_y1 | Welch_t_p | MannWhitney_p |
| --- | --- | --- | --- | --- | --- | --- |
| latitude | 40.718 | 40.743 | 40.724 | 40.736 | 2.47e-17 | 2.18e-19 |
| longitude | -73.948 | -73.953 | -73.937 | -73.941 | 1.34e-02 | 1.03e-04 |
| price | 126.0 | 109.0 | 176.077 | 271.443 | 2.03e-01 | 5.72e-24 |
| minimum_nights | 30.0 | 30.0 | 27.782 | 28.743 | 3.94e-01 | 1.69e-08 |
| calculated_host_listings_count | 2.0 | 3.0 | 8.329 | 21.764 | 2.85e-28 | 1.38e-101 |
| availability_365 | 188.0 | 250.0 | 201.487 | 218.688 | 4.50e-07 | 1.65e-08 |
| bedrooms | 1.0 | 1.0 | 1.313 | 1.225 | 2.75e-05 | 2.16e-06 |
| beds | 1.0 | 1.0 | 1.752 | 1.703 | 8.88e-02 | 9.91e-02 |
| baths | 1.0 | 1.0 | 1.174 | 1.157 | 1.46e-01 | 1.68e-02 |

### 5.2 類別特徵與目標關聯度 (Cramér's V 與次群體高風險率跨度)

| Feature | Cramers_V_vs_y | Chi2_p_value | Subgroup_Risk_Span (n>=30) |
| --- | --- | --- | --- |
| neighbourhood | 0.2067 | 6.62e-36 | Max: Theater District (31.9%) \| Min: South Slope (2.2%) |
| license | 0.1338 | 1.37e-53 | Max: Exempt (25.8%) \| Min: Registered (3.7%) |
| neighbourhood_group | 0.117 | 3.34e-39 | Max: Manhattan (18.8%) \| Min: Staten Island (9.2%) |
| room_type | 0.0727 | 1.67e-15 | Max: Hotel room (35.6%) \| Min: Entire home/apt (12.3%) |
| is_studio | 0.0273 | 1.48e-03 | Max: 1 (17.0%) \| Min: 0 (13.7%) |

### 5.3 全體 14 項特徵 Mutual Information (MI) 預測力初篩排序

| Feature | MI_Score |
| --- | --- |
| calculated_host_listings_count | 0.02458 |
| neighbourhood | 0.02204 |
| latitude | 0.0173 |
| longitude | 0.01614 |
| availability_365 | 0.00964 |
| license | 0.00884 |
| baths | 0.00852 |
| neighbourhood_group | 0.00692 |
| price | 0.00649 |
| minimum_nights | 0.00428 |
| room_type | 0.00232 |
| beds | 0.00086 |
| is_studio | 0.00036 |
| bedrooms | 0.0 |

## 6. 產出之研究報告探索性視覺化圖表清單

1. `outputs/figures/03_02_fig1_numeric_distributions.png` — 連續數值特徵單變量分佈 (直方圖 + KDE)
2. `outputs/figures/03_02_fig2_categorical_distributions.png` — 離散類別特徵頻率分佈與 1% 稀有警戒線
3. `outputs/figures/03_02_fig3_correlation_heatmaps.png` — 數值特徵 Pearson 與 Spearman 相關熱力圖
4. `outputs/figures/03_02_fig4_target_numeric_boxplots.png` — 關鍵數值特徵對目標類別分組盒鬚圖
5. `outputs/figures/03_02_fig5_target_categorical_mi.png` — 類別次群體高風險率對照與 MI 排序圖
