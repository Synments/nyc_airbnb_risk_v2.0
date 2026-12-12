# 階段 3 (03-03) 防外洩統計型清洗與資料轉換稽核報告

> 本報告由 `src/preprocessing.py` 於訓練／驗證集 (`n = 13,604`) 執行 5 折 `StratifiedGroupKFold` 防外洩壓力測試自動產出，全程零觸碰獨立封存測試集。

## 1. 雙軌前處理管線架構與特徵維度摘要

| 管線名稱 | 適用演算法家族 | 輸出維度 | 核心處置步驟 |
| --- | --- | :---: | --- |
| `build_linear_preprocessor()` | 線性／距離敏感模型 (如 Logistic Regression) | `25` 維 | 中位數補值 + 99.5% 截尾 + `log1p` + `RobustScaler`/`StandardScaler` + One-Hot + 折內頻率/稀有標記 + 折外平滑目標編碼 |
| `build_tree_preprocessor()` | 樹狀集成模型 (如 Random Forest / LightGBM) | `25` 維 | 中位數補值 (維持原尺度) + One-Hot + 折內頻率/稀有標記 + 折外平滑目標編碼 |

## 2. 6 項嚴重右偏特徵轉換前後偏態對照 (訓練集)

| Feature | Skew_Before | Skew_After_Log1p_Robust | Clip_P99.5_Train |
| --- | --- | --- | --- |
| price | 76.54 | 0.5 | 1339.4 |
| minimum_nights | 16.51 | -1.8 | 180.0 |
| calculated_host_listings_count | 5.88 | 1.97 | 256.0 |
| bedrooms | 2.02 | -0.07 | 5.0 |
| beds | 4.84 | 1.23 | 8.0 |
| baths | 5.62 | 2.06 | 4.0 |

## 3. 5 折 StratifiedGroupKFold 折內防外洩壓力測試結果

| Fold | Train_Rows | Val_Rows | Unseen_Val_Neighbourhoods | Linear_Dims | Tree_Dims | Finite_Check |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 10883 | 2721 | 2 | 25 | 25 | PASS |
| 2 | 10883 | 2721 | 6 | 25 | 25 | PASS |
| 3 | 10883 | 2721 | 1 | 25 | 25 | PASS |
| 4 | 10885 | 2719 | 1 | 25 | 25 | PASS |
| 5 | 10882 | 2722 | 5 | 25 | 25 | PASS |

## 4. 關鍵防錯與特例檢核結果

- `room_type: Hotel room` 獨立保留檢核：`PASS`
- 驗證折遭遇未見過社區 (`Unseen_Val_Neighbourhoods > 0`) 容錯檢核：`PASS` (零報錯、零 `NaN`/`Inf`)
- 跨折輸出特徵名稱與順序 100% 一致檢核：`PASS` (`25` 維)

## 5. 輸出特徵欄位清冊 (線性與樹模型管線共同對齊)

1. `skew_num__price`
2. `skew_num__minimum_nights`
3. `skew_num__calculated_host_listings_count`
4. `skew_num__bedrooms`
5. `skew_num__beds`
6. `skew_num__baths`
7. `sym_num__latitude`
8. `sym_num__longitude`
9. `sym_num__availability_365`
10. `low_cat__neighbourhood_group_Bronx`
11. `low_cat__neighbourhood_group_Brooklyn`
12. `low_cat__neighbourhood_group_Manhattan`
13. `low_cat__neighbourhood_group_Queens`
14. `low_cat__neighbourhood_group_Staten Island`
15. `low_cat__room_type_Entire home/apt`
16. `low_cat__room_type_Hotel room`
17. `low_cat__room_type_Private room`
18. `low_cat__room_type_Shared room`
19. `low_cat__license_Exempt`
20. `low_cat__license_No License`
21. `low_cat__license_Registered`
22. `high_cat_freq__neighbourhood_freq`
23. `high_cat_freq__neighbourhood_is_rare`
24. `high_cat_te__neighbourhood`
25. `bin_flag__is_studio`

## 6. 產出視覺化圖表

- `outputs/figures/03_03_fig1_skew_before_after.png` — 6 項嚴重右偏特徵截尾與對數轉換後分佈圖
