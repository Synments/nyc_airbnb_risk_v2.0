# 階段 2 (02-01) 原始資料載入與基礎檢核報告

> 本報告由 `src/data_inspection.py` 唯讀掃描自動產出，全程未對 `data/raw/` 進行任何寫入。

## 1. 檔案與載入基礎驗證

| 檢核項目 | 實測結果 |
| --- | --- |
| 檔案路徑 (相對) | `data/raw/new_york_listings_2024.csv` |
| 檔案大小 (磁碟) | `4.24 MB` |
| 驗證編碼格式 | `utf-8` |
| 資料維度 (形狀) | `20,758` 筆資料 (Rows) x `22` 個欄位 (Columns) |
| 記憶體佔用大小 | `6.13 MB` |

## 2. 逐欄結構盤點清單 (全 22 欄含範例值)

| No | Column | Dtype | Missing | Missing_% | Nunique | Samples |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | id | int64 | 0 | 0.0 | 20758 | 1312228, 45277537, 971353993633883038 |
| 2 | name | str | 0 | 0.0 | 9836 | Rental unit in Brookl..., Rental unit in New Yo..., Rental unit in New Yo... |
| 3 | host_id | int64 | 0 | 0.0 | 12449 | 7130382, 51501835, 528871354 |
| 4 | host_name | str | 0 | 0.0 | 5815 | Walter, Jeniffer, Joshua |
| 5 | neighbourhood_group | str | 0 | 0.0 | 5 | Brooklyn, Manhattan, Queens |
| 6 | neighbourhood | str | 0 | 0.0 | 221 | Clinton Hill, Hell's Kitchen, Chelsea |
| 7 | latitude | float64 | 0 | 0.0 | 15382 | 40.68371, 40.76661, 40.75076357257111 |
| 8 | longitude | float64 | 0 | 0.0 | 14477 | -73.96461, -73.9881, -73.99460514502687 |
| 9 | room_type | str | 0 | 0.0 | 4 | Private room, Entire home/apt, Hotel room |
| 10 | price | float64 | 0 | 0.0 | 785 | 55.0, 144.0, 187.0 |
| 11 | minimum_nights | int64 | 0 | 0.0 | 69 | 30, 2, 180 |
| 12 | number_of_reviews | int64 | 0 | 0.0 | 470 | 3, 9, 6 |
| 13 | last_review | str | 0 | 0.0 | 1878 | 2015-12-20, 2023-05-01, 2023-12-18 |
| 14 | reviews_per_month | float64 | 0 | 0.0 | 783 | 0.03, 0.24, 1.67 |
| 15 | calculated_host_listings_count | int64 | 0 | 0.0 | 68 | 1, 139, 2 |
| 16 | availability_365 | int64 | 0 | 0.0 | 366 | 0, 364, 343 |
| 17 | number_of_reviews_ltm | int64 | 0 | 0.0 | 153 | 0, 2, 6 |
| 18 | license | str | 0 | 0.0 | 879 | No License, Exempt, OSE-STRREG-0000942 |
| 19 | rating | str | 0 | 0.0 | 162 | 5.0, 4.67, 4.17 |
| 20 | bedrooms | str | 0 | 0.0 | 12 | 1, 2, Studio |
| 21 | beds | int64 | 0 | 0.0 | 17 | 1, 2, 3 |
| 22 | baths | str | 0 | 0.0 | 17 | Not specified, 1, 2 |

## 3. 評分相關欄位編碼概況 (前 10 大常見值)

### 欄位：`rating` (`dtype=str`)

| rating | Count | Ratio_% |
| --- | --- | --- |
| No rating | 3593 | 17.31 |
| 5.0  | 2882 | 13.88 |
| 4.67  | 517 | 2.49 |
| 4.75  | 469 | 2.26 |
| 4.80  | 439 | 2.11 |
| 4.83  | 426 | 2.05 |
| 4.88  | 424 | 2.04 |
| 4.86  | 421 | 2.03 |
| 4.89  | 378 | 1.82 |
| 4.92  | 369 | 1.78 |
