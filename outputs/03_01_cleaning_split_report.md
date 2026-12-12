# 階段 3 (03-01) 決定性清洗、資料切分與防外洩驗證自動報告

> 本報告由 `src/clean_and_split.py` 自動產出。所有清洗規則皆為逐筆獨立之決定性轉換 (零跨樣本統計量)，且獨立測試集已物理封存於 `data/processed/test_sealed/` 並設為唯讀，未檢視任何測試集特徵分佈。

## 1. 切分前決定性清洗稽核摘要

| 稽核項目 | 實測數值 | 說明 |
| --- | --- | --- |
| 原始資料載入筆數 | `20,758` 筆 | 唯讀載入 `data/raw/new_york_listings_2024.csv` |
| 移除完全重複列數 | `0` 筆 | 執行 `drop_duplicates()` 防禦性去重 |
| `baths` 轉標準 `NaN` 筆數 | `13` 筆 | `Not specified` 轉為 `NaN`，留待階段 3 訓練集擬合補值 |
| 物理硬邊界違規標記 `NaN` 數 | `0` 筆 | 經緯度、價格 `<= 0`、最低天數 `< 1` 等硬邊界檢核 |
| 獨立分離之冷啟動無評分母體 | `3,752` 筆 | `No rating` + `New`，獨立存於 `cold_start_pool` |
| 有效評分建模母體筆數 | `17,006` 筆 | 轉換為二元目標 `is_high_risk` (`rating < 4.5`)，並移除 `rating` |

## 2. 無外洩群組分層切分結果 (`StratifiedGroupKFold`)

| 子集名稱 | 樣本筆數 (佔建模母體%) | 獨立房東數 (`host_id`) | 正類筆數 (`is_high_risk=1`) | 正類佔比 (%) |
| --- | --- | --- | --- | --- |
| 建模母體總計 | `17,006` (`100.00%`) | `10,855` | `2,380` | `14.00%` |
| **訓練／驗證集 (`train_val`)** | `13,604` (`80.00%`) | `8,695` | `1,904` | `14.00%` |
| **封存測試集 (`test_sealed`)** | `3,402` (`20.00%`) | `2,160` | `476` | `13.99%` |

## 3. 防外洩斷言檢核結果 (Zero-Leakage Assertions)

| 斷言項目 | 實測結果 | 狀態 |
| --- | --- | --- |
| 切分前後樣本總數守恆 (`13,604 + 3,402 == 17,006`) | 吻合 | PASS |
| 跨集房東 (`host_id`) 交集數 | `0` 位 | PASS (零群組外洩) |
| 跨集房源 (`id`) 交集數 | `0` 筆 | PASS (零樣本重疊) |
| 原始評分欄位 (`rating`) 移除確認 | 已移除 | PASS (零目標外洩) |
| 訓練與測試目標變數缺失數 | `0` 筆 | PASS |
| 獨立測試集檔案唯讀封存屬性 | 已設定唯讀 | PASS (直至階段 5 解封) |

## 4. 固化輸出檔案清冊 (位於 `data/processed/`，受 `.gitignore` 隔離)

- 訓練／驗證集：`data\processed\train_val.parquet`
- 訓練／驗證集索引：`data\processed\train_idx.parquet`
- 冷啟動推論母體：`data\processed\cold_start_pool.parquet`
- 物理封存測試集 (唯讀)：`data\processed\test_sealed\test.parquet`
- 物理封存測試集索引 (唯讀)：`data\processed\test_sealed\test_idx.parquet`
