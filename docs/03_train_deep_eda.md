# 階段 3 (03-02)：訓練集深度探索性資料分析報告 (Training Set Deep EDA)

> **文件狀態**：已定案 (依據 `src/train_deep_eda.py` 僅於 `data/processed/train_val.parquet` 實測產出)  
> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **研究主題**：無評分與新上架房源品質風險預測  
> **防外洩聲明**：本報告所有統計檢定、相關矩陣、互資訊量計算與 5 張探索性圖表皆嚴格限定於訓練／驗證集 (`n = 13,604`) 執行，全程零觸碰封存獨立測試集 (`data/processed/test_sealed/`)。

---

## 1. 訓練集母體概況與缺失機制診斷

| 診斷維度 | 訓練集實測數據 | 處置規劃 (銜接 03-03) |
| :--- | :--- | :--- |
| **分析母體筆數** | `13,604` 筆 (佔建模母體 `80.00%`) | 嚴格隔離封存測試集 |
| **正類 (`is_high_risk = 1`) 筆數與佔比** | `1,904` 筆 (`14.00%`) | 類別不平衡比約 `6.14 : 1`，階段 4 規劃搭配類別權重 |
| **`baths` 缺失筆數與佔比** | `7` 筆 (`0.051%`) | 缺失比例極低，僅需於訓練集管線內擬合中位數補值 |
| **`baths` 缺失組 vs. 非缺失組風險率** | `14.3%` vs. `14.0%` | 兩組風險率幾乎無差異，判定接近完全隨機缺失 (MCAR) |

---

## 2. 單變量分佈與資料缺陷診斷

### 2.1 連續型數值特徵分佈形態 (見 Fig 1)
依訓練集偏態係數 (Skewness) 檢定結果，將 9 項連續數值特徵劃分為三類處置群組：
1. **嚴重右偏長尾 (`Skew > 1.0`，共 6 項)**：
   * `price` (`skew = 76.54`, `P99 = 990`)、`minimum_nights` (`skew = 16.51`, `P99 = 90`)、`calculated_host_listings_count` (`skew = 5.88`, `P99 = 164`)、`baths` (`skew = 5.62`)、`beds` (`skew = 4.84`)、`bedrooms` (`skew = 2.02`)。
   * **結構特徵**：`minimum_nights` 呈現顯著「法規雙峰結構」，大量集中於 `30` 天 (紐約市短租法規門檻) 與 `1-3` 天兩端。
   * **處置規劃**：線性與距離敏感型模型採用 `log1p` 轉換搭配穩健縮放 (`RobustScaler` / `StandardScaler`)；補值基準一律採訓練集中位數。
2. **接近對稱分佈 (`|Skew| <= 0.5`，共 2 項)**：
   * `latitude` (`skew = 0.22`) 與 `availability_365` (`skew = -0.17`，呈 `0` 天與 `365` 天雙端聚集之多峰形態)。
   * **處置規劃**：適用 `StandardScaler`，並可針對 `availability_365` 衍生年度開放比例與滿檔旗標。
3. **中度偏態 (`0.5 < |Skew| <= 1.0`，共 1 項)**：
   * `longitude` (`skew = 0.88`)，適用標準化或樹模型原生切分。

### 2.2 離散型類別特徵基數與 `< 1%` 稀有類別診斷 (見 Fig 2)
| 類別特徵 | 訓練集唯一值數 | `< 1%` 稀有類別數 | 稀有類別佔樣本比 (%) | 03-03 編碼與特例決策 |
| :--- | :---: | :---: | :---: | :--- |
| `neighbourhood_group` | 5 | 0 | `0.00%` | 低基數，採 One-Hot Encoding |
| `license` | 3 | 0 | `0.00%` | 低基數，採 One-Hot Encoding |
| `is_studio` | 2 | 0 | `0.00%` | 二元整數旗標，直接保留 |
| `room_type` | 4 | 1 (`Hotel room`, `0.64%`) | `0.64%` | **特例保留不合併**：雖低於 `1%`，但高風險率達 `35.6%`，直接完整 One-Hot Encoding |
| `neighbourhood` | 214 | 191 | `39.74%` | 高基數且長尾顯著，採訓練折內頻率編碼 ＋ 折內平滑目標編碼 |

---

## 3. 多變量關聯與多重共線性檢定 (見 Fig 3)

* **成對線性／單調相關性**：全體 9 項數值特徵中，**|Pearson r| > 0.85 或 |Spearman rho| > 0.85 之高共線特徵對為 `0` 對**。
* **變異數膨脹因子 (VIF)**：全體數值特徵 **VIF > 10 之數量為 `0` 個**。
* **中度正相關對**：僅見於物理空間規格之間，以 `bedrooms` 與 `beds` 最高 (`Pearson r = 0.70`, `Spearman rho = 0.62`)，其次為 `bedrooms` 與 `baths` (`r = 0.47`) 及 `price` 與 `beds` (`rho = 0.46`)。
* **檢定結論**：白名單特徵間無嚴重多重共線性問題，所有原始數值特徵皆具備獨立資訊價值，無須因共線性先行移除。

---

## 4. 特徵與目標 ($X\text{--}y$) 關聯挖掘與預測力初篩 (見 Fig 4 & Fig 5)

### 4.1 互資訊量 (Mutual Information, MI) 預測力初篩前 8 名
| 排名 | 特徵名稱 | MI 分數 (nats) | 訊號屬性 |
| :---: | :--- | :---: | :--- |
| 1 | `calculated_host_listings_count` | `0.02458` | 房東商業規模與管理負擔 |
| 2 | `neighbourhood` | `0.02204` | 細分微區位品質差異 |
| 3 | `latitude` | `0.01730` | 空間南北區位 |
| 4 | `longitude` | `0.01614` | 空間東西區位 |
| 5 | `availability_365` | `0.00964` | 房源年度開放與空置狀態 |
| 6 | `license` | `0.00884` | 紐約市短租法規合規狀態 |
| 7 | `baths` | `0.00852` | 衛浴硬體配置 |
| 8 | `neighbourhood_group` | `0.00692` | 五大行政區宏觀區位 |

### 4.2 關鍵次群體高風險率與數值方向實證 (訓練集基準率 = `14.00%`)
1. **房東多房源商業代管風險 (Fig 4)**：高風險組 (`Class 1`) 的 `log1p(calculated_host_listings_count)` 中位數與上四分位數顯著高於低風險組 (`Class 0`)；`availability_365` 中位數亦呈現高風險組顯著偏高 (`~250` 天 vs. `~185` 天)。
2. **執照狀態近 7 倍風險落差 (Fig 5)**：`Exempt` 高風險率達 **`25.8%`**、`No License` 為 `13.2%`，而合法註冊之 `Registered` 僅 **`3.7%`**。
3. **房型風險梯度 (Fig 5)**：`Hotel room` 達 **`35.6%`**、`Shared room` `20.7%`、`Private room` `15.6%`、`Entire home/apt` `12.3%`。
4. **行政區風險梯度 (Fig 5)**：`Manhattan` 最高 (**`18.8%`**)，其次為 `Bronx` (`15.5%`)、`Queens` (`13.8%`)、`Brooklyn` (`9.5%`) 與 `Staten Island` (`9.2%`)，為階段 5 公平性切片分析提供明確基準。

---

## 5. 具體特徵工程假說清單 (銜接卡片 03-03 實作)

依據上述訓練集實證發現，歸納五大可於訓練管線內無外洩實作之特徵工程假說：

1. **假說 H1 — 嚴重右偏數值穩定化轉換**：
   * 針對 `price`、`minimum_nights`、`calculated_host_listings_count`、`bedrooms`、`beds`、`baths` 6 項嚴重右偏特徵，於管線內套用 `log1p` 轉換 (對線性／距離模型搭配穩健縮放)，抑制極端長尾對參數估計的干擾。
2. **假說 H2 — 紐約法規門檻與營運型態旗標**：
   * 衍生 `is_long_term_30d` (`minimum_nights >= 30`) 捕捉短租法規雙峰結構；
   * 衍生 `is_multi_host` (`calculated_host_listings_count >= 2`) 與 `is_commercial_host` (`>= 10`) 強化 MI 第 1 名訊號；
   * 衍生 `availability_ratio` (`availability_365 / 365.0`) 與 `is_year_round_avail` (`>= 300`)。
3. **假說 H3 — 群組相對定價基準偏離 (嚴格限訓練折內擬合聚合表)**：
   * 單純絕對價格之單變量 MI 偏低 (`0.0065`)，須結合區位與房型脈絡。規劃於訓練折內計算 `(neighbourhood_group, room_type)` 之中位數定價，衍生相對定價比 `price_to_group_median_ratio` 與偏離差，捕捉核心區異常低價風險。
4. **假說 H4 — 硬體規格密度與單位定價交互商數**：
   * 衍生 `price_per_bed`、`price_per_bedroom`、`beds_per_bedroom` 與 `baths_per_bedroom` (分母皆加平滑常數 `+ 1` 防除以零)，衡量房源空間擁擠度與性價比異常。
5. **假說 H5 — 地理核心距離與高基數社區防外洩編碼**：
   * 計算房源經緯度至曼哈頓中城核心 (`40.7580, -73.9855`) 之距離 `dist_to_midtown_km`，將 `latitude`、`longitude` 轉化為具業務意義之空間梯度；
   * 針對 `neighbourhood` (`214` 類) 於訓練折內實作頻率編碼 (Frequency Encoding) 與平滑目標編碼 (Smoothed Target Encoding)，並完整保留 `room_type` 4 類 (不合併 `Hotel room`)。

---

## 6. 產出之研究報告探索性視覺化圖表清冊 (`outputs/figures/`)

1. `outputs/figures/03_02_fig1_numeric_distributions.png` — 訓練集 9 項連續數值特徵單變量分佈 (直方圖 + KDE)
2. `outputs/figures/03_02_fig2_categorical_distributions.png` — 訓練集離散類別特徵頻率分佈與 1% 稀有警戒線
3. `outputs/figures/03_02_fig3_correlation_heatmaps.png` — 訓練集數值特徵 Pearson 與 Spearman 相關矩陣熱力圖
4. `outputs/figures/03_02_fig4_target_numeric_boxplots.png` — 關鍵數值特徵對目標類別分組盒鬚圖
5. `outputs/figures/03_02_fig5_target_categorical_mi.png` — 類別次群體高風險率對照與 Mutual Information 排序圖