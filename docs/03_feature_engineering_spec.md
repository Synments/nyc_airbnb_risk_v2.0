# 階段 3 (03-04)：特徵建構、選取與降維效度規格書

> **文件狀態**：已定案 (依據 `src/feature_engineering.py` 於訓練集執行 5 折 `StratifiedGroupKFold` 效度對照完成)  
> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **研究主題**：無評分與新上架房源品質風險預測  
> **防外洩聲明**：所有衍生群組定價中位數、過濾診斷、嵌入式選取器與 PCA 投影矩陣皆嚴格限定於訓練／驗證集 (`n = 13,604`) 交叉驗證之訓練折內獨立擬合，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。

---

## 1. 領域特徵建構清單 (依據 03-02 五大假說)

`src/feature_engineering.py` 中之 `DomainFeatureBuilder` 嚴格僅以房源上架當下可觀測之靜態白名單欄位衍生 **12 項領域特徵** (編碼後總維度由 `25` 維擴充至 `37` 維)，100% 對齊階段 6 Streamlit 推論輸入：

| 對應假說 | 衍生特徵名稱 | 計算邏輯與防外洩機制 |
| :--- | :--- | :--- |
| **H2 法規與營運** | `is_long_term_30d` | `minimum_nights >= 30` (捕捉紐約市短租法規 30 天雙峰結構) |
| **H2 法規與營運** | `is_multi_host` | `calculated_host_listings_count >= 2` (多房源房東旗標) |
| **H2 法規與營運** | `is_commercial_host` | `calculated_host_listings_count >= 10` (大型商業代管旗標) |
| **H2 法規與營運** | `availability_ratio` | `availability_365 / 365.0` (年度開放比例) |
| **H2 法規與營運** | `is_year_round_avail` | `availability_365 >= 300` (全年滿檔開放旗標) |
| **H3 群組定價** | `price_to_group_median_ratio` | `price / median_train(neighbourhood_group, room_type)` (僅訓練折擬合中位數表，未見組合退回行政區與全域中位數) |
| **H3 群組定價** | `price_diff_from_group_median` | `price - median_train(neighbourhood_group, room_type)` (僅訓練折擬合) |
| **H4 規格商數** | `price_per_bed` | `price / (beds + 1)` (每床位單位定價) |
| **H4 規格商數** | `price_per_bedroom` | `price / (bedrooms + 1)` (每臥室單位定價) |
| **H4 規格商數** | `beds_per_bedroom` | `beds / (bedrooms + 1)` (單房床位擁擠密度) |
| **H4 規格商數** | `baths_per_bedroom` | `baths / (bedrooms + 1)` (衛浴配比，缺失暫補訓練折中位數) |
| **H5 空間距離** | `dist_to_midtown_km` | 房源座標至曼哈頓中城核心 (`40.7580, -73.9855`) 之 Haversine 球面距離 (km) |

* **時間衍生特徵適用性說明**：階段 2 已證實本資料集為 2024 年單一橫斷面快照，且 `last_review` 屬事後外洩黑名單，故週期性三角編碼、滯後特徵與滾動視窗統計不適用。

---

## 2. 5 折 `StratifiedGroupKFold` 效度對照結果 (主要指標：`PR-AUC`)

於固定 5 折群組分層交叉驗證框架下，系統性對照基準特徵 (`03-03`)、加入 12 項領域特徵 (`FE`)、折內嵌入式特徵選取 (`SelectFromModel`) 與連續特徵主成分降維 (`PCA 90%`) 之效度變化 (視覺對照見 `outputs/figures/03_04_fig1_fe_selection_pca_efficacy.png`)：

| 實驗方案 | 平均維度 | 5 折 `PR-AUC` 平均 | 5 折 `PR-AUC` 標準差 | 5 折 `ROC-AUC` 平均 | 效度判讀 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `LR_1_Base (03-03)` | `25` | `0.2701` | `0.0440` | `0.6810` | 線性基準 |
| `LR_2_Base+FE (Full)` | `37` | `0.2689` | `0.0392` | `0.6858` | 跨折標準差縮小、`ROC-AUC` 提升 |
| `LR_3_FE+L1_Select` | `19` | `0.2686` | `0.0391` | `0.6847` | 精簡半數維度仍維持相近效能 |
| `LR_4_FE+PCA(90%)` | `28` | **`0.2649`** | `0.0324` | `0.6833` | **效能下滑且喪失可解釋性 (捨棄)** |
| `RF_1_Base (03-03)` | `25` | `0.2525` | `0.0136` | `0.6843` | 樹模型基準 |
| **`RF_2_Base+FE (Full)`** | **`37`** | **`0.2700`** | `0.0228` | **`0.6904`** | **顯著增益 (`+0.0175`, 相對 `+6.93%`)** |
| `RF_3_FE+RF_Select` | `19` | `0.2652` | `0.0217` | `0.6858` | 激進刪除特徵造成效能回落 |

---

## 3. 特徵重要性驗證與共線性診斷

### 3.1 嵌入式特徵重要性實證 (見 `outputs/figures/03_04_fig2_top_feature_importance.png`)
於 5 折平均隨機森林特徵重要性前 15 名中，共有 **8 項為 `03-04` 建構之領域衍生特徵**，證實假說建構有效捕捉非線性品質風險訊號：
* **第 3 名**：`dist_to_midtown_km` (`0.0681`) — 地理核心距離表現甚至略優於原始經緯度。
* **第 6 名**：`price_per_bed` (`0.0602`) 與 **第 7 名**：`price_to_group_median_ratio` (`0.0583`) — 重要性皆超越原始絕對價格 `price` (`0.0550`)，直接驗證「相對定價與單位定價優於絕對定價」之核心假說。
* 其餘入選前 15 名衍生特徵：`availability_ratio` (`0.0564`)、`price_per_bedroom` (`0.0547`)、`price_diff_from_group_median` (`0.0495`)、`is_multi_host` (`0.0356`)、`is_commercial_host` (`0.0272`)。

### 3.2 過濾法共線性與 PCA 評估結論
* **零變異欄位**：`0` 個。
* **高單調共線對 (`|Spearman rho| > 0.85`)**：共檢出 `4` 對，皆源自同一原始變數與其衍生比例項間之自然關聯 (如 `availability_365` 與 `availability_ratio`)；線性模型將於階段 4 透過 L2/ElasticNet 正則化收斂權重，樹模型則可原生分裂不受共線性干擾。
* **PCA 降維最終決議**：雖 `8` 個主成分即可解釋 `90%` 連續特徵變異量，但實測 `PR-AUC` 不升反降 (`0.2689 -> 0.2649`)，且將原特徵轉為不具業務語意之線性組合會破壞階段 5 SHAP 可解釋性分析與階段 6 Streamlit 風險因子呈現，故**正式決議不採用 PCA 降維**。

---

## 4. 階段 4 建模特徵集定案與防外洩檢核

* **最終採納特徵管線**：保留完整 37 維 `build_fe_tree_pipeline()` 與 `build_fe_linear_pipeline(use_pca=False)` 進入階段 4 多模型交叉驗證與超參數調校 (同時保留 `03-03` 基礎 25 維管線供基準線對照)。
* [x] **零全域外洩**：群組定價中位數、選取器與 PCA 矩陣皆僅於交叉驗證訓練折內擬合，全程零觸碰 `data/processed/test_sealed/`。