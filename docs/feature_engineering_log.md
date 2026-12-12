# 資料前處理與特徵工程紀錄：紐約市 Airbnb 冷啟動品質風險預測

> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **文件定位**：ML Universal SOP v3.0 階段 3 必要交付物 (研究報告／期末報告第三章「資料前處理與特徵工程」核心實證基礎)  
> **防外洩聲明**：本階段嚴格劃分「切分前決定性清洗」與「切分後統計型前處理」之方法論邊界。獨立測試集自 `03-01` 切分完成後即物理封存於 `data/processed/test_sealed/` 並設為作業系統唯讀，後續所有深度 EDA、統計轉換、領域特徵衍生、效度對照、不平衡評估與管線封裝皆嚴格限定於訓練／驗證集 (`n = 13,604`) 執行，全程零觸碰獨立封存測試集。

---

## 1. 切分前決定性清洗與無外洩資料切分 (`03-01`)

### 1.1 切分前決定性清洗規則 (`src/clean_and_split.py`)
僅執行逐筆獨立、零跨樣本統計量之確定性規則，並嚴格維持 `data/raw/new_york_listings_2024.csv` 唯讀不可變：
1. **防禦性去重與角色篩選**：執行 `drop_duplicates()` (原始 `20,758` 筆，移除重複 `0` 筆)；剔除 `4` 項事後評論外洩黑名單 (`number_of_reviews`, `last_review`, `reviews_per_month`, `number_of_reviews_ltm`)、PII (`host_name`) 與內嵌 `★` 直接目標外洩之 `name`，僅保留主鍵 `id`、群組切分鍵 `host_id`、13 項靜態白名單特徵與目標來源欄 `rating`。
2. **字串格式與混合編碼解析**：清除所有字串欄位前後空白與不可見控制字元 (`\r`, `\n`, `\t`)；將 `bedrooms` 之 `"Studio"` 決定性映射為 `0.0` 並衍生布林旗標 `is_studio`；將 `baths` 之 `"Not specified"` 轉為標準 `NaN` (共 `13` 筆，**切分前嚴禁補值**)；將 `license` 高基數執照代碼收斂為 3 類低基數狀態 (`No License`, `Exempt`, `Registered`)，100% 對齊階段 6 Streamlit 下拉選單。
3. **物理硬邊界校驗**：檢核 `price <= 0`、`minimum_nights < 1`、`availability_365` 或紐約市經緯度越界，違規標記 `NaN` 共 `0` 筆 (不執行基於統計分佈或 IQR 之離群裁切)。
4. **目標轉換與右設限冷啟動分離**：將 `3,752` 筆非數值評分樣本 (`No rating` + `New`) 獨立分離至冷啟動推論池 (`cold_start_pool.parquet`)，嚴禁預設標為負類；有效評分母體 (`17,006` 筆) 依 `rating < 4.5` 生成二元目標 `is_high_risk` 後立即移除原始 `rating`。

### 1.2 無外洩群組分層切分與獨立測試集物理封存
依階段 2 實證鎖定之切分策略，使用固定全域隨機種子 (`random_seed = 42`) 執行 5 折 `StratifiedGroupKFold` (`shuffle=True`)，以 `host_id` 進行群組隔離、`is_high_risk` 進行分層抽樣，取第 0 折 (約 20%) 作為獨立封存測試集，其餘 4 折 (約 80%) 作為訓練／驗證集：

| 子集名稱 | 樣本筆數 (佔比) | 獨立房東數 (`host_id`) | 正類筆數 (`is_high_risk=1`) | 正類佔比 (%) | 固化路徑 (`data/processed/`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **建模母體總計** | `17,006` (`100.00%`) | `10,855` | `2,380` | `14.00%` | - |
| **訓練／驗證集 (`train_val`)** | `13,604` (`80.00%`) | `8,695` | `1,904` | `14.00%` | `train_val.parquet`、`train_idx.parquet` |
| **物理封存測試集 (`test_sealed`)** | `3,402` (`20.00%`) | `2,160` | `476` | `13.99%` | `test_sealed/test.parquet`、`test_idx.parquet` (唯讀) |

* **防外洩斷言全數通過**：樣本總數守恆 `PASS`、跨集房東 (`host_id`) 交集 **`0` 位 (`PASS`)**、跨集房源 (`id`) 交集 **`0` 筆 (`PASS`)**、原始 `rating` 已徹底移除 `PASS`、獨立測試集已設定作業系統唯讀屬性並受 `.gitignore` 隔離。

---

## 2. 訓練集深度探索性資料分析洞察 (`03-02`)

透過 `src/train_deep_eda.py` 僅針對訓練／驗證集 (`n = 13,604`) 執行單變量診斷、共線性檢定與 $X\text{--}y$ 關聯挖掘 (視覺圖表存於 `outputs/figures/03_02_fig1..fig5.png`)：

1. **分佈偏態與法規雙峰**：6 項數值特徵呈嚴重右偏長尾 ($\text{Skew} > 1$)：`price` (`76.54`)、`minimum_nights` (`16.51`，呈 30 天紐約短租法規與 1-3 天雙峰結構)、`calculated_host_listings_count` (`5.88`)、`baths` (`5.62`)、`beds` (`4.84`)、`bedrooms` (`2.02`)。
2. **極微量隨機缺失 (`baths`)**：訓練集僅 `baths` 存在 `7` 筆 (`0.051%`) 缺失，且缺失組與非缺失組高風險率幾乎一致 (`14.3%` vs. `14.0%`)，判定接近完全隨機缺失 (MCAR)。
3. **零多重共線性風險**：全體 9 項原始數值特徵成對相關 $\vert r \vert > 0.85$ 為 **`0` 對**，變異數膨脹因子 $\text{VIF} > 10$ 為 **`0` 個** (最高為 `bedrooms` vs. `beds` 之 $r = 0.70$)。
4. **類別風險梯度與 `Hotel room` 特例決策**：
   * `license` 呈現近 7 倍風險落差：`Exempt` (`25.8%`) $>$ `No License` (`13.2%`) $>$ `Registered` (`3.7%`)。
   * `room_type` 中 `Hotel room` 雖僅佔 `0.64%` (`87` 筆，低於 1% 稀有門檻)，但高風險率高達 **`35.6%`** (為基準率 `14.00%` 的 2.5 倍以上)，故決定**特例完整保留不併入 `Other`**。
   * `neighbourhood` 訓練集達 `214` 類且 `191` 類低於 1% (涵蓋 `39.74%` 樣本)，但互資訊量 (MI) 高居第 2 名 (`0.02204`)。
5. **關鍵預測訊號 (`Mutual Information`)**：前 4 名依序為 `calculated_host_listings_count` (`0.02458`)、`neighbourhood` (`0.02204`)、`latitude` (`0.01730`)、`longitude` (`0.01614`)，實證支撐商業代管風險與微區位品質假說。

---

## 3. 防外洩統計型前處理參數與雙軌管線 (`03-03`)

依據演算法對特徵尺度的數學假設，`src/preprocessing.py` 建立兩套嚴格僅於訓練折 `.fit()` 之標準前處理管線：
* **缺失值補值**：所有數值特徵統一採訓練折中位數 (`SimpleImputer(strategy="median")`)。
* **離群值截尾與偏態轉換 (線性管線專用)**：自訂 `QuantileClipper(0.0, 0.995)` 以訓練折 99.5% 分位數壓平 6 項嚴重右偏特徵上尾 (不刪除樣本)，接續執行 `log1p` 與 `RobustScaler`；實測偏態顯著改善 (`price`: `76.54 -> 0.50`、`bedrooms`: `2.02 -> -0.07`、`minimum_nights`: `16.51 -> -1.80`、`beds`: `4.84 -> 1.23`、`calculated_host_listings_count`: `5.88 -> 1.97`、`baths`: `5.62 -> 2.06`)。樹模型管線維持數值原尺度不變性。
* **類別編碼**：低基數 3 欄 (`neighbourhood_group`, `room_type`, `license`) 採 `OneHotEncoder(handle_unknown="ignore")` 並特例保留 `Hotel room`；高基數 `neighbourhood` 採雙軌安全編碼 — 自訂折內頻率與 `< 1%` 稀有／未知標記 (`RareFrequencyEncoder`) ＋ 折外平滑目標編碼 (`TargetEncoder(target_type="binary", smooth="auto", cv=StratifiedKFold(5, shuffle=True, random_state=42))`)。
* **5 折防外洩壓力測試**：驗證折分別遭遇 `1 ~ 6` 個訓練折未見社區，跨折維度一致、零報錯、零 `NaN`/`Inf` (`5/5 PASS`)。

---

## 4. 領域特徵建構、選取與降維效度對照 (`03-04`)

### 4.1 12 項防外洩領域衍生特徵 (`DomainFeatureBuilder`)
於 `src/feature_engineering.py` 實作 12 項 100% 由靜態白名單欄位計算之衍生特徵 (總編碼維度由 `25` 維擴充至 `37` 維)：
* **紐約法規與商業營運旗標 (5 項)**：`is_long_term_30d`、`is_multi_host`、`is_commercial_host`、`availability_ratio`、`is_year_round_avail`。
* **折內群組相對定價聚合 (2 項)**：`price_to_group_median_ratio`、`price_diff_from_group_median` (`(neighbourhood_group, room_type)` 中位數嚴格僅於訓練折 `.fit()` 計算，未見組合依序退回行政區與全域中位數)。
* **硬體規格密度與單位定價商數 (4 項)**：`price_per_bed`、`price_per_bedroom`、`beds_per_bedroom`、`baths_per_bedroom` (分母統一加 `+ 1.0` 防除以零)。
* **地理核心距離 (1 項)**：`dist_to_midtown_km` (至曼哈頓中城核心之 Haversine 球面距離)。
* *(時間滯後與週期性三角編碼：因資料為 2024 單一橫斷面快照且 `last_review` 屬事後黑名單，故不適用。)*

### 4.2 5 折 `StratifiedGroupKFold` 效度對照與降維決議
| 實驗方案 | 平均維度 | 5 折 `PR-AUC` (主指標) | 5 折 `ROC-AUC` | 實證結論 |
| :--- | :---: | :---: | :---: | :--- |
| `LR_1_Base (03-03)` | `25` | `0.2701` | `0.6810` | 線性基準 |
| `LR_2_Base+FE (Full)` | `37` | `0.2689` | `0.6858` | 跨折標準差縮小 (`0.0440 -> 0.0392`) |
| `LR_3_FE+L1_Select` | `19` | `0.2686` | `0.6847` | 與完整特徵持平 |
| `LR_4_FE+PCA(90%)` | `28` | **`0.2649`** | `0.6833` | **效能下滑且喪失可解釋性 (正式捨棄 PCA)** |
| `RF_1_Base (03-03)` | `25` | `0.2525` | `0.6843` | 樹模型基準 |
| **`RF_2_Base+FE (Full)`** | **`37`** | **`0.2700`** | **`0.6904`** | **顯著增益 (`+0.0175`，相對 `+6.93%`)** |
| `RF_3_FE+RF_Select` | `19` | `0.2652` | `0.6858` | 激進刪除特徵導致效能回落 |

* **特徵重要性驗證**：5 折平均隨機森林前 15 大特徵中有 **8 項**為衍生特徵 (`dist_to_midtown_km` 第 3 名、`price_per_bed` 第 6 名、`price_to_group_median_ratio` 第 7 名，均超越原始 `price`)。
* **最終決議**：保留完整 **37 維**特徵管線進入階段 4，正式捨棄 PCA 降維以兼顧最佳排序效能與高可解釋性 (SHAP)。

---

## 5. 訓練前健全性複檢與類別不平衡處置決策 (`03-05`)

透過 `src/pre_training_sanity.py` 於訓練折內執行次生重複複檢與 5 大不平衡處置策略對照 (驗證折嚴格維持 `14.00%` 真實分佈)：
* **次生重複與標籤衝突**：37 維特徵空間內檢出完全同質重複 `25` 筆 (`14` 組、`0.184%`) 與標籤衝突 `12` 筆 (`5` 組、`0.088%`)；僅於訓練折內清理可帶來微幅正向增益 (`RF PR-AUC: 0.2833 -> 0.2845`)。
* **類別不平衡策略對照 (核心實證)**：

| 模型家族 | 不平衡處置策略 | 5 折 `PR-AUC` | 5 折 `ROC-AUC` | 5 折 `Brier Score` | 平均預測機率 (真實先驗 `0.1400`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **LR** | **1. Unweighted (Prior)** | **`0.2703`** | `0.6843` | **`0.1134`** | **`0.1391`** |
| **LR** | 2. Class Weight / ROS / RUS / SMOTE | `0.2659 ~ 0.2689` | `0.6828 ~ 0.6858` | `0.2205 ~ 0.2224` | `0.4518 ~ 0.4577` |
| **RF** | **1. Unweighted (Prior)** | **`0.2833`** | **`0.6954`** | **`0.1129`** | **`0.1390`** |
| **RF** | 2. Class Weight (Bal) | `0.2700` | `0.6904` | `0.1643` | `0.3588` |
| **RF** | 3–5. In-Fold ROS / RUS / SMOTE | `0.2555 ~ 0.2637` | `0.6828 ~ 0.6882` | `0.1395 ~ 0.2139` | `0.2739 ~ 0.4471` |

* **階段 4 鎖定策略**：本資料集屬 `6.14 : 1` 中度不平衡，實證顯示資料層級折內重抽樣 (`ROS`/`RUS`/`SMOTE`) 與過度類別加權不僅拉低 `PR-AUC`，更引發嚴重先驗機率偏移 (`Brier Score` 惡化 `23% ~ 96%`)。因此**正式捨棄資料層級重抽樣**，階段 4 採「**保留原始真實先驗分佈 (`Unweighted`) ＋ 驗證集高召回決策門檻 ($\tau$) 調校 ＋ 必要時事後機率校準**」。

---

## 6. 端到端前處理管線封裝與一致性驗證 (`03-06`)

為徹底杜絕訓練與推論不一致 (Training-Serving Skew)，`src/features.py` 將冪等決定性正規化 (`DeterministicInputSanitizer`)、12 項領域特徵建構 (`DomainFeatureBuilder`) 與統計型 `ColumnTransformer` 封裝為單一標準 `scikit-learn Pipeline`，僅於 `train_val.parquet` 擬合並序列化匯出：
* **推論輸入契約**：統一接收 `13` 項原始靜態白名單欄位 (`RAW_SERVING_INPUT_COLS`) $\to$ 輸出鎖定順序之 `37` 維特徵矩陣，前端 `app.py` 嚴禁手寫重複清洗公式。
* **序列化產物清冊 (`artifacts/`)**：`preprocessor.joblib` (`7.8 KB`，預設樹模型版)、`preprocessor_tree.joblib` (`7.8 KB`)、`preprocessor_linear.joblib` (`9.0 KB`)、`preprocessor_meta.json`。
* **端到端一致性驗證 (`End-to-End Parity Check`)**：於冷啟動批次 (`n = 200`) 與模擬 Streamlit 原始髒值單筆表單 (`n = 2`，含前後空白、`"Studio"`、`"Not specified"`、執照碼、未見社區與 `Hotel room`) 上比對記憶體管線與磁碟 `joblib.load()` 產物，4 組測試之最大絕對誤差全數為 **`0.0` (`4/4 PASS`)**，且管線不含任何重抽樣或非參數降維 (`t-SNE`/`UMAP`)。

---

## 7. 階段 3 產出視覺化圖表索引 (`outputs/figures/`，嚴格限訓練集繪製)

1. `03_02_fig1_numeric_distributions.png` — 訓練集 9 項連續數值特徵單變量分佈 (直方圖 + KDE)
2. `03_02_fig2_categorical_distributions.png` — 訓練集類別特徵頻率分佈與 1% 稀有警戒線
3. `03_02_fig3_correlation_heatmaps.png` — 訓練集數值特徵 Pearson 與 Spearman 相關熱力圖
4. `03_02_fig4_target_numeric_boxplots.png` — 關鍵數值特徵對目標類別分組盒鬚圖
5. `03_02_fig5_target_categorical_mi.png` — 類別次群體高風險率與 Mutual Information 排序圖
6. `03_03_fig1_skew_before_after.png` — 6 項嚴重右偏特徵轉換前後偏態改善對照圖
7. `03_04_fig1_fe_selection_pca_efficacy.png` — 特徵工程、選取與 PCA 5 折效度對照及解釋變異曲線
8. `03_04_fig2_top_feature_importance.png` — 5 折平均前 15 大特徵重要性 (原始 vs. 衍生特徵)
9. `03_05_fig1_imbalance_strategy_comparison.png` — 5 大不平衡處置策略 `PR-AUC` 與 `Brier Score` 對照圖
10. `03_05_fig2_calibration_shift_check.png` — 平均預測機率偏移與折外校準曲線 (Reliability Diagram)

---

## 8. 階段 3 快速放行檢核 (Stage 3 Sign-off)

* [x] **切分前決定性清洗零外洩**：切分前僅執行完全重複移除、無效目標分離、黑名單剔除、逐筆格式正規化與硬邊界檢查，未計算任何跨樣本統計量。
* [x] **統計型處理與特徵工程 100% 限訓練集擬合**：所有補值、99.5% 截尾、縮放、編碼、群組中位數、特徵選取與 PCA 評估皆嚴格於訓練折擬合，獨立測試集 (`data/processed/test_sealed/`) 維持絕對唯讀封存未觸碰。
* [x] **不平衡處置與機率校準決策有據**：已於折內實測對照 5 種策略並證實重抽樣引發先驗偏移，正式捨棄重抽樣並鎖定階段 4 採原始先驗搭配門檻調校與事後校準檢核。
* [x] **端到端管線與交付物齊備**：`docs/feature_engineering_log.md`、`src/features.py`、`artifacts/preprocessor.joblib`、固化切分資料集與 10 張訓練集圖表均已完成驗證並就緒。