# 階段 3 (03-03)：防外洩統計型清洗與資料轉換規格書

> **文件狀態**：已定案 (依據 `src/preprocessing.py` 於訓練集執行 5 折 `StratifiedGroupKFold` 壓力測試通過)  
> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **研究主題**：無評分與新上架房源品質風險預測  
> **防外洩聲明**：所有跨樣本統計參數 (中位數補值常數、99.5% 分位數截尾上限、縮放參數、類別頻率表與平滑目標編碼) 一律封裝於 `scikit-learn` Estimator / `ColumnTransformer` 管線中，嚴格遵守僅於訓練折呼叫 `.fit()`、驗證折與測試集單向呼叫 `.transform()` 之鐵律，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。

---

## 1. 雙軌演算法適配管線架構

依據演算法對特徵尺度的數學敏感度，`src/preprocessing.py` 提供兩組輸出維度完全對齊 (`25` 維) 之防外洩前處理管線工廠：

| 管線工廠函式 | 適用演算法家族 | 輸出維度 | 數值特徵處置 | 類別特徵處置 |
| :--- | :--- | :---: | :--- | :--- |
| **`build_linear_preprocessor()`** | 線性／距離敏感型模型 (如 Logistic Regression) | `25` 維 | 6 項嚴重右偏特徵：中位數補值 $\to$ 99.5% 截尾 (`QuantileClipper`) $\to$ `log1p` $\to$ `RobustScaler`；<br>3 項對稱／地理特徵：中位數補值 $\to$ `StandardScaler` | 低基數 3 欄 (`neighbourhood_group`, `room_type`, `license`)：One-Hot (`handle_unknown="ignore"`)；<br>高基數 `neighbourhood`：折內頻率／稀有標記 (`RareFrequencyEncoder`) ＋ 折外平滑目標編碼 (`TargetEncoder`) ＋ `StandardScaler` |
| **`build_tree_preprocessor()`** | 樹狀集成模型 (如 Random Forest / LightGBM) | `25` 維 | 維持原尺度不變性，僅執行訓練集中位數補值 (`SimpleImputer`) | 低基數 3 欄採 One-Hot；高基數 `neighbourhood` 採折內頻率／稀有標記 ＋ 折外平滑目標編碼 (不額外縮放) |

---

## 2. 統計型清洗與類別編碼設計決策

### 2.1 缺失值補值策略
* 經 `03-02` 診斷，訓練集僅 `baths` 存在 `7` 筆 (`0.051%`) 缺失且屬完全隨機缺失 (MCAR)。
* 全體數值特徵於管線內統一採用訓練折中位數 (`SimpleImputer(strategy="median")`) 填補，兼顧防偏態干擾與未來推論端遇意外空值之容錯能力。

### 2.2 統計離群值處置 (Winsorization / Clipping)
* 針對 `03-02` 檢出之 6 項嚴重右偏特徵 (`price`, `minimum_nights`, `calculated_host_listings_count`, `bedrooms`, `beds`, `baths`)，於線性模型管線內套用自訂 `QuantileClipper(lower_quantile=0.0, upper_quantile=0.995)`。
* **不刪除樣本原則**：僅以訓練集 99.5% 分位數將極端上尾壓平，保留真實高價／長租樣本而不扭曲母體結構。

### 2.3 嚴重右偏特徵轉換前後偏態改善實測 (訓練集 `n = 13,604`)
視覺對照圖見 `outputs/figures/03_03_fig1_skew_before_after.png`：

| 特徵名稱 | 轉換前偏態 (Skew) | 截尾 + `log1p` + `RobustScaler` 後偏態 | 訓練集 99.5% 截尾上限 |
| :--- | :---: | :---: | :---: |
| `price` | `76.54` | **`0.50`** | `1,339.4` |
| `minimum_nights` | `16.51` | **`-1.80`** | `180.0` |
| `calculated_host_listings_count` | `5.88` | **`1.97`** | `256.0` |
| `bedrooms` | `2.02` | **`-0.07`** | `5.0` |
| `beds` | `4.84` | **`1.23`** | `8.0` |
| `baths` | `5.62` | **`2.06`** | `4.0` |

### 2.4 類別編碼與領域特例保留
* **低基數類別特例保留 (`room_type`)**：完整保留 4 類房型執行 One-Hot 編碼，**特例不將 `Hotel room` (`0.64%`，高風險率 `35.6%`) 合併至 `Other`**，並於壓力測試中以程式斷言驗證 `Hotel room` 獨立欄位存在 (`PASS`)。
* **高基數 `neighbourhood` (`214` 類) 雙軌防外洩編碼**：
  1. `RareFrequencyEncoder(min_freq=0.01)`：於訓練折內計算相對頻率 (未知社區填 `0.0`) 與稀有／未知二元旗標 (`< 1%` 或未見過皆標記為 `1.0`)。
  2. `TargetEncoder(target_type="binary", smooth="auto", cv=StratifiedKFold(5, shuffle=True, random_state=42))`：透過折外平滑化機制將高基數社區風險傾向壓縮為單一數值維度，兼顧防目標外洩與防維度爆炸。

---

## 3. 5 折 `StratifiedGroupKFold` 防外洩壓力測試結果

於訓練／驗證集 (`n = 13,604`) 內執行 5 折 `StratifiedGroupKFold`，每折僅於訓練折呼叫 `.fit_transform()`，驗證折單向呼叫 `.transform()`：

| Fold | 訓練折筆數 | 驗證折筆數 | 驗證折未見社區數 | 線性管線維度 | 樹管線維度 | 零 `NaN`/`Inf` 檢核 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `10,883` | `2,721` | `2` | `25` | `25` | **PASS** |
| 2 | `10,883` | `2,721` | `6` | `25` | `25` | **PASS** |
| 3 | `10,883` | `2,721` | `1` | `25` | `25` | **PASS** |
| 4 | `10,885` | `2,719` | `1` | `25` | `25` | **PASS** |
| 5 | `10,882` | `2,722` | `5` | `25` | `25` | **PASS** |

* **跨折一致與容錯結論**：即使每折驗證集皆實際遭遇 `1 ~ 6` 個訓練折未曾出現之細分社區，兩組管線皆穩定輸出 `25` 維且特徵名稱與順序 100% 一致，全程零報錯、零 `NaN`、零 `Inf`。

---

## 4. 邊界防護守則檢核

* [x] **母數參數絕對隔離**：補值中位數、截尾門檻、縮放參數、頻率字典與平滑目標編碼表皆僅於訓練折 `.fit()` 擬合固化。
* [x] **零觸碰封存測試集**：全模組未載入 `data/processed/test_sealed/` 內任何檔案。
* [x] **推論一致性就緒**：所有轉換邏輯封裝於標準 `scikit-learn` 管線，可直接銜接階段 3 (`03-04`) 特徵工程與階段 6 Streamlit 推論序列化產物。