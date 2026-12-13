# 階段 6 (06-01)：推論產物整合與輸入檢核規格書

> **文件狀態**：已定案 (依據 `src/inference.py` 執行 7 項整合與防呆單元測試全數通過)  
> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **研究主題**：無評分與新上架房源品質風險預測  
> **防 Training-Serving Skew 聲明**：本模組將欄位檢核、端到端前處理轉換、軟投票機率推論、固定門檻判定 (`decision_threshold = 0.165`) 與即時單筆 TreeSHAP 解釋完全封裝於 `src/inference.py`；階段 6 Streamlit 網頁前端 (`app.py`) 僅負責介面互動與呼叫此統一介面，嚴禁於前端手寫任何重複補值、縮放、編碼或衍生特徵公式。

---

## 1. 統一推論介面與邏輯解耦架構 (`src/inference.py`)

為確保階段 5 離線評估與階段 6 線上服務 100% 一致，所有定案產物統一透過 `InferenceBundle` 與五個標準函式對外提供服務：

| 介面函式 | 核心職責與設計規範 |
| :--- | :--- |
| `load_inference_bundle()` | 一次性讀取 `configs/config.yaml`、`artifacts/best_model.joblib`、`best_model_meta.json`、`ui_reference_catalog.json` 與 `shap_background.joblib`，供 Streamlit `@st.cache_resource` 單次載入快取 |
| `validate_and_align_input()` | 依階段 1 $t_0$ 靜態白名單核對 13 欄完整性、強制對齊訓練欄位順序、檢查階段 2 物理硬邊界與合法類別；違規時拋出結構化 `InputValidationError`，遇未見社區或極端邊界時回傳友善警語 |
| `predict_single()` | 執行單筆新上架房源推論，嚴格套用階段 4 鎖定門檻 `tau = 0.165` (`uncalibrated`)，輸出風險機率、二元風險判定、展示用風險分級、推論延遲與防呆警語 |
| `predict_batch()` | 執行批次上傳房源表單檢核與整批推論，附加 `risk_probability`、`is_high_risk`、`risk_decision` 與 `locked_threshold` 欄位 |
| `explain_single()` | 於機率空間即時計算 `0.5 * TreeSHAP(XGB) + 0.5 * TreeSHAP(LGB)`，回傳基準期望值、重建機率與前 $K$ 大推升／抑制風險因子 |

---

## 2. 依據 $t_0$ 規格之輸入檢核與防呆護欄 (`Input Guardrails`)

嚴格對照階段 1 (`01-02`) 鎖定之純冷啟動預測時間點 ($t_0$) 與階段 2 (`02-01`) 資料字典硬邊界，於資料進入前處理管線前執行多層防呆檢核：

| 檢核類別 | 鎖定規格與防呆處理規則 |
| :--- | :--- |
| **13 欄名稱與順序對齊** | 強制核對 `RAW_SERVING_INPUT_COLS` (`neighbourhood_group`, `neighbourhood`, `latitude`, `longitude`, `room_type`, `price`, `minimum_nights`, `calculated_host_listings_count`, `availability_365`, `license`, `bedrooms`, `beds`, `baths`)，亂序輸入自動依訓練順序重排 |
| **合法類別檢核** | `neighbourhood_group` 限定紐約五大行政區；`room_type` 限定 Airbnb 4 類標準房型；`license` 空值安全預設為 `No License`，原始註冊碼留由管線冪等收斂為 `Registered` |
| **物理硬邊界檢核 (`HARD_BOUNDS`)** | `latitude` `[40.45, 40.95]`、`longitude` `[-74.30, -73.65]`、`price` `[1, 50000]`、`minimum_nights` `[1, 1250]`、`calculated_host_listings_count` `[1, 1000]`、`availability_365` `[0, 365]`、`bedrooms` `[0, 20]`、`beds` `[0, 50]`、`baths` `[0, 20]` |
| **混合格式與未知值安全降級** | 相容 `"Studio"` (由管線解析為 `0` 並標記 `is_studio=1`) 與 `"Not specified"` (由管線以訓練集中位數補值)；未見細分社區安全降級為稀有／先驗估計並回傳提示警語，確保推論不中斷 |

---

## 3. 雲端輕量化產物與記憶體快取規劃 (Streamlit Community Cloud Ready)

因免費雲端平臺 (Streamlit Community Cloud) 僅由 GitHub 儲存庫建置，不含受 `.gitignore` 排除之 `data/` 目錄，且單一容器記憶體上限約 `1 GB` RAM，`src/inference.py` 匯出極輕量、完全去識別化之雲端輔助產物並搭配 `@st.cache_resource` 單次載入：

| 雲端推論產物路徑 | 功能角色 | 磁碟大小 (KB) | 雲端相容性檢核 |
| :--- | :--- | :---: | :---: |
| `artifacts/best_model.joblib` | 階段 3 端到端前處理管線 + 階段 4 `SoftBlend (XGB+LGB)` 模型 | `138.3 KB` | 遠低於 GitHub 100 MB 上限 |
| `artifacts/ui_reference_catalog.json` | 行政區對應社區下拉選單與中位數座標／定價預設表 (零原始個資) | `40.2 KB` | 零 `data/` 依賴 |
| `artifacts/shap_background.joblib` | 100 筆訓練集分層抽樣之匿名編碼 TreeSHAP 背景矩陣 (`float32`) | `4.9 KB` | 零 `data/` 依賴 |
| **雲端推論產物總體積** | **全套線上推論與即時 XAI 所需靜態產物合計** | **`183.4 KB`** | **PASS (< 0.2 MB)** |

---

## 4. 7 項推論整合與防呆單元自檢結果 (`uv run python -m src.inference`)

| 測試編號與項目 | 預期行為 | 實測結果 | 狀態 |
| :--- | :--- | :--- | :---: |
| `T1. Standard Single Input` | 輸出合法機率與鎖定門檻標籤 | `Prob=0.1689, y=1, 258.77ms` | **PASS** |
| `T2. Dirty High-Risk + Unseen Geo` | 容錯解析原始髒值、降級未見社區並發出警語 | `Prob=0.3520, y=1, Warn=1` | **PASS** |
| `T3. Registered Safe Listing` | 冪等收斂執照碼並判定低風險 | `Prob=0.0235, y=0` | **PASS** |
| `T4. Guardrail: Missing Column` | 缺少必要欄位時拋出 `InputValidationError` | `Caught (1 error)` | **PASS** |
| `T5. Guardrail: Hard Bounds` | 一次攔截負定價、越界經緯度、非法行政區與天數 | `Caught (4 errors)` | **PASS** |
| `T6. Batch + Shuffled Columns` | 13 欄反序批次輸入自動重排且與單筆推論零誤差 | `3 rows OK, Warns=1` | **PASS** |
| `T7. Realtime Single TreeSHAP` | 機率空間即時單筆 SHAP 重建誤差 `< 0.002` | `Err=0.00000, 1547.5ms` | **PASS** |

---

## 5. 邊界防護守則檢核

* [x] **前端零重複前處理邏輯**：所有清洗、衍生特徵、編碼與補值皆封裝於 `artifacts/best_model.joblib` 並經 `src/inference.py` 統一呼叫。
* [x] **嚴格沿用階段 4 鎖定門檻**：推論模組動態讀取 `configs/config.yaml` 中鎖定之 `decision_threshold = 0.165` (`uncalibrated`)，不於部署端任意修改。
* [x] **零原始資料外流**：雲端輔助產物僅含彙整中位數與匿名編碼矩陣，不含任何 `id`、`host_id` 或原始測試集樣本。