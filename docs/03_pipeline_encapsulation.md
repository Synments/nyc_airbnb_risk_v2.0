# 階段 3 (03-06)：前處理管線封裝與端到端一致性規格書

> **文件狀態**：已定案 (依據 `src/features.py` 擬合序列化與端到端一致性斷言驗證通過)  
> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **研究主題**：無評分與新上架房源品質風險預測  
> **防外洩聲明**：本模組所有序列化前處理管線產物皆嚴格僅使用訓練／驗證集 (`data/processed/train_val.parquet`, `n = 13,604`) 擬合匯出，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。

---

## 1. 單一事實來源與端到端封裝架構 (Single Source of Truth)

為徹底杜絕訓練與推論不一致 (Training-Serving Skew)，`src/features.py` 將階段 3 全部決定性清洗 (`03-01`)、領域特徵建構 (`03-04`) 與防外洩統計型轉換 (`03-03`) 串聯封裝為單一標準 `scikit-learn Pipeline`，供階段 4 模型訓練、階段 5 獨立測試評估與階段 6 Streamlit 線上原型共同呼叫：

```text
原始 13 項靜態白名單輸入 (RAW_SERVING_INPUT_COLS)
  │
  ▼  Step 1: DeterministicInputSanitizer (冪等決定性輸入正規化)
     - 清除字串前後空白與控制字元
     - license 收斂為 3 類狀態 (No License / Exempt / Registered)
     - bedrooms 解析 'Studio' -> 0.0 並衍生 is_studio
     - baths 解析 'Not specified' -> NaN；檢核物理硬邊界
  │
  ▼  Step 2: DomainFeatureBuilder (12 項領域特徵建構，群組中位數限訓練集擬合)
     - 法規與營運旗標 (5 項)、群組相對定價 (2 項)、規格商數 (4 項)、中城距離 (1 項)
  │
  ▼  Step 3: ColumnTransformer (防外洩統計型前處理)
     - Tree 版：訓練集中位數補值 (維持原尺度) + One-Hot + 折內頻率／折外平滑目標編碼
     - Linear 版：中位數補值 + 99.5% 截尾 + log1p + 縮放 + One-Hot + 高基數雙軌編碼
  │
  ▼
標準化 37 維特徵矩陣 (零 NaN / 零 Inf，欄位名稱與順序 100% 鎖定)
```

* **冪等前端入口設計 (`DeterministicInputSanitizer`)**：無論輸入資料為已清洗之 `train_val.parquet` 或階段 6 Streamlit 網頁表單原始字典，通過該轉換器皆輸出 100% 一致之 14 欄中間結構，前端 `app.py` 嚴禁另外手寫重複清洗或衍生公式。
* **避開 `__main__` 序列化陷阱**：匯出序列化物件時強制透過模組路徑 (`src.features`) 實例化轉換器，確保未來於其他腳本或雲端部署環境執行 `joblib.load()` 時不發生類別路徑解析錯誤。

---

## 2. 推論輸入契約與序列化產物清冊 (`artifacts/`)

### 2.1 階段 6 Streamlit 唯一標準原始輸入契約 (13 欄)
`neighbourhood_group`、`neighbourhood`、`latitude`、`longitude`、`room_type`、`price`、`minimum_nights`、`calculated_host_listings_count`、`availability_365`、`license`、`bedrooms`、`beds`、`baths`。

### 2.2 序列化產物清冊
| 產物檔案路徑 | 用途與架構定位 | 磁碟大小 | 輸出維度 |
| :--- | :--- | :---: | :---: |
| `artifacts/preprocessor.joblib` | 預設主線前處理管線 (對應樹模型版，供階段 6 快速載入) | `7.8 KB` | `37` 維 |
| `artifacts/preprocessor_tree.joblib` | 樹狀集成模型專用前處理管線 (維持數值原尺度不變性) | `7.8 KB` | `37` 維 |
| `artifacts/preprocessor_linear.joblib` | 線性／距離敏感模型專用前處理管線 (含截尾、`log1p` 與縮放) | `9.0 KB` | `37` 維 |
| `artifacts/preprocessor_meta.json` | 原始 13 欄輸入契約、37 維輸出特徵名稱清單與套件版本元資料 | `~2 KB` | - |

---

## 3. 端到端一致性驗證結果 (End-to-End Parity Check)

於全程零觸碰獨立封存測試集之前提下，採用「冷啟動母體批次抽樣 (`n = 200`)」與「模擬 Streamlit 前端原始髒值表單 (`n = 2`，含前後空白、`"Studio"`、`"Not specified"`、個別執照字號、未見社區與 `Hotel room`)」進行記憶體管線 vs. 磁碟 `joblib.load()` 反序列化產物之逐元素比對：

| 測試情境 | 管線類型 | 測試筆數 | 輸出維度 | 最大絕對誤差 (`Max_Abs_Diff`) | 欄位順序與數值一致性 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Cold-Start Batch (n=200)` | Tree Pipeline | `200` | `37` | **`0.0`** | **PASS** |
| `Cold-Start Batch (n=200)` | Linear Pipeline | `200` | `37` | **`0.0`** | **PASS** |
| `Streamlit Raw Mock (n=2)` | Tree Pipeline | `2` | `37` | **`0.0`** | **PASS** |
| `Streamlit Raw Mock (n=2)` | Linear Pipeline | `2` | `37` | **`0.0`** | **PASS** |

---

## 4. 邊界防護守則檢核 (Boundary Rules)

* [x] **100% 端到端一致性通過**：四組批次與單筆原始髒值測試之記憶體與序列化產物輸出完全相同 (`Max_Abs_Diff = 0.0`)，且零 `NaN`、零 `Inf`。
* [x] **推論管線零重抽樣汙染**：依卡片 `03-05` 實證決議，本專案正式捨棄資料層級重抽樣 (`SMOTE`/`ROS`/`RUS`)，推論管線維持純粹轉換邏輯。
* [x] **嚴禁混入非參數降維**：推論管線絕不包含 `t-SNE` 或 `UMAP`，並已依 `03-04` 效度對照捨棄 `PCA`。
* [x] **零觸碰獨立封存測試集**：全程僅於 `data/processed/train_val.parquet` 擬合，`data/processed/test_sealed/` 維持唯讀封存狀態。