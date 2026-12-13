# 階段 6 (06-02)：Streamlit 互動式原型建置與網路部署報告

> **文件狀態**：已定案 (已完成本機實測與 Streamlit Community Cloud 公開雲端部署驗證)  
> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **研究主題**：無評分與新上架房源品質風險預測  
> **線上公開原型網址**：[https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/](https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/)

---

## 1. Streamlit 互動介面功能分層實作 (`app.py`)

依據卡片 `06-02` 功能分層規範，於專案根目錄建置精簡清晰之 `app.py`，完整涵蓋「核心必備」與兩項「選配增強」模組：

| 功能層級 | 介面模組 | 實作細節與互動設計 |
| :---: | :--- | :--- |
| **核心必備** | **單筆特徵互動輸入表單 (Tab 1)** | 嚴格對照階段 1 鎖定之 $t_0$ 靜態白名單 (`13` 欄)，配置行政區與細分社區連動下拉選單 (自動帶入訓練集該社區中位數座標與定價參考)、`st.number_input` / `st.slider` 物理硬邊界限制與預設值，並以 `st.form` 包裝防止頻繁重跑；另內建三組簡報展示快速情境一鍵套用。 |
| **核心必備** | **推論結果與研究邊界展示 (側邊欄 + Tab 1 / Tab 3)** | 同步呈現預測高風險機率 $\hat{p}$、階段 4 鎖定決策門檻 `tau = 0.165` (`uncalibrated`)、二元判定結果與水平風險量尺；於側邊欄與 Tab 3 透明揭露階段 5 獨立盲測成績、行政區／定價公平性差距、冷啟動選擇偏誤及 `Attribution != Causality` 研究邊界警語。 |
| **選配增強** | **單筆即時 TreeSHAP 局部可解釋性圖表 (Tab 1)** | 銜接階段 5 (`05-03`) 可解釋性審查，於單筆評估下方即時呼叫 `src.inference.explain_single()` 繪製機率空間正負貢獻長條圖並附上 Top-8 明細表，直觀呈現基準機率推向最終預測之關鍵因子。 |
| **選配增強** | **批次 CSV 上傳推論 (Tab 2)** | 提供符合標準 13 欄規格之 CSV 範本一鍵下載 (`template_nyc_airbnb_t0.csv`)；支援使用者上傳多筆房源 CSV 呼叫 `src.inference.predict_batch()`，即時統計高風險預警筆數、繪製風險機率分佈直方圖並開放下載完整預測結果 CSV。 |

---

## 2. 架構防呆與雲端跨平臺相容設計

1. **前端零重複前處理邏輯 (Zero Training-Serving Skew)**：`app.py` 嚴格禁止手寫補值、縮放、編碼或衍生特徵公式，所有檢核與推論一律經由統一介面 `src/inference.py` 呼叫 `artifacts/best_model.joblib`。
2. **雲端記憶體單次快取 (`@st.cache_resource`)**：透過 `@st.cache_resource` 裝飾 `get_cached_bundle()`，確保總計僅 `183.4 KB` 之 `InferenceBundle` 僅於伺服器啟動時載入記憶體一次，避免反覆互動造成延遲或免費雲端容器 (`1 GB` RAM) 記憶體溢位。
3. **Linux 雲端圖表字型防呆**：網頁 UI 文字採用繁體中文由瀏覽器原生渲染；所有 Matplotlib 視覺化圖表 (風險量尺、TreeSHAP 水平長條圖、批次分佈直方圖) 座標軸與標題統一採用標準 ASCII 英文，徹底防範 Linux 雲端容器缺少中文字型產生方框亂碼。

---

## 3. GitHub 連動與 Streamlit Community Cloud 部署檢核

### 3.1 部署必要檔案與跨平臺相依套件驗證
| 檢核項目 | 實測確認結果 | 狀態 |
| :--- | :--- | :---: |
| **儲存庫與入口檔** | `Synments/nyc_airbnb_risk_v2.0` (`main` 分支，入口檔 `app.py`) | **PASS** |
| **核心模組與組態檔** | `src/inference.py`、`src/features.py`、`src/utils.py`、`configs/config.yaml` 完整入庫 | **PASS** |
| **輕量化序列化產物** | `artifacts/best_model.joblib` (`138.3 KB`)、`ui_reference_catalog.json` (`40.2 KB`)、`shap_background.joblib` (`4.9 KB`)，合計 `183.4 KB` (`< 0.2 MB`) | **PASS** |
| **跨平臺相依鎖定檔** | `requirements.txt` 由 `uv export --no-hashes --no-emit-project` 匯出，具環境標記且無 Windows 專屬衝突；Python 版本釘選 `3.12` | **PASS** |
| **零機密與零原始資料入庫** | `.gitignore` 確實生效，公開 GitHub 儲存庫未包含 `data/raw/`、`data/processed/` 或 `.env` | **PASS** |

### 3.2 雲端建置與冷啟動實測結果
* **部署平臺**：Streamlit Community Cloud (指定 Python `3.12`)。
* **公開網址**：`https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/`
* **跨環境可重現性實測**：本機 Windows 10 與雲端 Linux 容器皆成功載入 `artifacts/best_model.joblib` 與即時 TreeSHAP 引擎，單筆推論、快速範例切換、即時局部解釋圖表與批次 CSV 上傳下載全數正常運行無報錯。