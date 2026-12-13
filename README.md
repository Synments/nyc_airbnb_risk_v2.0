# NYC Airbnb Risk v2.0 — 無評分與新上架房源品質風險預測

本專案依循 **ML Universal SOP v3.0** 標準流程建置，以公開之紐約市 Airbnb 2024 年房源資料為研究基礎，聚焦於「無評分與新上架房源」之品質風險預測，已完成防外洩機器學習管線、獨立封存測試評估、SHAP 可解釋性審查與雲端互動式線上原型系統。

> **Streamlit 線上互動原型公開網址**：[https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/](https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/)

---

## 1. 原始資料來源與使用說明

* **資料集名稱**：Kaggle — New York Airbnb Open Data 2024 (`new_york_listings_2024.csv`)
* **合規與隔離原則**：為遵守第三方資料授權並避免 Git 儲存庫膨脹，原始資料與衍生資料皆透過 `.gitignore` 排除，不隨專案上傳至 GitHub。
* **本機還原方式**：自行至 Kaggle 下載 `new_york_listings_2024.csv`，放置於 `data/raw/` 目錄下，並建議將檔案屬性設為「唯讀 (Read-only)」，切勿使用 Excel 開啟存檔。
* **雲端運行說明**：線上原型僅依賴 `configs/` 與 `artifacts/` 中之輕量化序列化產物 (合計 `183.4 KB`，零原始個資)，無須 `data/` 目錄即可於 Streamlit Community Cloud 獨立運行。

---

## 2. 專案目錄結構

資料流向嚴格維持單向流動 (`data/raw/` -> `data/processed/` -> `artifacts/` -> `outputs/`、`docs/` -> `app.py`)：

```text
nyc_airbnb_risk_v2.0/
├── app.py                      # 階段 6 Streamlit 互動式線上原型主入口 (單筆/SHAP/批次 CSV)
├── configs/
│   └── config.yaml             # 集中式組態檔 (路徑、隨機種子、定案模型與鎖定門檻 tau=0.165)
├── data/
│   ├── raw/                    # 原始靜態資料 (唯讀隔離，Git 僅追蹤 .gitkeep)
│   └── processed/              # 切分與前處理衍生資料及 test_sealed/ (Git 僅追蹤 .gitkeep)
├── src/
│   ├── __init__.py             # 套件識別檔
│   ├── utils.py                # 跨平臺路徑解析、組態讀取、全域隨機種子與輕量斷言檢核
│   ├── features.py             # 階段 3 端到端防外洩前處理與 37 維特徵工程封裝模組
│   ├── inference.py            # 階段 6 統一推論介面、t0 輸入防呆護欄與即時 TreeSHAP 引擎
│   └── ...                     # 階段 2~5 稽核、訓練、調校、獨立盲測與 XAI 腳本
├── artifacts/
│   ├── best_model.joblib       # 端到端定案模型產物 (SoftBlend XGB+LGB, 138.3 KB)
│   ├── best_model_meta.json    # 模型超參數、輸入契約與套件版本元資料
│   ├── ui_reference_catalog.json # 行政區／社區選單與中位數預設參考表 (40.2 KB)
│   └── shap_background.joblib  # 100 筆匿名編碼 TreeSHAP 背景矩陣 (4.9 KB)
├── outputs/
│   ├── experiment_log.csv      # 階段 4 跨模型結構化實驗紀錄總表 (18 筆)
│   └── figures/                # 階段 2~5 發表級診斷與 XAI 視覺化圖表
├── docs/                       # 階段 1~6 正式分析報告 (直接對應研究報告各章節)
├── .gitignore                  # 排除原始資料、衍生資料、.venv、快取與機密憑證
├── .python-version             # 釘選 Python 3.12
├── pyproject.toml              # 專案核心套件宣告
├── uv.lock                     # 跨平臺精確套件鎖定檔
├── requirements.txt            # 供 Streamlit Community Cloud 讀取之跨平臺相依清單
├── CHANGELOG.md                # 階段里程碑變更紀錄
└── README.md                   # 專案總覽與環境啟動說明
```

---

## 3. 開發環境與定案模型規格摘要

| 項目 | 規格與實測成果 |
| :--- | :--- |
| **Python 與環境工具** | `Python 3.12` (`uv` 虛擬環境隔離於 `.venv/`) |
| **全域隨機種子與運算** | `random_seed: 42`、`n_jobs: 2` (本機 4 核心 / 8 GB RAM 安全上限) |
| **最終定案架構** | `SoftBlend (0.5 XGBoost + 0.5 LightGBM)` + 37 維端到端防外洩前處理管線 |
| **驗證集鎖定後處理** | `uncalibrated` ｜ 固定決策門檻 `decision_threshold = 0.165` |
| **獨立測試集盲測成績 (`n = 3,402`)** | `PR-AUC = 0.2713`、`ROC-AUC = 0.7169`、`Brier = 0.11218`、`Recall@0.165 = 54.20%` |

---

## 4. 環境建置與快速啟動指令

### (1) 還原專案虛擬環境與相依套件
於專案根目錄執行以下指令，即可自動建立 `.venv` 並還原 `uv.lock` 鎖定之完整環境：

```powershell
uv sync
```

### (2) 執行環境重現性與推論防呆自檢
驗證組態檔、隨機種子重現性與 7 項統一推論護欄自檢：

```powershell
uv run python -m src.utils
uv run python -m src.inference
```

### (3) 本機啟動 Streamlit 互動式原型網頁
```powershell
uv run streamlit run app.py
```