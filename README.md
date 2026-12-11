# NYC Airbnb Risk v2.0 — 無評分與新上架房源品質風險預測

本專案依循 **ML Universal SOP v3.0** 標準流程建置，以公開之紐約市 Airbnb 2024 年房源資料為研究基礎，聚焦於「無評分與新上架房源」之品質風險預測，最終將完成可重現之機器學習管線、學術研究報告與線上互動式原型系統。

> **Streamlit 線上互動原型網址**：*(待階段 6 部署完成後補入)*

---

## 1. 原始資料來源與使用說明

* **資料集名稱**：Kaggle — New York Airbnb Open Data 2024 (`new_york_listings_2024.csv`)
* **合規與隔離原則**：為遵守第三方資料授權並避免 Git 儲存庫膨脹，原始資料與衍生資料皆透過 `.gitignore` 排除，不隨專案上傳至 GitHub。
* **本機還原方式**：請自行至 Kaggle 下載 `new_york_listings_2024.csv`，放置於 `data/raw/` 目錄下，並建議將檔案屬性設為「唯讀 (Read-only)」，切勿使用 Excel 開啟存檔。

---

## 2. 專案目錄結構

資料流向嚴格維持單向流動 (`data/raw/` → `data/processed/` → `artifacts/` → `outputs/`、`docs/`)：

```text
nyc_airbnb_risk_v2.0/
├── configs/
│   └── config.yaml             # 集中式組態檔 (相對路徑、隨機種子、切分與運算參數)
├── data/
│   ├── raw/                    # 原始靜態資料 (唯讀隔離，Git 僅追蹤 .gitkeep)
│   └── processed/              # 切分與前處理衍生資料 (Git 僅追蹤 .gitkeep)
├── src/
│   ├── __init__.py             # 套件識別檔
│   └── utils.py                # 跨平臺路徑解析、組態讀取、全域隨機種子與輕量斷言檢核
├── artifacts/                  # 序列化模型與前處理管線產物
├── outputs/
│   └── figures/                # 實驗紀錄與報告圖表
├── docs/                       # 階段 1 至階段 6 分析文件
├── .gitignore                  # 排除原始資料、衍生資料、.venv、快取與機密憑證
├── .python-version             # 釘選 Python 3.12
├── pyproject.toml              # 專案核心套件宣告
├── uv.lock                     # 跨平臺精確套件鎖定檔
├── requirements.txt            # 供 Streamlit Community Cloud 讀取之跨平臺相依清單
├── CHANGELOG.md                # 階段里程碑變更紀錄
└── README.md                   # 專案總覽與環境啟動說明
```

---

## 3. 開發環境與本機硬體規格

| 項目 | 規格與設定 |
| :--- | :--- |
| **Python 版本** | `Python 3.12` (`CPython 3.12.16` 64-bit) |
| **環境管理工具** | `uv` (`0.13.9`)，虛擬環境隔離於 `.venv/` |
| **作業系統與開發工具** | Windows 10 專業版、VS Code、Git `2.56.0` |
| **本機硬體規格** | CPU 4 邏輯核心 / 總記憶體 8 GB |
| **平行運算安全上限** | `n_jobs: 2` (設定於 `configs/config.yaml`，保留系統緩衝資源) |
| **全域隨機種子** | `random_seed: 42` (固定重現用，嚴禁挑選種子) |

---

## 4. 環境建置與快速啟動指令

### (1) 還原專案虛擬環境與相依套件
於專案根目錄執行以下指令，即可自動建立 `.venv` 並還原 `uv.lock` 鎖定之完整環境：

```powershell
uv sync
```

### (2) 執行環境重現性與組態自檢
驗證 `configs/config.yaml` 讀取、隨機種子鎖定、輕量斷言函式與原始資料相對路徑定位：

```powershell
uv run python -m src.utils
```

*(預期輸出：`OK | nyc_airbnb_risk_v2.0 | seed: 42 | r1==r2: True (0.37454) | raw_exists: True`)*