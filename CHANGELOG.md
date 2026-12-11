# Changelog

本檔案依循精簡里程碑原則，僅於階段切換、資料定義變更或模型重大調整時留存紀錄。

## [Stage 0] - 2026-12-12
### Added
- 完成專案目錄骨架建置 (`data/raw/`、`data/processed/`、`configs/`、`src/`、`artifacts/`、`outputs/figures/`、`docs/`) 與原始資料 `new_york_listings_2024.csv` 唯讀隔離。
- 建立 `.gitignore` 隔離原始資料、衍生資料、`.venv/` 與快取，並完成本機 Git 與 GitHub (`nyc_airbnb_risk_v2.0`) 連動。
- 以 `uv` 建立獨立的 `Python 3.12` 虛擬環境，依漸進式原則鎖定 9 項核心套件並產出 `pyproject.toml`、`uv.lock` 與支援 Streamlit Cloud 的跨平臺 `requirements.txt`。
- 建立集中式組態檔 `configs/config.yaml` (`random_seed: 42`、`n_jobs: 2`) 與共用工具模組 `src/utils.py`，並通過重現性與跨平臺相對路徑自檢。
- 補齊 `README.md` 與 `CHANGELOG.md`，完成階段 0 必要交付物總驗收。