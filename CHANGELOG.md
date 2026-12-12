# Changelog

本檔案依循精簡里程碑原則，僅於階段切換、資料定義變更或模型重大調整時留存紀錄。

## [Stage 2] - 2026-12-12

### Added

* 完成原始資料唯讀載入驗證與結構化資料字典 (`02-01`)：以 `src/data_inspection.py` 確認 `new_york_listings_2024.csv` (`20,758` 筆 x `22` 欄、`4.24 MB`、`UTF-8`)，建立 `docs/02_data_dictionary.md` 並將真實英文欄位名稱 (`host_id` 與 13 項白名單特徵) 同步回寫至 `configs/config.yaml`。
* 完成切分前結構與品質健檢 (`02-02`)：以 `src/pre_split_audit.py` 在嚴守零數值統計量外洩前提下，產出 5+1 張合規品管圖表 (`outputs/figures/02_02_fig1..fig6.png`)，揭露 `rating` 前後空白與 `New`、`baths` 之 `Not specified`、`bedrooms` 之 `Studio` 等隱藏病灶；依 `53.63%` 多房源群組重疊與 `14.00%` 正類佔比實證鎖定階段 3 採用 `StratifiedGroupKFold`，維持 `rating < 4.5` 門檻並回寫組態檔。
* 完成目標變數品質審查與外洩排查 (`02-03`)：以 `src/target_leakage_audit.py` 產出純目標分佈圖 (`02_03_fig1_target_rating_dist.png`)，確認類別不平衡比為 `6.15 : 1` 與 `99.96%` 標籤成熟度；實證抓出 `name` 欄位 `82.69%` (`17,165` 筆) 內嵌 `★` 星等評分屬直接目標外洩並強制隔離，完成全 22 欄零遺漏歸類。
* 彙整產出階段 2 必要交付物資料字典與切分前品質健檢報告 (`docs/data_audit_eda.md`)，完成階段 2 總驗收。

## [Stage 1] - 2026-12-12

### Added

* 完成研究問題形式化與任務定義 (`01-01`)：鎖定監督式二元分類任務、單一房源樣本粒度與目標變數 `is_high_risk` ($\text{rating} < 4.5$)。
* 完成預測邊界與資料可用性盤點 (`01-02`)：鎖定純冷啟動預測時間點 ($t_0$)、靜態特徵白名單與事後評論黑名單、房東群組隔離鍵，並對齊階段 6 Streamlit 互動推論與行政區／價格帶公平性切片。
* 完成評估指標與基準線規劃 (`01-03`)：事前鎖定 `PR-AUC` 為唯一主要指標、`Brier Score` 與 `ROC-AUC` 為輔助指標，並規劃三層遞進對照基準線。
* 彙整產出階段 1 必要交付物研究問題規格書 (`docs/problem_formulation.md`)，同步更新 `configs/config.yaml` (補齊排除欄位清單骨架與階段狀態)，完成階段 1 總驗收。

## [Stage 0] - 2026-12-12

### Added

* 完成專案目錄骨架建置 (`data/raw/`、`data/processed/`、`configs/`、`src/`、`artifacts/`、`outputs/figures/`、`docs/`) 與原始資料 `new_york_listings_2024.csv` 唯讀隔離。
* 建立 `.gitignore` 隔離原始資料、衍生資料、`.venv/` 與快取，並完成本機 Git 與 GitHub (`nyc_airbnb_risk_v2.0`) 連動。
* 以 `uv` 建立獨立的 `Python 3.12` 虛擬環境，依漸進式原則鎖定 9 項核心套件並產出 `pyproject.toml`、`uv.lock` 與支援 Streamlit Cloud 的跨平臺 `requirements.txt`。
* 建立集中式組態檔 `configs/config.yaml` (`random_seed: 42`、`n_jobs: 2`) 與共用工具模組 `src/utils.py`，並通過重現性與跨平臺相對路徑自檢。
* 補齊 `README.md` 與 `CHANGELOG.md`，完成階段 0 必要交付物總驗收。