# Changelog

本檔案依循精簡里程碑原則，僅於階段切換、資料定義變更或模型重大調整時留存紀錄。

## [Stage 6] - 2026-12-13

### Added

* 完成統一推論呼叫介面與依據 $t_0$ 規格之多層輸入防呆護欄 (`06-01`)：建立 `src/inference.py` 整合 `artifacts/best_model.joblib` (`138.3 KB`)、`artifacts/best_model_meta.json` 與 `configs/config.yaml` 鎖定門檻 `decision_threshold = 0.165` (`uncalibrated`)，匯出零 `data/` 依賴之雲端輔助產物 `artifacts/ui_reference_catalog.json` (`40.2 KB`) 與 `artifacts/shap_background.joblib` (`4.9 KB`)，合計雲端推論包僅 `183.4 KB`，並通過 7 項整合、防呆與即時 TreeSHAP 單元測試 (`7/7 PASS`，重建誤差 `0.00000`)，撰寫規格書 `docs/06_inference_and_validation.md`。
* 完成 Streamlit 互動式線上原型建置與免費雲端部署 (`06-02`)：建置根目錄入口 `app.py` (採用 `@st.cache_resource` 資源快取、`st.form` 防重跑表單、單筆風險量尺與即時 TreeSHAP 正負貢獻圖、批次 CSV 上傳下載及研究邊界透明揭露)，透過 GitHub 連動與跨平臺 `requirements.txt` (`Python 3.12`) 成功部署至 Streamlit Community Cloud ([https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/](https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/))，完成冷啟動跨環境實測並更新 `README.md` 與 `docs/06_deployment_and_prototype.md`。
* 完成離線與線上推論一致性驗證 (`06-03`)：以 `src/verify_golden_samples.py` 自獨立測試集嚴選 8 筆去識別化黃金樣本 (`GS_01` ~ `GS_08`，涵蓋高低風險、緊鄰門檻 `0.1652` vs. `0.1649` 兩側、缺失字串、未見社區與高價套房邊界)，實證本機離線端與雲端線上原型達到 **`100% (8/8)` 分類一致**且最大機率誤差 **`0.00e+00`** (`Zero Training-Serving Skew`)。
* 完成階段 6 必要交付物清冊、全專案報告章節歸檔總表 (`docs/project_final_archive.md`) 與結案總驗收 (`06-04`)，正式完成整套 ML Universal SOP v3.0 研究與原型驗證流程。

## [Stage 5] - 2026-12-13

### Added

* 完成獨立測試集單次解封唯讀最終評估 (`05-01`)：以 `src/evaluate_test.py` 首度唯讀解封 `data/processed/test_sealed/test.parquet` (`3,402` 筆、`2,160` 位全新未見房東，跨集房東與房源交集皆為 `0`)，直接載入階段 4 定案產物 `artifacts/best_model.joblib` 與鎖定門檻 `decision_threshold = 0.165` (`uncalibrated`) 執行單次推論；取得 `PR-AUC = 0.2713` (`Boot CI95: [0.2394, 0.3074]`, 判定 `STABLE`)、`ROC-AUC = 0.7169`、`Brier = 0.11218`、`ECE = 0.01818` 及 `Recall@0.165 = 54.20%` (`Precision = 26.27%`, `Alert Rate = 28.87%`)，全程嚴守零反向調校原則。
* 完成誤差案例拆解、敏感屬性公平性審計與冷啟動選擇偏誤揭露 (`05-02`)：以 `src/error_and_subgroup_analysis.py` 量化行政區 (`DPD = 32.52%`, `EOD = 44.20%`) 與定價區間 (`DPD = 30.80%`, `FPR Diff = 32.70%`) 公平性差距；歸納三大結構性失效成因 (`FN` 落於 `[4.4, 4.5)` 邊界 `32.57%`、未觀測軟性營運因子缺失、`FP` 商業代管／豁免佔 `50.69%`)，並量化無評分冷啟動池商業代管佔比 (`33.66%`) 所致之 `+17.51%` 預警率偏移。
* 完成全域與局部模型可解釋性審查 (`05-03`)：漸進補裝 `shap` 並更新跨平臺 `requirements.txt`；以 `src/explainability.py` 計算原始 13 欄置換特徵重要性 (`neighbourhood`、`license`、`availability_365` 居前三)、4 項核心特徵 1D PDP 與機率空間精確 `SoftBlend` TreeSHAP (`Max_Err = 0.000643 PASS`)，確認無殘留外洩或異常捷徑 (`Top1 = 15.71%`) 且 12 項領域衍生特徵總貢獻達 `34.20%`，嚴守 `Attribution != Causality` 原則。
* 彙整產出階段 5 必要交付物總報告 `docs/evaluation_and_xai.md` 與 7 張發表級圖表 (`05_01_fig1..05_03_fig3.png`)，確認端到端產物備妥交接階段 6 Streamlit 原型部署，完成階段 5 總驗收 (`05-04`)。

## [Stage 4] - 2026-12-13

### Added

* 完成統一 5 折 `StratifiedGroupKFold` (`host_id` 跨折零交集) 驗證引擎與三層遞進基準模型 (`04-01`)，確立階段 4 線性效能底線 (`PR-AUC = 0.2707 +/- 0.0494`)。
* 完成五大主流演算法家族共 8 個候選模型公平競技 (`04-02`)、配適診斷與跨家族正則化超參數調校 (`04-03`)，將 `XGBoost` 推升至 `PR-AUC = 0.2863`、`LightGBM` 至 `0.2837`。
* 完成驗證集折內機率校準比較與成本導向門檻鎖定 (`04-04`)，定案 `SoftBlend (0.5 XGBoost + 0.5 LightGBM)` (`CV PR-AUC = 0.2892`, `OOF Brier = 0.11223`)，保留 `uncalibrated` 並鎖定 `decision_threshold = 0.165`。
* 完成輕量實驗紀錄 (`outputs/experiment_log.csv`, `18` 筆)、全訓練集重新擬合匯出 `artifacts/best_model.joblib` (`138.3 KB`) 與 `docs/modeling_experiments.md`，完成階段 4 總驗收 (`04-05` / `04-06`)。

## [Stage 3] - 2026-12-12

### Added

* 完成切分前決定性清洗與無外洩資料切分 (`03-01`)、訓練集深度探索性資料分析 (`03-02`)、防外洩統計型前處理 (`03-03`)、12 項領域特徵建構與效度對照 (`03-04`)、不平衡策略實證評估 (`03-05`) 與端到端管線封裝 (`03-06`)，彙整 `docs/feature_engineering_log.md` 完成階段 3 總驗收。

## [Stage 2] - 2026-12-12

### Added

* 完成原始資料唯讀載入驗證與全 22 欄結構化資料字典 (`02-01`)、切分前結構與品質健檢 (`02-02`)、目標變數品質審查與 `name` 欄位內嵌 `★` 直接目標外洩排查 (`02-03`)，彙整 `docs/data_audit_eda.md` 完成階段 2 總驗收。

## [Stage 1] - 2026-12-12

### Added

* 完成研究問題形式化與任務定義 (`01-01`)、預測邊界 ($t_0$) 與特徵白／黑名單鎖定 (`01-02`)、評估指標 (`PR-AUC` 為主、`Brier Score` 與 `ROC-AUC` 為輔) 與三層基準線規劃 (`01-03`)，彙整 `docs/problem_formulation.md` 完成階段 1 總驗收。

## [Stage 0] - 2026-12-12

### Added

* 完成專案目錄骨架建置、`data/raw/` 唯讀隔離、`.gitignore` 與 GitHub 連動、`uv` 虛擬環境與套件鎖定 (`pyproject.toml`, `uv.lock`, `requirements.txt`)、集中式組態檔 (`configs/config.yaml`) 與共用重現性工具模組 (`src/utils.py`)，完成階段 0 總驗收。