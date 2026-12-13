# Changelog

本檔案依循精簡里程碑原則，僅於階段切換、資料定義變更或模型重大調整時留存紀錄。

## [Stage 5] - 2026-12-13

### Added

* 完成獨立測試集單次解封唯讀最終評估 (`05-01`)：以 `src/evaluate_test.py` 首度唯讀解封 `data/processed/test_sealed/test.parquet` (`3,402` 筆、`2,160` 位全新未見房東，跨集房東與房源交集皆為 `0`)，直接載入階段 4 定案產物 `artifacts/best_model.joblib` 與鎖定門檻 `decision_threshold = 0.165` (`uncalibrated`) 執行單次推論；取得 `PR-AUC = 0.2713` (`Boot CI95: [0.2394, 0.3074]`, 判定 `STABLE`)、`ROC-AUC = 0.7169`、`Brier = 0.11218`、`ECE = 0.01818` 及 `Recall@0.165 = 54.20%` (`Precision = 26.27%`, `Alert Rate = 28.87%`)，全程嚴守零反向調校原則。
* 完成誤差案例拆解、敏感屬性公平性審計與冷啟動選擇偏誤揭露 (`05-02`)：以 `src/error_and_subgroup_analysis.py` 量化行政區 (`DPD = 32.52%`, `EOD = 44.20%`) 與定價區間 (`DPD = 30.80%`, `FPR Diff = 32.70%`) 公平性差距；歸納三大結構性失效成因 (`FN` 落於 `[4.4, 4.5)` 邊界 `32.57%`、未觀測軟性營運因子缺失、`FP` 商業代管／豁免佔 `50.69%`)，並量化無評分冷啟動池商業代管佔比 (`33.66%`) 所致之 `+17.51%` 預警率偏移。
* 完成全域與局部模型可解釋性審查 (`05-03`)：漸進補裝 `shap` 並更新跨平臺 `requirements.txt`；以 `src/explainability.py` 計算原始 13 欄置換特徵重要性 (`neighbourhood`、`license`、`availability_365` 居前三)、4 項核心特徵 1D PDP 與機率空間精確 `SoftBlend` TreeSHAP (`Max_Err = 0.000643 PASS`)，確認無殘留外洩或異常捷徑 (`Top1 = 15.71%`) 且 12 項領域衍生特徵總貢獻達 `34.20%`，嚴守 `Attribution != Causality` 原則。
* 彙整產出階段 5 必要交付物總報告 `docs/evaluation_and_xai.md` 與 7 張發表級圖表 (`05_01_fig1..05_03_fig3.png`)，確認端到端產物備妥交接階段 6 Streamlit 原型部署，完成階段 5 總驗收 (`05-04`)。

## [Stage 4] - 2026-12-13

### Added

* 建立統一 5 折 `StratifiedGroupKFold` (`host_id` 跨折零交集) 驗證引擎與三層遞進基準模型 (`04-01`)：以 `src/baselines.py` 實證揭露不平衡分類之準確率陷阱 (`Dummy` 86.00% 準確率但 `PR-AUC = 0.1400`)，確立階段 4 線性效能底線 (`PR-AUC = 0.2707 +/- 0.0494`)。
* 完成五大主流演算法家族共 8 個候選模型公平競技 (`04-02`)：漸進補裝 `lightgbm`、`xgboost` 並更新跨平臺 `requirements.txt`；透過 `src/model_comparison.py` 評估跨折效能、配對統計顯著性、訓練耗時與部署體積，收斂 `XGBoost`、`LightGBM`、`HistGradientBoosting` 與線性錨點進入調校階段。
* 完成配適診斷、跨家族正則化超參數調校與學習曲線繪製 (`04-03`)：以 `src/hyperparameter_tuning.py` 將 Boosting 過擬合落差大幅壓低約 `80%`，推升 `XGBoost` 至 `PR-AUC = 0.2863` (`78.2 KB`)、`LightGBM` 至 `0.2837` (`ROC-AUC = 0.7023`, `57.9 KB`)，並透過學習曲線證實線性模型遭遇高偏差高原。
* 完成驗證集折內機率校準比較與成本導向門檻鎖定 (`04-04`)：以 `src/calibration_and_threshold.py` 實證等權軟投票集成 `SoftBlend (0.5 XGBoost + 0.5 LightGBM)` 達 `CV PR-AUC = 0.2892` 與最低 `OOF Brier = 0.11223` (`ECE = 0.00736`)，決議保留原生機率輸出 (`uncalibrated`) 並於不對稱成本曲線谷底鎖定唯一決策門檻 `decision_threshold = 0.165` 回寫 `configs/config.yaml`。
* 完成輕量實驗紀錄彙整與最終模型全訓練集重訓封裝 (`04-05` / `04-06`)：以 `src/train_final_model.py` 產出 `outputs/experiment_log.csv` (`18` 筆實驗)、單一端到端產物 `artifacts/best_model.joblib` (`138.3 KB`) 與 `artifacts/best_model_meta.json`，通過記憶體 vs. 磁碟反序列化單筆推論一致性驗證 (`Max_Abs_Diff = 0.0`)，彙整 `docs/modeling_experiments.md` 完成階段 4 總驗收 (獨立測試集 `test_sealed/` 全程維持唯讀封存零觸碰)。

## [Stage 3] - 2026-12-12

### Added

* 完成切分前決定性清洗與無外洩資料切分 (`03-01`)：以 `src/clean_and_split.py` 執行逐筆獨立格式正規化並分離冷啟動推論池 (`3,752` 筆)；以 `StratifiedGroupKFold` (`seed=42`) 切分出訓練／驗證集 (`13,604` 筆、`14.00%` 正類) 與獨立封存測試集 (`3,402` 筆、`13.99%` 正類)，通過跨集房東交集為 `0` 斷言驗證並將測試集物理唯讀封存於 `data/processed/test_sealed/`。
* 完成訓練集深度探索性資料分析 (`03-02`)：以 `src/train_deep_eda.py` 嚴格限於訓練集完成單變量分佈、缺失機制 (`baths` MCAR)、零多重共線性驗證 (`VIF <= 10`) 與 $X\text{--}y$ 關聯分析，產出 5 張研究圖表 (`03_02_fig1..fig5.png`)，確立特例保留高風險稀有房型 `Hotel room` (`35.6%`) 並歸納五大特徵工程假說。
* 完成防外洩統計型前處理 (`03-03`)：建立 `src/preprocessing.py` 雙軌前處理管線 (`build_linear_preprocessor` / `build_tree_preprocessor`)，封裝中位數補值、99.5% 截尾、`log1p`、高基數 `neighbourhood` 折內頻率＋折外平滑目標編碼，通過 5 折未見社區容錯與零 `NaN`/`Inf` 壓力測試。
* 完成領域特徵建構、選取與降維效度對照 (`03-04`)：以 `src/feature_engineering.py` 衍生 12 項防外洩靜態領域特徵 (維度 `25 -> 37` 維)，於 5 折 CV 實證樹模型 `PR-AUC` 顯著提升 (`0.2525 -> 0.2700`, `+6.93%`)，且依實證效度與可解釋性權衡正式捨棄 PCA 降維。
* 完成訓練前健全性複檢與不平衡處置評估 (`03-05`)：以 `src/pre_training_sanity.py` 複檢次生重複 (`25` 筆) 與標籤衝突 (`12` 筆)，並於 5 折 CV 折內對照 5 種不平衡策略；實證 `Unweighted (Prior)` 於 `PR-AUC` (`0.2833`) 與 `Brier Score` (`0.1129`) 全面勝出且無先驗機率偏移，正式捨棄資料層級重抽樣，鎖定階段 4 採原始先驗搭配門檻調校。
* 完成端到端前處理管線封裝 (`03-06`)：以 `src/features.py` 整合冪等正規化、領域特徵與統計轉換，序列化匯出輕量產物 (`artifacts/preprocessor.joblib`, `7.8 KB`) 與元資料契約，通過 4 組記憶體 vs. 磁碟反序列化一致性驗證 (`Max_Abs_Diff = 0.0`)。
* 彙整產出階段 3 必要交付物 `docs/feature_engineering_log.md`，完成階段 3 總驗收。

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