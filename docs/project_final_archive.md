# 專案最終完整歸檔總表：研究報告章節與全階段產物對照清冊

> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **研究主題**：無評分與新上架房源品質風險預測  
> **依循規範**：ML Universal SOP v3.0 (階段 0 至階段 6 全流程零外洩實證與原型部署)  
> **線上公開原型網址**：[https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/](https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/)

---

## 1. 專案執行總結與核心里程碑數據

本專案針對紐約市 Airbnb 2024 年公開資料集 (`20,758` 筆房源 $\times$ `22` 欄)，鎖定房源剛完成上架、尚未產生任何旅客評價之純冷啟動預測時間點 ($t_0$)，建構端到端防外洩品質風險預測管線 (`is_high_risk = 1` if `rating < 4.5`) 與線上互動預警原型：

| 核心維度 | 最終實證與定案成果 |
| :--- | :--- |
| **資料隔離與切分** | 排除 4 項事後評論黑名單、PII 與內嵌 `★` 直接目標外洩之 `name` 欄位；分離 `3,752` 筆無評分冷啟動池；其餘 `17,006` 筆依 `host_id` 執行 `StratifiedGroupKFold` (`seed=42`) 切分為訓練／驗證集 (`13,604` 筆, `14.00%`) 與物理唯讀封存測試集 (`3,402` 筆, `13.99%`)，跨集房東與房源交集皆為 `0`。 |
| **特徵工程與前處理** | `src/features.py` 封裝冪等輸入正規化、12 項靜態領域衍生特徵 (衍生特徵貢獻 `34.20%` SHAP 影響力) 與折內頻率／折外平滑目標編碼 (`13` 原始欄 $\to$ `37` 編碼維度)，實證捨棄資料層級重抽樣與 PCA 降維。 |
| **定案模型與後處理** | **`SoftBlend (0.5 XGBoost + 0.5 LightGBM)`**，於全訓練集 (`13,604` 筆) 重新擬合匯出為單一端到端管線 `artifacts/best_model.joblib` (`138.3 KB`)；驗證集實證保留原生機率 (`uncalibrated`, `OOF Brier = 0.11223`)，並於不對稱成本曲線 (`FN:FP = 4:1`) 谷底鎖定唯一決策門檻 `decision_threshold = 0.165`。 |
| **獨立測試集單次盲測** | 解封 `test_sealed/test.parquet` (`n = 3,402`) 執行唯一一次唯讀評估 (零反向調校)：**`PR-AUC = 0.2713`** (`Boot CI95: [0.2394, 0.3074]`, 判定 `STABLE`)、**`ROC-AUC = 0.7169`**、**`Brier = 0.11218`**、**`ECE = 0.01818`**；鎖定門檻 `0.165` 下 **`Recall = 54.20%`**、**`Precision = 26.27%`**、**`F1 = 0.3539`**、**`Alert Rate = 28.87%`**。 |
| **線上部署與零落差驗證** | 部署至 Streamlit Community Cloud (`Python 3.12`)，8 筆去識別化黃金樣本離線 vs. 線上逐筆比對達成 **`100% (8/8)` 分類一致**且最大機率誤差 **`0.00e+00`** (`Zero Training-Serving Skew`)。 |

---

## 2. 研究報告／期末報告各章節與專案文件對照表

撰寫研究報告或期末報告時，可直接依下表對應讀取 `docs/` 內已完成之實證報告與 `outputs/` 數據表：

| 研究報告章節規劃 | 核心對應專案文件 (`docs/`) | 輔助實證數據與腳本 (`src/` & `outputs/`) |
| :--- | :--- | :--- |
| **第一章：緒論與問題定義**<br>(研究動機、RQ/假說、ML 必要性、預測時間點 $t_0$ 與指標鎖定) | **`docs/problem_formulation.md`**<br>*(細部：`01_problem_formulation.md`、`01_prediction_boundaries.md`、`01_evaluation_metrics.md`)* | `configs/config.yaml`、`src/utils.py` |
| **第二章：資料集介紹與品質健檢**<br>(資料來源、22 欄資料字典、隱性缺失、`name` 外洩實證、切分策略鎖定) | **`docs/data_audit_eda.md`**<br>*(細部：`02_data_dictionary.md`、`02_pre_split_audit.md`、`02_target_leakage_audit.md`)* | `src/data_inspection.py`、`src/pre_split_audit.py`、`src/target_leakage_audit.py`、`outputs/02_01..02_03_*.md` |
| **第三章：資料前處理與特徵工程**<br>(決定性清洗、群組分層切分、訓練集深度 EDA、12 項衍生特徵、不平衡與管線封裝) | **`docs/feature_engineering_log.md`**<br>*(細部：`03_cleaning_and_splitting.md`、`03_train_deep_eda.md`、`03_preprocessing_spec.md`、`03_feature_engineering_spec.md`、`03_sanity_and_imbalance.md`、`03_pipeline_encapsulation.md`)* | `src/clean_and_split.py`、`src/train_deep_eda.py`、`src/preprocessing.py`、`src/feature_engineering.py`、`src/pre_training_sanity.py`、`src/features.py`、`artifacts/preprocessor*.joblib` |
| **第四章：模型建置與調校實驗**<br>(5 折 CV 框架、三層基準線、8 模型公平競技、正則化調校、學習曲線、校準與門檻 `0.165` 鎖定) | **`docs/modeling_experiments.md`**<br>*(細部：`04_cv_and_baselines.md`、`04_model_comparison.md`、`04_tuning_and_diagnosis.md`、`04_calibration_and_threshold.md`)* | `src/baselines.py`、`src/model_comparison.py`、`src/hyperparameter_tuning.py`、`src/calibration_and_threshold.py`、`src/train_final_model.py`、`outputs/experiment_log.csv`、`artifacts/best_model.joblib` |
| **第五章：實驗結果、誤差與可解釋性**<br>(獨立測試集單次盲測、泛化穩定性、行政區／定價公平性切片、誤判歸因、選擇偏誤、Permutation/PDP/TreeSHAP 與研究限制) | **`docs/evaluation_and_xai.md`**<br>*(細部：`05_test_evaluation.md`、`05_error_and_subgroup_analysis.md`、`05_explainability_analysis.md`)* | `src/evaluate_test.py`、`src/error_and_subgroup_analysis.py`、`src/explainability.py`、`outputs/05_01..05_03_*.json` |
| **第六章與附錄：系統原型部署與驗證**<br>(統一推論防呆架構、Streamlit 三頁籤原型、雲端部署網址與 8 筆黃金樣本零落差驗證) | **`docs/deployment_verification.md`**<br>*(細部：`06_inference_and_validation.md`、`06_deployment_and_prototype.md`、`README.md`)* | `app.py`、`src/inference.py`、`src/verify_golden_samples.py`、`outputs/06_03_golden_samples_input.csv`、`outputs/06_03_parity_verification_report.md` |

---

## 3. 全專案視覺化圖表總清冊 (`outputs/figures/`，共 24 + 3 張)

1. **階段 2 切分前合規品管與目標分佈圖 (7 張)**：
   * `02_02_fig1_column_quality.png` — 全 22 欄品質組成堆疊長條圖
   * `02_02_fig2_missingness_matrix.png` — 顯式與隱藏缺失位置矩陣條碼圖
   * `02_02_fig3_categorical_cardinality.png` — 類別與文字欄位基數對照圖 (對數軸)
   * `02_02_fig4_temporal_coverage.png` — `last_review` 時間軸紀錄筆數覆蓋圖
   * `02_02_fig5_host_multiplicity.png` — 房東 (`host_id`) 群組重疊結構圖
   * `02_02_fig6_target_balance.png` — 建模母體與冷啟動池劃分及正負類佔比圖
   * `02_03_fig1_target_rating_dist.png` — 有效數值評分 (`rating`) 單變量分佈與 `4.5` 門檻切分圖
2. **階段 3 訓練集深度探索與前處理／特徵工程實證圖 (10 張，嚴格限訓練集)**：
   * `03_02_fig1_numeric_distributions.png` — 訓練集 9 項連續數值特徵單變量分佈圖
   * `03_02_fig2_categorical_distributions.png` — 訓練集類別特徵頻率分佈與 1% 稀有警戒線
   * `03_02_fig3_correlation_heatmaps.png` — 數值特徵 Pearson 與 Spearman 相關矩陣熱力圖
   * `03_02_fig4_target_numeric_boxplots.png` — 關鍵數值特徵對目標類別分組盒鬚圖
   * `03_02_fig5_target_categorical_mi.png` — 類別次群體高風險率對照與 Mutual Information 排序圖
   * `03_03_fig1_skew_before_after.png` — 6 項嚴重右偏特徵轉換前後偏態改善對照圖
   * `03_04_fig1_fe_selection_pca_efficacy.png` — 特徵工程、選取與 PCA 5 折效度對照及解釋變異曲線
   * `03_04_fig2_top_feature_importance.png` — 5 折平均前 15 大特徵重要性 (原始 vs. 衍生特徵)
   * `03_05_fig1_imbalance_strategy_comparison.png` — 5 大不平衡處置策略 `PR-AUC` 與 `Brier Score` 對照圖
   * `03_05_fig2_calibration_shift_check.png` — 平均預測機率偏移與折外校準曲線 (Reliability Diagram)
3. **階段 4 模型競技、配適診斷與後處理鎖定圖 (7 張)**：
   * `04_01_fig1_baseline_comparison.png` — 多層次基準模型 `PR-AUC` 效能底線與準確率陷阱對照圖
   * `04_02_fig1_model_leaderboard_pr_auc.png` — 五大演算法家族 8 候選模型 `PR-AUC` 與 `Brier Score` 排行榜
   * `04_02_fig2_efficiency_tradeoff.png` — 效能 vs. 訓練耗時與 Streamlit 產物體積權衡散佈圖
   * `04_03_fig1_fitting_diagnosis_before_after.png` — 調校前後驗證 `PR-AUC` 增益與過擬合落差收斂對照圖
   * `04_03_fig2_learning_curves.png` — 最佳調校 Boosting 模型與線性錨點學習曲線診斷圖
   * `04_04_fig1_calibration_reliability.png` — 驗證集可靠性曲線 (Reliability Diagram) 與 `ECE` 對照圖
   * `04_04_fig2_threshold_cost_curve.png` — 精確率／召回率／$F_\beta$ 權衡與不對稱誤判成本掃描曲線
4. **階段 5 獨立盲測、公平性切片與 XAI 可解釋性圖 (7 張)**：
   * `05_01_fig1_test_roc_pr_confusion.png` — 獨立測試集 PR 曲線、ROC 曲線與鎖定門檻混淆矩陣
   * `05_01_fig2_test_calibration_generalization.png` — 測試集唯讀可靠性曲線與泛化穩定性對照圖
   * `05_02_fig1_subgroup_fairness_audit.png` — 行政區與定價區間之公平性切片對照圖
   * `05_02_fig2_error_decomposition_audit.png` — 誤差四象限特徵輪廓與門檻邊界雜訊歸因圖
   * `05_03_fig1_global_importance_and_shap_beeswarm.png` — 置換重要性與 Top-15 TreeSHAP Beeswarm 摘要圖
   * `05_03_fig2_partial_dependence_plots.png` — 4 項核心領域特徵之 1D 部分相依圖 (PDP)
   * `05_03_fig3_local_shap_cases.png` — 4 類代表個案 (`TP` / `TN` / `FP_01` / `FN_01`) 局部 TreeSHAP 推拉瀑布圖
5. **階段 6 線上系統操作截圖歸檔路徑 (3 張)**：
   * `06_03_fig1_online_home.png`、`06_03_fig2_online_single_shap.png`、`06_03_fig3_online_batch_parity.png`