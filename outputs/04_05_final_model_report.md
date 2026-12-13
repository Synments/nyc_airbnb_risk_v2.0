# 階段 4 (04-05) 輕量實驗紀錄與最終模型封裝自動報告

> 本報告由 `src/train_final_model.py` 自動產出。最終模型嚴格僅於完整訓練／驗證集 (`data/processed/train_val.parquet`, `n = 13,604`) 重新擬合，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。

## 1. 最終定案端到端產物摘要

| 產物與規格項目 | 實測數值與配置 |
| --- | --- |
| 定案架構 | `SoftBlend (0.5 XGBoost + 0.5 LightGBM)` + 階段 3 端到端前處理管線 |
| 全訓練集擬合母體 | `data/processed/train_val.parquet` (`13,604` 筆，正類 `14.00%`) |
| 全訓練集擬合耗時 | `1.37` 秒 |
| 端到端模型產物 | `artifacts/best_model.joblib` (**`138.3 KB`**) |
| 產物元資料契約 | `artifacts/best_model_meta.json` (`13` 原始輸入欄 -> `37` 編碼維度) |
| 鎖定校準與門檻 | `uncalibrated` | `decision_threshold = 0.165` |
| 實驗紀錄總表 | `outputs/experiment_log.csv` (共 `18` 筆實驗紀錄) |

## 2. 端到端反序列化與推論一致性驗證 (`joblib.load`)

| Test_Case | Rows | Mean_Risk_Prob | Flagged_% | Infer_Ms | Max_Abs_Diff | Parity |
| --- | --- | --- | --- | --- | --- | --- |
| Cold-Start Batch (n=200) | 200 | 0.1745 | 44.0 | 44.1 | 0.0 | PASS |
| Streamlit Raw Mock (n=2) | 2 | 0.1574 | 50.0 | 41.9 | 0.0 | PASS |

### 模擬 Streamlit 原始髒值單筆推論實測

| Sample | Pred_Risk_Prob | Locked_Tau | Pred_Label |
| --- | --- | --- | --- |
| Mock_1 | 0.2854 | 0.165 | High Risk (1) |
| Mock_2 | 0.0294 | 0.165 | Low Risk (0) |

## 3. 鎖定超參數清冊

- **XGBoost**：`{"n_jobs": 2, "random_state": 42, "eval_metric": "logloss", "verbosity": 0, "tree_method": "hist", "subsample": 0.85, "reg_lambda": 15.0, "reg_alpha": 10.0, "n_estimators": 350, "min_child_weight": 120, "max_depth": 4, "learning_rate": 0.05, "colsample_bytree": 0.7}`
- **LightGBM**：`{"n_jobs": 2, "random_state": 42, "verbose": -1, "subsample_freq": 1, "subsample": 1.0, "reg_lambda": 1.0, "reg_alpha": 5.0, "num_leaves": 7, "n_estimators": 150, "min_child_samples": 120, "max_depth": 4, "learning_rate": 0.035, "colsample_bytree": 0.55}`
