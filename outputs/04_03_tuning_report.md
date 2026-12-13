# 階段 4 (04-03) 配適診斷與超參數調校自動報告

> 本報告由 `src/hyperparameter_tuning.py` 於與 `04-01`/`04-02` 完全相同之 5 折 `StratifiedGroupKFold` (`n = 13,604`, `seed = 42`) 上自動產出；所有前處理與超參數搜尋皆嚴格限定於訓練折內執行，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。

## 1. 調校前後配適診斷與效能增益總表 (Train vs. Val PR-AUC)

| Model | Default_Train_PR | Default_Val_PR | Default_Gap | Tuned_Train_PR | Tuned_Val_PR | Tuned_Val_SD | Tuned_Gap | Delta_Val_PR | Tuned_Brier | Tuned_ROC_AUC | Artifact_KB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.7468 | 0.2681 | 0.4788 | 0.3827 | 0.2863 | 0.0524 | 0.0964 | 0.0182 | 0.1125 | 0.6962 | 78.2 |
| LightGBM | 0.8139 | 0.2626 | 0.5513 | 0.3904 | 0.2837 | 0.0421 | 0.1067 | 0.0211 | 0.1125 | 0.7023 | 57.9 |
| HistGradientBoosting | 0.6157 | 0.27 | 0.3457 | 0.4863 | 0.2803 | 0.0442 | 0.2059 | 0.0103 | 0.1133 | 0.6949 | 63.4 |
| LogisticRegression | 0.3006 | 0.2699 | 0.0306 | 0.3104 | 0.2709 | 0.0441 | 0.0395 | 0.001 | 0.1134 | 0.6835 | 9.5 |

## 2. 最佳超參數與正則化配置清冊

- **XGBoost** (Random Search (15 trials)): `{"n_jobs": 2, "random_state": 42, "eval_metric": "logloss", "verbosity": 0, "tree_method": "hist", "subsample": 0.85, "reg_lambda": 15.0, "reg_alpha": 10.0, "n_estimators": 350, "min_child_weight": 120, "max_depth": 4, "learning_rate": 0.05, "colsample_bytree": 0.7}`
- **LightGBM** (Random Search (15 trials)): `{"n_jobs": 2, "random_state": 42, "verbose": -1, "subsample_freq": 1, "subsample": 1.0, "reg_lambda": 1.0, "reg_alpha": 5.0, "num_leaves": 7, "n_estimators": 150, "min_child_samples": 120, "max_depth": 4, "learning_rate": 0.035, "colsample_bytree": 0.55}`
- **HistGradientBoosting** (Random Search (15 trials)): `{"random_state": 42, "early_stopping": true, "validation_fraction": 0.15, "n_iter_no_change": 15, "min_samples_leaf": 80, "max_leaf_nodes": 15, "max_iter": 250, "max_features": 0.75, "max_depth": 6, "learning_rate": 0.06, "l2_regularization": 0.1}`
- **LogisticRegression** (Grid Search (12 combos)): `{"solver": "saga", "tol": 0.001, "max_iter": 500, "random_state": 42, "alpha": 20.0, "l1_ratio": 0.0}`

## 3. 學習曲線數據 (XGBoost，訓練樣本量 20% ~ 100%)

| Fraction | Train_Samples | Train_PR_Mean | Train_PR_SD | Val_PR_Mean | Val_PR_SD |
| --- | --- | --- | --- | --- | --- |
| 0.2 | 2176.2 | 0.1402 | 0.0 | 0.14 | 0.0001 |
| 0.4 | 4353.0 | 0.321 | 0.0133 | 0.2691 | 0.0365 |
| 0.6 | 6529.4 | 0.3554 | 0.01 | 0.274 | 0.0396 |
| 0.8 | 8706.2 | 0.3691 | 0.0133 | 0.2803 | 0.0501 |
| 1.0 | 10883.2 | 0.3792 | 0.0091 | 0.2863 | 0.0524 |

## 4. 產出檔案與視覺化圖表

- `outputs/04_03_tuned_metrics.json` — 調校後最佳超參數與跨折指標 JSON
- `outputs/figures/04_03_fig1_fitting_diagnosis_before_after.png` — 調校前後驗證 PR-AUC 與過擬合落差對照圖
- `outputs/figures/04_03_fig2_learning_curves.png` — 最佳 Boosting 與線性錨點學習曲線診斷圖
