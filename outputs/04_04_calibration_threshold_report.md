# 階段 4 (04-04) 驗證集後處理：機率校準與決策門檻鎖定自動報告

> 本報告由 `src/calibration_and_threshold.py` 嚴格於訓練／驗證集 (`n = 13,604`) 之 5 折 `StratifiedGroupKFold` 折外預測 (OOF) 產出；所有校準器均於外層訓練折內以 3 折內部 CV 獨立擬合，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。

## 1. 決選候選模型與機率校準比較總表 (5 折 OOF)

| Model | Calibration | CV_PR_AUC_Mean | CV_PR_AUC_SD | OOF_PR_AUC | OOF_ROC_AUC | OOF_Brier | OOF_ECE | Mean_Prob |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost (Tuned) | Uncalibrated | 0.2863 | 0.0524 | 0.2806 | 0.6963 | 0.11245 | 0.00529 | 0.1371 |
| XGBoost (Tuned) | Platt (sigmoid) | 0.2783 | 0.0434 | 0.2741 | 0.6844 | 0.11316 | 0.00534 | 0.1378 |
| XGBoost (Tuned) | Isotonic | 0.2744 | 0.0429 | 0.2716 | 0.6832 | 0.11348 | 0.00957 | 0.1369 |
| LightGBM (Tuned) | Uncalibrated | 0.2855 | 0.0415 | 0.2775 | 0.702 | 0.11241 | 0.01248 | 0.1368 |
| LightGBM (Tuned) | Platt (sigmoid) | 0.2806 | 0.0486 | 0.2718 | 0.7007 | 0.11272 | 0.01031 | 0.1374 |
| LightGBM (Tuned) | Isotonic | 0.2814 | 0.0521 | 0.2721 | 0.7009 | 0.11278 | 0.00803 | 0.1358 |
| SoftBlend (XGB+LGB) | Uncalibrated | 0.2892 | 0.0506 | 0.2805 | 0.7011 | 0.11223 | 0.00736 | 0.137 |
| SoftBlend (XGB+LGB) | Platt (sigmoid) | 0.2846 | 0.0501 | 0.2753 | 0.696 | 0.11266 | 0.00635 | 0.1376 |
| SoftBlend (XGB+LGB) | Isotonic | 0.2811 | 0.0482 | 0.2758 | 0.6963 | 0.11278 | 0.00902 | 0.1364 |

- 排序最優架構：**`SoftBlend (XGB+LGB)`**
- 最佳校準配置 (依最低 Brier / ECE)：**`Uncalibrated`**

## 2. 成本導向決策門檻掃描對照表 (SoftBlend (XGB+LGB) + Uncalibrated)

| Policy | Threshold | Recall | Precision | F1 | F1.5 | F2.0 | Alert_Rate_% | Cost_FN4_FP1_per1k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Default (0.50) | 0.5 | 0.011 | 0.5122 | 0.0216 | 0.0158 | 0.0137 | 0.3 | 555.1 |
| Max F1 (beta=1.0) | 0.165 | 0.5084 | 0.2564 | 0.3408 | 0.3903 | 0.4249 | 27.76 | 481.6 |
| Max F1.5 (beta=1.5) | 0.115 | 0.7468 | 0.2138 | 0.3325 | 0.4227 | 0.4984 | 48.88 | 526.0 |
| Max F2.0 (beta=2.0) | 0.115 | 0.7468 | 0.2138 | 0.3325 | 0.4227 | 0.4984 | 48.88 | 526.0 |
| Min Cost (FN:FP=3:1) | 0.24 | 0.2679 | 0.3236 | 0.2931 | 0.2828 | 0.2774 | 11.58 | 488.2 |
| Min Cost (FN:FP=4:1) | 0.19 | 0.4154 | 0.2844 | 0.3377 | 0.3639 | 0.3804 | 20.44 | 473.5 |

## 3. 產出檔案與視覺化圖表

- `outputs/04_04_postprocessing_decision.json` — 校準比較與各策略門檻鎖定數據
- `outputs/figures/04_04_fig1_calibration_reliability.png` — 驗證集可靠性曲線 (Reliability Diagram) 與 ECE 對照圖
- `outputs/figures/04_04_fig2_threshold_cost_curve.png` — 精確率／召回率／F-beta 與不對稱誤判成本掃描曲線
