# 階段 6 (06-03) 離線與線上黃金樣本一致性驗證報告

> 本報告由 `src/verify_golden_samples.py` 自動產出。黃金樣本均已去識別化 (移除 `id`、`host_id` 與真實標籤)，嚴格驗證階段 5 離線推論與階段 6 線上 Streamlit 網頁推論之零落差一致性 (`Zero Training-Serving Skew`)。

- 鎖定決策門檻：`decision_threshold = 0.165` (`uncalibrated`)
- 浮點數容忍門檻：`|p_online - p_offline| < 1e-06`
- 黃金樣本輸入 CSV：`outputs/06_03_golden_samples_input.csv` (共 `8` 筆)

## 1. 黃金樣本離線與線上推論比對總表

| Sample_ID | Scenario_Category | Key_Input_Profile | Offline_Prob | Offline_Label | Online_Prob | Online_Label | Abs_Diff | Parity_Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GS_01 | High Risk (Strong Alert) | Manhattan \| Private room \| $80 \| host=25 \| lic=No License | 0.5482 | High Risk | 0.5482 | High Risk | 0.00e+00 | PASS |
| GS_02 | High Risk (Moderate Alert) | Manhattan \| Entire home/apt \| $85 \| host=30 \| lic=No License | 0.2991 | High Risk | 0.2991 | High Risk | 0.00e+00 | PASS |
| GS_03 | Boundary Near Tau (+Side >=0.165) | Bronx \| Entire home/apt \| $169 \| host=4 \| lic=No License | 0.1652 | High Risk | 0.1652 | High Risk | 0.00e+00 | PASS |
| GS_04 | Boundary Near Tau (-Side <0.165) | Queens \| Entire home/apt \| $129 \| host=6 \| lic=No License | 0.1649 | Low Risk | 0.1649 | Low Risk | 0.00e+00 | PASS |
| GS_05 | Low Risk (Safe Registered) | Brooklyn \| Entire home/apt \| $368 \| host=1 \| lic=Registered | 0.0207 | Low Risk | 0.0207 | Low Risk | 0.00e+00 | PASS |
| GS_06 | Boundary: Missing baths ('Not specified') | Brooklyn \| Private room \| $135 \| host=1 \| lic=No License | 0.1269 | Low Risk | 0.1269 | Low Risk | 0.00e+00 | PASS |
| GS_07 | Boundary: Unseen Neighbourhood (OOD Geo) | Queens \| Private room \| $149 \| host=1 \| lic=No License | 0.1361 | Low Risk | 0.1361 | Low Risk | 0.00e+00 | PASS |
| GS_08 | Boundary: High Price + 'Studio' String | Manhattan \| Private room \| $1953 \| host=2 \| lic=Exempt | 0.1157 | Low Risk | 0.1157 | Low Risk | 0.00e+00 | PASS |

## 2. 離線與線上一致性總結判定

- 分類結果一致度：**`100% (8/8 完全一致)`**
- 最大機率絕對差值：**`0.00e+00`** (`< 1.00e-06` 容忍標準)
- 整體驗收結論：**`PASS — 零訓練與推論落差 (Zero Training-Serving Skew)`**
