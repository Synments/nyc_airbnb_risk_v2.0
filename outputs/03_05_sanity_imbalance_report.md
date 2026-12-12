# 階段 3 (03-05) 訓練前資料健全性複檢與不平衡處置自動報告

> 本報告由 `src/pre_training_sanity.py` 嚴格限定於訓練／驗證集 (`n = 13,604`) 透過 5 折 `StratifiedGroupKFold` 自動產出；所有去重與重抽樣操作僅於各訓練折內執行，驗證折維持真實不平衡分佈 (`14.00%`)，全程零觸碰獨立封存測試集。

## 1. 特徵工程後次生重複與標籤衝突複檢 (訓練集 `n = 13,604`)

| 複檢項目 | 實測筆數 / 組數 | 佔訓練集比例 |
| --- | :---: | :---: |
| 完全同質重複列 (`x` 與 `y` 皆相同) | `25` 筆 (`14` 組) | `0.184%` |
| 標籤衝突群組 (`x` 相同但 `y` 不同) | `12` 筆 (`5` 組) | `0.088%` |

### 訓練折內去重與衝突排除效度對照 (Random Forest Unweighted)

| Model | Strategy | CV_PR_AUC | PR_AUC_Std | CV_ROC_AUC | CV_Brier | Mean_Pred_Prob |
| --- | --- | --- | --- | --- | --- | --- |
| RF | Unweighted (Raw) | 0.2833 | 0.0353 | 0.6954 | 0.1129 | 0.139 |
| RF | Unweighted + InFold_Dedup | 0.2845 | 0.0327 | 0.6985 | 0.1127 | 0.1385 |

## 2. 類別不平衡 5 大處置策略對照 (演算法層級 vs. 折內資料層級重抽樣)

- 訓練集真實正類先驗機率：`P(y = 1) = 0.1400` (`14.00%`，類別比 `6.14 : 1`，屬中度不平衡)
- 評估原則：主要指標 `CV_PR_AUC` (越高越佳)、校準診斷指標 `CV_Brier` (越低越佳)、平均預測機率 `Mean_Pred_Prob` (越接近 `0.1400` 代表越無先驗偏移)

| Model | Strategy | CV_PR_AUC | PR_AUC_Std | CV_ROC_AUC | CV_Brier | Mean_Pred_Prob |
| --- | --- | --- | --- | --- | --- | --- |
| LR | 1. Unweighted (Prior) | 0.2703 | 0.0398 | 0.6843 | 0.1134 | 0.1391 |
| LR | 2. Class Weight (Bal) | 0.2689 | 0.0392 | 0.6858 | 0.2205 | 0.4555 |
| LR | 3. In-Fold ROS (1:1) | 0.2663 | 0.0359 | 0.6852 | 0.2207 | 0.4553 |
| LR | 4. In-Fold RUS (1:1) | 0.2659 | 0.0385 | 0.6835 | 0.2224 | 0.4577 |
| LR | 5. In-Fold SMOTE (1:1) | 0.2675 | 0.0419 | 0.6828 | 0.2205 | 0.4518 |
| RF | 1. Unweighted (Prior) | 0.2833 | 0.0353 | 0.6954 | 0.1129 | 0.139 |
| RF | 2. Class Weight (Bal) | 0.27 | 0.0228 | 0.6904 | 0.1643 | 0.3588 |
| RF | 3. In-Fold ROS (1:1) | 0.2637 | 0.0202 | 0.6882 | 0.1758 | 0.3811 |
| RF | 4. In-Fold RUS (1:1) | 0.2555 | 0.0217 | 0.6872 | 0.2139 | 0.4471 |
| RF | 5. In-Fold SMOTE (1:1) | 0.2563 | 0.0137 | 0.6828 | 0.1395 | 0.2739 |

## 3. 產出視覺化圖表

1. `outputs/figures/03_05_fig1_imbalance_strategy_comparison.png` — 不平衡處置策略之 PR-AUC 與 Brier Score 對照圖
2. `outputs/figures/03_05_fig2_calibration_shift_check.png` — 平均預測機率偏移與折外校準曲線 (Reliability Diagram)
