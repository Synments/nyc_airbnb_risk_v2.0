# 階段 4 (04-01) 交叉驗證策略與多層次基準模型自動報告

> 本報告由 `src/baselines.py` 嚴格限定於 `data/processed/train_val.parquet` (`n = 13,604`) 透過 5 折 `StratifiedGroupKFold` (`seed = 42`) 自動產出；所有前處理與規則門檻皆僅於訓練折擬合，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。

## 1. 5 折 `StratifiedGroupKFold` 結構與零外洩稽核表

| Fold | Train_Rows | Val_Rows | Train_Hosts | Val_Hosts | Host_Overlap | Val_Pos_Rate_% |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 10883 | 2721 | 6937 | 1758 | 0 | 14.0 |
| 2 | 10883 | 2721 | 6960 | 1735 | 0 | 14.0 |
| 3 | 10883 | 2721 | 6977 | 1718 | 0 | 14.0 |
| 4 | 10885 | 2719 | 6961 | 1734 | 0 | 13.98 |
| 5 | 10882 | 2722 | 6945 | 1750 | 0 | 14.0 |

## 2. 多層次基準模型跨折評估結果 (Mean +/- SD 與 95% 信賴區間)

| Tier | Model | PR_AUC_Mean | PR_AUC_SD | PR_AUC_CI95 | Brier_Mean | ROC_AUC_Mean | Acc_Mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tier 1A | Dummy (most_frequent) | 0.14 | 0.0001 | [0.1398, 0.1401] | 0.14 | 0.5 | 0.86 |
| Tier 1B | Dummy (prior) | 0.14 | 0.0001 | [0.1398, 0.1401] | 0.1204 | 0.5 | 0.86 |
| Tier 2 | Heuristic Rules (3 rules) | 0.2179 | 0.0257 | [0.1860, 0.2499] | 0.1156 | 0.6415 | 0.86 |
| Tier 3A | LogReg Base (25d, 03-03) | 0.2707 | 0.0494 | [0.2093, 0.3320] | 0.1135 | 0.6804 | 0.8615 |
| Tier 3B | LogReg FE (37d, 03-06) | 0.27 | 0.0431 | [0.2165, 0.3236] | 0.1134 | 0.6848 | 0.8614 |

## 3. 準確率陷阱 (Accuracy Paradox) 與效能底線觀察

- `Dummy (most_frequent)` 完全不使用任何特徵即可取得 `86.00%` 準確率，但 `PR-AUC` 僅 `0.1400`、`ROC-AUC` 僅 `0.5000`，驗證不平衡任務嚴禁以準確率作為評選依據。
- 層級 2 領域啟發式規則 (`Heuristic Rules`) 將 `PR-AUC` 由 `0.1400` 提升至 `0.2179`，證明靜態白名單屬性確實攜帶基本風險訊號。
- 層級 3 簡單線性模型 (`LogReg FE 37d`) 將 `PR-AUC` 進一步推進至 `0.2700 +/- 0.0431` (`Brier = 0.1134`)，正式確立階段 4 進階非線性模型必須顯著超越之**效能底線 (Performance Floor)**。

## 4. 產出檔案與圖表

- `outputs/04_01_baseline_metrics.json` — 基準模型跨折指標 JSON (供 `04-02` 自動讀取比較)
- `outputs/figures/04_01_fig1_baseline_comparison.png` — 多層次基準模型 PR-AUC (含 95% CI) 與準確率陷阱對照圖
