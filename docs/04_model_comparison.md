# 階段 4 (04-02)：候選演算法訓練與系統性比較報告

> **文件狀態**：已定案 (依據 `src/model_comparison.py` 於統一 5 折 `StratifiedGroupKFold` 實測完成)  
> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **研究主題**：無評分與新上架房源品質風險預測  
> **防外洩聲明**：全體 8 個候選模型皆於與 `04-01` 完全相同之 5 折 `StratifiedGroupKFold` (`n = 13,604`, `seed = 42`) 上以預設／輕量標準超參數進行公平初篩，前處理管線均於各訓練折獨立擬合，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。

---

## 1. 候選演算法家族涵蓋與公平比較協定

依據本資料集規模 (`n = 13,604`、`37` 維編碼特徵)、非線性交互作用強度與階段 5 SHAP 高可解釋性需求，自五大主流演算法家族中挑選 `8` 個具代表性之候選模型進行公平對照：

| 演算法家族 | 候選模型 | 專屬前處理管線 (`src/features.py`) | 預設／標準超參數設定 |
| :--- | :--- | :---: | :--- |
| **Linear & GLM** | `LogisticRegression` | `linear` (37d，含截尾、`log1p` 與縮放) | `max_iter=1000` (預設 L2) |
| **Bagging Trees** | `RandomForest`、`ExtraTrees` | `tree` (37d，維持原尺度) | `n_estimators=200` (預設無限制樹深) |
| **Boosting Trees** | `HistGradientBoosting`、`LightGBM`、`XGBoost` | `tree` (37d，維持原尺度) | `n_estimators/max_iter=200`, `lr=0.05` |
| **Instance & Kernel** | `KNN (k=15)` | `linear` (37d，含縮放) | `n_neighbors=15`, `weights="distance"` |
| **Tabular DNN** | `MLP (64,32)` | `linear` (37d，含縮放) | `hidden_layer_sizes=(64, 32)`, `early_stopping=True` |

* **不平衡策略對齊**：依階段 3 (`03-05`) 實證決議，全體模型均於原始真實先驗分佈 (`Unweighted`, `14.00%`) 下訓練，不啟用資料層級重抽樣。

---

## 2. 五大演算法家族 5 折 CV 綜合排行榜 (效能與計算／部署成本)

以階段 4 (`04-01`) 鎖定之線性效能底線 (`PR-AUC = 0.2707`) 為參照，8 個候選模型之跨折統計聚合 (`ddof=1`) 與成本量測結果如下 (視覺對照見 `outputs/figures/04_02_fig1_model_leaderboard_pr_auc.png` 與 `04_02_fig2_efficiency_tradeoff.png`)：

| 排名 | 模型名稱 | 演算法家族 | 5 折 `PR-AUC` (`Mean +/- SD`, 主指標) | 5 折 `Brier Score` | 5 折 `ROC-AUC` | 單折訓練耗時 (秒) | 壓縮產物大小 (KB) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `LogisticRegression` | Linear & GLM | `0.2700 +/- 0.0431` | **`0.1134`** | `0.6848` | `0.80` | **`9.5`** |
| 2 | `HistGradientBoosting` | Boosting Trees | `0.2684 +/- 0.0267` | `0.1139` | **`0.6941`** | `0.95` | `97.3` |
| 3 | `XGBoost` | Boosting Trees | `0.2681 +/- 0.0105` | `0.1149` | `0.6864` | `0.99` | `228.6` |
| 4 | `RandomForest` | Bagging Trees | `0.2653 +/- 0.0252` | `0.1159` | `0.6771` | `2.68` | `8,886.1` |
| 5 | `LightGBM` | Boosting Trees | `0.2639 +/- 0.0138` | `0.1156` | `0.6843` | `0.76` | `296.4` |
| 6 | `MLP (64,32)` | Tabular DNN | `0.2527 +/- 0.0224` | `0.1157` | `0.6682` | `1.57` | `116.1` |
| 7 | `ExtraTrees` | Bagging Trees | `0.2344 +/- 0.0182` | `0.1220` | `0.6506` | `2.00` | `21,688.2` |
| 8 | `KNN (k=15)` | Instance & Kernel | `0.2276 +/- 0.0240` | `0.1215` | `0.6313` | `0.25` | `893.3` |

---

## 3. 配對統計顯著性檢定與深度判讀

針對排名第 1 名 (`LogisticRegression`) 與其餘候選模型之 5 折配對 `PR-AUC` 執行配對樣本 $t$ 檢定 (`Paired t-test`) 與無母數 `Wilcoxon` 符號秩檢定：

| 對照組合 | 平均差值 (`Delta PR-AUC`) | `Paired t-test p` | `Wilcoxon p` | 統計顯著性 ($p < 0.05$) |
| :--- | :---: | :---: | :---: | :---: |
| `LogisticRegression` vs. `HistGradientBoosting` | `+0.0017` | `0.8861` | `0.8125` | 無顯著差異 (高度接近) |
| `LogisticRegression` vs. `XGBoost` | `+0.0020` | `0.9077` | `0.6250` | 無顯著差異 (高度接近) |
| `LogisticRegression` vs. `RandomForest` | `+0.0048` | `0.7224` | `1.0000` | 無顯著差異 (高度接近) |
| `LogisticRegression` vs. `LightGBM` | `+0.0061` | `0.7449` | `0.6250` | 無顯著差異 (高度接近) |
| `LogisticRegression` vs. `MLP (64,32)` | `+0.0174` | `0.3620` | `0.3125` | 無顯著差異 (效能落後) |
| `LogisticRegression` vs. `ExtraTrees` | `+0.0356` | `0.1859` | `0.3125` | 無顯著差異 (效能明顯落後) |
| `LogisticRegression` vs. `KNN (k=15)` | `+0.0425` | `0.1289` | `0.0625` | 邊緣趨勢 (效能墊底) |

### 關鍵實證分析
1. **未正則化預設樹模型存在過擬合雜訊現象**：前 5 名模型於預設參數下分數高度膠著 (`0.2639 ~ 0.2700`)，且預設無限制深度之 `RandomForest` (`0.2653`) 低於 `03-05` 限制樹深版本 (`max_depth=10, min_samples_leaf=5` 達 `0.2833`)。此對照直接證明本資料集含主觀星等雜訊，預設複雜樹容易過擬合訓練折，**於 `04-03` 執行系統性正則化與樹深調校將具顯著效能提升空間**。
2. **跨折穩定度 (`SD`) 差距懸殊**：`LogisticRegression` 雖平均分略高 (`0.2700`)，但跨折標準差高達 `0.0431`；反觀 `XGBoost` (`SD = 0.0105`) 與 `LightGBM` (`SD = 0.0138`) 跨折穩定度遠勝線性模型達 `3 ~ 4` 倍，展現對群組切分波動之高度抗性。
3. **部署成本與可解釋性權衡**：`RandomForest` (`8.9 MB`) 與 `ExtraTrees` (`21.7 MB`) 體積為 Boosting 家族的 `30 ~ 200` 倍且訓練較慢；`MLP` 與 `KNN` 則於 `PR-AUC` 與可解釋性皆處劣勢。

---

## 4. 收斂進入 `04-03` 超參數調校之候選模型定案

綜合效能潛力、跨折穩健度、訓練耗時、Streamlit 雲端部署輕量性與階段 5 SHAP 原生支援度，正式淘汰 `RandomForest`、`ExtraTrees`、`MLP` 與 `KNN`，收斂以下核心候選模型進入 `04-03` 超參數調校與早停優化：

1. **主力候選 1 — `XGBoost` (Boosting Trees)**：全場跨折最穩健 (`SD = 0.0105`)、輕量 (`228.6 KB`)、原生支援 TreeSHAP，重點調校樹深 (`max_depth`)、最小葉權重 (`min_child_weight`)、行列抽樣與 L1/L2 正則化。
2. **主力候選 2 — `LightGBM` (Boosting Trees)**：訓練最快 (`0.76 秒/折`)、次佳穩健度 (`SD = 0.0138`)、輕量 (`296.4 KB`)、原生支援 TreeSHAP，重點調校 `num_leaves`、`min_child_samples`、特徵抽樣與正則化。
3. **主力候選 3 — `HistGradientBoosting` (Boosting Trees)**：Boosting 家族預設第 1 名 (`PR-AUC = 0.2684`)、全場最高 `ROC-AUC` (`0.6941`) 與次佳 `Brier` (`0.1139`)、極輕量 (`97.3 KB`)，重點調校 `max_leaf_nodes`、`min_samples_leaf` 與 `l2_regularization`。
4. **線性家族對照錨點 — `LogisticRegression` (Linear & GLM)**：預設 `PR-AUC` 第 1 名 (`0.2700`)、最低 `Brier` (`0.1134`) 與極致輕量 (`9.5 KB`)，於 `04-03` 進行正則化強度 (`alpha`) 與 `l1_ratio` 輕量調校，檢驗調校後 Boosting 家族是否能顯著突破線性天花板。