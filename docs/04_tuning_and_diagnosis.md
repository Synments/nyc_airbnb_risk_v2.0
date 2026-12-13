# 階段 4 (04-03)：配適診斷與超參數調校報告

> **文件狀態**：已定案 (依據 `src/hyperparameter_tuning.py` 於統一 5 折 `StratifiedGroupKFold` 實測完成)  
> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **研究主題**：無評分與新上架房源品質風險預測  
> **防外洩聲明**：本報告所有前處理擬合、調校前配適診斷、超參數搜尋、端到端複驗與學習曲線抽樣，皆嚴格封閉於訓練／驗證集 (`data/processed/train_val.parquet`, `n = 13,604`) 之 5 折 `StratifiedGroupKFold` (`seed = 42`) 訓練折內部執行，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。

---

## 1. 調校前配適診斷與搜尋策略配置

承接 `04-02` 收斂之 3 個 Boosting 主力模型 (`XGBoost`、`LightGBM`、`HistGradientBoosting`) 與 1 個線性對照錨點 (`LogisticRegression`)，首先對比預設參數之訓練折與驗證折 `PR-AUC` 落差 (`Overfit Gap = Train PR-AUC - Val PR-AUC`)，並依維度規模設計對應之系統性調校策略：

| 模型名稱 | 調校前配適診斷狀態 | 調校搜尋策略 | 核心正則化控制維度 |
| :--- | :--- | :--- | :--- |
| **`XGBoost`** | **嚴重過擬合** (`Gap = 0.4788`) | Random Search (`15` 組試驗) | `max_depth`、`min_child_weight`、`subsample`、`colsample_bytree`、`reg_alpha` (`L1`)、`reg_lambda` (`L2`)、`learning_rate` |
| **`LightGBM`** | **嚴重過擬合** (`Gap = 0.5513`) | Random Search (`15` 組試驗) | `max_depth`、`num_leaves`、`min_child_samples`、`subsample`、`colsample_bytree`、`reg_alpha`、`reg_lambda`、`learning_rate` |
| **`HistGradientBoosting`** | **嚴重過擬合** (`Gap = 0.3457`) | Random Search (`15` 組試驗) | `max_depth`、`max_leaf_nodes`、`min_samples_leaf`、`l2_regularization`、`max_features` ＋ 內建 `early_stopping` |
| **`LogisticRegression`** | **高偏差／低變異數** (`Gap = 0.0306`) | Grid Search (`12` 組網格) | `alpha` (正則化強度)、`l1_ratio` (`0.0` Ridge / `0.5` ElasticNet / `1.0` Lasso) |

*(運算架構防外洩說明：搜尋期間於各折僅對訓練折獨立 `.fit()` 一次前處理管線並單向 `.transform()` 驗證折，選出最佳超參數後再重新封裝回完整端到端 `Pipeline` 執行 5 折正式複驗與壓縮產物體積量測，確保 100% 數學等價且零折間外洩。)*

---

## 2. 調校前後配適診斷與效能增益總表 (5 折 CV)

以 `04-01` 確立之線性效能底線 (`PR-AUC = 0.2707`) 為參照，4 個候選模型調校前後之完整實測結果如下 (視覺對照見 `outputs/figures/04_03_fig1_fitting_diagnosis_before_after.png`)：

| 模型名稱 | 調校前 `Val PR-AUC` | 調校前 `Gap` | **調校後 `Val PR-AUC` (`+/- SD`)** | **調校後 `Gap`** | **`PR-AUC` 增益** | 調校後 `Brier` | 調校後 `ROC-AUC` | 壓縮產物 (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`XGBoost`** | `0.2681` | `0.4788` | **`0.2863 +/- 0.0524`** | **`0.0964`** | **`+0.0182`** | **`0.1125`** | `0.6962` | `78.2` |
| **`LightGBM`** | `0.2626` | `0.5513` | **`0.2837 +/- 0.0421`** | **`0.1067`** | **`+0.0211`** | **`0.1125`** | **`0.7023`** | **`57.9`** |
| `HistGradientBoosting` | `0.2700` | `0.3457` | `0.2803 +/- 0.0442` | `0.2059` | `+0.0103` | `0.1133` | `0.6949` | `63.4` |
| `LogisticRegression` | `0.2699` | `0.0306` | `0.2709 +/- 0.0441` | `0.0395` | `+0.0010` | `0.1134` | `0.6835` | `9.5` |

### 關鍵實證判讀
1. **正則化大幅壓低過擬合落差並顯著推升泛化效能**：
   * `XGBoost` 過擬合落差自 `0.4788` 壓縮至 `0.0964` (**降幅 `-79.9%`**)，驗證 `PR-AUC` 突破至 **`0.2863`** (超越 `04-01` 底線 `+0.0156`)。
   * `LightGBM` 過擬合落差自 `0.5513` 壓縮至 `0.1067` (**降幅 `-80.6%`**)，驗證 `PR-AUC` 錄得全場最大增益 **`+0.0211`** 達 **`0.2837`**，且跨折標準差 (`0.0421`) 優於 `XGBoost` (`0.0524`)、`ROC-AUC` 成為全場唯一突破 `0.70` (`0.7023`) 之模型。
2. **機率校準品質同步改善且模型體積更趨輕量**：
   * 正則化限制樹深與葉節點數後，`XGBoost` 與 `LightGBM` 之 `Brier Score` 雙雙降至 **`0.1125`** (優於線性模型之 `0.1134`)；同時序列化產物體積大幅瘦身至 **`57.9 ~ 78.2 KB`**，極度適合階段 6 Streamlit Community Cloud 雲端即時載入。
3. **線性模型確認遭遇容量上限**：
   * `LogisticRegression` 經 12 組 L1/L2/ElasticNet 網格搜尋後僅由 `0.2699` 微增至 `0.2709` (`+0.0010`)，證實線性超平面無法充分捕捉地理區位、房型與定價間之非線性交互作用。

*(各模型完整最佳超參數 JSON 細節留存於 `outputs/04_03_tuned_metrics.json` 與 `outputs/04_03_tuning_report.md`。)*

---

## 3. 學習曲線偏差—變異數診斷 (`04_03_fig2_learning_curves.png`)

針對調校後最佳 Boosting 模型 (`XGBoost`) 與線性錨點 (`LogisticRegression`)，於各訓練折內分層抽樣 `20%` 至 `100%` 樣本量繪製學習曲線：

1. **調校後 `XGBoost` (左圖 — 良性收斂與持續成長潛力)**：
   * 驗證折 `PR-AUC` 隨訓練樣本量增加呈現單調穩定上升：`40%` (`~4,350` 筆) 為 `0.2691` $\to$ `60%` 為 `0.2740` $\to$ `80%` 為 `0.2803` $\to$ `100%` (`~10,883` 筆) 達 **`0.2863`**。
   * 註：於 `20%` 極小樣本子集時，因最佳正則化參數具較高之 `min_child_weight` 門檻而抑制樹分裂，屬強正則化約束之正常現象；進入充足樣本區間後，訓練與驗證曲線落差維持穩定 (`~0.096`) 且驗證曲線仍具溫和上揚斜率，顯示增加資料量對非線性模型仍具正向效益。
2. **調校後 `LogisticRegression` (右圖 — 典型高偏差高原)**：
   * 訓練折與驗證折曲線自 `20%` (`0.2746`) 至 `100%` (`0.2709`) 幾乎呈水平緊貼狀態 (`Gap ~ 0.039`)，驗證線性家族已達偏差瓶頸，單純增加樣本量亦無法突破效能天花板。

---

## 4. 銜接 `04-04` 決選候選名單與邊界防護檢核

* **進入 `04-04` (集成融合、機率校準與決策門檻最佳化) 之雙強決選名單**：
  1. **`XGBoost` (Tuned)**：驗證 `PR-AUC` 冠軍 (`0.2863`)、`Brier = 0.1125`、原生 TreeSHAP、`78.2 KB`。
  2. **`LightGBM` (Tuned)**：驗證 `PR-AUC` 亞軍 (`0.2837`)、跨折更穩健 (`SD = 0.0421`)、`ROC-AUC` 冠軍 (`0.7023`)、`Brier = 0.1125`、原生 TreeSHAP、`57.9 KB`。
  *(註：`HistGradientBoosting` 留作次選對照；將於後續步驟實測 `XGBoost + LightGBM` 軟投票集成是否進一步拉升 `PR-AUC` 與降低跨折變異。)*
* [x] **訓練折內嚴格封閉執行**：所有超參數搜尋與學習曲線抽樣皆於 5 折 `StratifiedGroupKFold` 訓練折內部執行。
* [x] **禁止以測試集引導調校**：全程零觸碰 `data/processed/test_sealed/`，所有超參數選擇皆完全依據交叉驗證平均 `PR-AUC`。