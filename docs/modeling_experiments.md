# 模型建置、系統性比較與最佳模型定案紀錄

> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **文件定位**：ML Universal SOP v3.0 階段 4 必要交付物 (研究報告／期末報告第四章「模型建置、調校與後處理實驗」核心實證基礎)  
> **防外洩聲明**：本階段全體 18 筆實驗、超參數搜尋、折內機率校準比較、決策門檻鎖定及最終全訓練集重新擬合，皆嚴格限定於訓練／驗證集 (`data/processed/train_val.parquet`, `n = 13,604`, 正類 `14.00%`) 執行，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`, `n = 3,402`)。

---

## 1. 統一驗證框架與實驗總覽

* **交叉驗證策略**：5 折 `StratifiedGroupKFold` (`n_splits=5`, `shuffle=True`, `random_state=42`)，依 `host_id` 進行嚴格群組隔離 (5/5 折跨折房東交集皆為 `0`)，各驗證折正類盛行率鎖定於 `13.98% ~ 14.00%`。
* **不平衡策略對齊**：依階段 3 (`03-05`) 實證決議，全體模型均於原始真實先驗分佈 (`Unweighted`, `14.00%`) 下訓練，不啟用資料層級重抽樣，確保預測機率具備統計校準意義。
* **唯一主要評估指標**：`PR-AUC` (跨折統計以樣本標準差 `ddof=1` 呈現 `Mean +/- SD`)，輔以 `Brier Score` 與 `ROC-AUC`。
* **完整結構化實驗紀錄檔**：`outputs/experiment_log.csv` (涵蓋 `04-01` 至 `04-05` 共 `18` 筆可追溯實驗)。

---

## 2. 跨階段關鍵實驗實證比較表 (節錄自 `outputs/experiment_log.csv`)

| 階段 | 模型與架構名稱 | 前處理設定 | 5 折 `PR-AUC` (`Mean +/- SD`) | 5 折 `Brier` | 5 折 `ROC-AUC` | 單折／全訓耗時 (秒) | 壓縮體積 (KB) | 後處理與門檻設定 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `04-01` | `Dummy (most_frequent)` | 無 (僅目標先驗) | `0.1400 +/- 0.0001` | `0.1400` | `0.5000` | - | - | `uncalibrated`, `tau=0.50` (準確率 `86.00%` 陷阱) |
| `04-01` | `Heuristic Rules (3 rules)` | 3 條 $\le t_0$ 靜態規則 | `0.2179 +/- 0.0257` | `0.1156` | `0.6415` | - | - | `uncalibrated`, `tau=0.50` |
| `04-01` | `LogReg Base (25d)` | `linear_25d` (`03-03`) | `0.2707 +/- 0.0494` | `0.1135` | `0.6804` | - | - | 確立階段 4 線性效能底線 (`0.2707`) |
| `04-02` | `LogisticRegression` (預設) | `linear_37d_FE` | `0.2700 +/- 0.0431` | `0.1134` | `0.6848` | `0.80` | `9.5` | `uncalibrated`, `tau=0.50` |
| `04-02` | `HistGradientBoosting` (預設) | `tree_37d_FE` | `0.2684 +/- 0.0267` | `0.1139` | `0.6941` | `0.95` | `97.3` | 嚴重過擬合 (`Gap=0.3457`) |
| `04-02` | `XGBoost` (預設) | `tree_37d_FE` | `0.2681 +/- 0.0105` | `0.1149` | `0.6864` | `0.99` | `228.6` | 嚴重過擬合 (`Gap=0.4788`) |
| `04-02` | `RandomForest` (預設) | `tree_37d_FE` | `0.2653 +/- 0.0252` | `0.1159` | `0.6771` | `2.68` | `8,886.1` | 體積龐大，初篩淘汰 |
| `04-02` | `LightGBM` (預設) | `tree_37d_FE` | `0.2639 +/- 0.0138` | `0.1156` | `0.6843` | `0.76` | `296.4` | 嚴重過擬合 (`Gap=0.5513`) |
| `04-02` | `MLP (64,32)` / `ExtraTrees` / `KNN` | `linear` / `tree` | `0.2276 ~ 0.2527` | `0.1157 ~ 0.1220` | `0.6313 ~ 0.6682` | `0.25 ~ 2.00` | `116 ~ 21,688` | 效能落後，初篩淘汰 |
| `04-03` | `LogisticRegression (Tuned)` | `linear_37d_FE` | `0.2709 +/- 0.0441` | `0.1134` | `0.6835` | `0.72` | `9.5` | 學習曲線確認遭遇高偏差高原 |
| `04-03` | `HistGradientBoosting (Tuned)` | `tree_37d_FE` | `0.2803 +/- 0.0442` | `0.1133` | `0.6949` | `0.85` | `63.4` | 過擬合落差降至 `0.2059` |
| `04-03` | `LightGBM (Tuned)` | `tree_37d_FE` | `0.2837 +/- 0.0421` | `0.1125` | `0.7023` | `0.68` | `57.9` | 過擬合落差暴減 `-80.6%` (`0.1067`) |
| `04-03` | `XGBoost (Tuned)` | `tree_37d_FE` | `0.2863 +/- 0.0524` | `0.1125` | `0.6962` | `0.75` | `78.2` | 過擬合落差暴減 `-79.9%` (`0.0964`) |
| **`04-04/05`** | **`SoftBlend (0.5 XGB + 0.5 LGB)`** | **`tree_37d_FE` (端到端)** | **`0.2892`** | **`0.11223`** | **`0.7031`** | **`1.37` (全訓)** | **`138.3`** | **`uncalibrated` (`ECE=0.00736`), 鎖定 `tau=0.165`** |

---

## 3. 最終模型選型理由 (簡約原則與多維度權衡)

依據模型簡約原則 (Parsimony)、驗證效能、機率校準品質、可解釋性與階段 6 Streamlit 雲端部署需求，正式定案 **`SoftBlend (0.5 XGBoost + 0.5 LightGBM)`** 為最終優勝模型：
1. **排序與校準雙冠**：5 折驗證 `PR-AUC` 達 **`0.2892`**，較 `04-01` 線性效能底線 (`0.2707`) 提升 `+0.0185`，同時取得全場最低 `OOF_Brier` (`0.11223`) 與極低預期校準誤差 (`ECE = 0.00736`)。
2. **簡潔穩定且原生支援可解釋性**：僅結合兩個經嚴格正則化之淺層梯度提升樹 (`VotingClassifier(voting="soft", weights=[0.5, 0.5])`)，排除複雜堆疊 (Stacking) 過擬合風險；兩基模型皆原生支援 TreeSHAP，集成特徵貢獻度可透過線性可加性精確拆解。
3. **極致輕量與低延遲推論**：全訓練集重新擬合僅耗時 **`1.37 秒`**，完整端到端序列化檔案 `artifacts/best_model.joblib` 僅 **`138.3 KB`**，單筆推論延遲約 `21 毫秒`，完美適配免費雲端部署資源限制。
4. **後處理參數鎖定**：驗證集折內校準實證顯示原生輸出已具最優 `Brier Score`，故保留 `uncalibrated`；於不對稱錯誤成本曲線 (`FN:FP = 4:1`) 谷底區間鎖定唯一決策門檻 **`decision_threshold = 0.165`** (`Recall = 50.84%`, `Precision = 25.64%`, `Alert Rate = 27.76%`)，徹底解決預設門檻 `0.50` 漏報率高達 `98.9%` 之問題。

---

## 4. 全訓練集重新擬合與端到端封裝驗證 (`src/train_final_model.py`)

嚴格遵守「不抽取單一交叉驗證折模型」與「嚴禁混入獨立封存測試集」原則，合併全部 `13,604` 筆訓練／驗證樣本 (`train_val.parquet`) 執行完整 `.fit()`，並以單一標準 `scikit-learn Pipeline` 整合階段 3 前處理管線 (`src.features.build_full_preprocessing_pipeline("tree")`) 與定案軟投票分類器：

### 4.1 封裝產物清冊 (`artifacts/` 與 `outputs/`)
* `artifacts/best_model.joblib` (`138.3 KB`) — 完整端到端推論管線 (直接接收 13 項原始靜態白名單輸入 $\to$ 自動正規化與衍生 37 維特徵 $\to$ 輸出風險機率)。
* `artifacts/best_model_meta.json` — 鎖定超參數、權重、決策門檻 `0.165`、輸入／輸出欄位契約與套件版本元資料。
* `outputs/experiment_log.csv` — 階段 4 全部 `18` 筆實驗結構化紀錄表。
* `configs/config.yaml` — 已同步回寫 `best_model_artifact`、`selected_model`、`calibration_method` 與 `decision_threshold: 0.165`。

### 4.2 端到端反序列化推論一致性驗證 (零觸碰 `test_sealed/`)
| 測試情境 | 筆數 | 平均預測風險機率 | 預警比例 (`>= 0.165`) | 推論耗時 (ms) | 記憶體 vs. 磁碟最大誤差 | 一致性檢核 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Cold-Start Batch (n=200)` | `200` | `0.1745` | `44.00%` | `44.1` | **`0.0`** | **PASS** |
| `Streamlit Raw Mock (n=2)` | `2` | `0.1574` | `50.00%` | `41.9` | **`0.0`** | **PASS** |

* **模擬 Streamlit 原始髒值單筆推論實測**：
  * `Mock_1` (曼哈頓 `Hotel room`、`Exempt`、15 間代管、未見社區、`"Studio"`、`"Not specified"`)：預測風險機率 **`0.2854`** $\to$ **`High Risk (1)`**。
  * `Mock_2` (布魯克林 `Williamsburg` 整套房源、註冊執照碼 `"OSE-STRREG-0001234"`、1 間自營)：預測風險機率 **`0.0294`** $\to$ **`Low Risk (0)`**。

---

## 5. 階段 4 產出視覺化圖表清冊 (`outputs/figures/`)

1. `04_01_fig1_baseline_comparison.png` — 多層次基準模型 `PR-AUC` 效能底線與準確率陷阱對照圖
2. `04_02_fig1_model_leaderboard_pr_auc.png` — 五大演算法家族 8 候選模型 `PR-AUC` 與 `Brier Score` 排行榜
3. `04_02_fig2_efficiency_tradeoff.png` — 效能 vs. 訓練耗時與 Streamlit 產物體積權衡散佈圖
4. `04_03_fig1_fitting_diagnosis_before_after.png` — 調校前後驗證 `PR-AUC` 增益與過擬合落差收斂對照圖
5. `04_03_fig2_learning_curves.png` — 最佳調校 Boosting 模型與線性錨點學習曲線診斷圖
6. `04_04_fig1_calibration_reliability.png` — 驗證集可靠性曲線 (Reliability Diagram) 與 `ECE` 對照圖
7. `04_04_fig2_threshold_cost_curve.png` — 精確率／召回率／$F_\beta$ 權衡與不對稱誤判成本掃描曲線

---

## 6. 階段 4 必要交付物清冊與快速放行檢核 (`04-06` Stage 4 Sign-off)

| 交付等級 | 對應交付項目 | 本專案到位路徑與驗收狀態 |
| :---: | :--- | :--- |
| **必備 1** | 建模實驗總紀錄與比較表 | `docs/modeling_experiments.md`、`outputs/experiment_log.csv` (`18` 筆完整可追溯實驗) — **到位** |
| **必備 2** | 定案模型產物組合與組態同步 | `artifacts/best_model.joblib` (`138.3 KB`，整合階段 3 前處理管線)、`artifacts/best_model_meta.json`、`configs/config.yaml` (回寫 `decision_threshold: 0.165` 與 `uncalibrated`) — **到位** |
| **選配** | 訓練診斷與後處理視覺化圖表 | `outputs/figures/04_01_fig1.png` 至 `04_04_fig2.png` (共 7 張實證圖表) — **到位** |

### 快速放行檢核 (Stage 4 Sign-off)
* [x] **統一公平比較**：所有基準模型與五大演算法家族共 8 個候選模型皆於 100% 相同之 5 折 `StratifiedGroupKFold` (`host_id` 零交集) 與主要指標 `PR-AUC` 下公平比較，以 `Mean +/- SD` (`ddof=1`) 呈現並完整記錄訓練耗時與壓縮體積。
* [x] **零折間外洩與驗證集後處理鎖定**：所有超參數搜尋與折內校準比較皆嚴格封閉於訓練折內部執行，機率校準決議 (`uncalibrated`) 與唯一決策門檻 (`0.165`) 已於驗證集鎖定並寫入 `configs/config.yaml`。
* [x] **全訓練集重訓與測試集 100% 封存**：最終定案模型 `SoftBlend (0.5 XGB + 0.5 LGB)` 僅於完整訓練／驗證集 (`13,604` 筆) 完成重新擬合並通過反序列化單筆推論驗證 (`Max_Abs_Diff = 0.0`)；獨立測試集 (`data/processed/test_sealed/`) 截至本階段結束仍維持 100% 唯讀封存零觸碰，正式放行進入 **階段 5 (獨立測試集解封評估、誤差分析與 SHAP 可解釋性解析)**。