# 階段 6 (06-03 / 06-04)：離線與線上推論一致性驗證與部署驗收報告

> **文件狀態**：已定案 (依據 `src/verify_golden_samples.py` 完成階段 5 離線基準與 Streamlit Community Cloud 線上原型逐筆浮點數比對，達成 `8/8 PASS` 零落差驗收與階段 6 總結案)  
> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **研究主題**：無評分與新上架房源品質風險預測  
> **線上公開原型網址**：[https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/](https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/)

---

## 1. 驗證協定與零推論落差標準 (`Zero Training-Serving Skew`)

為驗證本機 Windows 10 離線評估環境 (階段 5) 與 Linux 雲端 Streamlit Community Cloud 線上服務環境 (階段 6) 具備 100% 數學與邏輯一致性，自階段 5 已解封之獨立測試集 (`data/processed/test_sealed/test.parquet`, `n = 3,402`) 嚴選 **8 筆去識別化黃金樣本 (`GS_01` ~ `GS_08`)**，徹底移除 `id`、`host_id` 與真實標籤後執行雙端對照：

* **離線基準端 (Stage 5)**：直接載入階段 4 定案端到端產物 `artifacts/best_model.joblib` (`SoftBlend: 0.5 XGBoost + 0.5 LightGBM`, `138.3 KB`)，套用鎖定決策門檻 `decision_threshold = 0.165` (`uncalibrated`)。
* **線上服務端 (Stage 6)**：透過公開部署網址上傳去識別化黃金樣本輸入檔 (`outputs/06_03_golden_samples_input.csv`)，經線上網頁端統一推論引擎 (`src/inference.py`) 計算並匯出預測結果。
* **驗收通過門檻**：分類結果一致度達 **`100% (8/8)`**，且兩端輸出機率之絕對差值滿足 $\vert \hat{p}_{\text{online}} - \hat{p}_{\text{offline}} \vert < 10^{-6}$。

---

## 2. 黃金樣本挑選覆蓋度與逐筆對照驗收結果

### 2.1 8 筆代表性黃金樣本設計覆蓋維度
1. **`GS_01` (`High Risk - Strong Alert`)**：高風險商業短租典型案例 (`Manhattan`, `Hotel room`, `Exempt`, `25` 間房源)。
2. **`GS_02` (`High Risk - Moderate Alert`)**：中高風險預警案例 (`Manhattan`, `Private room`, `No License`)。
3. **`GS_03` (`Boundary Near Tau +Side`)**：緊鄰鎖定門檻正側試金石 (`0.1652 >= 0.165`)，驗證微小正偏差不致誤翻為低風險。
4. **`GS_04` (`Boundary Near Tau -Side`)**：緊鄰鎖定門檻負側試金石 (`0.1649 < 0.165`)，與 `GS_03` 僅差 `0.0003`，精準檢驗雙端浮點數零漂移。
5. **`GS_05` (`Low Risk - Safe Registered`)**：合法註冊且低開放度之安全自營房源 (`Registered`, `0.0207`)。
6. **`GS_06` (`Boundary: Missing baths`)**：包含原始文字型缺失值 `baths = "Not specified"`，驗證線上管線訓練集中位數補值一致性。
7. **`GS_07` (`Boundary: Unseen Neighbourhood`)**：包含訓練集未見細分社區 (`OOD Geo`)，驗證線上頻率與平滑目標編碼安全降級一致性。
8. **`GS_08` (`Boundary: High Price + 'Studio'`)**：包含高價位尾部定價與文字型臥室編碼 `bedrooms = "Studio"`，驗證冪等正規化一致性。

### 2.2 離線 (Stage 5) vs. 線上雲端 Streamlit 逐筆對照總表
| 樣本編號 | 測試情境與邊界類型 | 離線機率 (`Stage 5`) | 線上機率 (`Streamlit`) | 絕對差值 (`Abs_Diff`) | 離線判定 | 線上判定 | 驗收狀態 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GS_01`** | High Risk (Strong Alert) | `0.5482` | `0.5482` | **`0.00e+00`** | `High Risk` | `High Risk` | **PASS** |
| **`GS_02`** | High Risk (Moderate Alert) | `0.2991` | `0.2991` | **`0.00e+00`** | `High Risk` | `High Risk` | **PASS** |
| **`GS_03`** | Boundary Near Tau (`+Side >=0.165`) | `0.1652` | `0.1652` | **`0.00e+00`** | `High Risk` | `High Risk` | **PASS** |
| **`GS_04`** | Boundary Near Tau (`-Side <0.165`) | `0.1649` | `0.1649` | **`0.00e+00`** | `Low Risk` | `Low Risk` | **PASS** |
| **`GS_05`** | Low Risk (Safe Registered) | `0.0207` | `0.0207` | **`0.00e+00`** | `Low Risk` | `Low Risk` | **PASS** |
| **`GS_06`** | Boundary: Missing `baths` (`Not specified`) | `0.1269` | `0.1269` | **`0.00e+00`** | `Low Risk` | `Low Risk` | **PASS** |
| **`GS_07`** | Boundary: Unseen Neighbourhood (`OOD Geo`) | `0.1361` | `0.1361` | **`0.00e+00`** | `Low Risk` | `Low Risk` | **PASS** |
| **`GS_08`** | Boundary: High Price + `'Studio'` String | `0.1157` | `0.1157` | **`0.00e+00`** | `Low Risk` | `Low Risk` | **PASS** |

* **驗收總結**：
  * **分類結果一致度**：**`100% (8/8 完全一致)`**。
  * **最大機率絕對差值**：**`0.00e+00`** (遠優於 `< 1.00e-06` 容忍標準)。

---

## 3. 邊界防呆測試紀錄與線上系統操作說明

### 3.1 輸入邊界與異常格式防呆實測紀錄
透過 `src/inference.py` 與線上 Streamlit 網頁實測以下邊界與異常情境，全程均顯示友善提示，未發生任何未處理之程式例外 (`Traceback`)：
1. **單筆表單硬邊界約束**：網頁端元件依據 `HARD_BOUNDS` 鎖定物理合理區間 (`price >= 1`、`availability_365` `[0, 365]`、`latitude` `[40.45, 40.95]`、`longitude` `[-74.30, -73.65]`、`bedrooms = 0` 自動轉為 `"Studio"`)；切換行政區與細分社區時自動帶入訓練集中位數座標與定價參考。
2. **極端邊界警語提示**：輸入高價尾部 (`price > $10,000`)、超長入住天數 (`minimum_nights > 365`) 或訓練集未見過之細分社區時，系統安全降級推論並於結果下方顯示藍色防呆提示框 (`st.info`)。
3. **批次 CSV 異常攔截**：上傳缺少必要白名單欄位、含負定價或非法行政區名稱之 CSV 檔案時，`InputValidationError` 精準攔截並逐條列出修正建議 (`st.error`)，不中斷服務運作。

### 3.2 線上互動原型操作指南 (供研究報告附錄與簡報展示)
1. **單筆新上架房源風險評估 (`Tab 1`)**：
   * 於頂部「簡報展示快速情境」下拉選單挑選預設範例 (如「高風險商業短租範例」或「低風險合規自營範例」) 並點選「套用範例情境」，或自行選擇行政區、細分社區與各項 $t_0$ 靜態規格。
   * 勾選「同步計算即時 TreeSHAP 單筆風險因子拆解」後點選「執行品質風險評估」，即可檢視預測高風險機率、相對於鎖定門檻 `tau = 0.165` 之水平風險量尺，以及即時單筆 TreeSHAP 正負貢獻水平長條圖。
2. **批次 CSV 上傳推論 (`Tab 2`)**：
   * 點選「下載標準 13 欄批次範例檔」取得範本 (或直接上傳 `outputs/06_03_golden_samples_input.csv`)，按下「開始執行批次推論」即可檢視高風險預警統計、機率分佈直方圖並下載完整預測 CSV。
3. **模型規格與研究邊界 (`Tab 3` 與側邊欄)**：
   * 檢視階段 5 獨立測試集盲測成績 (`PR-AUC = 0.2713`、`ROC-AUC = 0.7169`、`Brier = 0.1122`、`Recall@0.165 = 54.20%`)、公平性切片限制與 `Attribution != Causality` 聲明。

---

## 4. 實證素材與公開網址歸檔清單

1. **線上互動原型公開網址**：[https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/](https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/) (已同步歸檔於專案根目錄 `README.md`)。
2. **核心應用程式與驗證腳本**：`app.py`、`src/inference.py`、`src/verify_golden_samples.py`。
3. **去識別化黃金樣本與比對紀錄**：
   * `outputs/06_03_golden_samples_input.csv` (8 筆去識別化 13 欄輸入檔，可直接用於簡報現場實機展示上傳)
   * `outputs/06_03_offline_golden_baseline.json` (離線基準機率、鎖定門檻與前三大 TreeSHAP 因子)
   * `outputs/06_03_parity_verification_report.md` (自動化逐筆比對報告)
4. **線上操作畫面截圖存檔規範路徑 (`outputs/figures/`)**：
   * `outputs/figures/06_03_fig1_online_home.png` — 線上首頁表單與側邊欄模型規格畫面
   * `outputs/figures/06_03_fig2_online_single_shap.png` — 單筆高風險推論與即時 TreeSHAP 風險因子長條圖畫面
   * `outputs/figures/06_03_fig3_online_batch_parity.png` — 批次黃金樣本上傳推論與結果統計畫面

---

## 5. 階段 6 必要交付物清冊與全專案結案檢核 (`06-04` Stage 6 Sign-off)

| 交付等級 | 對應交付項目 | 本專案到位路徑與驗收狀態 |
| :---: | :--- | :--- |
| **必備 1** | Streamlit 應用程式碼與統一推論模組 | `app.py`、`src/inference.py` (整合 `artifacts/best_model.joblib`、`ui_reference_catalog.json`、`shap_background.joblib` 與 `decision_threshold: 0.165`，具 $t_0$ 輸入檢核與 `@st.cache_resource` 快取) — **到位** |
| **必備 2** | 可公開存取驗證之 Streamlit 線上部署網址 | `https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/` (已透過 GitHub 連動與跨平臺 `requirements.txt` 部署驗證，並同步記錄於 `README.md` 與本報告) — **到位** |
| **必備 3** | 離線與線上推論一致性驗證報告 | `docs/deployment_verification.md` (含 8 筆去識別化黃金樣本零誤差對照表、邊界防呆測試紀錄、操作說明與截圖歸檔路徑) — **到位** |
| **選配** | 專案最終完整歸檔索引 | `docs/project_final_archive.md` (完整彙整階段 0 至階段 6 全部文件與視覺化圖表對應研究報告各章節清冊) — **到位** |

### 快速放行檢核 (Stage 6 & Full Project Sign-off)
* [x] **跨環境建置與公開網址驗證通過**：線上部署網址可公開開啟並正常載入模型與即時 TreeSHAP，輸入邊界數值與異常 CSV 皆能妥善防呆提示，零程式例外錯誤。
* [x] **零訓練與推論落差 (`Zero Training-Serving Skew`)**：8 筆黃金樣本於本機離線端 (Windows 10) 與線上網頁端 (Linux 雲端容器) 之輸出機率誤差為 `0.00e+00` (`< 10^{-6}`)，分類判定 `100% (8/8)` 完全一致。
* [x] **全階段交付物與版控安全歸檔**：`README.md`、`docs/deployment_verification.md`、`docs/project_final_archive.md` 與全階段報告、圖表皆已完成歸檔，且 `.gitignore` 嚴格隔離原始隱私資料集與衍生資料，正式完成整套 **ML Universal SOP v3.0** 研究與原型驗證流程。