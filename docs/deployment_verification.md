# 階段 6 (06-03)：離線與線上推論一致性驗證報告

> **文件狀態**：已定案 (依據 `src/verify_golden_samples.py` 完成階段 5 離線基準與 Streamlit Community Cloud 線上原型逐筆浮點數比對，達成 `8/8 PASS` 零落差驗收)  
> **專案代號**：`nyc_airbnb_risk_v2.0`  
> **研究主題**：無評分與新上架房源品質風險預測  
> **線上公開原型網址**：[https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/](https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/)

---

## 1. 驗證協定與零推論落差標準 (`Zero Training-Serving Skew`)

為驗證本機 Windows 10 離線評估環境 (階段 5) 與 Linux 雲端 Streamlit Community Cloud 線上服務環境 (階段 6) 具備 100% 數學與邏輯一致性，自階段 5 已解封之獨立測試集 (`data/processed/test_sealed/test.parquet`, `n = 3,402`) 嚴選 **8 筆去識別化黃金樣本 (`GS_01` ~ `GS_08`)**，徹底移除 `id`、`host_id` 與真實標籤後執行雙端對照：

* **離線基準端 (Stage 5)**：直接載入階段 4 定案端到端產物 `artifacts/best_model.joblib` (`SoftBlend: 0.5 XGBoost + 0.5 LightGBM`)，套用鎖定決策門檻 `decision_threshold = 0.165` (`uncalibrated`)。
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
  * **邊界數值與異常格式防呆實測**：線上單筆表單邊界輸入與批次 CSV 推論均正常運作並顯示清晰提示，未發生任何未處理之程式例外 (`Traceback`)。

---

## 3. 實證素材與公開網址歸檔清單

1. **線上互動原型公開網址**：[https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/](https://nycairbnbriskv20-jzqwnxkz5wm6q3gvml56ks.streamlit.app/) (已同步歸檔於專案根目錄 `README.md`)。
2. **自動化一致性驗證程式**：`src/verify_golden_samples.py`。
3. **去識別化黃金樣本與比對紀錄**：
   * `outputs/06_03_golden_samples_input.csv` (8 筆去識別化 13 欄輸入檔，可直接用於簡報現場實機展示上傳)
   * `outputs/06_03_offline_golden_baseline.json` (離線基準機率、鎖定門檻與前三大 TreeSHAP 因子)
   * `outputs/06_03_parity_verification_report.md` (自動化逐筆比對報告)
4. **線上操作畫面截圖存檔路徑 (`outputs/figures/`)**：
   * `outputs/figures/06_03_fig1_online_home.png` — 線上首頁表單與側邊欄模型規格畫面
   * `outputs/figures/06_03_fig2_online_single_shap.png` — 單筆高風險推論與即時 TreeSHAP 風險因子長條圖畫面
   * `outputs/figures/06_03_fig3_online_batch_parity.png` — 批次黃金樣本上傳推論與結果統計畫面