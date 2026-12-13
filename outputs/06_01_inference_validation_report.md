# 階段 6 (06-01) 推論產物整合與輸入檢核自檢報告

> 本報告由 `src/inference.py` 自動執行 7 項整合與邊界防呆測試產出，全程零觸碰獨立封存測試集。

## 1. 雲端推論產物體積與資源控管摘要 (GitHub < 100 MB / Streamlit Cloud 1 GB RAM)

| 產物檔案路徑 | 功能角色 | 磁碟大小 (KB) |
| --- | --- | :---: |
| `artifacts/best_model.joblib` | 階段 3 前處理 + 階段 4 SoftBlend 端到端推論管線 | `138.3 KB` |
| `artifacts/ui_reference_catalog.json` | 行政區／社區選單與中位數預設座標表 (零原始個資) | `40.2 KB` |
| `artifacts/shap_background.joblib` | 100 筆匿名編碼 TreeSHAP 背景矩陣 (`float32`) | `4.9 KB` |
| **雲端推論產物總體積** | **遠低於 GitHub 100 MB 限制與免費雲端記憶體上限** | **`183.4 KB`** |

- 鎖定校準策略：`uncalibrated` | 鎖定決策門檻：`decision_threshold = 0.165`

## 2. 7 項推論整合與輸入防呆單元測試結果

| Test_Case | Expected | Result | Status |
| --- | --- | --- | --- |
| T1. Standard Single Input | Valid Prob & Label | Prob=0.1689, y=1, 258.77ms | PASS |
| T2. Dirty High-Risk + Unseen Geo | High Risk + Warning | Prob=0.3520, y=1, Warn=1 | PASS |
| T3. Registered Safe Listing | Low Risk (y=0) | Prob=0.0235, y=0 | PASS |
| T4. Guardrail: Missing Column | InputValidationError | Caught (1 error) | PASS |
| T5. Guardrail: Hard Bounds | Catch >=4 Violations | Caught (4 errors) | PASS |
| T6. Batch + Shuffled Columns | 3 Rows Exact Parity | 3 rows OK, Warns=1 | PASS |
| T7. Realtime Single TreeSHAP | Recon Err < 0.002 | Err=0.00000, 1547.5ms | PASS |
