# 階段 3 (03-06) 前處理管線封裝與端到端一致性驗證自動報告

> 本報告由 `src/features.py` 僅使用訓練／驗證集 (`data/processed/train_val.parquet`, `n = 13,604`) 擬合並序列化匯出，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。

## 1. 封裝管線產物清冊 (`artifacts/`)

| 產物檔案路徑 | 用途與架構說明 | 檔案大小 (KB) | 輸出維度 |
| --- | --- | :---: | :---: |
| `artifacts/preprocessor.joblib` | 預設主線前處理管線 (樹模型版：決定性正規化 + 12 項領域特徵 + 統計編碼) | `7.8 KB` | `37` 維 |
| `artifacts/preprocessor_tree.joblib` | 樹狀集成模型專用前處理管線 (維持數值原尺度不變性) | `7.8 KB` | `37` 維 |
| `artifacts/preprocessor_linear.joblib` | 線性／距離敏感模型專用前處理管線 (含 99.5% 截尾 + `log1p` + 縮放) | `9.0 KB` | `37` 維 |
| `artifacts/preprocessor_meta.json` | 原始 13 欄推論輸入契約、37 維輸出特徵清單與版本元資料 | `~2 KB` | - |

## 2. 端到端一致性驗證結果 (記憶體管線 vs. 磁碟 `joblib.load` 產物)

| Test_Case | Pipeline | Rows | Dims | Max_Abs_Diff | Exact_Parity |
| --- | --- | --- | --- | --- | --- |
| Cold-Start Batch (n=200) | Tree Pipeline | 200 | 37 | 0.0 | PASS |
| Cold-Start Batch (n=200) | Linear Pipeline | 200 | 37 | 0.0 | PASS |
| Streamlit Raw Mock (n=2) | Tree Pipeline | 2 | 37 | 0.0 | PASS |
| Streamlit Raw Mock (n=2) | Linear Pipeline | 2 | 37 | 0.0 | PASS |

## 3. 防外洩與推論邊界檢核

- 僅於訓練集擬合確認：`PASS` (`train_val.parquet`, `n = 13,604`)
- 推論管線不含資料層級重抽樣 (SMOTE/ROS/RUS)：`PASS` (依 03-05 實證捨棄)
- 推論管線不含非參數降維 (t-SNE/UMAP)：`PASS`
- Streamlit 原始髒值單筆模擬 (`Studio` / `Not specified` / 執照字號 / 未知社區)：`PASS` (零報錯、零 `NaN`/`Inf`、100% 數值一致)
