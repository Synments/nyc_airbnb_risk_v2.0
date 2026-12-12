"""階段 3 (03-06) 端到端防外洩前處理與特徵工程封裝模組 (Pipeline Encapsulation)。

功能說明：
1. 統一單一事實來源 (Single Source of Truth)：
   - 整合階段 3 全部決定性清洗規則 (03-01)、統計型前處理 (03-03) 與領域特徵建構 (03-04)，
     封裝為標準 scikit-learn Pipeline，供階段 4 訓練、階段 5 獨立測試與階段 6 Streamlit 共用。
   - 徹底杜絕 Training-Serving Skew：前端 app.py 僅需傳入 13 項原始靜態輸入欄位，
     嚴禁於前端另外手寫清洗或衍生公式。
2. 冪等決定性輸入正規化 (DeterministicInputSanitizer)：
   - 無論輸入為「原始 13 欄表單 (含 Studio / Not specified / 執照字號)」或
     「已經 03-01 清洗之 train_val.parquet」，通過此轉換器皆產出 100% 一致之 14 欄結構。
3. 管線產物序列化與防 __main__ 陷阱設計：
   - 僅使用 data/processed/train_val.parquet (13,604 筆) 擬合管線，絕不觸碰 test_sealed/。
   - 匯出 artifacts/preprocessor_tree.joblib、artifacts/preprocessor_linear.joblib、
     artifacts/preprocessor.joblib (預設樹模型主線) 與 artifacts/preprocessor_meta.json。
   - 依 03-05 實證結果，本專案正式捨棄資料層級重抽樣，且嚴禁於推論管線混入 t-SNE/UMAP。
4. 端到端一致性驗證 (End-to-End Parity Check)：
   - 使用冷啟動母體樣本與模擬 Streamlit 原始髒值單筆輸入，比對記憶體管線與磁碟載入之
     joblib 產物輸出，斷言特徵矩陣數值與欄位順序 100% 完全一致。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from src.feature_engineering import (
    build_fe_linear_pipeline,
    build_fe_tree_pipeline,
)
from src.utils import (
    assert_feature_columns_match,
    load_config,
    resolve_path,
    set_global_seed,
)

# 階段 6 Streamlit 與推論端唯一標準原始輸入契約 (13 項上架靜態白名單欄位)
RAW_SERVING_INPUT_COLS: list[str] = [
    "neighbourhood_group",
    "neighbourhood",
    "latitude",
    "longitude",
    "room_type",
    "price",
    "minimum_nights",
    "calculated_host_listings_count",
    "availability_365",
    "license",
    "bedrooms",
    "beds",
    "baths",
]

# 通過 DeterministicInputSanitizer 後之標準 14 欄結構 (對齊 03-03 / 03-04)
SANITIZED_FEATURE_COLS: list[str] = [
    "price",
    "minimum_nights",
    "calculated_host_listings_count",
    "bedrooms",
    "beds",
    "baths",
    "latitude",
    "longitude",
    "availability_365",
    "neighbourhood_group",
    "room_type",
    "license",
    "neighbourhood",
    "is_studio",
]

BATHS_HIDDEN_MISSING_TOKENS = {"Not specified", "NA", "N/A", "NULL", "None", ""}


def _sanitize_text_col(series: pd.Series) -> pd.Series:
    """逐筆清除字串前後空白與不可見控制字元，並保留原有缺失狀態。"""
    cleaned = (
        series.astype(str)
        .str.replace(r"[\r\n\t]+", " ", regex=True)
        .str.strip()
    )
    return cleaned.where(~series.isna(), other=np.nan)


class DeterministicInputSanitizer(BaseEstimator, TransformerMixin):
    """冪等 (Idempotent) 決定性輸入正規化轉換器。

    確保無論資料來自：
    (1) 階段 3/4 已清洗之 train_val.parquet (含 is_studio、float bedrooms/baths)
    (2) 階段 6 Streamlit 前端表單之原始 13 欄輸入 (可能含 'Studio'、'Not specified' 或執照碼)
    皆會決定性轉換為 100% 一致之 14 欄標準結構，零跨樣本統計量且完全無狀態。
    """

    def __init__(self) -> None:
        pass

    def fit(self, X: pd.DataFrame, y: Any = None) -> DeterministicInputSanitizer:
        self.expected_raw_cols_ = list(RAW_SERVING_INPUT_COLS)
        return self

    def transform(self, X: pd.DataFrame | dict[str, Any]) -> pd.DataFrame:
        if isinstance(X, dict):
            df = pd.DataFrame([X])
        else:
            df = pd.DataFrame(X).copy()

        # 檢核 13 項必備靜態欄位是否齊全
        missing_cols = [c for c in RAW_SERVING_INPUT_COLS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"輸入資料缺少必備靜態白名單欄位：{missing_cols}")

        # 1. 清理類別字串欄位前後空白與不可見字元
        for col in ("neighbourhood_group", "neighbourhood", "room_type", "license"):
            df[col] = _sanitize_text_col(df[col])

        # 2. 冪等收斂 license 為三類狀態 (No License / Exempt / Registered)
        lic_str = df["license"].fillna("No License").astype(str)
        df["license"] = np.where(
            lic_str.isin(["No License", "Exempt", "Registered"]),
            lic_str,
            "Registered",
        )

        # 3. 冪等解析 bedrooms 與 is_studio
        if "is_studio" in df.columns and pd.api.types.is_numeric_dtype(df["bedrooms"]):
            df["is_studio"] = pd.to_numeric(df["is_studio"], errors="coerce").fillna(0).astype("int8")
            df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce").astype("float64")
        else:
            bed_str = _sanitize_text_col(df["bedrooms"])
            is_studio_mask = bed_str.astype(str).str.lower() == "studio"
            df["is_studio"] = is_studio_mask.astype("int8")
            bed_mapped = bed_str.where(~is_studio_mask, other="0")
            df["bedrooms"] = pd.to_numeric(bed_mapped, errors="coerce").astype("float64")

        # 4. 冪等解析 baths ('Not specified' 等隱藏缺失轉標準 NaN)
        if pd.api.types.is_numeric_dtype(df["baths"]):
            df["baths"] = pd.to_numeric(df["baths"], errors="coerce").astype("float64")
        else:
            bath_str = _sanitize_text_col(df["baths"])
            bath_clean = bath_str.where(~bath_str.isin(BATHS_HIDDEN_MISSING_TOKENS), other=np.nan)
            df["baths"] = pd.to_numeric(bath_clean, errors="coerce").astype("float64")

        # 5. 確保所有數值型白名單欄位皆為浮點數，並對硬性物理違規標記 NaN (與 03-01 一致)
        num_numeric_cols = [
            "latitude",
            "longitude",
            "price",
            "minimum_nights",
            "calculated_host_listings_count",
            "availability_365",
            "beds",
        ]
        for col in num_numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

        hard_rules = [
            ("price", df["price"] <= 0),
            ("minimum_nights", df["minimum_nights"] < 1),
            ("availability_365", (df["availability_365"] < 0) | (df["availability_365"] > 365)),
            ("latitude", (df["latitude"] < 40.45) | (df["latitude"] > 40.95)),
            ("longitude", (df["longitude"] < -74.30) | (df["longitude"] > -73.65)),
            ("calculated_host_listings_count", df["calculated_host_listings_count"] < 1),
            ("beds", df["beds"] < 0),
            ("bedrooms", df["bedrooms"] < 0),
            ("baths", df["baths"] < 0),
        ]
        for col, violation_mask in hard_rules:
            if bool(violation_mask.any()):
                df.loc[violation_mask, col] = np.nan

        return df[SANITIZED_FEATURE_COLS].copy()


def build_full_preprocessing_pipeline(
    model_family: str = "tree",
    random_state: int = 42,
) -> Pipeline:
    """建置端到端標準前處理管線 (決定性正規化 -> 12 項領域特徵 -> 統計型前處理)。

    參數：
        model_family: "tree" (樹狀集成模型，維持數值原尺度) 或 "linear" (線性／距離模型)
        random_state: 全域隨機種子 (用於 TargetEncoder 內部折外切分)
    """
    if model_family == "tree":
        fe_pipe = build_fe_tree_pipeline(random_state=random_state)
    elif model_family == "linear":
        fe_pipe = build_fe_linear_pipeline(random_state=random_state, use_pca=False)
    else:
        raise ValueError(f"不支援之 model_family='{model_family}'，請選擇 'tree' 或 'linear'。")

    return Pipeline(
        steps=[
            ("sanitizer", DeterministicInputSanitizer()),
            ("domain_fe", fe_pipe.named_steps["domain_fe"]),
            ("preprocess", fe_pipe.named_steps["preprocess"]),
        ]
    )


def get_pipeline_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """擷取已擬合封裝管線之輸出特徵欄位名稱清單。"""
    return [str(c) for c in fitted_pipeline.named_steps["preprocess"].get_feature_names_out()]


def run_encapsulation_and_parity_check() -> None:
    """於訓練集擬合封裝管線、序列化匯出至 artifacts/ 並執行端到端一致性驗證。"""
    cfg = load_config()
    seed = set_global_seed(int(cfg["reproducibility"]["random_seed"]))

    paths_cfg = cfg["paths"]
    processed_rel = (
        paths_cfg.get("processed_data")
        or paths_cfg.get("processed_dir")
        or "data/processed"
    )
    artifacts_rel = (
        paths_cfg.get("artifacts")
        or paths_cfg.get("artifacts_dir")
        or "artifacts"
    )
    outputs_rel = paths_cfg.get("outputs") or paths_cfg.get("outputs_dir") or "outputs"

    processed_dir = resolve_path(processed_rel)
    artifacts_dir = resolve_path(artifacts_rel)
    outputs_dir = resolve_path(outputs_rel)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    target_col = str(cfg["data"]["target_col"])

    # 1. 嚴格僅載入訓練／驗證集 (13,604 筆) 進行擬合，絕不觸碰 data/processed/test_sealed/
    train_path = processed_dir / "train_val.parquet"
    train_df = (
        pd.read_parquet(train_path)
        if train_path.exists()
        else pd.read_csv(processed_dir / "train_val.csv", encoding="utf-8")
    )
    X_train_raw = train_df[RAW_SERVING_INPUT_COLS].copy()
    y_train = train_df[target_col].to_numpy(dtype=int)

    # 重要防雷：改從 src.features 模組路徑匯入工廠函式，避免 joblib 記錄 __main__ 類別路徑
    import src.features as features_mod

    tree_pipe = features_mod.build_full_preprocessing_pipeline("tree", random_state=seed)
    linear_pipe = features_mod.build_full_preprocessing_pipeline("linear", random_state=seed)

    tree_pipe.fit(X_train_raw, y_train)
    linear_pipe.fit(X_train_raw, y_train)

    tree_out_cols = get_pipeline_feature_names(tree_pipe)
    linear_out_cols = get_pipeline_feature_names(linear_pipe)
    assert len(tree_out_cols) == 37, f"預期樹管線輸出 37 維，實際為 {len(tree_out_cols)} 維"
    assert len(linear_out_cols) == 37, f"預期線性管線輸出 37 維，實際為 {len(linear_out_cols)} 維"

    # 2. 序列化匯出管線產物至 artifacts/
    tree_artifact = artifacts_dir / "preprocessor_tree.joblib"
    linear_artifact = artifacts_dir / "preprocessor_linear.joblib"
    default_artifact = artifacts_dir / "preprocessor.joblib"
    meta_artifact = artifacts_dir / "preprocessor_meta.json"

    joblib.dump(tree_pipe, tree_artifact, compress=3)
    joblib.dump(linear_pipe, linear_artifact, compress=3)
    # 預設主線 preprocessor.joblib 指向實證領先之樹模型管線
    joblib.dump(tree_pipe, default_artifact, compress=3)

    meta_payload = {
        "project": cfg["project"]["name"],
        "stage": "03-06",
        "random_seed": seed,
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version.split()[0],
        "fitted_on": "data/processed/train_val.parquet",
        "train_rows": int(len(train_df)),
        "default_preprocessor": "preprocessor_tree.joblib",
        "raw_serving_input_cols": RAW_SERVING_INPUT_COLS,
        "output_feature_count": len(tree_out_cols),
        "tree_output_feature_names": tree_out_cols,
        "linear_output_feature_names": linear_out_cols,
        "imbalance_resampling_in_pipeline": False,
        "non_parametric_dim_reduction_in_pipeline": False,
    }
    meta_artifact.write_text(
        json.dumps(meta_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 3. 端到端一致性驗證 (End-to-End Parity Check，全程零觸碰 test_sealed/)
    #    測試集 A：自冷啟動母體 (cold_start_pool) 抽取 200 筆真實樣本
    cold_path = processed_dir / "cold_start_pool.parquet"
    cold_df = (
        pd.read_parquet(cold_path)
        if cold_path.exists()
        else pd.read_csv(processed_dir / "cold_start_pool.csv", encoding="utf-8")
    )
    sample_cold = cold_df[RAW_SERVING_INPUT_COLS].head(200).copy()

    #    測試集 B：模擬階段 6 Streamlit 前端單筆原始髒值表單 (含 Studio、Not specified、執照碼、未知社區)
    streamlit_mock_rows = pd.DataFrame(
        [
            {
                "neighbourhood_group": " Manhattan ",
                "neighbourhood": "Unseen_Future_Block_XYZ",
                "latitude": 40.7580,
                "longitude": -73.9855,
                "room_type": "Entire home/apt",
                "price": 185.0,
                "minimum_nights": 30,
                "calculated_host_listings_count": 12,
                "availability_365": 320,
                "license": "OSE-STRREG-0001234",
                "bedrooms": "Studio",
                "beds": 1,
                "baths": "Not specified",
            },
            {
                "neighbourhood_group": "Brooklyn",
                "neighbourhood": "Williamsburg",
                "latitude": 40.7081,
                "longitude": -73.9571,
                "room_type": "Hotel room",
                "price": 240.0,
                "minimum_nights": 2,
                "calculated_host_listings_count": 1,
                "availability_365": 90,
                "license": "Exempt",
                "bedrooms": "2",
                "beds": 2,
                "baths": "1.5",
            },
        ]
    )

    # 重新從磁碟載入序列化產物，驗證跨程序反序列化與 100% 輸出一致
    loaded_tree = joblib.load(default_artifact)
    loaded_linear = joblib.load(linear_artifact)

    parity_records: list[dict[str, Any]] = []
    for test_label, test_X in [
        ("Cold-Start Batch (n=200)", sample_cold),
        ("Streamlit Raw Mock (n=2)", streamlit_mock_rows),
    ]:
        for family_name, mem_pipe, disk_pipe in [
            ("Tree Pipeline", tree_pipe, loaded_tree),
            ("Linear Pipeline", linear_pipe, loaded_linear),
        ]:
            out_mem = np.asarray(mem_pipe.transform(test_X), dtype=float)
            out_disk = np.asarray(disk_pipe.transform(test_X), dtype=float)
            cols_mem = get_pipeline_feature_names(mem_pipe)
            cols_disk = get_pipeline_feature_names(disk_pipe)

            assert_feature_columns_match(cols_mem, cols_disk, f"{test_label}-{family_name}")
            assert np.isfinite(out_mem).all() and np.isfinite(out_disk).all(), (
                f"{test_label}-{family_name} 輸出含 NaN 或 Inf！"
            )
            max_abs_diff = float(np.max(np.abs(out_mem - out_disk)))
            exact_match = bool(np.array_equal(out_mem, out_disk))
            assert exact_match and max_abs_diff == 0.0, (
                f"端到端一致性驗證失敗：{test_label}-{family_name} (max_diff={max_abs_diff})"
            )

            parity_records.append(
                {
                    "Test_Case": test_label,
                    "Pipeline": family_name,
                    "Rows": int(out_disk.shape[0]),
                    "Dims": int(out_disk.shape[1]),
                    "Max_Abs_Diff": max_abs_diff,
                    "Exact_Parity": "PASS",
                }
            )

    parity_df = pd.DataFrame(parity_records)

    # 計算序列化產物檔案大小 (KB)
    tree_kb = tree_artifact.stat().st_size / 1024.0
    linear_kb = linear_artifact.stat().st_size / 1024.0
    default_kb = default_artifact.stat().st_size / 1024.0

    # 4. 自動輸出稽核報告至 outputs/03_06_pipeline_encapsulation_report.md
    report_path = outputs_dir / "03_06_pipeline_encapsulation_report.md"
    headers = list(parity_df.columns)
    table_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
        *[
            "| " + " | ".join(str(v) for v in row) + " |"
            for row in parity_df.itertuples(index=False, name=None)
        ],
    ]

    md_lines = [
        "# 階段 3 (03-06) 前處理管線封裝與端到端一致性驗證自動報告",
        "",
        "> 本報告由 `src/features.py` 僅使用訓練／驗證集 (`data/processed/train_val.parquet`, `n = 13,604`) 擬合並序列化匯出，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。",
        "",
        "## 1. 封裝管線產物清冊 (`artifacts/`)",
        "",
        "| 產物檔案路徑 | 用途與架構說明 | 檔案大小 (KB) | 輸出維度 |",
        "| --- | --- | :---: | :---: |",
        f"| `{artifacts_rel}/preprocessor.joblib` | 預設主線前處理管線 (樹模型版：決定性正規化 + 12 項領域特徵 + 統計編碼) | `{default_kb:.1f} KB` | `37` 維 |",
        f"| `{artifacts_rel}/preprocessor_tree.joblib` | 樹狀集成模型專用前處理管線 (維持數值原尺度不變性) | `{tree_kb:.1f} KB` | `37` 維 |",
        f"| `{artifacts_rel}/preprocessor_linear.joblib` | 線性／距離敏感模型專用前處理管線 (含 99.5% 截尾 + `log1p` + 縮放) | `{linear_kb:.1f} KB` | `37` 維 |",
        f"| `{artifacts_rel}/preprocessor_meta.json` | 原始 13 欄推論輸入契約、37 維輸出特徵清單與版本元資料 | `~2 KB` | - |",
        "",
        "## 2. 端到端一致性驗證結果 (記憶體管線 vs. 磁碟 `joblib.load` 產物)",
        "",
        *table_lines,
        "",
        "## 3. 防外洩與推論邊界檢核",
        "",
        "- 僅於訓練集擬合確認：`PASS` (`train_val.parquet`, `n = 13,604`)",
        "- 推論管線不含資料層級重抽樣 (SMOTE/ROS/RUS)：`PASS` (依 03-05 實證捨棄)",
        "- 推論管線不含非參數降維 (t-SNE/UMAP)：`PASS`",
        "- Streamlit 原始髒值單筆模擬 (`Studio` / `Not specified` / 執照字號 / 未知社區)：`PASS` (零報錯、零 `NaN`/`Inf`、100% 數值一致)",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 5. 終端機精簡不折行摘要 (寬度 <= 78 字元)
    print("=" * 76)
    print("階段 3 (03-06) 前處理管線封裝與端到端一致性驗證精簡摘要")
    print("=" * 76)
    print(f"擬合母體 (嚴格限訓練集) : {len(train_df):,} 筆 (零觸碰 test_sealed/)")
    print(f"推論輸入契約 / 輸出維度 : {len(RAW_SERVING_INPUT_COLS)} 項原始靜態欄 -> {len(tree_out_cols)} 維")
    print(f"產物大小 (tree/linear)  : {tree_kb:.1f} KB / {linear_kb:.1f} KB (壓縮 joblib)")
    print(f"預設管線與元資料匯出    : {artifacts_rel}/preprocessor.joblib + meta.json")
    print("-" * 76)
    print("[端到端一致性驗證 (記憶體管線 vs. 磁碟 joblib.load)]")
    print(parity_df.to_string(index=False))
    print("-" * 76)
    print(f"完整報告已輸出 : {outputs_rel}/03_06_pipeline_encapsulation_report.md")
    print("03-06 前處理管線封裝與端到端一致性驗證全數通過 (PASS)。")


if __name__ == "__main__":
    try:
        run_encapsulation_and_parity_check()
    except Exception as exc:
        print(f"[ERROR] 03-06 前處理管線封裝失敗：{exc}")
        raise