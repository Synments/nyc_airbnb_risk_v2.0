"""階段 6 (06-01) 統一推論介面與輸入檢核模組 (Inference Bundling & Input Validation)。

功能說明：
1. 統一推論呼叫介面與邏輯解耦 (杜絕 Training-Serving Skew)：
   - 整合通過階段 5 獨立測試驗證之端到端定案產物 artifacts/best_model.joblib (138.3 KB，
     已內嵌階段 3 前處理管線 src.features.build_full_preprocessing_pipeline("tree"))、
     artifacts/best_model_meta.json 與 configs/config.yaml 鎖定之唯一決策門檻 tau = 0.165。
   - 提供標準介面 load_inference_bundle()、validate_and_align_input()、
     predict_single()、predict_batch() 與 explain_single()，供階段 6 Streamlit 前端 (app.py)
     直接呼叫，前端嚴禁手寫任何重複清洗、補值、縮放或衍生特徵公式。
2. 依據 t0 規格之輸入欄位檢核與防呆護欄 (Input Validation & Guardrails)：
   - 嚴格核對 13 項靜態白名單欄位 (RAW_SERVING_INPUT_COLS) 並強制重排為訓練鎖定順序。
   - 依階段 2 資料字典驗證物理硬邊界 (紐約經緯度、定價 > 0、minimum_nights >= 1、
     availability_365 in [0, 365]、host listings >= 1、合法行政區與房型)。
   - 相容 'Studio'、'Not specified'、執照碼與未見社區安全降級，並回傳友善警語或拋出
     結構化 InputValidationError，確保網頁端絕不發生未攔截程式例外。
3. 雲端輕量化與零資料夾依賴設計 (Streamlit Community Cloud Ready)：
   - 本機執行自檢時，自動自 train_val.parquet 萃取兩項極輕量、去識別化之雲端參考產物：
     (a) artifacts/ui_reference_catalog.json (行政區 -> 社區選單與中位數預設座標／定價)
     (b) artifacts/shap_background.joblib (100 筆匿名編碼背景矩陣，供雲端即時 TreeSHAP)
   - 雲端執行時僅讀取 configs/ 與 artifacts/，完全不依賴受 .gitignore 排除之 data/ 目錄。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from src.features import RAW_SERVING_INPUT_COLS, get_pipeline_feature_names
from src.utils import load_config, resolve_path, set_global_seed

# 依據階段 2 資料字典 (docs/02_data_dictionary.md) 鎖定之合法類別集合與物理硬邊界
VALID_BOROUGHS: tuple[str, ...] = (
    "Manhattan",
    "Brooklyn",
    "Queens",
    "Bronx",
    "Staten Island",
)
VALID_ROOM_TYPES: tuple[str, ...] = (
    "Entire home/apt",
    "Private room",
    "Shared room",
    "Hotel room",
)
VALID_LICENSE_UI_OPTIONS: tuple[str, ...] = (
    "No License",
    "Exempt",
    "Registered",
)

HARD_BOUNDS: dict[str, tuple[float, float]] = {
    "latitude": (40.45, 40.95),
    "longitude": (-74.30, -73.65),
    "price": (1.0, 50000.0),
    "minimum_nights": (1.0, 1250.0),
    "calculated_host_listings_count": (1.0, 1000.0),
    "availability_365": (0.0, 365.0),
    "bedrooms": (0.0, 20.0),
    "beds": (0.0, 50.0),
    "baths": (0.0, 20.0),
}

# 預設範例房源輸入 (與紐約市常見靜態上架情境對齊)
DEFAULT_SAMPLE_INPUT: dict[str, Any] = {
    "neighbourhood_group": "Manhattan",
    "neighbourhood": "Midtown",
    "latitude": 40.7549,
    "longitude": -73.9840,
    "room_type": "Entire home/apt",
    "price": 180.0,
    "minimum_nights": 30,
    "calculated_host_listings_count": 2,
    "availability_365": 180,
    "license": "No License",
    "bedrooms": 1.0,
    "beds": 1,
    "baths": 1.0,
}


class InputValidationError(ValueError):
    """自訂輸入檢核例外，封裝可於網頁端友善呈現之錯誤訊息清單。"""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("輸入資料未通過 t0 規格檢核：" + " | ".join(errors))


@dataclass
class InferenceBundle:
    """封裝所有推論與可解釋性必要資源 (供 Streamlit @st.cache_resource 單次載入快取)。"""

    model: Any
    meta: dict[str, Any]
    locked_threshold: float
    calibration_method: str
    feature_cols: list[str]
    encoded_feature_names: list[str]
    ui_catalog: dict[str, Any]
    shap_background: np.ndarray | None
    model_size_kb: float


def _clean_feature_label(raw_name: str) -> str:
    """移除 ColumnTransformer 前綴，產出簡潔特徵顯示名稱。"""
    return raw_name.split("__", 1)[1] if "__" in raw_name else raw_name


def _parse_numeric_field(
    raw_val: Any,
    col: str,
    allow_studio: bool = False,
    allow_missing_baths: bool = False,
) -> tuple[float | None, str | None]:
    """安全解析單一數值欄位並檢核物理硬邊界；回傳 (轉換後值或 None, 錯誤訊息或 None)。"""
    if allow_missing_baths:
        if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
            return None, None
        if isinstance(raw_val, str) and raw_val.strip().lower() in {
            "",
            "not specified",
            "na",
            "n/a",
            "null",
            "none",
            "nan",
        }:
            return None, None

    if allow_studio and isinstance(raw_val, str) and raw_val.strip().lower() == "studio":
        return 0.0, None

    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return None, f"欄位 '{col}' 不可為空值。"

    try:
        val = float(str(raw_val).strip())
    except (TypeError, ValueError):
        return None, f"欄位 '{col}' 必須為合法數值，收到 '{raw_val}'。"

    if not np.isfinite(val):
        return None, f"欄位 '{col}' 不可為 NaN 或無限大。"

    lo, hi = HARD_BOUNDS[col]
    if val < lo or val > hi:
        return None, f"欄位 '{col}' 超出合理物理區間 [{lo:g}, {hi:g}]，收到 {val:g}。"

    return val, None


def validate_and_align_input(
    payload: dict[str, Any] | pd.DataFrame,
    ui_catalog: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """依階段 1 t0 規格與階段 2 資料字典硬邊界檢核輸入，並強制對齊 13 欄順序。

    回傳：
        aligned_df: 欄位名稱與順序 100% 對齊 RAW_SERVING_INPUT_COLS 之 DataFrame。
        warnings: 不中斷推論之友善防呆警語清單 (例如未見細分社區安全降級、極端高價提示)。
    """
    if isinstance(payload, dict):
        df = pd.DataFrame([payload])
    elif isinstance(payload, pd.DataFrame):
        if len(payload) == 0:
            raise InputValidationError(["輸入資料表為空 (0 筆資料)。"])
        df = payload.copy()
    else:
        raise InputValidationError([f"不支援的輸入型態：{type(payload).__name__}"])

    # 1. 欄位完整性核對
    missing_cols = [c for c in RAW_SERVING_INPUT_COLS if c not in df.columns]
    if missing_cols:
        raise InputValidationError([f"缺少必要之 t0 靜態輸入欄位：{missing_cols}"])

    # 強制依訓練階段鎖定順序重新排列
    df = df[RAW_SERVING_INPUT_COLS].copy().reset_index(drop=True)
    known_nb_set: set[str] = set()
    if ui_catalog and "known_neighbourhoods" in ui_catalog:
        known_nb_set = set(ui_catalog["known_neighbourhoods"])

    errors: list[str] = []
    warnings: list[str] = []

    # 2. 逐筆檢核類別與數值物理硬邊界 (批次僅詳列前 5 筆錯誤避免訊息過長)
    for row_idx in range(len(df)):
        prefix = f"第 {row_idx + 1} 筆：" if len(df) > 1 else ""

        # 類別檢核 1：行政區
        borough_raw = df.at[row_idx, "neighbourhood_group"]
        borough = "" if pd.isna(borough_raw) else str(borough_raw).strip()
        if borough not in VALID_BOROUGHS:
            errors.append(
                f"{prefix}行政區 '{borough}' 非合法紐約五大行政區 {list(VALID_BOROUGHS)}。"
            )
        else:
            df.at[row_idx, "neighbourhood_group"] = borough

        # 類別檢核 2：房型
        room_raw = df.at[row_idx, "room_type"]
        room = "" if pd.isna(room_raw) else str(room_raw).strip()
        if room not in VALID_ROOM_TYPES:
            errors.append(
                f"{prefix}房型 '{room}' 非合法選項 {list(VALID_ROOM_TYPES)}。"
            )
        else:
            df.at[row_idx, "room_type"] = room

        # 類別檢核 3：細分社區 (允許未見類別安全降級並給予提示)
        nb_raw = df.at[row_idx, "neighbourhood"]
        nb = "" if pd.isna(nb_raw) else str(nb_raw).strip()
        if not nb:
            errors.append(f"{prefix}細分社區 'neighbourhood' 不可為空字串。")
        else:
            df.at[row_idx, "neighbourhood"] = nb
            if known_nb_set and nb not in known_nb_set and len(warnings) < 5:
                warnings.append(
                    f"{prefix}社區 '{nb}' 未見於訓練母體，管線將自動安全降級為稀有／先驗估計。"
                )

        # 類別檢核 4：執照狀態 (空值安全預設為 No License；原始註冊碼留由管線冪等收斂)
        lic_raw = df.at[row_idx, "license"]
        lic = "No License" if pd.isna(lic_raw) or not str(lic_raw).strip() else str(lic_raw).strip()
        df.at[row_idx, "license"] = lic

        # 數值檢核 (對照 HARD_BOUNDS)
        for num_col in (
            "latitude",
            "longitude",
            "price",
            "minimum_nights",
            "calculated_host_listings_count",
            "availability_365",
            "beds",
        ):
            val, err = _parse_numeric_field(df.at[row_idx, num_col], num_col)
            if err:
                errors.append(f"{prefix}{err}")
            elif num_col == "price" and val is not None and val > 10000.0 and len(warnings) < 5:
                warnings.append(f"{prefix}定價 ${val:,.0f} 屬極端高價尾部，預測不確定性較高。")
            elif num_col == "minimum_nights" and val is not None and val > 365.0 and len(warnings) < 5:
                warnings.append(f"{prefix}最低入住天數 {val:.0f} 晚超過 365 天，屬極端長租邊界。")

        # 特殊混合格式欄位：bedrooms (支援 'Studio') 與 baths (支援 'Not specified' 交由管線中位數補值)
        _, err_bed = _parse_numeric_field(
            df.at[row_idx, "bedrooms"], "bedrooms", allow_studio=True
        )
        if err_bed:
            errors.append(f"{prefix}{err_bed}")

        _, err_bath = _parse_numeric_field(
            df.at[row_idx, "baths"], "baths", allow_missing_baths=True
        )
        if err_bath:
            errors.append(f"{prefix}{err_bath}")

        if len(errors) >= 10:
            errors.append("錯誤數量超過 10 項，已中止後續逐列檢查。")
            break

    if errors:
        raise InputValidationError(errors)

    return df, warnings


def _classify_risk_tier(prob: float, locked_tau: float) -> tuple[str, str]:
    """依鎖定門檻 tau = 0.165 對應展示用風險分級 (不改動二元鎖定決策邊界)。"""
    if prob >= 0.30:
        return "極高風險預警 (Very High Risk)", "high"
    if prob >= locked_tau:
        return "高風險預警 (High Risk)", "high"
    if prob >= 0.10:
        return "中低風險觀察 (Moderate-Low)", "medium"
    return "低風險通過 (Low Risk)", "low"


def load_inference_bundle(config_rel_path: str = "configs/config.yaml") -> InferenceBundle:
    """一次性載入所有定案推論產物 (供 Streamlit @st.cache_resource 快取使用)。"""
    cfg = load_config(config_rel_path)
    paths_cfg = cfg["paths"]

    model_rel = paths_cfg.get("best_model_artifact") or "artifacts/best_model.joblib"
    meta_rel = paths_cfg.get("best_model_meta") or "artifacts/best_model_meta.json"
    artifacts_rel = paths_cfg.get("artifacts_dir") or "artifacts"

    model_path = resolve_path(model_rel)
    meta_path = resolve_path(meta_rel)
    artifacts_dir = resolve_path(artifacts_rel)
    catalog_path = artifacts_dir / "ui_reference_catalog.json"
    shap_bg_path = artifacts_dir / "shap_background.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"找不到定案模型產物：{model_path}")

    model = joblib.load(model_path)
    model_size_kb = float(model_path.stat().st_size / 1024.0)

    meta = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.exists()
        else {}
    )
    ui_catalog = (
        json.loads(catalog_path.read_text(encoding="utf-8"))
        if catalog_path.exists()
        else {}
    )
    shap_bg = (
        np.asarray(joblib.load(shap_bg_path), dtype=np.float64)
        if shap_bg_path.exists()
        else None
    )

    locked_tau = float(cfg["evaluation"]["decision_threshold"])
    calib_method = str(cfg.get("postprocessing", {}).get("calibration_method", "uncalibrated"))

    preprocessor = model.named_steps["preprocessor"]
    encoded_names = [_clean_feature_label(c) for c in get_pipeline_feature_names(preprocessor)]

    return InferenceBundle(
        model=model,
        meta=meta,
        locked_threshold=locked_tau,
        calibration_method=calib_method,
        feature_cols=list(RAW_SERVING_INPUT_COLS),
        encoded_feature_names=encoded_names,
        ui_catalog=ui_catalog,
        shap_background=shap_bg,
        model_size_kb=round(model_size_kb, 1),
    )


def predict_single(
    sample_dict: dict[str, Any],
    bundle: InferenceBundle | None = None,
) -> dict[str, Any]:
    """對單一新上架房源執行輸入檢核、端到端轉換、風險機率推論與鎖定門檻判定。"""
    b = bundle if bundle is not None else load_inference_bundle()
    aligned_df, warnings = validate_and_align_input(sample_dict, ui_catalog=b.ui_catalog)

    t0 = time.perf_counter()
    prob = float(b.model.predict_proba(aligned_df)[0, 1])
    infer_ms = (time.perf_counter() - t0) * 1000.0

    is_high_risk = int(prob >= b.locked_threshold)
    tier_label, tier_level = _classify_risk_tier(prob, b.locked_threshold)

    return {
        "risk_probability": round(prob, 4),
        "is_high_risk": is_high_risk,
        "prediction_label": "High Risk (建議人工覆核)" if is_high_risk == 1 else "Low Risk (常規上架通過)",
        "risk_tier": tier_label,
        "risk_level": tier_level,
        "locked_threshold": b.locked_threshold,
        "calibration_method": b.calibration_method,
        "infer_ms": round(infer_ms, 2),
        "warnings": warnings,
    }


def predict_batch(
    batch_df: pd.DataFrame,
    bundle: InferenceBundle | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """對批次上傳房源表執行輸入檢核、端到端推論並附加鎖定門檻風險判定欄位。"""
    b = bundle if bundle is not None else load_inference_bundle()
    aligned_df, warnings = validate_and_align_input(batch_df, ui_catalog=b.ui_catalog)

    probs = b.model.predict_proba(aligned_df)[:, 1]
    preds = (probs >= b.locked_threshold).astype(int)

    out_df = batch_df.copy().reset_index(drop=True)
    out_df["risk_probability"] = np.round(probs, 4)
    out_df["is_high_risk"] = preds
    out_df["risk_decision"] = np.where(preds == 1, "High Risk", "Low Risk")
    out_df["locked_threshold"] = b.locked_threshold
    return out_df, warnings


def explain_single(
    sample_dict: dict[str, Any],
    bundle: InferenceBundle | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """對單一房源即時計算機率空間精確 TreeSHAP 貢獻 (0.5 XGB + 0.5 LGB)。"""
    import shap

    b = bundle if bundle is not None else load_inference_bundle()
    if b.shap_background is None:
        raise FileNotFoundError(
            "找不到 artifacts/shap_background.joblib，請先本機執行 uv run python -m src.inference 產出。"
        )

    aligned_df, _ = validate_and_align_input(sample_dict, ui_catalog=b.ui_catalog)
    preprocessor = b.model.named_steps["preprocessor"]
    voting_clf = b.model.named_steps["classifier"]
    xgb_est = voting_clf.named_estimators_["xgb"]
    lgb_est = voting_clf.named_estimators_["lgb"]

    X_row_mat = np.asarray(preprocessor.transform(aligned_df), dtype=np.float64)

    def _single_pos_shap(est: Any) -> tuple[np.ndarray, float]:
        expl = shap.TreeExplainer(
            est,
            data=b.shap_background,
            feature_perturbation="interventional",
            model_output="probability",
        )
        raw_sv = expl.shap_values(X_row_mat, check_additivity=False)
        ev = expl.expected_value

        if isinstance(raw_sv, list):
            sv = np.asarray(raw_sv[1], dtype=float).ravel()
        else:
            arr = np.asarray(raw_sv, dtype=float)
            sv = arr[0, :, 1] if arr.ndim == 3 else arr.ravel()

        if isinstance(ev, (list, tuple, np.ndarray)):
            ev_arr = np.asarray(ev, dtype=float).ravel()
            base_v = float(ev_arr[1]) if len(ev_arr) >= 2 else float(ev_arr[0])
        else:
            base_v = float(ev)
        return sv, base_v

    sv_xgb, base_xgb = _single_pos_shap(xgb_est)
    sv_lgb, base_lgb = _single_pos_shap(lgb_est)

    sv_blend = 0.5 * sv_xgb + 0.5 * sv_lgb
    base_blend = 0.5 * base_xgb + 0.5 * base_lgb

    top_idx = np.argsort(np.abs(sv_blend))[::-1][:top_k]
    contrib_rows = [
        {
            "feature": b.encoded_feature_names[i],
            "encoded_value": round(float(X_row_mat[0, i]), 3),
            "shap_contribution": round(float(sv_blend[i]), 5),
            "direction": "推升風險 (+)" if sv_blend[i] > 0 else "降低風險 (-)",
        }
        for i in top_idx
    ]

    return {
        "base_value": round(base_blend, 4),
        "reconstructed_prob": round(float(base_blend + np.sum(sv_blend)), 4),
        "top_contributions": contrib_rows,
    }


def export_cloud_support_artifacts(cfg: dict[str, Any]) -> tuple[Path, Path]:
    """自訓練集匯出極輕量、去識別化之雲端輔助產物 (供 Streamlit Cloud 零 data/ 目錄運行)。"""
    seed = set_global_seed(int(cfg["reproducibility"]["random_seed"]))
    paths_cfg = cfg["paths"]
    processed_rel = paths_cfg.get("processed_dir") or "data/processed"
    artifacts_rel = paths_cfg.get("artifacts_dir") or "artifacts"
    model_rel = paths_cfg.get("best_model_artifact") or "artifacts/best_model.joblib"

    train_path = resolve_path(processed_rel) / "train_val.parquet"
    artifacts_dir = resolve_path(artifacts_rel)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = artifacts_dir / "ui_reference_catalog.json"
    shap_bg_path = artifacts_dir / "shap_background.joblib"

    if not train_path.exists():
        raise FileNotFoundError(f"找不到訓練集以匯出雲端參考目錄：{train_path}")

    train_df = pd.read_parquet(train_path)
    target_col = str(cfg["data"]["target_col"])

    # 1. 建置行政區 -> 細分社區清單與中位數座標／定價參考表 (純統計彙整，零原始個資)
    borough_neighbourhoods: dict[str, list[str]] = {}
    neighbourhood_defaults: dict[str, dict[str, float]] = {}

    for b_name in VALID_BOROUGHS:
        sub_b = train_df[train_df["neighbourhood_group"] == b_name]
        nb_order = sub_b["neighbourhood"].value_counts().index.astype(str).tolist()
        borough_neighbourhoods[b_name] = nb_order

    nb_grp = train_df.groupby("neighbourhood").agg(
        lat=("latitude", "median"),
        lon=("longitude", "median"),
        price=("price", "median"),
        count=("price", "size"),
    )
    for nb_name, row in nb_grp.iterrows():
        neighbourhood_defaults[str(nb_name)] = {
            "latitude": round(float(row["lat"]), 5),
            "longitude": round(float(row["lon"]), 5),
            "median_price": round(float(row["price"]), 1),
            "train_count": int(row["count"]),
        }

    catalog_payload = {
        "source": "train_val.parquet (aggregated statistics only, zero raw PII)",
        "valid_boroughs": list(VALID_BOROUGHS),
        "valid_room_types": list(VALID_ROOM_TYPES),
        "valid_license_options": list(VALID_LICENSE_UI_OPTIONS),
        "hard_bounds": {k: [v[0], v[1]] for k, v in HARD_BOUNDS.items()},
        "known_neighbourhoods": sorted(neighbourhood_defaults.keys()),
        "borough_neighbourhoods": borough_neighbourhoods,
        "neighbourhood_defaults": neighbourhood_defaults,
    }
    catalog_path.write_text(
        json.dumps(catalog_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 2. 建置 100 筆分層抽樣之匿名編碼 TreeSHAP 背景矩陣 (float32 壓縮，約 10 KB)
    model = joblib.load(resolve_path(model_rel))
    preprocessor = model.named_steps["preprocessor"]
    sss = StratifiedShuffleSplit(n_splits=1, train_size=100, random_state=seed)
    bg_idx, _ = next(sss.split(train_df, train_df[target_col]))
    X_bg_raw = train_df.iloc[bg_idx][RAW_SERVING_INPUT_COLS].copy()
    X_bg_mat = np.asarray(preprocessor.transform(X_bg_raw), dtype=np.float32)
    joblib.dump(X_bg_mat, shap_bg_path, compress=3)

    return catalog_path, shap_bg_path


def run_inference_self_test() -> None:
    """執行 06-01 推論產物整合、雲端輕量輔助產物匯出與輸入檢核防呆全套自檢。"""
    t0 = time.perf_counter()
    cfg = load_config()
    outputs_rel = cfg["paths"].get("outputs") or "outputs"
    outputs_dir = resolve_path(outputs_rel)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # 1. 匯出雲端零 data/ 依賴輔助產物
    catalog_path, shap_bg_path = export_cloud_support_artifacts(cfg)
    catalog_kb = catalog_path.stat().st_size / 1024.0
    shap_bg_kb = shap_bg_path.stat().st_size / 1024.0

    # 2. 載入統一推論組件
    bundle = load_inference_bundle()

    # 3. 執行 7 項單筆／批次／邊界／防呆與即時 SHAP 整合測試
    test_results: list[dict[str, Any]] = []

    # 測試 1：標準正常單筆輸入
    r1 = predict_single(DEFAULT_SAMPLE_INPUT, bundle=bundle)
    assert 0.0 <= r1["risk_probability"] <= 1.0
    test_results.append(
        {
            "Test_Case": "T1. Standard Single Input",
            "Expected": "Valid Prob & Label",
            "Result": f"Prob={r1['risk_probability']:.4f}, y={r1['is_high_risk']}, {r1['infer_ms']}ms",
            "Status": "PASS",
        }
    )

    # 測試 2：高風險原始髒值與未見社區降級 (Studio, Not specified, 空白, 未見社區)
    dirty_high_risk = {
        "neighbourhood_group": " Manhattan ",
        "neighbourhood": "Unseen_Cloud_Block_99",
        "latitude": 40.7580,
        "longitude": -73.9855,
        "room_type": "Hotel room",
        "price": 160.0,
        "minimum_nights": 1,
        "calculated_host_listings_count": 25,
        "availability_365": 360,
        "license": "Exempt",
        "bedrooms": "Studio",
        "beds": 1,
        "baths": "Not specified",
    }
    r2 = predict_single(dirty_high_risk, bundle=bundle)
    assert r2["is_high_risk"] == 1 and len(r2["warnings"]) >= 1
    test_results.append(
        {
            "Test_Case": "T2. Dirty High-Risk + Unseen Geo",
            "Expected": "High Risk + Warning",
            "Result": f"Prob={r2['risk_probability']:.4f}, y={r2['is_high_risk']}, Warn={len(r2['warnings'])}",
            "Status": "PASS",
        }
    )

    # 測試 3：低風險合法註冊房源 (含原始註冊字號 OSE-STRREG-...)
    safe_registered = {
        "neighbourhood_group": "Brooklyn",
        "neighbourhood": "Williamsburg",
        "latitude": 40.7081,
        "longitude": -73.9571,
        "room_type": "Entire home/apt",
        "price": 240.0,
        "minimum_nights": 2,
        "calculated_host_listings_count": 1,
        "availability_365": 60,
        "license": "OSE-STRREG-0001234",
        "bedrooms": 2,
        "beds": 2,
        "baths": 1.5,
    }
    r3 = predict_single(safe_registered, bundle=bundle)
    assert r3["is_high_risk"] == 0
    test_results.append(
        {
            "Test_Case": "T3. Registered Safe Listing",
            "Expected": "Low Risk (y=0)",
            "Result": f"Prob={r3['risk_probability']:.4f}, y={r3['is_high_risk']}",
            "Status": "PASS",
        }
    )

    # 測試 4：異常防呆攔截 — 缺少必要欄位
    bad_missing = {k: v for k, v in DEFAULT_SAMPLE_INPUT.items() if k != "price"}
    try:
        predict_single(bad_missing, bundle=bundle)
        raise AssertionError("缺少 price 欄位時應拋出 InputValidationError！")
    except InputValidationError as err:
        test_results.append(
            {
                "Test_Case": "T4. Guardrail: Missing Column",
                "Expected": "InputValidationError",
                "Result": f"Caught ({len(err.errors)} error)",
                "Status": "PASS",
            }
        )

    # 測試 5：異常防呆攔截 — 物理硬邊界違規 (負定價、越界經緯度、非法行政區)
    bad_bounds = {
        **DEFAULT_SAMPLE_INPUT,
        "neighbourhood_group": "New Jersey",
        "price": -50,
        "latitude": 25.0330,
        "availability_365": 400,
    }
    try:
        predict_single(bad_bounds, bundle=bundle)
        raise AssertionError("物理硬邊界違規時應拋出 InputValidationError！")
    except InputValidationError as err:
        assert len(err.errors) >= 4
        test_results.append(
            {
                "Test_Case": "T5. Guardrail: Hard Bounds",
                "Expected": "Catch >=4 Violations",
                "Result": f"Caught ({len(err.errors)} errors)",
                "Status": "PASS",
            }
        )

    # 測試 6：批次推論與欄位亂序自動重排驗證
    shuffled_cols = list(reversed(RAW_SERVING_INPUT_COLS))
    batch_in = pd.DataFrame([DEFAULT_SAMPLE_INPUT, dirty_high_risk, safe_registered])[shuffled_cols]
    batch_out, batch_warns = predict_batch(batch_in, bundle=bundle)
    assert len(batch_out) == 3 and "risk_probability" in batch_out.columns
    assert abs(float(batch_out.loc[0, "risk_probability"]) - r1["risk_probability"]) < 1e-6
    test_results.append(
        {
            "Test_Case": "T6. Batch + Shuffled Columns",
            "Expected": "3 Rows Exact Parity",
            "Result": f"3 rows OK, Warns={len(batch_warns)}",
            "Status": "PASS",
        }
    )

    # 測試 7：單筆即時 TreeSHAP 可解釋性驗證 (驗證效率性公理重建誤差 < 0.002)
    t_sh0 = time.perf_counter()
    shap_res = explain_single(dirty_high_risk, bundle=bundle, top_k=5)
    shap_ms = (time.perf_counter() - t_sh0) * 1000.0
    recon_err = abs(shap_res["reconstructed_prob"] - r2["risk_probability"])
    assert recon_err < 0.002, f"單筆 TreeSHAP 重建誤差過大：{recon_err}"
    test_results.append(
        {
            "Test_Case": "T7. Realtime Single TreeSHAP",
            "Expected": "Recon Err < 0.002",
            "Result": f"Err={recon_err:.5f}, {shap_ms:.1f}ms",
            "Status": "PASS",
        }
    )

    test_df = pd.DataFrame(test_results)
    total_cloud_kb = bundle.model_size_kb + catalog_kb + shap_bg_kb

    # 4. 輸出自動驗證報告 outputs/06_01_inference_validation_report.md
    headers = list(test_df.columns)
    table_md = "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *[
                "| " + " | ".join(str(v) for v in row) + " |"
                for row in test_df.itertuples(index=False, name=None)
            ],
        ]
    )
    report_path = outputs_dir / "06_01_inference_validation_report.md"
    md_lines = [
        "# 階段 6 (06-01) 推論產物整合與輸入檢核自檢報告",
        "",
        "> 本報告由 `src/inference.py` 自動執行 7 項整合與邊界防呆測試產出，全程零觸碰獨立封存測試集。",
        "",
        "## 1. 雲端推論產物體積與資源控管摘要 (GitHub < 100 MB / Streamlit Cloud 1 GB RAM)",
        "",
        "| 產物檔案路徑 | 功能角色 | 磁碟大小 (KB) |",
        "| --- | --- | :---: |",
        f"| `artifacts/best_model.joblib` | 階段 3 前處理 + 階段 4 SoftBlend 端到端推論管線 | `{bundle.model_size_kb:.1f} KB` |",
        f"| `artifacts/ui_reference_catalog.json` | 行政區／社區選單與中位數預設座標表 (零原始個資) | `{catalog_kb:.1f} KB` |",
        f"| `artifacts/shap_background.joblib` | 100 筆匿名編碼 TreeSHAP 背景矩陣 (`float32`) | `{shap_bg_kb:.1f} KB` |",
        f"| **雲端推論產物總體積** | **遠低於 GitHub 100 MB 限制與免費雲端記憶體上限** | **`{total_cloud_kb:.1f} KB`** |",
        "",
        f"- 鎖定校準策略：`{bundle.calibration_method}` | 鎖定決策門檻：`decision_threshold = {bundle.locked_threshold}`",
        "",
        "## 2. 7 項推論整合與輸入防呆單元測試結果",
        "",
        table_md,
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 5. 終端機精簡不折行摘要 (寬度 <= 78 字元)
    print("=" * 76)
    print(f"階段 6 (06-01) 推論產物整合與輸入檢核自檢摘要 (耗時 {time.perf_counter() - t0:.1f}s)")
    print("=" * 76)
    print(f"鎖定模型 / 門檻  : SoftBlend (XGB+LGB) | {bundle.calibration_method} | tau = {bundle.locked_threshold}")
    print(
        f"雲端產物總體積   : {total_cloud_kb:.1f} KB "
        f"(model={bundle.model_size_kb:.1f}KB, catalog={catalog_kb:.1f}KB, shap_bg={shap_bg_kb:.1f}KB)"
    )
    print("-" * 76)
    print("[7 項推論整合、防呆護欄與即時 TreeSHAP 測試結果]")
    print(test_df.to_string(index=False))
    print("-" * 76)
    print(f"自檢報告已輸出   : {outputs_rel}/06_01_inference_validation_report.md")
    print("06-01 推論產物整合與輸入檢核全數通過 (7/7 PASS)。")


if __name__ == "__main__":
    try:
        run_inference_self_test()
    except Exception as exc:
        print(f"[ERROR] 06-01 推論產物整合自檢失敗：{exc}")
        raise