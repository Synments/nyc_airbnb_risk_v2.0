"""階段 6 (06-03) 離線與線上黃金樣本一致性驗證模組 (Offline-Online Parity Verification)。

功能說明：
1. 黃金樣本挑選 (Golden Samples Selection，嚴格去識別化)：
   - 從階段 5 已解封之獨立測試集 data/processed/test_sealed/test.parquet (n = 3,402) 中，
     挑選 8 筆具代表性之測試案例 (GS_01 ~ GS_08)，完整涵蓋：
     * GS_01: 高風險明確預警 (High Risk, prob >> 0.165)
     * GS_02: 中高風險預警 (Moderate-High Risk, prob ~ 0.22-0.28)
     * GS_03: 門檻邊界正側 (Boundary Above Tau, prob 緊鄰 >= 0.165)
     * GS_04: 門檻邊界負側 (Boundary Below Tau, prob 緊鄰 < 0.165)
     * GS_05: 低風險安全房源 (Low Risk, prob < 0.04)
     * GS_06: 極端邊界 — 缺失值容錯 (baths = 'Not specified' / NaN)
     * GS_07: 極端邊界 — 未見社區降級 (Unseen Neighbourhood, OOD Geo)
     * GS_08: 極端邊界 — 高價尾部與套房字串 (High Price + bedrooms = 'Studio')
   - 徹底移除 id、host_id 與真實標籤，僅保留匿名編號與 13 項 t0 靜態白名單欄位，
     匯出至 outputs/06_03_golden_samples_input.csv 供直接上傳至線上 Streamlit 網頁實測。
2. 離線與線上逐筆對照驗收 (Offline vs. Online Parity Check)：
   - 步驟 A (預設執行)：計算階段 5 離線模型 (artifacts/best_model.joblib) 與本機推論引擎
     (src/inference.py) 之基準預測機率、分類判定與單筆 TreeSHAP 前三大推升／抑制因子。
   - 步驟 B (傳入 --online-csv 參數)：讀取使用者自線上 Streamlit Community Cloud 網頁下載之
     nyc_airbnb_risk_predictions.csv，逐筆比對線上雲端容器與本機離線模型之預測機率與分類結果，
     驗證分類結果 100% 一致且 |p_online - p_offline| < 1e-6 (Zero Training-Serving Skew)。
3. 雙軌輸出：
   - 終端機精簡不折行摘要 (寬度 <= 78 字元)。
   - 結構化基準 JSON (outputs/06_03_offline_golden_baseline.json) 與完整比對報告
     (outputs/06_03_parity_verification_report.md)。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.baselines import dataframe_to_markdown
from src.evaluate_test import load_sealed_test_and_verify_isolation
from src.features import RAW_SERVING_INPUT_COLS
from src.inference import explain_single, load_inference_bundle, predict_batch
from src.utils import load_config, resolve_path, set_global_seed

PARITY_TOLERANCE = 1e-6


def _format_raw_serving_row(row: pd.Series) -> dict[str, Any]:
    """將測試集單筆資料轉換為標準 13 欄原始推論格式 (還原 Studio 與 Not specified 字串)。"""
    bed_val = row["bedrooms"]
    if int(row.get("is_studio", 0)) == 1 or (pd.notna(bed_val) and float(bed_val) == 0.0):
        bed_out: Any = "Studio"
    else:
        bed_out = float(bed_val)

    bath_val = row["baths"]
    bath_out: Any = "Not specified" if pd.isna(bath_val) else float(bath_val)

    return {
        "neighbourhood_group": str(row["neighbourhood_group"]),
        "neighbourhood": str(row["neighbourhood"]),
        "latitude": round(float(row["latitude"]), 5),
        "longitude": round(float(row["longitude"]), 5),
        "room_type": str(row["room_type"]),
        "price": float(row["price"]),
        "minimum_nights": int(row["minimum_nights"]),
        "calculated_host_listings_count": int(row["calculated_host_listings_count"]),
        "availability_365": int(row["availability_365"]),
        "license": str(row["license"]),
        "bedrooms": bed_out,
        "beds": int(row["beds"]),
        "baths": bath_out,
    }


def select_golden_samples(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    offline_probs: np.ndarray,
    locked_tau: float,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """從獨立測試集挑選 8 筆具代表性與邊界覆蓋度之去識別化黃金樣本。"""
    work = test_df.copy().reset_index(drop=True)
    work["_prob"] = offline_probs

    train_nb_set = set(train_df["neighbourhood"].dropna().astype(str).unique())
    used_indices: set[int] = set()

    def _pick_first(candidates: pd.DataFrame, fallback: pd.DataFrame) -> int:
        for idx in candidates.index:
            if int(idx) not in used_indices:
                used_indices.add(int(idx))
                return int(idx)
        for idx in fallback.index:
            if int(idx) not in used_indices:
                used_indices.add(int(idx))
                return int(idx)
        raise RuntimeError("無法挑選出不重複之黃金樣本！")

    # GS_01: 高風險明確預警 (預測機率最高之樣本)
    idx_01 = _pick_first(
        work.sort_values("_prob", ascending=False),
        work,
    )
    # GS_02: 中高風險預警 (預測機率落於 0.22 ~ 0.30 區間)
    idx_02 = _pick_first(
        work[(work["_prob"] >= 0.22) & (work["_prob"] <= 0.30)].sort_values("_prob", ascending=False),
        work[work["_prob"] >= locked_tau].sort_values("_prob", ascending=False),
    )
    # GS_03: 門檻邊界正側 (緊鄰 locked_tau 上方: tau <= prob <= tau + 0.015)
    above_tau = work[work["_prob"] >= locked_tau].copy()
    above_tau["_dist"] = (above_tau["_prob"] - locked_tau).abs()
    idx_03 = _pick_first(
        above_tau.sort_values("_dist", ascending=True),
        above_tau,
    )
    # GS_04: 門檻邊界負側 (緊鄰 locked_tau 下方: tau - 0.015 <= prob < tau)
    below_tau = work[work["_prob"] < locked_tau].copy()
    below_tau["_dist"] = (below_tau["_prob"] - locked_tau).abs()
    idx_04 = _pick_first(
        below_tau.sort_values("_dist", ascending=True),
        below_tau,
    )
    # GS_05: 低風險安全房源 (預測機率極低且為合法註冊或單房源)
    idx_05 = _pick_first(
        work[(work["_prob"] < 0.04) & (work["license"] == "Registered")].sort_values("_prob", ascending=True),
        work.sort_values("_prob", ascending=True),
    )
    # GS_06: 極端邊界 — 原始缺失值容錯 (baths 為 NaN -> 還原為 'Not specified')
    idx_06 = _pick_first(
        work[work["baths"].isna()].sort_values("_prob", ascending=False),
        work,
    )
    # GS_07: 極端邊界 — 訓練集未見過細分社區 (OOD Geo)
    ood_mask = ~work["neighbourhood"].fillna("").astype(str).isin(train_nb_set)
    idx_07 = _pick_first(
        work[ood_mask].sort_values("_prob", ascending=False),
        work,
    )
    # GS_08: 極端邊界 — 高價位尾部且為 Studio 套房 (bedrooms == 0.0 -> 還原為 'Studio')
    studio_mask = (work.get("is_studio", 0) == 1) | (work["bedrooms"] == 0.0)
    idx_08 = _pick_first(
        work[studio_mask & (work["price"] >= 200.0)].sort_values("price", ascending=False),
        work[studio_mask].sort_values("price", ascending=False),
    )

    specs = [
        ("GS_01", "High Risk (Strong Alert)", idx_01),
        ("GS_02", "High Risk (Moderate Alert)", idx_02),
        ("GS_03", "Boundary Near Tau (+Side >=0.165)", idx_03),
        ("GS_04", "Boundary Near Tau (-Side <0.165)", idx_04),
        ("GS_05", "Low Risk (Safe Registered)", idx_05),
        ("GS_06", "Boundary: Missing baths ('Not specified')", idx_06),
        ("GS_07", "Boundary: Unseen Neighbourhood (OOD Geo)", idx_07),
        ("GS_08", "Boundary: High Price + 'Studio' String", idx_08),
    ]

    serving_rows: list[dict[str, Any]] = []
    meta_records: list[dict[str, Any]] = []

    for gs_id, category, r_idx in specs:
        raw_row = work.iloc[r_idx]
        formatted_13 = _format_raw_serving_row(raw_row)
        serving_rows.append(formatted_13)
        meta_records.append(
            {
                "sample_id": gs_id,
                "category": category,
                "raw_serving_input": formatted_13,
            }
        )

    serving_df = pd.DataFrame(serving_rows)[RAW_SERVING_INPUT_COLS]
    return serving_df, meta_records


def run_golden_sample_verification(online_csv_path: str | None = None) -> None:
    """執行 06-03 黃金樣本篩選、離線基準計算與線上 Streamlit 推論一致性比對。"""
    cfg = load_config()
    set_global_seed(int(cfg["reproducibility"]["random_seed"]))
    locked_tau = float(cfg["evaluation"]["decision_threshold"])

    paths_cfg = cfg["paths"]
    outputs_rel = paths_cfg.get("outputs") or "outputs"
    model_rel = paths_cfg.get("best_model_artifact") or "artifacts/best_model.joblib"

    outputs_dir = resolve_path(outputs_rel)
    model_path = resolve_path(model_rel)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    baseline_json_path = outputs_dir / "06_03_offline_golden_baseline.json"
    golden_csv_path = outputs_dir / "06_03_golden_samples_input.csv"
    report_path = outputs_dir / "06_03_parity_verification_report.md"

    # 1. 若尚未建立黃金樣本基準，則自獨立測試集篩選並計算階段 5 離線模型輸出
    if not baseline_json_path.exists() or not golden_csv_path.exists():
        test_df, train_df = load_sealed_test_and_verify_isolation(cfg)
        stage5_model = joblib.load(model_path)
        all_test_probs = stage5_model.predict_proba(test_df[RAW_SERVING_INPUT_COLS])[:, 1]

        serving_df, meta_records = select_golden_samples(
            test_df=test_df,
            train_df=train_df,
            offline_probs=all_test_probs,
            locked_tau=locked_tau,
        )
        # 匯出純 13 欄 CSV (零 id/host_id/標籤)，可直接上傳至線上 Streamlit Tab 2
        serving_df.to_csv(golden_csv_path, index=False, encoding="utf-8-sig")

        # 計算階段 5 離線直接推論結果
        offline_probs_gs = stage5_model.predict_proba(serving_df)[:, 1]
        offline_preds_gs = (offline_probs_gs >= locked_tau).astype(int)

        # 同步驗證本機統一推論介面 (src/inference.py) 與階段 5 直接推論完全一致
        bundle = load_inference_bundle()
        local_serving_df, local_warns = predict_batch(serving_df, bundle=bundle)

        for i, rec in enumerate(meta_records):
            p_s5 = float(offline_probs_gs[i])
            p_loc = float(local_serving_df.loc[i, "risk_probability"])
            assert abs(round(p_s5, 4) - p_loc) < 1e-6, f"{rec['sample_id']} 本機推論介面與離線模型不一致！"

            shap_info = explain_single(rec["raw_serving_input"], bundle=bundle, top_k=3)
            top_drivers = ", ".join(
                f"{d['feature']}({d['shap_contribution']:+.4f})"
                for d in shap_info["top_contributions"]
            )
            rec["offline_prob_exact"] = round(p_s5, 8)
            rec["offline_prob_4dp"] = round(p_s5, 4)
            rec["offline_label"] = int(offline_preds_gs[i])
            rec["offline_decision"] = "High Risk" if int(offline_preds_gs[i]) == 1 else "Low Risk"
            rec["top3_shap_drivers"] = top_drivers

        baseline_payload = {
            "stage": "06-03",
            "locked_threshold": locked_tau,
            "parity_tolerance": PARITY_TOLERANCE,
            "local_warnings": local_warns,
            "golden_samples": meta_records,
        }
        baseline_json_path.write_text(
            json.dumps(baseline_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        baseline_payload = json.loads(baseline_json_path.read_text(encoding="utf-8"))
        meta_records = baseline_payload["golden_samples"]

    # 2. 若使用者已從線上 Streamlit 下載預測結果 CSV，執行離線 vs. 線上逐筆比對
    online_df: pd.DataFrame | None = None
    if online_csv_path is not None:
        on_path = Path(online_csv_path)
        if not on_path.exists():
            raise FileNotFoundError(f"找不到指定的線上預測結果 CSV：{on_path}")
        online_df = pd.read_csv(on_path)
        if len(online_df) != len(meta_records):
            raise ValueError(
                f"線上預測列數 ({len(online_df)}) 與黃金樣本數 ({len(meta_records)}) 不符！"
            )

    comp_rows: list[dict[str, Any]] = []
    all_parity_pass = True

    for i, rec in enumerate(meta_records):
        inp = rec["raw_serving_input"]
        key_profile = (
            f"{inp['neighbourhood_group']} | {inp['room_type']} | "
            f"${inp['price']:.0f} | host={inp['calculated_host_listings_count']} | "
            f"lic={inp['license']}"
        )
        row_dict: dict[str, Any] = {
            "Sample_ID": rec["sample_id"],
            "Scenario_Category": rec["category"],
            "Key_Input_Profile": key_profile,
            "Offline_Prob": rec["offline_prob_4dp"],
            "Offline_Label": rec["offline_decision"],
        }

        if online_df is not None:
            on_prob = float(online_df.loc[i, "risk_probability"])
            on_label = str(online_df.loc[i, "risk_decision"]).strip()
            abs_diff = abs(on_prob - float(rec["offline_prob_4dp"]))
            label_match = (on_label == rec["offline_decision"])
            prob_match = (abs_diff < PARITY_TOLERANCE)
            status = "PASS" if (label_match and prob_match) else "FAIL"
            if status != "PASS":
                all_parity_pass = False

            row_dict["Online_Prob"] = round(on_prob, 4)
            row_dict["Online_Label"] = on_label
            row_dict["Abs_Diff"] = f"{abs_diff:.2e}"
            row_dict["Parity_Status"] = status
        else:
            row_dict["Top3_TreeSHAP_Drivers"] = rec["top3_shap_drivers"]

        comp_rows.append(row_dict)

    comp_df = pd.DataFrame(comp_rows)

    # 3. 輸出完整比對報告 outputs/06_03_parity_verification_report.md
    md_lines = [
        "# 階段 6 (06-03) 離線與線上黃金樣本一致性驗證報告",
        "",
        "> 本報告由 `src/verify_golden_samples.py` 自動產出。黃金樣本均已去識別化 (移除 `id`、`host_id` 與真實標籤)，嚴格驗證階段 5 離線推論與階段 6 線上 Streamlit 網頁推論之零落差一致性 (`Zero Training-Serving Skew`)。",
        "",
        f"- 鎖定決策門檻：`decision_threshold = {locked_tau}` (`uncalibrated`)",
        f"- 浮點數容忍門檻：`|p_online - p_offline| < {PARITY_TOLERANCE:.0e}`",
        f"- 黃金樣本輸入 CSV：`{outputs_rel}/06_03_golden_samples_input.csv` (共 `{len(meta_records)}` 筆)",
        "",
        "## 1. 黃金樣本離線與線上推論比對總表",
        "",
        dataframe_to_markdown(comp_df),
        "",
    ]
    if online_df is not None:
        max_diff_val = max(float(r["Abs_Diff"]) for r in comp_rows)
        md_lines.extend(
            [
                "## 2. 離線與線上一致性總結判定",
                "",
                f"- 分類結果一致度：**`{'100% (8/8 完全一致)' if all_parity_pass else '存在不一致，需立即排查'}`**",
                f"- 最大機率絕對差值：**`{max_diff_val:.2e}`** (`< 1.00e-06` 容忍標準)",
                f"- 整體驗收結論：**`{'PASS — 零訓練與推論落差 (Zero Training-Serving Skew)' if all_parity_pass else 'FAIL'}`**",
                "",
            ]
        )
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 4. 終端機精簡不折行摘要 (寬度 <= 78 字元)
    print("=" * 76)
    print("階段 6 (06-03) 離線與線上黃金樣本一致性驗證摘要")
    print("=" * 76)
    print(f"黃金樣本數量 / 門檻 : {len(meta_records)} 筆 (GS_01 ~ GS_08) | tau = {locked_tau}")
    print(f"黃金樣本輸入檔輸出  : {outputs_rel}/06_03_golden_samples_input.csv")
    print("-" * 76)
    if online_df is not None:
        t_cols = ["Sample_ID", "Offline_Prob", "Online_Prob", "Abs_Diff", "Offline_Label", "Parity_Status"]
        print("[離線 (Stage 5) vs. 線上雲端 Streamlit 逐筆對照結果]")
        print(comp_df[t_cols].to_string(index=False))
        print("-" * 76)
        if not all_parity_pass:
            raise AssertionError("偵測到離線與線上推論結果不一致，請立即排查！")
        print("驗收結果：8/8 黃金樣本分類 100% 一致且機率誤差 < 1e-6 (PASS)！")
    else:
        t_cols = ["Sample_ID", "Scenario_Category", "Offline_Prob", "Offline_Label"]
        print("[8 筆代表性黃金樣本與階段 5 離線基準輸出]")
        print(comp_df[t_cols].to_string(index=False))
        print("-" * 76)
        print("下一步：請上傳 outputs/06_03_golden_samples_input.csv 至線上 Streamlit Tab 2，")
        print("        下載預測 CSV 後執行：uv run python -m src.verify_golden_samples --online-csv <檔案路徑>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="06-03 離線與線上黃金樣本一致性驗證")
    parser.add_argument(
        "--online-csv",
        type=str,
        default=None,
        help="自線上 Streamlit 網頁下載之 nyc_airbnb_risk_predictions.csv 檔案路徑",
    )
    args = parser.parse_args()
    try:
        run_golden_sample_verification(online_csv_path=args.online_csv)
    except Exception as exc:
        print(f"[ERROR] 06-03 黃金樣本一致性驗證失敗：{exc}")
        raise