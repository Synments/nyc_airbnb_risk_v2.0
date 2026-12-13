"""階段 4 (04-05) 輕量實驗紀錄與最佳模型定案封裝模組。

功能說明：
1. 輕量結構化實驗紀錄 (outputs/experiment_log.csv)：
   - 自動彙整 04-01 (多層次基準)、04-02 (五大演算法家族比較)、04-03 (正則化超參數調校)
     與 04-04 (機率校準與軟投票集成) 全部實驗紀錄至單一標準 CSV 表格，
     直接作為研究報告第四章跨模型實證比較表之資料來源。
2. 最終模型全訓練集重新擬合 (Final Full-Train Re-fit)：
   - 嚴格僅載入完整訓練／驗證集 data/processed/train_val.parquet (n = 13,604)，
     絕不混入或觸碰獨立封存測試集 (data/processed/test_sealed/)。
   - 讀取 outputs/04_03_tuned_metrics.json 中鎖定之 XGBoost 與 LightGBM 最佳超參數，
     以 scikit-learn 原生 VotingClassifier(voting="soft", weights=[0.5, 0.5]) 串接
     階段 3 封裝前處理管線 (src.features.build_full_preprocessing_pipeline("tree"))，
     完成單一端到端 Pipeline 之最終全訓練集 .fit()。
3. 定案產物組合封裝與端到端單筆推論驗證：
   - 匯出 artifacts/best_model.joblib (端到端推論管線) 與 artifacts/best_model_meta.json
     (含鎖定超參數、決策門檻 0.165、校準決議、推論輸入契約與環境版本)。
   - 使用冷啟動母體抽樣 (n=200) 與模擬 Streamlit 原始髒值單筆輸入 (n=2) 驗證
     記憶體管線 vs. 磁碟 joblib.load() 輸出機率與二元風險判定 100% 零誤差吻合。
4. 雙軌輸出：
   - 終端機精簡不折行摘要 (寬度 <= 78 字元)。
   - 完整稽核報告 outputs/04_05_final_model_report.md。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
import xgboost
from lightgbm import LGBMClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.baselines import dataframe_to_markdown, load_train_val_for_modeling
from src.features import RAW_SERVING_INPUT_COLS, get_pipeline_feature_names
from src.utils import resolve_path, set_global_seed


def _compact_params_str(params: dict[str, Any]) -> str:
    """將超參數字典濃縮為易讀單行字串 (略去 verbose / n_jobs 等系統參數)。"""
    skip_keys = {"n_jobs", "verbose", "verbosity", "eval_metric", "tree_method"}
    kept = {k: v for k, v in params.items() if k not in skip_keys}
    return "; ".join(f"{k}={v}" for k, v in kept.items())


def build_experiment_log_csv(outputs_dir: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    """彙整 04-01 ~ 04-04 結構化 JSON 產出為單一 outputs/experiment_log.csv。"""
    seed = int(cfg["reproducibility"]["random_seed"])
    locked_tau = float(cfg["evaluation"]["decision_threshold"])

    rows: list[dict[str, Any]] = []
    exp_counter = 1

    # 1. 載入 04-01 多層次基準模型紀錄
    p01 = outputs_dir / "04_01_baseline_metrics.json"
    if p01.exists():
        for item in json.loads(p01.read_text(encoding="utf-8")):
            m_name = str(item["Model"])
            prep_desc = (
                "none (target prior only)"
                if "Dummy" in m_name
                else "3 static <=t0 rules (in-fold thresholds)"
                if "Heuristic" in m_name
                else "linear_25d (03-03, unweighted)"
                if "25d" in m_name
                else "linear_37d_FE (03-06, unweighted)"
            )
            rows.append(
                {
                    "exp_id": f"exp_{exp_counter:02d}_04_01_baseline",
                    "stage": "04-01",
                    "model_name": m_name,
                    "family": str(item["Tier"]),
                    "preprocessing_config": prep_desc,
                    "key_hyperparams": f"default; seed={seed}",
                    "cv_pr_auc_mean": item["PR_AUC_Mean"],
                    "cv_pr_auc_sd": item["PR_AUC_SD"],
                    "cv_brier_mean": item["Brier_Mean"],
                    "cv_roc_auc_mean": item["ROC_AUC_Mean"],
                    "fit_sec_mean": np.nan,
                    "artifact_kb": np.nan,
                    "calibration_setting": "uncalibrated",
                    "locked_threshold": 0.50,
                }
            )
            exp_counter += 1

    # 2. 載入 04-02 五大演算法家族公平比較紀錄
    p02 = outputs_dir / "04_02_model_comparison_metrics.json"
    if p02.exists():
        for item in json.loads(p02.read_text(encoding="utf-8")):
            prep_type = str(item["Prep_Type"])
            prep_desc = (
                "linear_37d_FE (clip+log1p+scale, unweighted)"
                if prep_type == "linear"
                else "tree_37d_FE (native scale, unweighted)"
            )
            rows.append(
                {
                    "exp_id": f"exp_{exp_counter:02d}_04_02_compare",
                    "stage": "04-02",
                    "model_name": str(item["Model"]),
                    "family": str(item["Family"]),
                    "preprocessing_config": prep_desc,
                    "key_hyperparams": f"default/standard_200trees; seed={seed}",
                    "cv_pr_auc_mean": item["PR_AUC_Mean"],
                    "cv_pr_auc_sd": item["PR_AUC_SD"],
                    "cv_brier_mean": item["Brier_Mean"],
                    "cv_roc_auc_mean": item["ROC_AUC_Mean"],
                    "fit_sec_mean": item["Fit_Sec_Mean"],
                    "artifact_kb": item["Artifact_KB"],
                    "calibration_setting": "uncalibrated",
                    "locked_threshold": 0.50,
                }
            )
            exp_counter += 1

    # 3. 載入 04-03 正則化超參數調校紀錄
    p03 = outputs_dir / "04_03_tuned_metrics.json"
    if p03.exists():
        for item in json.loads(p03.read_text(encoding="utf-8")):
            prep_type = str(item["Prep_Type"])
            prep_desc = (
                "linear_37d_FE (clip+log1p+scale, unweighted)"
                if prep_type == "linear"
                else "tree_37d_FE (native scale, unweighted)"
            )
            rows.append(
                {
                    "exp_id": f"exp_{exp_counter:02d}_04_03_tuned",
                    "stage": "04-03",
                    "model_name": f"{item['Model']} (Tuned)",
                    "family": "Linear & GLM" if prep_type == "linear" else "Boosting Trees",
                    "preprocessing_config": prep_desc,
                    "key_hyperparams": _compact_params_str(item["Best_Params"]),
                    "cv_pr_auc_mean": item["Val_PR_AUC"],
                    "cv_pr_auc_sd": item["Val_PR_SD"],
                    "cv_brier_mean": item["Val_Brier"],
                    "cv_roc_auc_mean": item["Val_ROC_AUC"],
                    "fit_sec_mean": item["Fit_Sec_Mean"],
                    "artifact_kb": item["Artifact_KB"],
                    "calibration_setting": "uncalibrated",
                    "locked_threshold": 0.50,
                }
            )
            exp_counter += 1

    # 4. 載入 04-04 最終定案 SoftBlend (XGB+LGB) 紀錄
    p04 = outputs_dir / "04_04_postprocessing_decision.json"
    if p04.exists():
        d04 = json.loads(p04.read_text(encoding="utf-8"))
        for row_c in d04["calibration_table"]:
            if row_c["Model"] == "SoftBlend (XGB+LGB)" and row_c["Calibration"] == "Uncalibrated":
                rows.append(
                    {
                        "exp_id": f"exp_{exp_counter:02d}_04_04_final_selected",
                        "stage": "04-04/05",
                        "model_name": "SoftBlend (0.5 XGBoost + 0.5 LightGBM)",
                        "family": "Boosting Ensemble (Final)",
                        "preprocessing_config": "tree_37d_FE (03-06 end-to-end, unweighted)",
                        "key_hyperparams": f"weights=[0.5, 0.5]; tuned_xgb+tuned_lgb; seed={seed}",
                        "cv_pr_auc_mean": row_c["CV_PR_AUC_Mean"],
                        "cv_pr_auc_sd": row_c["CV_PR_AUC_SD"],
                        "cv_brier_mean": row_c["OOF_Brier"],
                        "cv_roc_auc_mean": row_c["OOF_ROC_AUC"],
                        "fit_sec_mean": np.nan,
                        "artifact_kb": np.nan,
                        "calibration_setting": (
                            f"uncalibrated (OOF Brier={row_c['OOF_Brier']:.5f}, "
                            f"ECE={row_c['OOF_ECE']:.5f})"
                        ),
                        "locked_threshold": locked_tau,
                    }
                )
                exp_counter += 1

    exp_df = pd.DataFrame(rows)
    csv_path = outputs_dir / "experiment_log.csv"
    exp_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return exp_df


def run_final_model_export() -> None:
    """彙整實驗紀錄、於全訓練集重新擬合最終端到端模型並完成產物封裝與推論驗證。"""
    t_start = time.perf_counter()
    X_train_full, y_train_full, _, cfg = load_train_val_for_modeling()
    seed = set_global_seed(int(cfg["reproducibility"]["random_seed"]))
    locked_tau = float(cfg["evaluation"]["decision_threshold"])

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

    # 1. 讀取 04-03 調校鎖定之最佳超參數
    tuned_json = outputs_dir / "04_03_tuned_metrics.json"
    if not tuned_json.exists():
        raise FileNotFoundError(f"找不到 04-03 最佳超參數檔：{tuned_json}")
    tuned_records = json.loads(tuned_json.read_text(encoding="utf-8"))
    tuned_map = {str(r["Model"]): dict(r["Best_Params"]) for r in tuned_records}
    xgb_params = tuned_map["XGBoost"]
    lgb_params = tuned_map["LightGBM"]

    # 2. 建置最終端到端 Pipeline (避開 __main__ 陷阱：由 src.features 模組路徑建構)
    import src.features as features_mod

    preprocessor = features_mod.build_full_preprocessing_pipeline("tree", random_state=seed)
    voting_clf = VotingClassifier(
        estimators=[
            ("xgb", XGBClassifier(**xgb_params)),
            ("lgb", LGBMClassifier(**lgb_params)),
        ],
        voting="soft",
        weights=[0.5, 0.5],
        n_jobs=1,  # 內部基模型已配置 n_jobs=2，外層設 1 避免巢狀平行爭搶 CPU
    )
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", voting_clf),
        ]
    )

    # 3. 於完整訓練／驗證集 (13,604 筆) 執行最終重新擬合 (嚴禁混入 test_sealed/)
    t_fit0 = time.perf_counter()
    final_pipeline.fit(X_train_full, y_train_full)
    full_fit_sec = time.perf_counter() - t_fit0

    out_feature_names = get_pipeline_feature_names(final_pipeline.named_steps["preprocessor"])

    # 4. 序列化匯出最終端到端模型產物至 artifacts/best_model.joblib
    model_artifact_path = artifacts_dir / "best_model.joblib"
    joblib.dump(final_pipeline, model_artifact_path, compress=3)
    model_kb = model_artifact_path.stat().st_size / 1024.0

    # 同步產生完整結構化實驗紀錄 outputs/experiment_log.csv，並補齊最終模型耗時與體積
    exp_df = build_experiment_log_csv(outputs_dir, cfg)
    last_idx = exp_df.index[-1]
    exp_df.loc[last_idx, "fit_sec_mean"] = round(full_fit_sec, 2)
    exp_df.loc[last_idx, "artifact_kb"] = round(model_kb, 1)
    exp_df.to_csv(outputs_dir / "experiment_log.csv", index=False, encoding="utf-8-sig")

    # 5. 端到端單筆與批次推論一致性驗證 (記憶體管線 vs. 磁碟 joblib.load，零觸碰 test_sealed/)
    loaded_pipeline: Pipeline = joblib.load(model_artifact_path)

    cold_path = processed_dir / "cold_start_pool.parquet"
    cold_df = (
        pd.read_parquet(cold_path)
        if cold_path.exists()
        else pd.read_csv(processed_dir / "cold_start_pool.csv", encoding="utf-8")
    )
    sample_cold = cold_df[RAW_SERVING_INPUT_COLS].head(200).copy()

    streamlit_mock_df = pd.DataFrame(
        [
            {
                "neighbourhood_group": " Manhattan ",
                "neighbourhood": "Unseen_Future_Block_XYZ",
                "latitude": 40.7580,
                "longitude": -73.9855,
                "room_type": "Hotel room",
                "price": 185.0,
                "minimum_nights": 30,
                "calculated_host_listings_count": 15,
                "availability_365": 320,
                "license": "Exempt",
                "bedrooms": "Studio",
                "beds": 1,
                "baths": "Not specified",
            },
            {
                "neighbourhood_group": "Brooklyn",
                "neighbourhood": "Williamsburg",
                "latitude": 40.7081,
                "longitude": -73.9571,
                "room_type": "Entire home/apt",
                "price": 240.0,
                "minimum_nights": 2,
                "calculated_host_listings_count": 1,
                "availability_365": 90,
                "license": "OSE-STRREG-0001234",
                "bedrooms": "2",
                "beds": 2,
                "baths": "1.5",
            },
        ]
    )

    parity_rows: list[dict[str, Any]] = []
    single_infer_ms = 0.0
    mock_predictions: list[dict[str, Any]] = []

    for case_name, test_X in [
        ("Cold-Start Batch (n=200)", sample_cold),
        ("Streamlit Raw Mock (n=2)", streamlit_mock_df),
    ]:
        p_mem = final_pipeline.predict_proba(test_X)[:, 1]
        t_inf0 = time.perf_counter()
        p_disk = loaded_pipeline.predict_proba(test_X)[:, 1]
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0

        assert np.isfinite(p_disk).all(), f"{case_name} 預測機率含 NaN 或 Inf！"
        assert ((p_disk >= 0.0) & (p_disk <= 1.0)).all(), f"{case_name} 預測機率越界 [0, 1]！"
        max_diff = float(np.max(np.abs(p_mem - p_disk)))
        pred_mem = (p_mem >= locked_tau).astype(int)
        pred_disk = (p_disk >= locked_tau).astype(int)
        assert max_diff == 0.0 and np.array_equal(pred_mem, pred_disk), (
            f"端到端推論一致性驗證失敗：{case_name} (max_diff={max_diff})"
        )

        if "Mock" in case_name:
            single_infer_ms = inf_ms / len(test_X)
            for idx_r, (prob_v, pred_v) in enumerate(zip(p_disk, pred_disk), start=1):
                mock_predictions.append(
                    {
                        "Sample": f"Mock_{idx_r}",
                        "Pred_Risk_Prob": round(float(prob_v), 4),
                        "Locked_Tau": locked_tau,
                        "Pred_Label": "High Risk (1)" if int(pred_v) == 1 else "Low Risk (0)",
                    }
                )

        parity_rows.append(
            {
                "Test_Case": case_name,
                "Rows": int(len(test_X)),
                "Mean_Risk_Prob": round(float(np.mean(p_disk)), 4),
                "Flagged_%": round(float(np.mean(pred_disk) * 100.0), 2),
                "Infer_Ms": round(inf_ms, 1),
                "Max_Abs_Diff": max_diff,
                "Parity": "PASS",
            }
        )

    parity_df = pd.DataFrame(parity_rows)
    mock_pred_df = pd.DataFrame(mock_predictions)

    # 6. 匯出最終模型元資料契約 artifacts/best_model_meta.json
    meta_payload = {
        "project": cfg["project"]["name"],
        "stage": "04-05",
        "selected_model": "SoftBlend (0.5 XGBoost + 0.5 LightGBM)",
        "artifact_path": f"{artifacts_rel}/best_model.joblib",
        "artifact_size_kb": round(model_kb, 1),
        "fitted_on": "data/processed/train_val.parquet",
        "train_rows": int(len(X_train_full)),
        "train_positive_rate": round(float(np.mean(y_train_full)), 4),
        "full_train_fit_sec": round(full_fit_sec, 2),
        "single_sample_infer_ms": round(single_infer_ms, 2),
        "random_seed": seed,
        "calibration_method": "uncalibrated",
        "locked_decision_threshold": locked_tau,
        "blend_weights": {"xgb": 0.5, "lgb": 0.5},
        "best_hyperparameters": {
            "xgboost": xgb_params,
            "lightgbm": lgb_params,
        },
        "raw_serving_input_cols": RAW_SERVING_INPUT_COLS,
        "encoded_feature_count": len(out_feature_names),
        "encoded_feature_names": out_feature_names,
        "environment_versions": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__,
        },
    }
    meta_path = artifacts_dir / "best_model_meta.json"
    meta_path.write_text(
        json.dumps(meta_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 7. 自動產出稽核報告至 outputs/04_05_final_model_report.md
    report_path = outputs_dir / "04_05_final_model_report.md"
    md_lines = [
        "# 階段 4 (04-05) 輕量實驗紀錄與最終模型封裝自動報告",
        "",
        "> 本報告由 `src/train_final_model.py` 自動產出。最終模型嚴格僅於完整訓練／驗證集 (`data/processed/train_val.parquet`, `n = 13,604`) 重新擬合，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。",
        "",
        "## 1. 最終定案端到端產物摘要",
        "",
        "| 產物與規格項目 | 實測數值與配置 |",
        "| --- | --- |",
        "| 定案架構 | `SoftBlend (0.5 XGBoost + 0.5 LightGBM)` + 階段 3 端到端前處理管線 |",
        f"| 全訓練集擬合母體 | `data/processed/train_val.parquet` (`{len(X_train_full):,}` 筆，正類 `{np.mean(y_train_full)*100:.2f}%`) |",
        f"| 全訓練集擬合耗時 | `{full_fit_sec:.2f}` 秒 |",
        f"| 端到端模型產物 | `{artifacts_rel}/best_model.joblib` (**`{model_kb:.1f} KB`**) |",
        f"| 產物元資料契約 | `{artifacts_rel}/best_model_meta.json` (`13` 原始輸入欄 -> `{len(out_feature_names)}` 編碼維度) |",
        f"| 鎖定校準與門檻 | `uncalibrated` | `decision_threshold = {locked_tau}` |",
        f"| 實驗紀錄總表 | `{outputs_rel}/experiment_log.csv` (共 `{len(exp_df)}` 筆實驗紀錄) |",
        "",
        "## 2. 端到端反序列化與推論一致性驗證 (`joblib.load`)",
        "",
        dataframe_to_markdown(parity_df),
        "",
        "### 模擬 Streamlit 原始髒值單筆推論實測",
        "",
        dataframe_to_markdown(mock_pred_df),
        "",
        "## 3. 鎖定超參數清冊",
        "",
        f"- **XGBoost**：`{json.dumps(xgb_params, ensure_ascii=False)}`",
        f"- **LightGBM**：`{json.dumps(lgb_params, ensure_ascii=False)}`",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 8. 終端機精簡不折行摘要 (寬度 <= 78 字元)
    print("=" * 76)
    print(f"階段 4 (04-05) 實驗紀錄彙整與最終模型定案摘要 (耗時 {time.perf_counter() - t_start:.1f}s)")
    print("=" * 76)
    print(f"最終定案模型     : SoftBlend (0.5 XGBoost + 0.5 LightGBM)")
    print(f"全訓練集重訓母體 : {len(X_train_full):,} 筆 | 擬合耗時: {full_fit_sec:.2f}s (零觸碰 test_sealed/)")
    print(f"端到端模型產物   : {artifacts_rel}/best_model.joblib ({model_kb:.1f} KB)")
    print(f"鎖定校準 / 門檻  : uncalibrated | decision_threshold = {locked_tau}")
    print(f"實驗紀錄總表     : {outputs_rel}/experiment_log.csv ({len(exp_df)} 筆跨階段實驗)")
    print("-" * 76)
    print("[端到端反序列化推論一致性驗證 (記憶體管線 vs. joblib.load)]")
    print(parity_df.to_string(index=False))
    print("-" * 76)
    print("[模擬 Streamlit 原始髒值單筆風險推論實測]")
    print(mock_pred_df.to_string(index=False))
    print("-" * 76)
    print(f"完整報告已輸出   : {outputs_rel}/04_05_final_model_report.md")
    print("04-05 最終模型全訓練集重訓與端到端封裝驗證全數通過 (PASS)。")


if __name__ == "__main__":
    try:
        run_final_model_export()
    except Exception as exc:
        print(f"[ERROR] 04-05 實驗紀錄與最終模型封裝失敗：{exc}")
        raise