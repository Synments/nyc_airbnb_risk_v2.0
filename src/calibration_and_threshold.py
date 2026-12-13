"""階段 4 (04-04) 驗證集後處理：機率校準與決策門檻鎖定模組。

功能說明：
1. 嚴格遵守防外洩邊界與固定順序 (先校準 -> 再鎖定門檻)：
   - 複用 src.baselines.load_train_val_for_modeling() 與 get_cv_splits()，
     與 04-01~04-03 完全對齊同一 5 折 StratifiedGroupKFold (n=13,604, seed=42)。
   - 全程僅於訓練／驗證集之折外預測 (Out-of-Fold, OOF) 執行校準比較與門檻掃描，
     絕不觸碰 data/processed/test_sealed/。
2. 決選候選模型與折內無外洩機率校準比較：
   - 讀取 outputs/04_03_tuned_metrics.json 中調校定案之 XGBoost 與 LightGBM 最佳超參數。
   - 比較三種架構：XGBoost (Tuned)、LightGBM (Tuned) 與 SoftBlend (0.5 XGB + 0.5 LGB)。
   - 針對每種架構，於外層訓練折內以 3 折 CalibratedClassifierCV 獨立擬合
     Platt Scaling (sigmoid) 與 Isotonic Regression (isotonic)，對外層驗證折產出
     100% 零外洩之 OOF 校準機率，全面比對 Brier Score、ECE (預期校準誤差) 與 PR-AUC。
3. 成本導向決策門檻掃描 (Cost-Benefit & F-beta Threshold Optimization)：
   - 依階段 1 鎖定之「偽陰性 FN 代價高 > 偽陽性 FP 代價中等可控」原則，
     於最佳校準機率空間掃描 tau in [0.05, 0.60]，對照 Default (0.50)、Max F1、
     Max F1.5、Max F2.0 以及不對稱成本曲線 (C_FN : C_FP = 3:1 與 4:1)。
4. 雙軌輸出：
   - 終端機精簡不折行摘要 (寬度 <= 78 字元) 與即時進度顯示。
   - 完整報告 outputs/04_04_calibration_threshold_report.md、結構化決策檔
     outputs/04_04_postprocessing_decision.json 與 2 張圖表 outputs/figures/04_04_fig1..fig2.png。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.baselines import (
    dataframe_to_markdown,
    get_cv_splits,
    load_train_val_for_modeling,
)
from src.hyperparameter_tuning import precompute_fold_matrices
from src.utils import resolve_path, set_global_seed

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """計算預期校準誤差 (Expected Calibration Error, ECE，等寬 10 區間加權平均)。"""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_prob, dtype=float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = len(y_t)

    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(np.mean(y_p[mask]))
            avg_acc = float(np.mean(y_t[mask]))
            ece += (cnt / n_total) * abs(avg_acc - avg_conf)
    return float(ece)


def load_tuned_params(outputs_dir: Path) -> dict[str, dict[str, Any]]:
    """讀取 04-03 儲存之最佳超參數 JSON。"""
    json_path = outputs_dir / "04_03_tuned_metrics.json"
    if not json_path.exists():
        raise FileNotFoundError(f"找不到 04-03 調校結果檔：{json_path}，請先執行 src.hyperparameter_tuning。")
    records = json.loads(json_path.read_text(encoding="utf-8"))
    return {str(r["Model"]): dict(r["Best_Params"]) for r in records}


def generate_oof_calibration_suite(
    estimator_cls: Any,
    params: dict[str, Any],
    fold_mats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    n_total: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """於 5 折外層訓練折內獨立擬合未校準、Platt (sigmoid) 與保序 (isotonic) 校準器。

    回傳三組完全無外洩之折外預測機率陣列 (長度 = n_total)。
    """
    oof_raw = np.zeros(n_total, dtype=float)
    oof_sig = np.zeros(n_total, dtype=float)
    oof_iso = np.zeros(n_total, dtype=float)

    for fold_idx, ((X_tr, y_tr, X_va, _), (_, va_idx)) in enumerate(zip(fold_mats, cv_splits)):
        # 1. 未校準原始模型
        raw_clf = estimator_cls(**params)
        raw_clf.fit(X_tr, y_tr)
        oof_raw[va_idx] = raw_clf.predict_proba(X_va)[:, 1]

        # 2. Platt Scaling (sigmoid) — 嚴格於外層訓練折內以 3 折內部 CV 擬合
        inner_cv_sig = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + fold_idx * 7)
        sig_clf = CalibratedClassifierCV(
            estimator=estimator_cls(**params),
            method="sigmoid",
            cv=inner_cv_sig,
        )
        sig_clf.fit(X_tr, y_tr)
        oof_sig[va_idx] = sig_clf.predict_proba(X_va)[:, 1]

        # 3. Isotonic Regression (isotonic) — 嚴格於外層訓練折內以 3 折內部 CV 擬合
        inner_cv_iso = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + fold_idx * 11)
        iso_clf = CalibratedClassifierCV(
            estimator=estimator_cls(**params),
            method="isotonic",
            cv=inner_cv_iso,
        )
        iso_clf.fit(X_tr, y_tr)
        oof_iso[va_idx] = iso_clf.predict_proba(X_va)[:, 1]

    return {
        "Uncalibrated": oof_raw,
        "Platt (sigmoid)": oof_sig,
        "Isotonic": oof_iso,
    }


def evaluate_oof_metrics(
    model_name: str,
    calib_method: str,
    y_true: np.ndarray,
    oof_prob: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """計算 OOF 整體與 5 折平均之 PR-AUC、ROC-AUC、Brier Score、ECE 與平均預測機率。"""
    fold_prs = [
        float(average_precision_score(y_true[va_idx], oof_prob[va_idx]))
        for _, va_idx in cv_splits
    ]
    return {
        "Model": model_name,
        "Calibration": calib_method,
        "CV_PR_AUC_Mean": round(float(np.mean(fold_prs)), 4),
        "CV_PR_AUC_SD": round(float(np.std(fold_prs, ddof=1)), 4),
        "OOF_PR_AUC": round(float(average_precision_score(y_true, oof_prob)), 4),
        "OOF_ROC_AUC": round(float(roc_auc_score(y_true, oof_prob)), 4),
        "OOF_Brier": round(float(brier_score_loss(y_true, oof_prob)), 5),
        "OOF_ECE": round(compute_ece(y_true, oof_prob, n_bins=10), 5),
        "Mean_Prob": round(float(np.mean(oof_prob)), 4),
    }


def evaluate_threshold_point(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tau: float,
    cost_fn: float = 4.0,
    cost_fp: float = 1.0,
) -> dict[str, Any]:
    """於單一決策門檻 tau 計算分類混淆矩陣、F_beta 指標與單位誤判成本。"""
    y_pred = (y_prob >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n_total = len(y_true)
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(fbeta_score(y_true, y_pred, beta=1.0, zero_division=0))
    f15 = float(fbeta_score(y_true, y_pred, beta=1.5, zero_division=0))
    f20 = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))
    alert_rate = float((tp + fp) / n_total)
    # 期望誤判損失 (每 1000 筆房源之加權誤判成本，越低越佳)
    cost_per_1k = float((fn * cost_fn + fp * cost_fp) / n_total * 1000.0)
    return {
        "Threshold": round(float(tau), 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "F1.5": round(f15, 4),
        "F2.0": round(f20, 4),
        "Alert_Rate_%": round(alert_rate * 100.0, 2),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Cost_FN4_FP1_per1k": round(cost_per_1k, 1),
    }


def scan_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """於 [0.05, 0.60] 區間精細掃描決策門檻，並彙整各策略最優門檻對照表。"""
    taus = np.round(np.arange(0.05, 0.605, 0.005), 4)
    grid_rows = [evaluate_threshold_point(y_true, y_prob, float(t)) for t in taus]
    grid_df = pd.DataFrame(grid_rows)

    # 另計算 C_FN=3, C_FP=1 之輔助成本欄位
    n_total = len(y_true)
    grid_df["Cost_FN3_FP1_per1k"] = (
        (grid_df["FN"] * 3.0 + grid_df["FP"] * 1.0) / n_total * 1000.0
    ).round(1)

    # 提取 6 個關鍵策略代表點
    idx_f1 = int(grid_df["F1"].idxmax())
    idx_f15 = int(grid_df["F1.5"].idxmax())
    idx_f20 = int(grid_df["F2.0"].idxmax())
    idx_c3 = int(grid_df["Cost_FN3_FP1_per1k"].idxmin())
    idx_c4 = int(grid_df["Cost_FN4_FP1_per1k"].idxmin())

    summary_specs = [
        ("Default (0.50)", evaluate_threshold_point(y_true, y_prob, 0.50)),
        ("Max F1 (beta=1.0)", grid_df.loc[idx_f1].to_dict()),
        ("Max F1.5 (beta=1.5)", grid_df.loc[idx_f15].to_dict()),
        ("Max F2.0 (beta=2.0)", grid_df.loc[idx_f20].to_dict()),
        ("Min Cost (FN:FP=3:1)", grid_df.loc[idx_c3].to_dict()),
        ("Min Cost (FN:FP=4:1)", grid_df.loc[idx_c4].to_dict()),
    ]
    summary_rows: list[dict[str, Any]] = []
    for label, row_dict in summary_specs:
        entry = {"Policy": label}
        for col in [
            "Threshold",
            "Recall",
            "Precision",
            "F1",
            "F1.5",
            "F2.0",
            "Alert_Rate_%",
            "Cost_FN4_FP1_per1k",
        ]:
            entry[col] = row_dict[col]
        summary_rows.append(entry)

    return grid_df, pd.DataFrame(summary_rows)


def plot_fig1_calibration_reliability(
    y_true: np.ndarray,
    winner_name: str,
    winner_probs: dict[str, np.ndarray],
    calib_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """圖 1：勝出架構之驗證集可靠性曲線 (左) 與三種校準方法 Brier / ECE 對照 (右)。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # 左圖：Reliability Diagram (10 quantile bins)
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    colors = {
        "Uncalibrated": "#457B9D",
        "Platt (sigmoid)": "#2A9D8F",
        "Isotonic": "#E76F51",
    }
    for method, probs in winner_probs.items():
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        brier_v = brier_score_loss(y_true, probs)
        ece_v = compute_ece(y_true, probs, n_bins=10)
        axes[0].plot(
            mean_pred,
            frac_pos,
            marker="o",
            linewidth=1.8,
            color=colors[method],
            label=f"{method} (Brier={brier_v:.4f}, ECE={ece_v:.4f})",
        )
    axes[0].set_xlim(0.0, 0.55)
    axes[0].set_ylim(0.0, 0.55)
    axes[0].set_xlabel("Mean Predicted Probability (OOF)")
    axes[0].set_ylabel("Observed High-Risk Fraction")
    axes[0].set_title(f"Reliability Diagram: {winner_name}", fontsize=10.5)
    axes[0].legend(loc="upper left", fontsize=8.0)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # 右圖：所有候選模型 x 校準方式之 ECE 對照 (越低越佳)
    sub_df = calib_df.copy()
    models = sub_df["Model"].unique().tolist()
    methods = ["Uncalibrated", "Platt (sigmoid)", "Isotonic"]
    x = np.arange(len(models))
    width = 0.25

    for idx_m, m_label in enumerate(methods):
        vals = [
            float(
                sub_df[(sub_df["Model"] == mdl) & (sub_df["Calibration"] == m_label)][
                    "OOF_ECE"
                ].iloc[0]
            )
            for mdl in models
        ]
        bars = axes[1].bar(
            x + (idx_m - 1) * width,
            vals,
            width,
            color=colors[m_label],
            label=m_label,
            alpha=0.9,
        )
        for bar in bars:
            h = float(bar.get_height())
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.0005,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, fontsize=8.8)
    axes[1].set_ylim(0.0, float(sub_df["OOF_ECE"].max()) * 1.30)
    axes[1].set_ylabel("Expected Calibration Error (ECE, Lower is Better)")
    axes[1].set_title("OOF Calibration Error (ECE) Across Models & Methods", fontsize=10.5)
    axes[1].legend(loc="upper right", fontsize=8.2)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Fig 1 (04-04). Validation Probability Calibration Audit (5-Fold Group CV OOF)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig2_threshold_cost_curve(
    grid_df: pd.DataFrame,
    locked_tau: float,
    locked_label: str,
    out_path: Path,
) -> None:
    """圖 2：門檻掃描 Precision/Recall/F_beta 曲線 (左) 與不對稱誤判成本曲線 (右)。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    taus = grid_df["Threshold"].to_numpy()

    # 左圖：Precision, Recall, F1, F1.5, F2.0 vs. Threshold
    axes[0].plot(taus, grid_df["Recall"], color="#E63946", linewidth=1.8, label="Recall (高風險攔截率)")
    axes[0].plot(taus, grid_df["Precision"], color="#457B9D", linewidth=1.8, label="Precision (預警精確率)")
    axes[0].plot(taus, grid_df["F1"], color="#8D99AE", linestyle="--", linewidth=1.4, label="F1 (beta=1.0)")
    axes[0].plot(taus, grid_df["F1.5"], color="#2A9D8F", linewidth=2.0, label="F1.5 (beta=1.5)")
    axes[0].plot(taus, grid_df["F2.0"], color="#F4A261", linewidth=1.8, label="F2.0 (beta=2.0)")
    axes[0].axvline(
        locked_tau,
        color="#1D3557",
        linestyle=":",
        linewidth=1.8,
        label=f"Recommended tau={locked_tau:.3f} ({locked_label})",
    )
    axes[0].axvline(0.50, color="#6C757D", linestyle="-.", linewidth=1.1, alpha=0.7, label="Default tau=0.50")
    axes[0].set_xlim(0.05, 0.55)
    axes[0].set_ylim(0.0, 1.02)
    axes[0].set_xlabel("Decision Threshold (tau)")
    axes[0].set_ylabel("Metric Score")
    axes[0].set_title("Precision, Recall & F-beta Trade-off Across Thresholds", fontsize=10.5)
    axes[0].legend(loc="upper right", fontsize=7.6)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # 右圖：不對稱錯誤成本曲線 (每千筆房源誤判成本，越低越佳)
    axes[1].plot(
        taus,
        grid_df["Cost_FN3_FP1_per1k"],
        color="#457B9D",
        linewidth=1.8,
        label="Expected Cost (C_FN=3, C_FP=1)",
    )
    axes[1].plot(
        taus,
        grid_df["Cost_FN4_FP1_per1k"],
        color="#E76F51",
        linewidth=2.0,
        label="Expected Cost (C_FN=4, C_FP=1)",
    )
    axes[1].axvline(
        locked_tau,
        color="#1D3557",
        linestyle=":",
        linewidth=1.8,
        label=f"Recommended tau={locked_tau:.3f}",
    )
    axes[1].axvline(0.50, color="#6C757D", linestyle="-.", linewidth=1.1, alpha=0.7, label="Default tau=0.50")

    ax2 = axes[1].twinx()
    ax2.plot(
        taus,
        grid_df["Alert_Rate_%"],
        color="#2A9D8F",
        linestyle="--",
        linewidth=1.3,
        alpha=0.75,
        label="Alert Rate (% Flagged)",
    )
    ax2.set_ylabel("Alert Rate (% of Listings Flagged)", color="#2A9D8F")
    ax2.tick_params(axis="y", labelcolor="#2A9D8F")
    ax2.set_ylim(0, 100)

    axes[1].set_xlim(0.05, 0.55)
    axes[1].set_xlabel("Decision Threshold (tau)")
    axes[1].set_ylabel("Expected Misclassification Cost per 1,000 Listings")
    axes[1].set_title("Asymmetric Cost-Benefit Curve & Alert Volume", fontsize=10.5)

    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "Fig 2 (04-04). Cost-Oriented Decision Threshold Optimization (OOF Validation)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_calibration_and_threshold_audit() -> None:
    """執行 04-04 機率校準比較與成本導向決策門檻掃描。"""
    t_start = time.perf_counter()
    X_raw, y, groups, cfg = load_train_val_for_modeling()
    seed = set_global_seed(int(cfg["reproducibility"]["random_seed"]))
    cv_folds = int(cfg["split"].get("cv_folds", 5))

    paths_cfg = cfg["paths"]
    outputs_rel = paths_cfg.get("outputs") or paths_cfg.get("outputs_dir") or "outputs"
    figures_rel = paths_cfg.get("figures") or paths_cfg.get("figures_dir") or "outputs/figures"
    outputs_dir = resolve_path(outputs_rel)
    figures_dir = resolve_path(figures_rel)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tuned_params = load_tuned_params(outputs_dir)
    xgb_params = tuned_params["XGBoost"]
    lgb_params = tuned_params["LightGBM"]

    cv_splits = get_cv_splits(X_raw, y, groups, n_splits=cv_folds, random_state=seed)
    n_total = len(y)

    # 1. 僅於外層訓練折獨立擬合前處理管線並快取矩陣 (100% 零外洩)
    print("[進度 1/4] 正在於 5 折內獨立擬合前處理管線並快取矩陣...", flush=True)
    tree_folds = precompute_fold_matrices(X_raw, y, cv_splits, prep_type="tree", seed=seed)

    # 2. 折內無外洩機率校準比較 (XGBoost, LightGBM 與 SoftBlend)
    print("[進度 2/4] 正在執行 XGBoost 與 LightGBM 之 5 折折內校準評估...", flush=True)
    xgb_oofs = generate_oof_calibration_suite(XGBClassifier, xgb_params, tree_folds, cv_splits, n_total, seed)
    lgb_oofs = generate_oof_calibration_suite(LGBMClassifier, lgb_params, tree_folds, cv_splits, n_total, seed + 100)

    blend_oofs = {
        method: 0.5 * xgb_oofs[method] + 0.5 * lgb_oofs[method]
        for method in ("Uncalibrated", "Platt (sigmoid)", "Isotonic")
    }

    all_oof_map = {
        "XGBoost (Tuned)": xgb_oofs,
        "LightGBM (Tuned)": lgb_oofs,
        "SoftBlend (XGB+LGB)": blend_oofs,
    }

    calib_rows: list[dict[str, Any]] = []
    for mdl_name, method_dict in all_oof_map.items():
        for c_method, probs in method_dict.items():
            calib_rows.append(evaluate_oof_metrics(mdl_name, c_method, y, probs, cv_splits))

    calib_df = pd.DataFrame(calib_rows)

    # 選定主指標 (CV_PR_AUC_Mean) 最高且校準誤差最優之勝出架構與校準方式
    best_model_df = (
        calib_df[calib_df["Calibration"] == "Uncalibrated"]
        .sort_values(["CV_PR_AUC_Mean", "CV_PR_AUC_SD"], ascending=[False, True])
        .reset_index(drop=True)
    )
    winner_model = str(best_model_df.loc[0, "Model"])

    # 在勝出架構之三種校準方式中，依 OOF_Brier 最低者選定推薦校準器
    winner_calib_df = (
        calib_df[calib_df["Model"] == winner_model]
        .sort_values(["OOF_Brier", "OOF_ECE"], ascending=[True, True])
        .reset_index(drop=True)
    )
    winner_calib = str(winner_calib_df.loc[0, "Calibration"])
    winner_oof_prob = all_oof_map[winner_model][winner_calib]

    # 3. 於校準後機率空間執行決策門檻掃描 (嚴格遵守 先校準 -> 再掃描門檻 順序)
    print(f"[進度 3/4] 正在於 {winner_model} [{winner_calib}] 機率空間掃描決策門檻...", flush=True)
    grid_df, policy_df = scan_thresholds(y, winner_oof_prob)

    # 預設推薦高召回且兼顧覆核量能之 Max F1.5 門檻作為主要鎖定建議 (同時完整呈現 F2.0 與 Cost 門檻供定案)
    rec_row = policy_df[policy_df["Policy"] == "Max F1.5 (beta=1.5)"].iloc[0]
    rec_tau = float(rec_row["Threshold"])

    # 4. 輸出圖表、結構化 JSON 與完整 Markdown 報告
    print("[進度 4/4] 正在輸出校準曲線、成本門檻圖與稽核報告...", flush=True)
    fig1_path = figures_dir / "04_04_fig1_calibration_reliability.png"
    fig2_path = figures_dir / "04_04_fig2_threshold_cost_curve.png"
    plot_fig1_calibration_reliability(
        y, winner_model, all_oof_map[winner_model], calib_df, fig1_path
    )
    plot_fig2_threshold_cost_curve(grid_df, rec_tau, "Max F1.5", fig2_path)

    decision_payload = {
        "winner_model": winner_model,
        "winner_calibration": winner_calib,
        "recommended_threshold_f15": rec_tau,
        "calibration_table": calib_rows,
        "threshold_policies": policy_df.to_dict(orient="records"),
    }
    decision_json_path = outputs_dir / "04_04_postprocessing_decision.json"
    decision_json_path.write_text(
        json.dumps(decision_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report_path = outputs_dir / "04_04_calibration_threshold_report.md"
    md_lines = [
        "# 階段 4 (04-04) 驗證集後處理：機率校準與決策門檻鎖定自動報告",
        "",
        "> 本報告由 `src/calibration_and_threshold.py` 嚴格於訓練／驗證集 (`n = 13,604`) 之 5 折 `StratifiedGroupKFold` 折外預測 (OOF) 產出；所有校準器均於外層訓練折內以 3 折內部 CV 獨立擬合，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。",
        "",
        "## 1. 決選候選模型與機率校準比較總表 (5 折 OOF)",
        "",
        dataframe_to_markdown(calib_df),
        "",
        f"- 排序最優架構：**`{winner_model}`**",
        f"- 最佳校準配置 (依最低 Brier / ECE)：**`{winner_calib}`**",
        "",
        f"## 2. 成本導向決策門檻掃描對照表 ({winner_model} + {winner_calib})",
        "",
        dataframe_to_markdown(policy_df),
        "",
        "## 3. 產出檔案與視覺化圖表",
        "",
        f"- `{outputs_rel}/04_04_postprocessing_decision.json` — 校準比較與各策略門檻鎖定數據",
        f"- `{figures_rel}/04_04_fig1_calibration_reliability.png` — 驗證集可靠性曲線 (Reliability Diagram) 與 ECE 對照圖",
        f"- `{figures_rel}/04_04_fig2_threshold_cost_curve.png` — 精確率／召回率／F-beta 與不對稱誤判成本掃描曲線",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 終端機精簡不折行摘要 (寬度 <= 78 字元)
    print("=" * 76)
    print(f"階段 4 (04-04) 機率校準與決策門檻鎖定精簡摘要 (耗時 {time.perf_counter() - t_start:.1f}s)")
    print("=" * 76)
    print(f"排序最優架構 / 校準 : {winner_model} | {winner_calib}")
    print("-" * 76)
    print("[決選架構 x 折內校準比較 (5 折 OOF, 真實正類先驗=0.1400)]")
    term_c = ["Model", "Calibration", "CV_PR_AUC_Mean", "OOF_Brier", "OOF_ECE", "Mean_Prob"]
    print(calib_df[term_c].to_string(index=False))
    print("-" * 76)
    print(f"[門檻掃描策略對照 ({winner_model} + {winner_calib})]")
    term_t = ["Policy", "Threshold", "Recall", "Precision", "F1.5", "F2.0", "Alert_Rate_%"]
    print(policy_df[term_t].to_string(index=False))
    print("-" * 76)
    print(f"完整報告已輸出 : {outputs_rel}/04_04_calibration_threshold_report.md")
    print(f"2 張圖表已輸出 : {figures_rel}/04_04_fig1..fig2.png")
    print("04-04 驗證集後處理評估完成 (全程零觸碰 test_sealed/)。")


if __name__ == "__main__":
    try:
        run_calibration_and_threshold_audit()
    except Exception as exc:
        print(f"[ERROR] 04-04 機率校準與決策門檻評估失敗：{exc}")
        raise