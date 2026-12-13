"""階段 5 (05-01) 獨立測試集解封與一次性最終評估模組 (Independent Test Set Evaluation)。

功能說明：
1. 單次解封推論協議 (Single-Shot Unsealing Protocol)：
   - 唯讀載入階段 3 物理隔離封存之獨立測試集 data/processed/test_sealed/test.parquet (n = 3,402)。
   - 執行跨集零外洩複驗斷言 (host_id 與 id 跨集交集嚴格為 0、無 rating 欄位、目標零缺失)。
   - 直接載入階段 4 定案之端到端模型產物 artifacts/best_model.joblib，並套用 configs/config.yaml
     鎖定之唯一決策門檻 decision_threshold = 0.165 (uncalibrated)，嚴禁於測試集重新擬合或微調。
2. 核心評估指標、機率校準與泛化穩定性檢查：
   - 計算主要指標 PR-AUC (附 1,000 次 Bootstrap 95% 信賴區間)、輔助指標 Brier Score、ECE 與 ROC-AUC。
   - 對照階段 4 基準底線 (PR-AUC = 0.2707) 與 5 折 CV 驗證結果 (Mean +/- SD 與 95% CI)，
     客觀判定模型面對未知房東與未知房源之泛化穩定性。
   - 於鎖定門檻 tau = 0.165 下產出混淆矩陣 (TN, FP, FN, TP) 與 Recall / Precision / F1 / F1.5 / Alert Rate。
3. 選配分布外與極端邊界壓力測試 (OOD Stress Slices)：
   - 針對訓練集未見過之細分社區 (Unseen Neighbourhoods)、30 天以上長租法規邊界、
     大型商業房東 (>=10 間) 與高價位前 10% 房源進行唯讀效能退化檢視。
4. 雙軌輸出：
   - 終端機精簡不折行摘要 (寬度 <= 78 字元)。
   - 結構化指標檔 outputs/05_01_test_evaluation_metrics.json、完整稽核報告
     outputs/05_01_test_evaluation_report.md 與 2 張發表級圖表 outputs/figures/05_01_fig1..fig2.png。
   - 不將逐筆測試集樣本寫入 outputs/，確保 GitHub 版控零資料外流。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.baselines import dataframe_to_markdown
from src.calibration_and_threshold import compute_ece
from src.features import RAW_SERVING_INPUT_COLS
from src.utils import (
    assert_no_missing_target,
    load_config,
    resolve_path,
    set_global_seed,
)

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_sealed_test_and_verify_isolation(
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """唯讀載入獨立封存測試集與訓練集，並執行跨集零外洩安全複驗斷言。"""
    paths_cfg = cfg["paths"]
    processed_rel = (
        paths_cfg.get("processed_data")
        or paths_cfg.get("processed_dir")
        or "data/processed"
    )
    sealed_rel = paths_cfg.get("sealed_test_dir") or f"{processed_rel}/test_sealed"

    processed_dir = resolve_path(processed_rel)
    sealed_dir = resolve_path(sealed_rel)

    test_parquet = sealed_dir / "test.parquet"
    test_csv = sealed_dir / "test.csv"
    if test_parquet.exists():
        test_df = pd.read_parquet(test_parquet)
    elif test_csv.exists():
        test_df = pd.read_csv(test_csv, encoding="utf-8")
    else:
        raise FileNotFoundError(f"找不到獨立封存測試集：{test_parquet} 或 {test_csv}")

    train_parquet = processed_dir / "train_val.parquet"
    train_csv = processed_dir / "train_val.csv"
    train_df = (
        pd.read_parquet(train_parquet)
        if train_parquet.exists()
        else pd.read_csv(train_csv, encoding="utf-8")
    )

    group_col = str(cfg["data"]["group_col"])
    target_col = str(cfg["data"]["target_col"])

    # 嚴格跨集零外洩複驗斷言
    host_overlap = set(train_df[group_col].unique()).intersection(set(test_df[group_col].unique()))
    id_overlap = set(train_df["id"].unique()).intersection(set(test_df["id"].unique()))
    assert len(host_overlap) == 0, f"外洩警報：訓練與測試集存在 {len(host_overlap)} 位重疊房東！"
    assert len(id_overlap) == 0, f"外洩警報：訓練與測試集存在 {len(id_overlap)} 筆重疊房源！"
    assert "rating" not in test_df.columns, "外洩警報：測試集不應包含原始 rating 欄位！"
    assert_no_missing_target(test_df[target_col], stage_name="05-01 獨立測試集")

    return test_df, train_df


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Any,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """對測試集唯讀預測結果執行非參數 Bootstrap 估算 95% 信賴區間 (不觸碰模型參數)。"""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        scores.append(float(metric_fn(y_b, y_prob[idx])))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return float(lo), float(hi)


def compute_threshold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tau: float,
    label: str,
) -> dict[str, Any]:
    """於指定固定門檻 tau 下計算完整二元分類績效與混淆矩陣。"""
    y_pred = (y_prob >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n_total = len(y_true)
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(fbeta_score(y_true, y_pred, beta=1.0, zero_division=0))
    f15 = float(fbeta_score(y_true, y_pred, beta=1.5, zero_division=0))
    f20 = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    spec = float(tn / (fp + tn)) if (fp + tn) > 0 else 0.0
    alert_rate = float((tp + fp) / n_total)
    return {
        "Threshold_Policy": label,
        "Tau": round(float(tau), 4),
        "Recall": round(rec, 4),
        "Precision": round(prec, 4),
        "F1": round(f1, 4),
        "F1.5": round(f15, 4),
        "F2.0": round(f20, 4),
        "FPR": round(fpr, 4),
        "Specificity": round(spec, 4),
        "Alert_Rate_%": round(alert_rate * 100.0, 2),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


def evaluate_ood_stress_slices(
    test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    locked_tau: float,
    overall_pr_auc: float,
) -> pd.DataFrame:
    """評估分布外 (OOD) 與極端營運邊界切片之模型穩健極限 (唯讀統計)。"""
    train_nb_set = set(train_df["neighbourhood"].dropna().astype(str).unique())
    price_p90_train = float(train_df["price"].quantile(0.90))

    slices: list[tuple[str, pd.Series]] = [
        (
            "All Test Set (Reference)",
            pd.Series(True, index=test_df.index),
        ),
        (
            "Unseen Neighbourhoods (OOD Geo)",
            ~test_df["neighbourhood"].fillna("").astype(str).isin(train_nb_set),
        ),
        (
            "Long-Term Rule (>=30 nights)",
            test_df["minimum_nights"] >= 30,
        ),
        (
            "Commercial Hosts (>=10 listings)",
            test_df["calculated_host_listings_count"] >= 10,
        ),
        (
            f"High Price Tail (>Train P90=${price_p90_train:.0f})",
            test_df["price"] > price_p90_train,
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, mask in slices:
        m = mask.to_numpy(dtype=bool)
        n_s = int(m.sum())
        pos_s = int(y_true[m].sum()) if n_s > 0 else 0
        pos_rate = float(pos_s / n_s) if n_s > 0 else 0.0

        if n_s >= 5 and 0 < pos_s < n_s:
            pr_s = float(average_precision_score(y_true[m], y_prob[m]))
            roc_s = float(roc_auc_score(y_true[m], y_prob[m]))
            brier_s = float(brier_score_loss(y_true[m], y_prob[m]))
            rec_s = float(recall_score(y_true[m], (y_prob[m] >= locked_tau).astype(int), zero_division=0))
            delta_pr = pr_s - overall_pr_auc
            lift = pr_s / pos_rate if pos_rate > 0 else np.nan
        else:
            pr_s = np.nan
            roc_s = np.nan
            brier_s = np.nan
            rec_s = np.nan
            delta_pr = np.nan
            lift = np.nan

        rows.append(
            {
                "Stress_Slice": name,
                "N": n_s,
                "Pos_Rate_%": round(pos_rate * 100.0, 2),
                "PR_AUC": round(pr_s, 4) if np.isfinite(pr_s) else "N/A",
                "PR_Lift_vs_Prior": round(lift, 2) if np.isfinite(lift) else "N/A",
                "ROC_AUC": round(roc_s, 4) if np.isfinite(roc_s) else "N/A",
                "Brier": round(brier_s, 4) if np.isfinite(brier_s) else "N/A",
                "Recall_at_Tau": round(rec_s, 4) if np.isfinite(rec_s) else "N/A",
                "Delta_PR_vs_All": round(delta_pr, 4) if np.isfinite(delta_pr) else "N/A",
            }
        )
    return pd.DataFrame(rows)


def plot_fig1_roc_pr_confusion(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    locked_tau: float,
    test_pr_auc: float,
    test_roc_auc: float,
    out_path: Path,
) -> None:
    """圖 1：獨立測試集 PR 曲線 (左)、ROC 曲線 (中) 與鎖定門檻混淆矩陣 (右)。"""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    base_rate = float(np.mean(y_true))

    # 左圖：Precision-Recall Curve (標註鎖定門檻點與隨機先驗基線)
    prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_prob)
    y_pred_locked = (y_prob >= locked_tau).astype(int)
    locked_rec = recall_score(y_true, y_pred_locked, zero_division=0)
    locked_prec = precision_score(y_true, y_pred_locked, zero_division=0)

    axes[0].plot(rec_arr, prec_arr, color="#2A9D8F", linewidth=2.0, label=f"SoftBlend (PR-AUC={test_pr_auc:.4f})")
    axes[0].axhline(base_rate, color="#8D99AE", linestyle="--", linewidth=1.3, label=f"Prior Baseline ({base_rate:.4f})")
    axes[0].scatter(
        [locked_rec],
        [locked_prec],
        color="#E63946",
        s=75,
        zorder=5,
        label=f"Locked tau={locked_tau:.3f} (R={locked_rec:.2f}, P={locked_prec:.2f})",
    )
    axes[0].set_xlim(0.0, 1.02)
    axes[0].set_ylim(0.0, 0.70)
    axes[0].set_xlabel("Recall (High-Risk Capture Rate)")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall Curve (Primary)", fontsize=10.5)
    axes[0].legend(loc="upper right", fontsize=7.6)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # 中圖：ROC Curve
    fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_locked, labels=[0, 1]).ravel()
    locked_fpr = fp / (fp + tn)
    axes[1].plot(fpr_arr, tpr_arr, color="#457B9D", linewidth=2.0, label=f"SoftBlend (ROC-AUC={test_roc_auc:.4f})")
    axes[1].plot([0, 1], [0, 1], color="#8D99AE", linestyle="--", linewidth=1.3, label="Random (0.5000)")
    axes[1].scatter(
        [locked_fpr],
        [locked_rec],
        color="#E63946",
        s=75,
        zorder=5,
        label=f"Locked tau={locked_tau:.3f} (FPR={locked_fpr:.2f})",
    )
    axes[1].set_xlim(0.0, 1.02)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_xlabel("False Positive Rate (FPR)")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].set_title("ROC Curve (Auxiliary)", fontsize=10.5)
    axes[1].legend(loc="lower right", fontsize=7.8)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    # 右圖：Confusion Matrix (於鎖定門檻 tau=0.165)
    cm = np.array([[tn, fp], [fn, tp]])
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    im = axes[2].imshow(cm, cmap="Blues", aspect="auto")
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(["Pred Low (0)", "Pred High (1)"], fontsize=9)
    axes[2].set_yticklabels(["Actual Low (0)", "Actual High (1)"], fontsize=9)
    axes[2].set_title(f"Confusion Matrix (Locked tau={locked_tau:.3f})", fontsize=10.5)

    thresh_color = cm.max() * 0.55
    for r in range(2):
        for c in range(2):
            txt_color = "white" if cm[r, c] > thresh_color else "#1D3557"
            axes[2].text(
                c,
                r,
                f"{cm[r, c]:,}\n({cm_pct[r, c]:.1f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=10.5,
                fontweight="bold",
            )
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.suptitle(
        "Fig 1 (05-01). Independent Sealed Test Set Evaluation (n = 3,402, Single-Shot)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig2_calibration_and_generalization(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    test_brier: float,
    test_ece: float,
    gen_bars: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """圖 2：獨立測試集可靠性曲線 (左) 與階段 4 CV vs. 獨立測試集泛化穩定性對照 (右)。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # 左圖：Reliability Diagram (唯讀驗證)
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
    axes[0].plot(
        mean_pred,
        frac_pos,
        marker="o",
        linewidth=2.0,
        color="#2A9D8F",
        label=f"Test Set (Brier={test_brier:.4f}, ECE={test_ece:.4f})",
    )
    axes[0].set_xlim(0.0, 0.50)
    axes[0].set_ylim(0.0, 0.50)
    axes[0].set_xlabel("Mean Predicted Risk Probability (Test Set)")
    axes[0].set_ylabel("Observed High-Risk Fraction (Test Set)")
    axes[0].set_title("Read-Only Calibration Reliability Diagram", fontsize=10.5)
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    # 右圖：Stage 4 基準 vs. 5-Fold CV vs. 獨立測試集泛化對照 (含 95% CI)
    labels = [b["Label"] for b in gen_bars]
    means = [b["Mean"] for b in gen_bars]
    err_lo = [max(0.0, b["Mean"] - b["CI_Low"]) for b in gen_bars]
    err_hi = [max(0.0, b["CI_High"] - b["Mean"]) for b in gen_bars]
    colors = [b["Color"] for b in gen_bars]

    x = np.arange(len(labels))
    bars = axes[1].bar(
        x,
        means,
        yerr=[err_lo, err_hi],
        capsize=4.5,
        color=colors,
        width=0.55,
        alpha=0.92,
    )
    for bar, m_val, hi_err in zip(bars, means, err_hi):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            m_val + hi_err + 0.008,
            f"{m_val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylim(0.0, max(m + e for m, e in zip(means, err_hi)) * 1.25)
    axes[1].set_ylabel("PR-AUC (Primary Metric, with 95% CI)")
    axes[1].set_title("Generalization Stability: Baselines vs. CV vs. Test", fontsize=10.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Fig 2 (05-01). Test Set Calibration & Generalization Stability Audit",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_independent_test_evaluation() -> None:
    """執行 05-01 獨立測試集單次解封唯讀最終評估。"""
    t0 = time.perf_counter()
    cfg = load_config()
    seed = set_global_seed(int(cfg["reproducibility"]["random_seed"]))
    locked_tau = float(cfg["evaluation"]["decision_threshold"])
    target_col = str(cfg["data"]["target_col"])

    paths_cfg = cfg["paths"]
    outputs_rel = paths_cfg.get("outputs") or paths_cfg.get("outputs_dir") or "outputs"
    figures_rel = paths_cfg.get("figures") or paths_cfg.get("figures_dir") or "outputs/figures"
    model_rel = paths_cfg.get("best_model_artifact") or "artifacts/best_model.joblib"

    outputs_dir = resolve_path(outputs_rel)
    figures_dir = resolve_path(figures_rel)
    model_path = resolve_path(model_rel)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. 唯讀解封獨立測試集並複驗零外洩斷言
    test_df, train_df = load_sealed_test_and_verify_isolation(cfg)
    X_test_raw = test_df[RAW_SERVING_INPUT_COLS].copy()
    y_test = test_df[target_col].to_numpy(dtype=int)

    # 2. 載入階段 4 定案端到端模型並執行唯一一次唯讀推論 (絕不重新擬合或調整門檻)
    if not model_path.exists():
        raise FileNotFoundError(f"找不到最終模型產物：{model_path}")
    best_model = joblib.load(model_path)

    t_inf0 = time.perf_counter()
    y_prob_test = best_model.predict_proba(X_test_raw)[:, 1]
    infer_ms = (time.perf_counter() - t_inf0) * 1000.0

    assert np.isfinite(y_prob_test).all(), "測試集預測機率含 NaN 或 Inf！"
    assert ((y_prob_test >= 0.0) & (y_prob_test <= 1.0)).all(), "測試集預測機率越界 [0, 1]！"

    # 3. 計算核心指標與 Bootstrap 95% 信賴區間 (純唯讀統計量)
    test_pr_auc = float(average_precision_score(y_test, y_prob_test))
    test_roc_auc = float(roc_auc_score(y_test, y_prob_test))
    test_brier = float(brier_score_loss(y_test, y_prob_test))
    test_ece = float(compute_ece(y_test, y_prob_test, n_bins=10))
    test_mean_prob = float(np.mean(y_prob_test))
    test_pos_rate = float(np.mean(y_test))

    pr_ci_lo, pr_ci_hi = bootstrap_metric_ci(
        y_test, y_prob_test, average_precision_score, n_boot=1000, seed=seed
    )
    roc_ci_lo, roc_ci_hi = bootstrap_metric_ci(
        y_test, y_prob_test, roc_auc_score, n_boot=1000, seed=seed + 1
    )

    # 4. 讀取階段 4 CV 與基準指標進行泛化穩定性對照
    cv_pr_mean, cv_pr_sd, cv_brier, cv_ece, cv_roc = 0.2892, 0.0470, 0.11223, 0.00736, 0.7031
    p04 = outputs_dir / "04_04_postprocessing_decision.json"
    if p04.exists():
        d04 = json.loads(p04.read_text(encoding="utf-8"))
        for row_c in d04["calibration_table"]:
            if row_c["Model"] == "SoftBlend (XGB+LGB)" and row_c["Calibration"] == "Uncalibrated":
                cv_pr_mean = float(row_c["CV_PR_AUC_Mean"])
                cv_pr_sd = float(row_c["CV_PR_AUC_SD"])
                cv_brier = float(row_c["OOF_Brier"])
                cv_ece = float(row_c["OOF_ECE"])
                cv_roc = float(row_c["OOF_ROC_AUC"])
                break

    t_crit = float(stats.t.ppf(0.975, df=4))
    cv_ci_hw = t_crit * (cv_pr_sd / np.sqrt(5.0))
    cv_ci_lo = cv_pr_mean - cv_ci_hw
    cv_ci_hi = cv_pr_mean + cv_ci_hw

    baseline_floor = 0.2707
    dummy_floor = 0.1400
    p01 = outputs_dir / "04_01_baseline_metrics.json"
    if p01.exists():
        b01 = json.loads(p01.read_text(encoding="utf-8"))
        baseline_floor = max(float(item["PR_AUC_Mean"]) for item in b01)
        dummy_floor = min(float(item["PR_AUC_Mean"]) for item in b01)

    if test_pr_auc >= cv_ci_lo:
        gen_status = "STABLE (Within or Above Stage 4 CV 95% CI)"
    elif test_pr_auc >= baseline_floor:
        gen_status = "MILD DROP (Below CV 95% CI Lower Bound, Above Baseline Floor)"
    else:
        gen_status = "ALERT (Below Stage 4 Baseline Floor — Audit Required, Zero Reverse Tuning)"

    # 5. 固定門檻分類指標 (鎖定門檻 tau=0.165 vs. 預設門檻 0.50 僅供對照)
    locked_row = compute_threshold_metrics(y_test, y_prob_test, locked_tau, "Locked Stage 4 Tau")
    default_row = compute_threshold_metrics(y_test, y_prob_test, 0.50, "Default 0.50 (Ref)")
    thresh_df = pd.DataFrame([locked_row, default_row])

    # 6. 選配 OOD 與極端邊界壓力切片評估
    ood_df = evaluate_ood_stress_slices(
        test_df=test_df,
        train_df=train_df,
        y_true=y_test,
        y_prob=y_prob_test,
        locked_tau=locked_tau,
        overall_pr_auc=test_pr_auc,
    )

    # 7. 繪製 2 張發表級最終評估與泛化穩定性圖表
    fig1_path = figures_dir / "05_01_fig1_test_roc_pr_confusion.png"
    fig2_path = figures_dir / "05_01_fig2_test_calibration_generalization.png"

    plot_fig1_roc_pr_confusion(
        y_true=y_test,
        y_prob=y_prob_test,
        locked_tau=locked_tau,
        test_pr_auc=test_pr_auc,
        test_roc_auc=test_roc_auc,
        out_path=fig1_path,
    )

    gen_bars = [
        {
            "Label": "Dummy Prior\n(04-01)",
            "Mean": dummy_floor,
            "CI_Low": dummy_floor,
            "CI_High": dummy_floor,
            "Color": "#8D99AE",
        },
        {
            "Label": "Linear Floor\n(04-01)",
            "Mean": baseline_floor,
            "CI_Low": baseline_floor,
            "CI_High": baseline_floor,
            "Color": "#F4A261",
        },
        {
            "Label": "SoftBlend CV\n(04-04, 5-Fold)",
            "Mean": cv_pr_mean,
            "CI_Low": cv_ci_lo,
            "CI_High": cv_ci_hi,
            "Color": "#457B9D",
        },
        {
            "Label": "Sealed Test\n(05-01, n=3,402)",
            "Mean": test_pr_auc,
            "CI_Low": pr_ci_lo,
            "CI_High": pr_ci_hi,
            "Color": "#2A9D8F",
        },
    ]
    plot_fig2_calibration_and_generalization(
        y_true=y_test,
        y_prob=y_prob_test,
        test_brier=test_brier,
        test_ece=test_ece,
        gen_bars=gen_bars,
        out_path=fig2_path,
    )

    # 8. 儲存結構化最終評估指標 JSON (不含逐筆明文測試資料)
    metrics_payload = {
        "stage": "05-01",
        "protocol": "single_shot_unsealing_read_only",
        "model_artifact": model_rel,
        "locked_threshold": locked_tau,
        "calibration_method": "uncalibrated",
        "test_rows": int(len(y_test)),
        "test_unique_hosts": int(test_df[cfg["data"]["group_col"]].nunique()),
        "test_positive_count": int(y_test.sum()),
        "test_positive_rate": round(test_pos_rate, 4),
        "batch_infer_ms": round(infer_ms, 1),
        "test_metrics": {
            "pr_auc": round(test_pr_auc, 4),
            "pr_auc_boot_ci95": [round(pr_ci_lo, 4), round(pr_ci_hi, 4)],
            "roc_auc": round(test_roc_auc, 4),
            "roc_auc_boot_ci95": [round(roc_ci_lo, 4), round(roc_ci_hi, 4)],
            "brier_score": round(test_brier, 5),
            "ece_10bins": round(test_ece, 5),
            "mean_pred_prob": round(test_mean_prob, 4),
        },
        "stage4_cv_reference": {
            "cv_pr_auc_mean": round(cv_pr_mean, 4),
            "cv_pr_auc_sd": round(cv_pr_sd, 4),
            "cv_pr_auc_ci95": [round(cv_ci_lo, 4), round(cv_ci_hi, 4)],
            "oof_roc_auc": round(cv_roc, 4),
            "oof_brier": round(cv_brier, 5),
            "oof_ece": round(cv_ece, 5),
            "baseline_floor_pr_auc": round(baseline_floor, 4),
        },
        "generalization_delta_pr_auc": round(test_pr_auc - cv_pr_mean, 4),
        "generalization_status": gen_status,
        "locked_threshold_metrics": locked_row,
        "default_threshold_ref": default_row,
        "ood_stress_slices": ood_df.to_dict(orient="records"),
    }
    json_path = outputs_dir / "05_01_test_evaluation_metrics.json"
    json_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 9. 自動輸出完整報告至 outputs/05_01_test_evaluation_report.md
    gen_table_df = pd.DataFrame(
        [
            {
                "Metric": "PR-AUC (Primary)",
                "Stage4_CV_OOF": f"{cv_pr_mean:.4f} +/- {cv_pr_sd:.4f} (CI95: [{cv_ci_lo:.4f}, {cv_ci_hi:.4f}])",
                "Independent_Test": f"{test_pr_auc:.4f} (Boot CI95: [{pr_ci_lo:.4f}, {pr_ci_hi:.4f}])",
                "Delta_Test_vs_CV": f"{test_pr_auc - cv_pr_mean:+.4f}",
            },
            {
                "Metric": "ROC-AUC (Auxiliary)",
                "Stage4_CV_OOF": f"{cv_roc:.4f}",
                "Independent_Test": f"{test_roc_auc:.4f} (Boot CI95: [{roc_ci_lo:.4f}, {roc_ci_hi:.4f}])",
                "Delta_Test_vs_CV": f"{test_roc_auc - cv_roc:+.4f}",
            },
            {
                "Metric": "Brier Score (Lower Better)",
                "Stage4_CV_OOF": f"{cv_brier:.5f}",
                "Independent_Test": f"{test_brier:.5f}",
                "Delta_Test_vs_CV": f"{test_brier - cv_brier:+.5f}",
            },
            {
                "Metric": "ECE 10-bins (Lower Better)",
                "Stage4_CV_OOF": f"{cv_ece:.5f}",
                "Independent_Test": f"{test_ece:.5f}",
                "Delta_Test_vs_CV": f"{test_ece - cv_ece:+.5f}",
            },
            {
                "Metric": "Mean Pred Prob vs. True Prior",
                "Stage4_CV_OOF": "0.1370 vs. 0.1400",
                "Independent_Test": f"{test_mean_prob:.4f} vs. {test_pos_rate:.4f}",
                "Delta_Test_vs_CV": f"{test_mean_prob - test_pos_rate:+.4f} (Test Bias)",
            },
        ]
    )

    report_path = outputs_dir / "05_01_test_evaluation_report.md"
    md_lines = [
        "# 階段 5 (05-01) 獨立測試集解封與一次性最終評估自動報告",
        "",
        "> 本報告由 `src/evaluate_test.py` 依循「單次解封推論協議」唯讀載入 `data/processed/test_sealed/test.parquet` (`n = 3,402`) 與階段 4 定案產物 `artifacts/best_model.joblib` 自動產出；全程套用鎖定門檻 `decision_threshold = 0.165`，未執行任何反向調校或參數重擬合。",
        "",
        "## 1. 獨立測試集隔離複驗與泛化穩定性總表",
        "",
        f"- 測試集樣本數 / 獨立房東數：`{len(y_test):,}` 筆 / `{test_df[cfg['data']['group_col']].nunique():,}` 位 (與訓練集跨集交集：`0` 位房東、`0` 筆房源，`PASS`)",
        f"- 測試集真實正類筆數 / 佔比：`{int(y_test.sum()):,}` 筆 (`{test_pos_rate * 100:.2f}%`)",
        f"- 批次端到端推論耗時：`{infer_ms:.1f}` 毫秒 (`3,402` 筆)",
        f"- 泛化穩定性判定：**`{gen_status}`** (相較 `04-01` 線性底線 `{baseline_floor:.4f}` 之增益：`{test_pr_auc - baseline_floor:+.4f}`)",
        "",
        dataframe_to_markdown(gen_table_df),
        "",
        f"## 2. 固定鎖定門檻 (`tau = {locked_tau}`) 分類績效與混淆矩陣",
        "",
        dataframe_to_markdown(thresh_df),
        "",
        "## 3. 分布外 (OOD) 與極端邊界壓力測試切片 (選配唯讀檢視)",
        "",
        dataframe_to_markdown(ood_df),
        "",
        "## 4. 產出檔案與視覺化圖表",
        "",
        f"- `{outputs_rel}/05_01_test_evaluation_metrics.json` — 最終盲測結構化指標與壓力切片數據",
        f"- `{figures_rel}/05_01_fig1_test_roc_pr_confusion.png` — 測試集 PR 曲線、ROC 曲線與鎖定門檻混淆矩陣",
        f"- `{figures_rel}/05_01_fig2_test_calibration_generalization.png` — 測試集唯讀可靠性曲線與泛化穩定性對照圖",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 10. 終端機精簡不折行摘要 (寬度 <= 78 字元)
    print("=" * 76)
    print(f"階段 5 (05-01) 獨立測試集解封與一次性最終評估摘要 (耗時 {time.perf_counter() - t0:.1f}s)")
    print("=" * 76)
    print(f"解封測試集母體   : {len(y_test):,} 筆 | 房東: {test_df[cfg['data']['group_col']].nunique():,} 位 (零外洩 PASS)")
    print(f"定案模型 / 門檻  : SoftBlend (XGB+LGB) | uncalibrated | tau = {locked_tau}")
    print("-" * 76)
    print(f"獨立測試 PR-AUC  : {test_pr_auc:.4f} (Boot 95% CI: [{pr_ci_lo:.4f}, {pr_ci_hi:.4f}])")
    print(f"對照 Stage 4 CV  : {cv_pr_mean:.4f} +/- {cv_pr_sd:.4f} | Delta: {test_pr_auc - cv_pr_mean:+.4f}")
    print(f"對照 04-01 底線  : {baseline_floor:.4f} | 超越底線: {test_pr_auc - baseline_floor:+.4f}")
    print(f"泛化穩定性判定   : {gen_status}")
    print(f"輔助指標 (Test)  : ROC-AUC={test_roc_auc:.4f} | Brier={test_brier:.5f} | ECE={test_ece:.5f}")
    print("-" * 76)
    print(f"[鎖定門檻 tau={locked_tau} 混淆矩陣與分類表現 (vs. Default 0.50 參考)]")
    term_t = ["Threshold_Policy", "Tau", "Recall", "Precision", "F1", "Alert_Rate_%", "TP", "FP", "FN"]
    print(thresh_df[term_t].to_string(index=False))
    print("-" * 76)
    print("[分布外 (OOD) 與極端營運邊界壓力切片]")
    term_o = ["Stress_Slice", "N", "Pos_Rate_%", "PR_AUC", "ROC_AUC", "Recall_at_Tau"]
    print(ood_df[term_o].to_string(index=False))
    print("-" * 76)
    print(f"完整報告已輸出   : {outputs_rel}/05_01_test_evaluation_report.md")
    print(f"2 張發表級圖表   : {figures_rel}/05_01_fig1..fig2.png")
    print("05-01 獨立測試集一次性盲測評估完成 (嚴守零反向調校原則)。")


if __name__ == "__main__":
    try:
        run_independent_test_evaluation()
    except Exception as exc:
        print(f"[ERROR] 05-01 獨立測試集評估失敗：{exc}")
        raise