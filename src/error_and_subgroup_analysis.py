"""階段 5 (05-02) 誤差分析、次群體切片與演算法公平性審計模組。

功能說明：
1. 嚴格遵守邊界防護守則 (Read-Only Audit, Zero Reverse Tuning)：
   - 唯讀載入獨立測試集 data/processed/test_sealed/test.parquet (n = 3,402) 與
     階段 4 定案產物 artifacts/best_model.joblib，套用固定鎖定門檻 decision_threshold = 0.165。
   - 所有誤差洞察、次群體落差與公平性差距僅作為研究報告第五章「誤差歸因、研究限制
     與未來改進方向」之實證素材，絕不回頭微調模型或門檻。
2. 預測錯誤案例拆解與結構性成因歸納 (Error Decomposition & Root-Cause Attribution)：
   - 比較 TP / FP / FN / TN 四群體之關鍵靜態特徵分佈輪廓。
   - 抽檢 Top-10 高信心偽陽性 (High-Confidence FP) 與 Top-10 高信心偽陰性 (High-Confidence FN)
     匿名個案特徵，歸納結構性失靈模式。
   - 唯讀對照原始資料之 rating 與 number_of_reviews (僅供事後雜訊歸因診斷，未參與任何預測)，
     量化 FN / FP 中屬於「門檻邊界 [4.4, 4.6) 模糊帶」與「低評論成熟度 (<=5 reviews) 主觀雜訊」之比例。
3. 次群體切片與演算法公平性量化 (Subgroup & Fairness Metrics)：
   - 針對階段 1 鎖定之兩大敏感屬性維度：行政區 (neighbourhood_group) 與定價區間 (Price Tier，
     切點嚴格僅由訓練集四分位數決定)，以及房型 (room_type)、執照狀態 (license) 進行切片分析。
   - 量化三大公平性指標差距：Demographic Parity Diff (Alert Rate 跨群組差)、
     Equal Opportunity Diff (TPR/Recall 跨群組差) 與 Equalized Odds Diff (max(TPR Diff, FPR Diff))。
4. 冷啟動選擇偏誤揭露 (Cold-Start Selection Bias Audit)：
   - 比對建模訓練母體 (n = 13,604) 與無評分冷啟動池 (n = 3,752) 之特徵分佈與風險預警率差異，
     呼應階段 1 (01-02) 研究限制承諾。
5. 雙軌輸出：
   - 終端機精簡不折行摘要 (寬度 <= 78 字元)。
   - 結構化指標 JSON outputs/05_02_error_subgroup_metrics.json、完整稽核報告
     outputs/05_02_error_subgroup_report.md 與 2 張發表級圖表 outputs/figures/05_02_fig1..fig2.png。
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
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.baselines import dataframe_to_markdown
from src.evaluate_test import load_sealed_test_and_verify_isolation
from src.features import RAW_SERVING_INPUT_COLS
from src.utils import load_config, resolve_path, set_global_seed

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def evaluate_subgroup_table(
    df: pd.DataFrame,
    group_col: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    locked_tau: float,
    order: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """對指定分組欄位執行次群體切片評估，並計算三大演算法公平性差距指標。"""
    y_pred = (y_prob >= locked_tau).astype(int)
    groups_unique = order if order is not None else sorted(df[group_col].dropna().astype(str).unique())

    rows: list[dict[str, Any]] = []
    for g_val in groups_unique:
        mask = (df[group_col].astype(str) == str(g_val)).to_numpy()
        n_g = int(mask.sum())
        if n_g == 0:
            continue
        yt = y_true[mask]
        yp = y_prob[mask]
        yh = y_pred[mask]

        pos_cnt = int(yt.sum())
        pos_rate = float(pos_cnt / n_g)
        alert_rate = float(yh.mean())

        tn, fp, fn, tp = confusion_matrix(yt, yh, labels=[0, 1]).ravel()
        tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else np.nan
        prec = float(precision_score(yt, yh, zero_division=0))

        if n_g >= 5 and 0 < pos_cnt < n_g:
            pr_auc = float(average_precision_score(yt, yp))
            roc_auc = float(roc_auc_score(yt, yp))
            brier = float(brier_score_loss(yt, yp))
        else:
            pr_auc = np.nan
            roc_auc = np.nan
            brier = np.nan

        rows.append(
            {
                "Subgroup": str(g_val),
                "N": n_g,
                "Pos_N": pos_cnt,
                "Pos_Rate_%": round(pos_rate * 100.0, 2),
                "PR_AUC": round(pr_auc, 4) if np.isfinite(pr_auc) else np.nan,
                "ROC_AUC": round(roc_auc, 4) if np.isfinite(roc_auc) else np.nan,
                "Brier": round(brier, 4) if np.isfinite(brier) else np.nan,
                "Alert_Rate_%": round(alert_rate * 100.0, 2),
                "TPR_Recall_%": round(tpr * 100.0, 2) if np.isfinite(tpr) else np.nan,
                "FPR_%": round(fpr * 100.0, 2) if np.isfinite(fpr) else np.nan,
                "Precision_%": round(prec * 100.0, 2),
            }
        )

    sub_df = pd.DataFrame(rows)

    # 計算公平性差距時，僅納入樣本充足之群組 (N >= 30 且 Pos_N >= 5)，並標註排除之極小群組
    stable_df = sub_df[(sub_df["N"] >= 30) & (sub_df["Pos_N"] >= 5)].copy()
    excluded_small = sub_df[~sub_df.index.isin(stable_df.index)]["Subgroup"].tolist()

    if len(stable_df) >= 2:
        dp_diff = float(stable_df["Alert_Rate_%"].max() - stable_df["Alert_Rate_%"].min())
        tpr_diff = float(stable_df["TPR_Recall_%"].max() - stable_df["TPR_Recall_%"].min())
        fpr_diff = float(stable_df["FPR_%"].max() - stable_df["FPR_%"].min())
        eq_odds_diff = max(tpr_diff, fpr_diff)

        max_alert_grp = str(stable_df.loc[stable_df["Alert_Rate_%"].idxmax(), "Subgroup"])
        min_alert_grp = str(stable_df.loc[stable_df["Alert_Rate_%"].idxmin(), "Subgroup"])
        max_tpr_grp = str(stable_df.loc[stable_df["TPR_Recall_%"].idxmax(), "Subgroup"])
        min_tpr_grp = str(stable_df.loc[stable_df["TPR_Recall_%"].idxmin(), "Subgroup"])
    else:
        dp_diff = tpr_diff = fpr_diff = eq_odds_diff = np.nan
        max_alert_grp = min_alert_grp = max_tpr_grp = min_tpr_grp = "N/A"

    fairness_summary = {
        "dimension": group_col,
        "evaluated_groups": stable_df["Subgroup"].tolist(),
        "excluded_small_groups_N_lt_30": excluded_small,
        "demographic_parity_diff_pct": round(dp_diff, 2) if np.isfinite(dp_diff) else None,
        "equal_opportunity_diff_tpr_pct": round(tpr_diff, 2) if np.isfinite(tpr_diff) else None,
        "fpr_diff_pct": round(fpr_diff, 2) if np.isfinite(fpr_diff) else None,
        "equalized_odds_diff_pct": round(eq_odds_diff, 2) if np.isfinite(eq_odds_diff) else None,
        "alert_rate_span": f"{max_alert_grp} vs. {min_alert_grp}",
        "tpr_span": f"{max_tpr_grp} vs. {min_tpr_grp}",
    }
    return sub_df, fairness_summary


def build_error_quadrant_profile(eval_df: pd.DataFrame) -> pd.DataFrame:
    """彙整混淆矩陣四象限 (TP, FP, FN, TN) 之特徵輪廓與事後標籤雜訊比例。"""
    quad_order = ["TP (Correct High)", "FP (False Alarm)", "FN (Missed High)", "TN (Correct Low)"]
    rows: list[dict[str, Any]] = []

    for q_label in quad_order:
        sub = eval_df[eval_df["Quadrant"] == q_label]
        n_q = len(sub)
        if n_q == 0:
            continue

        # 門檻邊界模糊帶定義：[4.4, 4.5) 對 FN/TP；[4.5, 4.6) 對 FP/TN
        near_boundary_pct = float(
            ((sub["orig_rating"] >= 4.4) & (sub["orig_rating"] < 4.6)).mean() * 100.0
        )
        low_rev_pct = float((sub["orig_reviews"] <= 5).mean() * 100.0)
        exempt_pct = float((sub["license"] == "Exempt").mean() * 100.0)
        comm_host_pct = float((sub["calculated_host_listings_count"] >= 10).mean() * 100.0)

        rows.append(
            {
                "Quadrant": q_label,
                "N": n_q,
                "Mean_Prob": round(float(sub["pred_prob"].mean()), 4),
                "Median_Price": round(float(sub["price"].median()), 1),
                "Med_Host_Cnt": round(float(sub["calculated_host_listings_count"].median()), 1),
                "Comm_Host_%": round(comm_host_pct, 1),
                "Exempt_Lic_%": round(exempt_pct, 1),
                "Med_Avail_365": round(float(sub["availability_365"].median()), 1),
                "Near_4.5_Band_%": round(near_boundary_pct, 1),
                "Low_Rev_<=5_%": round(low_rev_pct, 1),
            }
        )
    return pd.DataFrame(rows)


def extract_high_confidence_cases(
    eval_df: pd.DataFrame,
    quadrant: str,
    ascending: bool,
    top_k: int = 10,
) -> pd.DataFrame:
    """抽檢高信心誤判個案 (去識別化，不含 id / host_id，僅保留匿名序號與分析特徵)。"""
    sub = (
        eval_df[eval_df["Quadrant"] == quadrant]
        .sort_values("pred_prob", ascending=ascending)
        .head(top_k)
        .copy()
    )
    prefix = "FP" if "FP" in quadrant else "FN"
    sub.insert(0, "Case_ID", [f"{prefix}_{i:02d}" for i in range(1, len(sub) + 1)])

    cols = [
        "Case_ID",
        "pred_prob",
        "orig_rating",
        "orig_reviews",
        "neighbourhood_group",
        "room_type",
        "license",
        "price",
        "minimum_nights",
        "calculated_host_listings_count",
        "availability_365",
    ]
    out = sub[cols].copy()
    out["pred_prob"] = out["pred_prob"].round(4)
    out["orig_rating"] = out["orig_rating"].round(2)
    out["price"] = out["price"].round(0).astype(int)
    out = out.rename(
        columns={
            "neighbourhood_group": "Borough",
            "calculated_host_listings_count": "Host_Listings",
            "availability_365": "Avail_365",
        }
    )
    return out.reset_index(drop=True)


def audit_cold_start_selection_bias(
    train_df: pd.DataFrame,
    cold_df: pd.DataFrame,
    best_model: Any,
    locked_tau: float,
) -> pd.DataFrame:
    """對照建模訓練母體與無評分冷啟動池之分佈差異，誠實量化冷啟動選擇偏誤。"""
    X_cold = cold_df[RAW_SERVING_INPUT_COLS].copy()
    cold_probs = best_model.predict_proba(X_cold)[:, 1]
    cold_alerts = (cold_probs >= locked_tau).astype(int)

    X_train = train_df[RAW_SERVING_INPUT_COLS].copy()
    train_probs = best_model.predict_proba(X_train)[:, 1]
    train_alerts = (train_probs >= locked_tau).astype(int)

    rows = [
        {
            "Metric_Dimension": "Sample Size (N)",
            "Modeling_Train_Pool": f"{len(train_df):,}",
            "Cold_Start_Pool": f"{len(cold_df):,}",
            "Shift_Observation": "冷啟動母體佔全資料 18.07%",
        },
        {
            "Metric_Dimension": "Median Price (USD)",
            "Modeling_Train_Pool": f"${train_df['price'].median():.1f}",
            "Cold_Start_Pool": f"${cold_df['price'].median():.1f}",
            "Shift_Observation": f"差值 {cold_df['price'].median() - train_df['price'].median():+.1f} USD",
        },
        {
            "Metric_Dimension": "Commercial Host (>=10 listings) %",
            "Modeling_Train_Pool": f"{(train_df['calculated_host_listings_count'] >= 10).mean() * 100:.2f}%",
            "Cold_Start_Pool": f"{(cold_df['calculated_host_listings_count'] >= 10).mean() * 100:.2f}%",
            "Shift_Observation": "商業多房源於冷啟動池佔比差異",
        },
        {
            "Metric_Dimension": "License = Exempt %",
            "Modeling_Train_Pool": f"{(train_df['license'] == 'Exempt').mean() * 100:.2f}%",
            "Cold_Start_Pool": f"{(cold_df['license'] == 'Exempt').mean() * 100:.2f}%",
            "Shift_Observation": "執照豁免房源結構偏移",
        },
        {
            "Metric_Dimension": "Long-Term (>=30 nights) %",
            "Modeling_Train_Pool": f"{(train_df['minimum_nights'] >= 30).mean() * 100:.2f}%",
            "Cold_Start_Pool": f"{(cold_df['minimum_nights'] >= 30).mean() * 100:.2f}%",
            "Shift_Observation": "長租法規型態佔比變化",
        },
        {
            "Metric_Dimension": "Mean Predicted Risk Prob",
            "Modeling_Train_Pool": f"{float(np.mean(train_probs)):.4f}",
            "Cold_Start_Pool": f"{float(np.mean(cold_probs)):.4f}",
            "Shift_Observation": f"差值 {float(np.mean(cold_probs) - np.mean(train_probs)):+.4f}",
        },
        {
            "Metric_Dimension": f"Flagged High-Risk Rate (tau={locked_tau})",
            "Modeling_Train_Pool": f"{float(np.mean(train_alerts) * 100):.2f}%",
            "Cold_Start_Pool": f"{float(np.mean(cold_alerts) * 100):.2f}%",
            "Shift_Observation": f"冷啟動預警率差值 {(np.mean(cold_alerts) - np.mean(train_alerts)) * 100:+.2f}%",
        },
    ]
    return pd.DataFrame(rows)


def plot_fig1_subgroup_fairness(
    borough_df: pd.DataFrame,
    price_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """圖 1：行政區 (左) 與定價區間 (右) 之演算法公平性切片對照 (Alert Rate / TPR / FPR)。"""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4), sharey=True)

    for ax, sub_df, title in [
        (axes[0], borough_df, "Sensitive Attribute 1: Borough (neighbourhood_group)"),
        (axes[1], price_df, "Sensitive Attribute 2: Price Tier (Train Quartiles)"),
    ]:
        labels = [f"{r['Subgroup']}\n(n={r['N']})" for _, r in sub_df.iterrows()]
        x = np.arange(len(labels))
        width = 0.25

        b1 = ax.bar(
            x - width,
            sub_df["Alert_Rate_%"].fillna(0),
            width,
            color="#457B9D",
            label="Alert Rate % (Dem. Parity)",
        )
        b2 = ax.bar(
            x,
            sub_df["TPR_Recall_%"].fillna(0),
            width,
            color="#2A9D8F",
            label="TPR / Recall % (Equal Opp.)",
        )
        b3 = ax.bar(
            x + width,
            sub_df["FPR_%"].fillna(0),
            width,
            color="#E76F51",
            label="FPR % (False Alarm Rate)",
        )

        for bars in (b1, b2, b3):
            for bar in bars:
                h = float(bar.get_height())
                if h > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        h + 1.2,
                        f"{h:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.3,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.3)
        ax.set_ylim(0, 95)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8.0)

    axes[0].set_ylabel("Percentage (%) at Locked Threshold tau = 0.165")
    fig.suptitle(
        "Fig 1 (05-02). Subgroup & Algorithmic Fairness Audit on Independent Test Set (n = 3,402)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig2_error_decomposition(
    eval_df: pd.DataFrame,
    quad_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """圖 2：誤差四象限之商業代管與門檻邊界雜訊比例 (左) 與 FP/FN 原始評分分佈對照 (右)。"""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # 左圖：四象限之結構性特徵佔比 (Commercial Host %, Near 4.5 Boundary %, Low Review <=5 %)
    labels = ["TP\n(Correct High)", "FP\n(False Alarm)", "FN\n(Missed High)", "TN\n(Correct Low)"]
    x = np.arange(len(labels))
    width = 0.25

    b1 = axes[0].bar(
        x - width,
        quad_df["Comm_Host_%"],
        width,
        color="#264653",
        label="Commercial Host (>=10 listings) %",
    )
    b2 = axes[0].bar(
        x,
        quad_df["Near_4.5_Band_%"],
        width,
        color="#F4A261",
        label="Near Cutoff Band [4.4, 4.6) %",
    )
    b3 = axes[0].bar(
        x + width,
        quad_df["Low_Rev_<=5_%"],
        width,
        color="#E76F51",
        label="Low Review Maturity (<=5 rev) %",
    )
    for bars in (b1, b2, b3):
        for bar in bars:
            h = float(bar.get_height())
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.4,
            )

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0, max(float(quad_df[["Comm_Host_%", "Near_4.5_Band_%", "Low_Rev_<=5_%"]].max().max()) * 1.25, 50))
    axes[0].set_ylabel("Subgroup Proportion (%)")
    axes[0].set_title("Root-Cause Profile Across Confusion Matrix Quadrants", fontsize=10.5)
    axes[0].legend(loc="upper right", fontsize=8.0)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # 右圖：FP 與 FN 樣本之原始評分 (rating) 分佈直方圖，直觀展示 4.5 邊界雜訊聚集
    fn_ratings = eval_df.loc[eval_df["Quadrant"] == "FN (Missed High)", "orig_rating"].dropna()
    fp_ratings = eval_df.loc[eval_df["Quadrant"] == "FP (False Alarm)", "orig_rating"].dropna()
    bins = np.arange(3.0, 5.05, 0.1)

    axes[1].hist(
        fn_ratings,
        bins=bins,
        color="#E63946",
        alpha=0.75,
        edgecolor="white",
        label=f"FN: Missed High Risk (n={len(fn_ratings)}, rating < 4.5)",
    )
    axes[1].hist(
        fp_ratings,
        bins=bins,
        color="#457B9D",
        alpha=0.65,
        edgecolor="white",
        label=f"FP: False Alarm (n={len(fp_ratings)}, rating >= 4.5)",
    )
    axes[1].axvline(4.5, color="#1D3557", linestyle="--", linewidth=1.8, label="Risk Cutoff (rating = 4.5)")
    axes[1].axvspan(4.4, 4.6, color="#F4A261", alpha=0.18, label="Boundary Ambiguity [4.4, 4.6)")
    axes[1].set_xlim(3.0, 5.05)
    axes[1].set_xlabel("Original Numeric Rating (Post-Hoc Diagnostic Only)")
    axes[1].set_ylabel("Error Listing Count")
    axes[1].set_title("Rating Distribution of Misclassified Samples (FP vs. FN)", fontsize=10.5)
    axes[1].legend(loc="upper left", fontsize=7.8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Fig 2 (05-02). Error Case Decomposition & Label Boundary Noise Attribution",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_error_and_subgroup_analysis() -> None:
    """執行 05-02 誤差案例拆解、次群體切片、公平性量化與冷啟動選擇偏誤審計。"""
    t0 = time.perf_counter()
    cfg = load_config()
    set_global_seed(int(cfg["reproducibility"]["random_seed"]))
    locked_tau = float(cfg["evaluation"]["decision_threshold"])
    target_col = str(cfg["data"]["target_col"])

    paths_cfg = cfg["paths"]
    processed_rel = (
        paths_cfg.get("processed_data")
        or paths_cfg.get("processed_dir")
        or "data/processed"
    )
    outputs_rel = paths_cfg.get("outputs") or paths_cfg.get("outputs_dir") or "outputs"
    figures_rel = paths_cfg.get("figures") or paths_cfg.get("figures_dir") or "outputs/figures"
    model_rel = paths_cfg.get("best_model_artifact") or "artifacts/best_model.joblib"

    processed_dir = resolve_path(processed_rel)
    outputs_dir = resolve_path(outputs_rel)
    figures_dir = resolve_path(figures_rel)
    raw_path = resolve_path(paths_cfg["raw_data"])
    model_path = resolve_path(model_rel)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. 唯讀載入獨立測試集、訓練集與定案端到端模型 (套用固定門檻 0.165)
    test_df, train_df = load_sealed_test_and_verify_isolation(cfg)
    best_model = joblib.load(model_path)

    X_test_raw = test_df[RAW_SERVING_INPUT_COLS].copy()
    y_test = test_df[target_col].to_numpy(dtype=int)
    y_prob = best_model.predict_proba(X_test_raw)[:, 1]
    y_pred = (y_prob >= locked_tau).astype(int)

    # 2. 唯讀回查原始檔之 rating 與 number_of_reviews (僅供事後誤差歸因，不參與任何推論)
    raw_diag = pd.read_csv(
        raw_path,
        usecols=["id", "rating", "number_of_reviews"],
        encoding="utf-8",
    )
    raw_diag["orig_rating"] = pd.to_numeric(
        raw_diag["rating"].astype(str).str.strip(), errors="coerce"
    )
    raw_diag = raw_diag.rename(columns={"number_of_reviews": "orig_reviews"})[
        ["id", "orig_rating", "orig_reviews"]
    ]

    eval_df = test_df.merge(raw_diag, on="id", how="left")
    eval_df["pred_prob"] = y_prob
    eval_df["pred_label"] = y_pred

    # 標記混淆矩陣四象限
    conditions = [
        (y_test == 1) & (y_pred == 1),
        (y_test == 0) & (y_pred == 1),
        (y_test == 1) & (y_pred == 0),
        (y_test == 0) & (y_pred == 0),
    ]
    choices = [
        "TP (Correct High)",
        "FP (False Alarm)",
        "FN (Missed High)",
        "TN (Correct Low)",
    ]
    eval_df["Quadrant"] = np.select(conditions, choices, default="Unknown")

    # 3. 依訓練集四分位數建立定價區間切片 (嚴格禁止使用測試集分位數)
    q25 = float(train_df["price"].quantile(0.25))
    q50 = float(train_df["price"].quantile(0.50))
    q75 = float(train_df["price"].quantile(0.75))
    price_bins = [-np.inf, q25, q50, q75, np.inf]
    price_labels = [
        f"Budget (<=${q25:.0f})",
        f"Mid-Low (${q25:.0f}-${q50:.0f})",
        f"Mid-High (${q50:.0f}-${q75:.0f})",
        f"Premium (>${q75:.0f})",
    ]
    eval_df["price_tier"] = pd.cut(eval_df["price"], bins=price_bins, labels=price_labels).astype(str)

    # 4. 執行四大次群體切片與演算法公平性量化
    borough_order = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"]
    borough_df, borough_fair = evaluate_subgroup_table(
        eval_df, "neighbourhood_group", y_test, y_prob, locked_tau, order=borough_order
    )
    price_df, price_fair = evaluate_subgroup_table(
        eval_df, "price_tier", y_test, y_prob, locked_tau, order=price_labels
    )
    room_df, room_fair = evaluate_subgroup_table(
        eval_df, "room_type", y_test, y_prob, locked_tau
    )
    lic_df, lic_fair = evaluate_subgroup_table(
        eval_df, "license", y_test, y_prob, locked_tau, order=["Exempt", "No License", "Registered"]
    )

    # 5. 誤差四象限輪廓與 Top-10 高信心誤判案例拆解
    quad_df = build_error_quadrant_profile(eval_df)
    top_fp_df = extract_high_confidence_cases(eval_df, "FP (False Alarm)", ascending=False, top_k=10)
    top_fn_df = extract_high_confidence_cases(eval_df, "FN (Missed High)", ascending=True, top_k=10)

    # 計算關鍵誤差歸因統計量
    fn_sub = eval_df[eval_df["Quadrant"] == "FN (Missed High)"]
    fp_sub = eval_df[eval_df["Quadrant"] == "FP (False Alarm)"]
    fn_near_45_pct = float(((fn_sub["orig_rating"] >= 4.4) & (fn_sub["orig_rating"] < 4.5)).mean() * 100.0)
    fp_near_45_pct = float(((fp_sub["orig_rating"] >= 4.5) & (fp_sub["orig_rating"] < 4.6)).mean() * 100.0)
    fn_low_rev_pct = float((fn_sub["orig_reviews"] <= 5).mean() * 100.0)
    fp_comm_or_exempt_pct = float(
        ((fp_sub["calculated_host_listings_count"] >= 10) | (fp_sub["license"] == "Exempt")).mean() * 100.0
    )

    # 6. 冷啟動選擇偏誤 (Selection Bias) 審計
    cold_path = processed_dir / "cold_start_pool.parquet"
    cold_df = (
        pd.read_parquet(cold_path)
        if cold_path.exists()
        else pd.read_csv(processed_dir / "cold_start_pool.csv", encoding="utf-8")
    )
    cold_bias_df = audit_cold_start_selection_bias(train_df, cold_df, best_model, locked_tau)

    # 7. 繪製 2 張發表級誤差與公平性視覺化圖表
    fig1_path = figures_dir / "05_02_fig1_subgroup_fairness_audit.png"
    fig2_path = figures_dir / "05_02_fig2_error_decomposition_audit.png"
    plot_fig1_subgroup_fairness(borough_df, price_df, fig1_path)
    plot_fig2_error_decomposition(eval_df, quad_df, fig2_path)

    # 8. 輸出結構化 JSON 與完整自動報告
    metrics_payload = {
        "stage": "05-02",
        "locked_threshold": locked_tau,
        "train_price_quartiles": {"q25": q25, "q50": q50, "q75": q75},
        "fairness_borough": borough_fair,
        "fairness_price_tier": price_fair,
        "borough_slices": borough_df.to_dict(orient="records"),
        "price_tier_slices": price_df.to_dict(orient="records"),
        "room_type_slices": room_df.to_dict(orient="records"),
        "license_slices": lic_df.to_dict(orient="records"),
        "error_quadrant_profile": quad_df.to_dict(orient="records"),
        "root_cause_highlights": {
            "fn_near_4.4_to_4.5_pct": round(fn_near_45_pct, 2),
            "fp_near_4.5_to_4.6_pct": round(fp_near_45_pct, 2),
            "fn_low_review_le5_pct": round(fn_low_rev_pct, 2),
            "fp_commercial_or_exempt_pct": round(fp_comm_or_exempt_pct, 2),
        },
        "cold_start_selection_bias": cold_bias_df.to_dict(orient="records"),
    }
    json_path = outputs_dir / "05_02_error_subgroup_metrics.json"
    json_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fair_summary_df = pd.DataFrame(
        [
            {
                "Sensitive_Dimension": "Borough (neighbourhood_group)",
                "Evaluated_Groups": ", ".join(borough_fair["evaluated_groups"]),
                "Dem_Parity_Diff_%": borough_fair["demographic_parity_diff_pct"],
                "Equal_Opp_TPR_Diff_%": borough_fair["equal_opportunity_diff_tpr_pct"],
                "FPR_Diff_%": borough_fair["fpr_diff_pct"],
                "Equalized_Odds_Diff_%": borough_fair["equalized_odds_diff_pct"],
            },
            {
                "Sensitive_Dimension": "Price Tier (Train Quartiles)",
                "Evaluated_Groups": ", ".join(price_fair["evaluated_groups"]),
                "Dem_Parity_Diff_%": price_fair["demographic_parity_diff_pct"],
                "Equal_Opp_TPR_Diff_%": price_fair["equal_opportunity_diff_tpr_pct"],
                "FPR_Diff_%": price_fair["fpr_diff_pct"],
                "Equalized_Odds_Diff_%": price_fair["equalized_odds_diff_pct"],
            },
        ]
    )

    report_path = outputs_dir / "05_02_error_subgroup_report.md"
    md_lines = [
        "# 階段 5 (05-02) 誤差分析與次群體表現檢視自動報告",
        "",
        "> 本報告由 `src/error_and_subgroup_analysis.py` 於獨立測試集 (`n = 3,402`) 固定門檻 `tau = 0.165` 之唯讀推論結果上自動產出，嚴守零反向調校原則。",
        "",
        "## 1. 敏感屬性演算法公平性量化摘要 (僅統計 N >= 30 且 Pos_N >= 5 之穩定群組)",
        "",
        dataframe_to_markdown(fair_summary_df),
        "",
        f"- 行政區排除之極小樣本群組：`{borough_fair['excluded_small_groups_N_lt_30']}`",
        "",
        "## 2. 次群體切片明細表",
        "",
        "### 2.1 行政區切片 (`neighbourhood_group`)",
        "",
        dataframe_to_markdown(borough_df),
        "",
        "### 2.2 定價區間切片 (`Price Tier`，嚴格採用訓練集四分位數切點)",
        "",
        dataframe_to_markdown(price_df),
        "",
        "### 2.3 房型切片 (`room_type`)",
        "",
        dataframe_to_markdown(room_df),
        "",
        "### 2.4 執照狀態切片 (`license`)",
        "",
        dataframe_to_markdown(lic_df),
        "",
        "## 3. 混淆矩陣四象限特徵輪廓與結構性錯誤歸因",
        "",
        dataframe_to_markdown(quad_df),
        "",
        f"- 漏報樣本 (`FN`, `n={len(fn_sub)}`) 中落於門檻邊界 `[4.4, 4.5)` 佔比：**`{fn_near_45_pct:.2f}%`**；低評論數 (`<= 5` 則) 佔比：**`{fn_low_rev_pct:.2f}%`**",
        f"- 誤報樣本 (`FP`, `n={len(fp_sub)}`) 中落於門檻邊界 `[4.5, 4.6)` 佔比：**`{fp_near_45_pct:.2f}%`**；具商業代管 (`>=10` 間) 或執照豁免 (`Exempt`) 屬性佔比：**`{fp_comm_or_exempt_pct:.2f}%`**",
        "",
        "### 3.1 高信心偽陽性個案抽檢 (Top-10 Highest-Risk FP，去識別化)",
        "",
        dataframe_to_markdown(top_fp_df),
        "",
        "### 3.2 高信心偽陰性個案抽檢 (Top-10 Lowest-Risk FN，去識別化)",
        "",
        dataframe_to_markdown(top_fn_df),
        "",
        "## 4. 冷啟動選擇偏誤審計 (建模訓練母體 vs. 無評分冷啟動池)",
        "",
        dataframe_to_markdown(cold_bias_df),
        "",
        "## 5. 產出視覺化圖表",
        "",
        f"- `{figures_rel}/05_02_fig1_subgroup_fairness_audit.png` — 行政區與定價區間之公平性切片對照圖",
        f"- `{figures_rel}/05_02_fig2_error_decomposition_audit.png` — 誤差四象限特徵輪廓與門檻邊界雜訊歸因圖",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 9. 終端機精簡不折行摘要 (寬度 <= 78 字元)
    print("=" * 76)
    print(f"階段 5 (05-02) 誤差分析與次群體公平性審計摘要 (耗時 {time.perf_counter() - t0:.1f}s)")
    print("=" * 76)
    print("[敏感屬性 1：行政區 (neighbourhood_group) 切片表現]")
    t_cols = ["Subgroup", "N", "Pos_Rate_%", "PR_AUC", "Alert_Rate_%", "TPR_Recall_%", "FPR_%"]
    print(borough_df[t_cols].to_string(index=False))
    print(
        f"-> 公平性差距 (排除極小群組 {borough_fair['excluded_small_groups_N_lt_30']}): "
        f"DPD={borough_fair['demographic_parity_diff_pct']}% | "
        f"EOD(TPR)={borough_fair['equal_opportunity_diff_tpr_pct']}% | "
        f"EqOdds={borough_fair['equalized_odds_diff_pct']}%"
    )
    print("-" * 76)
    print("[敏感屬性 2：定價區間 (Price Tier, 訓練集四分位數) 切片表現]")
    print(price_df[t_cols].to_string(index=False))
    print(
        f"-> 公平性差距: DPD={price_fair['demographic_parity_diff_pct']}% | "
        f"EOD(TPR)={price_fair['equal_opportunity_diff_tpr_pct']}% | "
        f"EqOdds={price_fair['equalized_odds_diff_pct']}%"
    )
    print("-" * 76)
    print("[誤差四象限歸因摘要 (FN 邊界雜訊 vs. FP 結構過度預警)]")
    print(
        f"FN (n={len(fn_sub)}) : 落於 [4.4,4.5) 邊界={fn_near_45_pct:.1f}% | "
        f"低評論(<=5則)={fn_low_rev_pct:.1f}%"
    )
    print(
        f"FP (n={len(fp_sub)}) : 落於 [4.5,4.6) 邊界={fp_near_45_pct:.1f}% | "
        f"商業代管/豁免執照={fp_comm_or_exempt_pct:.1f}%"
    )
    print("-" * 76)
    print(f"完整報告已輸出 : {outputs_rel}/05_02_error_subgroup_report.md")
    print(f"2 張圖表已輸出 : {figures_rel}/05_02_fig1..fig2.png")
    print("05-02 誤差分析與次群體審計完成 (全程唯讀、零反向調校)。")


if __name__ == "__main__":
    try:
        run_error_and_subgroup_analysis()
    except Exception as exc:
        print(f"[ERROR] 05-02 誤差分析與次群體審計失敗：{exc}")
        raise