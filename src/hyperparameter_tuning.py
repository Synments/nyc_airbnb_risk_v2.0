"""階段 4 (04-03) 配適診斷與超參數調校模組 (Fitting Diagnosis & Hyperparameter Tuning)。

功能說明：
1. 嚴格遵守防外洩邊界：
   - 複用 src.baselines.load_train_val_for_modeling() 與 get_cv_splits()，
     與 04-01、04-02 完全對齊同一 5 折 StratifiedGroupKFold (seed=42)。
   - 所有前處理擬合、超參數搜尋與學習曲線抽樣皆嚴格封閉於訓練折內部，
     全程零觸碰獨立封存測試集 (data/processed/test_sealed/)。
2. 調校前配適診斷 (Fitting Diagnosis)：
   - 計算 04-02 收斂之 4 個核心候選模型 (XGBoost, LightGBM, HistGradientBoosting,
     LogisticRegression) 在預設參數下之 Train PR-AUC、Val PR-AUC 與 Overfit Gap。
3. 跨家族正則化與系統性超參數調校：
   - LogisticRegression (2 維參數)：採 Grid Search 調整 alpha 與 l1_ratio (Ridge/ElasticNet/Lasso)。
   - Boosting 三強 (多維參數)：採 Random Search (ParameterSampler, n_iter=24) 強化樹深、
     葉節點最小權重／樣本數、行列抽樣、L1/L2 正則化與低學習率控制。
   - 兼顧本機 4 核 / 8 GB RAM 運算資源：於每折僅對訓練折獨立 .fit() 一次前處理矩陣，
     驗證折單向 .transform()，再於該折矩陣上高速搜尋，確保 100% 數學等價且零折間外洩；
     選出最佳超參數後再重跑完整端到端 Pipeline 進行 5 折複驗與產物體積量測。
4. 學習曲線診斷 (Learning Curves)：
   - 針對調校後最佳 Boosting 模型與線性錨點，於各訓練折內分層抽樣 20%~100% 訓練量，
     繪製 Train vs. Val PR-AUC 學習曲線以判讀偏差—變異數瓶頸。
5. 雙軌輸出：
   - 終端機精簡不折行摘要 (寬度 <= 78 字元)。
   - 完整報告 outputs/04_03_tuning_report.md、最佳參數 JSON 與 2 張診斷圖表。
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import ParameterGrid, ParameterSampler, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.baselines import (
    dataframe_to_markdown,
    get_cv_splits,
    load_train_val_for_modeling,
    summarize_fold_scores,
)
from src.features import build_full_preprocessing_pipeline
from src.model_comparison import measure_serialized_kb
from src.utils import resolve_path, set_global_seed

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def precompute_fold_matrices(
    X_raw: pd.DataFrame,
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    prep_type: str,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """於每一折僅對訓練折 .fit() 前處理管線並單向 .transform() 驗證折 (零折間外洩)。"""
    fold_mats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in cv_splits:
        X_tr_raw, X_va_raw = X_raw.iloc[tr_idx], X_raw.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        prep = build_full_preprocessing_pipeline(prep_type, random_state=seed)
        X_tr_mat = np.asarray(prep.fit_transform(X_tr_raw, y_tr), dtype=np.float32)
        X_va_mat = np.asarray(prep.transform(X_va_raw), dtype=np.float32)
        fold_mats.append((X_tr_mat, y_tr, X_va_mat, y_va))
    return fold_mats


def eval_params_on_folds(
    estimator_cls: Any,
    params: dict[str, Any],
    fold_mats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """於預先轉換之零外洩 5 折矩陣上評估單組超參數之 Train/Val 表現。"""
    tr_prs: list[float] = []
    va_prs: list[float] = []
    va_rocs: list[float] = []
    va_briers: list[float] = []

    for X_tr, y_tr, X_va, y_va in fold_mats:
        clf = estimator_cls(**params)
        clf.fit(X_tr, y_tr)

        tr_prob = clf.predict_proba(X_tr)[:, 1]
        va_prob = clf.predict_proba(X_va)[:, 1]

        tr_prs.append(float(average_precision_score(y_tr, tr_prob)))
        va_prs.append(float(average_precision_score(y_va, va_prob)))
        va_rocs.append(float(roc_auc_score(y_va, va_prob)))
        va_briers.append(float(brier_score_loss(y_va, va_prob)))

    va_m, va_s, va_lo, va_hi = summarize_fold_scores(va_prs)
    tr_m, _, _, _ = summarize_fold_scores(tr_prs)
    br_m, _, _, _ = summarize_fold_scores(va_briers)
    roc_m, _, _, _ = summarize_fold_scores(va_rocs)

    return {
        "Train_PR_AUC": round(tr_m, 4),
        "Val_PR_AUC": round(va_m, 4),
        "Val_PR_SD": round(va_s, 4),
        "Val_PR_CI95": f"[{va_lo:.4f}, {va_hi:.4f}]",
        "Overfit_Gap": round(tr_m - va_m, 4),
        "Val_Brier": round(br_m, 4),
        "Val_ROC_AUC": round(roc_m, 4),
        "Fold_Val_PRs": [round(v, 5) for v in va_prs],
    }


def diagnose_fitting_status(train_pr: float, val_pr: float) -> str:
    """依 Train vs. Val PR-AUC 落差給出配適狀態診斷標籤。"""
    gap = train_pr - val_pr
    if gap >= 0.25:
        return "Severe Overfitting"
    if gap >= 0.10:
        return "Moderate Overfitting"
    if gap >= 0.04:
        return "Mild Overfitting"
    return "Well-Regularized"


def verify_end_to_end_pipeline(
    model_name: str,
    prep_type: str,
    estimator_cls: Any,
    best_params: dict[str, Any],
    X_raw: pd.DataFrame,
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> dict[str, Any]:
    """將最佳超參數封裝回完整端到端 Pipeline 進行 5 折正式複驗與成本量測。"""
    tr_prs: list[float] = []
    va_prs: list[float] = []
    va_rocs: list[float] = []
    va_briers: list[float] = []
    fit_secs: list[float] = []
    artifact_kb = 0.0

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
        X_tr, X_va = X_raw.iloc[tr_idx], X_raw.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        pipe = Pipeline(
            steps=[
                ("prep", build_full_preprocessing_pipeline(prep_type, random_state=seed)),
                ("clf", estimator_cls(**best_params)),
            ]
        )

        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_secs.append(time.perf_counter() - t0)

        tr_prob = pipe.predict_proba(X_tr)[:, 1]
        va_prob = pipe.predict_proba(X_va)[:, 1]

        tr_prs.append(float(average_precision_score(y_tr, tr_prob)))
        va_prs.append(float(average_precision_score(y_va, va_prob)))
        va_rocs.append(float(roc_auc_score(y_va, va_prob)))
        va_briers.append(float(brier_score_loss(y_va, va_prob)))

        if fold_idx == 0:
            artifact_kb = measure_serialized_kb(pipe)

    va_m, va_s, va_lo, va_hi = summarize_fold_scores(va_prs)
    tr_m, _, _, _ = summarize_fold_scores(tr_prs)
    br_m, br_s, _, _ = summarize_fold_scores(va_briers)
    roc_m, roc_s, _, _ = summarize_fold_scores(va_rocs)

    return {
        "Model": model_name,
        "Prep_Type": prep_type,
        "Train_PR_AUC": round(tr_m, 4),
        "Val_PR_AUC": round(va_m, 4),
        "Val_PR_SD": round(va_s, 4),
        "Val_PR_CI95": f"[{va_lo:.4f}, {va_hi:.4f}]",
        "Overfit_Gap": round(tr_m - va_m, 4),
        "Status": diagnose_fitting_status(tr_m, va_m),
        "Val_Brier": round(br_m, 4),
        "Val_Brier_SD": round(br_s, 4),
        "Val_ROC_AUC": round(roc_m, 4),
        "Val_ROC_SD": round(roc_s, 4),
        "Fit_Sec_Mean": round(float(np.mean(fit_secs)), 2),
        "Artifact_KB": round(artifact_kb, 1),
        "Fold_Val_PRs": [round(v, 5) for v in va_prs],
    }


def compute_learning_curve_on_folds(
    estimator_cls: Any,
    params: dict[str, Any],
    fold_mats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    fractions: list[float],
    seed: int,
) -> pd.DataFrame:
    """於 5 折預轉換訓練折內執行分層子抽樣，計算學習曲線 (Train vs. Val PR-AUC)。"""
    rows: list[dict[str, float]] = []
    for frac in fractions:
        tr_scores: list[float] = []
        va_scores: list[float] = []
        sample_sizes: list[int] = []

        for fold_idx, (X_tr, y_tr, X_va, y_va) in enumerate(fold_mats):
            if frac < 0.999:
                sss = StratifiedShuffleSplit(
                    n_splits=1,
                    train_size=frac,
                    random_state=seed + fold_idx * 13,
                )
                sub_idx, _ = next(sss.split(X_tr, y_tr))
                X_sub, y_sub = X_tr[sub_idx], y_tr[sub_idx]
            else:
                X_sub, y_sub = X_tr, y_tr

            clf = estimator_cls(**params)
            clf.fit(X_sub, y_sub)
            tr_prob = clf.predict_proba(X_sub)[:, 1]
            va_prob = clf.predict_proba(X_va)[:, 1]

            tr_scores.append(float(average_precision_score(y_sub, tr_prob)))
            va_scores.append(float(average_precision_score(y_va, va_prob)))
            sample_sizes.append(len(y_sub))

        rows.append(
            {
                "Fraction": frac,
                "Train_Samples": float(np.mean(sample_sizes)),
                "Train_PR_Mean": float(np.mean(tr_scores)),
                "Train_PR_SD": float(np.std(tr_scores, ddof=1)),
                "Val_PR_Mean": float(np.mean(va_scores)),
                "Val_PR_SD": float(np.std(va_scores, ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def plot_fig1_fitting_diagnosis(
    comp_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """圖 1：調校前後配適診斷對照 (左：驗證集 PR-AUC 提升；右：過擬合落差 Gap 收斂)。"""
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4))

    models = comp_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.36

    # 左圖：Val PR-AUC (Default vs. Tuned)
    b1 = axes[0].bar(
        x - width / 2,
        comp_df["Default_Val_PR"],
        width,
        color="#8D99AE",
        label="Default (04-02)",
    )
    b2 = axes[0].bar(
        x + width / 2,
        comp_df["Tuned_Val_PR"],
        width,
        color="#2A9D8F",
        label="Tuned & Regularized (04-03)",
    )
    for bars in (b1, b2):
        for bar in bars:
            h = float(bar.get_height())
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.004,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )
    axes[0].axhline(0.2707, color="#1D3557", linestyle="--", linewidth=1.3, label="04-01 Floor (0.2707)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=12, ha="right", fontsize=8.8)
    axes[0].set_ylim(0.20, float(comp_df["Tuned_Val_PR"].max()) * 1.18)
    axes[0].set_ylabel("5-Fold CV Validation PR-AUC (Higher is Better)")
    axes[0].set_title("Validation PR-AUC Gain After Regularization", fontsize=10.5)
    axes[0].legend(loc="lower right", fontsize=8.2)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # 右圖：Overfitting Gap (Train PR-AUC - Val PR-AUC，越低代表泛化越穩健)
    b3 = axes[1].bar(
        x - width / 2,
        comp_df["Default_Gap"],
        width,
        color="#E76F51",
        label="Default Gap (Train - Val)",
    )
    b4 = axes[1].bar(
        x + width / 2,
        comp_df["Tuned_Gap"],
        width,
        color="#457B9D",
        label="Tuned Gap (Train - Val)",
    )
    for bars in (b3, b4):
        for bar in bars:
            h = float(bar.get_height())
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=12, ha="right", fontsize=8.8)
    axes[1].set_ylim(0.0, float(comp_df["Default_Gap"].max()) * 1.22)
    axes[1].set_ylabel("Overfitting Gap = Train PR-AUC - Val PR-AUC")
    axes[1].set_title("Overfitting Gap Reduction (Regularization Impact)", fontsize=10.5)
    axes[1].legend(loc="upper right", fontsize=8.2)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Fig 1 (04-03). Fitting Diagnosis & Hyperparameter Tuning Impact (5-Fold Group CV)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig2_learning_curves(
    lc_boost_df: pd.DataFrame,
    boost_name: str,
    lc_lr_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """圖 2：調校後最佳 Boosting 模型 (左) 與線性錨點 (右) 之學習曲線診斷圖。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), sharey=True)

    for ax, df_lc, title in [
        (axes[0], lc_boost_df, f"Best Tuned Boosting: {boost_name}"),
        (axes[1], lc_lr_df, "Tuned Linear Anchor: LogisticRegression"),
    ]:
        x_n = df_lc["Train_Samples"].to_numpy()
        tr_m = df_lc["Train_PR_Mean"].to_numpy()
        tr_s = df_lc["Train_PR_SD"].to_numpy()
        va_m = df_lc["Val_PR_Mean"].to_numpy()
        va_s = df_lc["Val_PR_SD"].to_numpy()

        ax.plot(x_n, tr_m, "o-", color="#E76F51", linewidth=1.8, label="Train Fold PR-AUC")
        ax.fill_between(x_n, tr_m - tr_s, tr_m + tr_s, color="#E76F51", alpha=0.14)

        ax.plot(x_n, va_m, "s-", color="#2A9D8F", linewidth=2.0, label="Validation Fold PR-AUC")
        ax.fill_between(x_n, va_m - va_s, va_m + va_s, color="#2A9D8F", alpha=0.18)

        for xi, vm in zip(x_n, va_m):
            ax.annotate(
                f"{vm:.4f}",
                (xi, vm),
                textcoords="offset points",
                xytext=(0, -14),
                ha="center",
                fontsize=7.8,
                color="#1D3557",
            )

        ax.set_xlabel("Training Fold Sample Size (20% to 100%)")
        ax.set_title(title, fontsize=10.5)
        ax.legend(loc="upper right", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("5-Fold StratifiedGroupKFold PR-AUC")
    axes[0].set_ylim(0.18, 0.58)
    fig.suptitle(
        "Fig 2 (04-03). Learning Curves of Tuned Models (Bias-Variance Diagnosis)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_fitting_diagnosis_and_tuning() -> None:
    """執行 04-03 配適診斷、跨家族正則化超參數調校與學習曲線繪製。"""
    X_raw, y, groups, cfg = load_train_val_for_modeling()
    seed = set_global_seed(int(cfg["reproducibility"]["random_seed"]))
    cv_folds = int(cfg["split"].get("cv_folds", 5))
    n_jobs = int(cfg.get("compute", {}).get("n_jobs", 2))

    paths_cfg = cfg["paths"]
    outputs_rel = paths_cfg.get("outputs") or paths_cfg.get("outputs_dir") or "outputs"
    figures_rel = paths_cfg.get("figures") or paths_cfg.get("figures_dir") or "outputs/figures"
    outputs_dir = resolve_path(outputs_rel)
    figures_dir = resolve_path(figures_rel)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    cv_splits = get_cv_splits(X_raw, y, groups, n_splits=cv_folds, random_state=seed)

    # 1. 僅於各訓練折獨立擬合前處理管線並快取轉換後矩陣 (100% 零外洩、大幅加速搜尋)
    print("[進度 1/5] 正在於 5 折內獨立擬合前處理管線並快取矩陣...", flush=True)
    tree_folds = precompute_fold_matrices(X_raw, y, cv_splits, prep_type="tree", seed=seed)
    linear_folds = precompute_fold_matrices(X_raw, y, cv_splits, prep_type="linear", seed=seed)

    # ------------------------------------------------------------------
    # 2. 調校前配適診斷 (04-02 預設超參數之 Train vs. Val PR-AUC 落差)
    # ------------------------------------------------------------------
    default_specs: list[tuple[str, str, Any, dict[str, Any], list[Any]]] = [
        (
            "XGBoost",
            "tree",
            XGBClassifier,
            {
                "n_estimators": 200,
                "learning_rate": 0.05,
                "n_jobs": n_jobs,
                "random_state": seed,
                "eval_metric": "logloss",
                "verbosity": 0,
            },
            tree_folds,
        ),
        (
            "LightGBM",
            "tree",
            LGBMClassifier,
            {
                "n_estimators": 200,
                "learning_rate": 0.05,
                "n_jobs": n_jobs,
                "random_state": seed,
                "verbose": -1,
            },
            tree_folds,
        ),
        (
            "HistGradientBoosting",
            "tree",
            HistGradientBoostingClassifier,
            {
                "max_iter": 200,
                "learning_rate": 0.05,
                "random_state": seed,
            },
            tree_folds,
        ),
        (
            "LogisticRegression",
            "linear",
            LogisticRegression,
            {
                "max_iter": 1000,
                "random_state": seed,
            },
            linear_folds,
        ),
    ]

    default_diag: dict[str, dict[str, Any]] = {}
    print("[進度 2/5] 正在執行 4 個預設模型之配適診斷 (Train vs. Val)...", flush=True)
    for m_name, _, cls, d_params, f_mats in default_specs:
        res = eval_params_on_folds(cls, d_params, f_mats)
        res["Status"] = diagnose_fitting_status(res["Train_PR_AUC"], res["Val_PR_AUC"])
        default_diag[m_name] = res

    # ------------------------------------------------------------------
    # 3. 系統性超參數搜尋 (Grid Search for LR; Random Search n_iter=15 for Boosting)
    # ------------------------------------------------------------------
    n_random_trials = 15
    search_spaces: dict[str, dict[str, Any]] = {
        "XGBoost": {
            "cls": XGBClassifier,
            "prep_type": "tree",
            "folds": tree_folds,
            "method": f"Random Search ({n_random_trials} trials)",
            "fixed": {
                "n_jobs": n_jobs,
                "random_state": seed,
                "eval_metric": "logloss",
                "verbosity": 0,
                "tree_method": "hist",
            },
            "candidates": list(
                ParameterSampler(
                    {
                        "n_estimators": [150, 250, 350],
                        "learning_rate": [0.015, 0.025, 0.035, 0.05],
                        "max_depth": [2, 3, 4, 5],
                        "min_child_weight": [10, 25, 50, 80, 120],
                        "subsample": [0.65, 0.75, 0.85, 1.0],
                        "colsample_bytree": [0.55, 0.70, 0.85, 1.0],
                        "reg_alpha": [0.0, 0.5, 2.0, 5.0, 10.0],
                        "reg_lambda": [1.0, 5.0, 15.0, 30.0],
                    },
                    n_iter=n_random_trials,
                    random_state=seed,
                )
            ),
        },
        "LightGBM": {
            "cls": LGBMClassifier,
            "prep_type": "tree",
            "folds": tree_folds,
            "method": f"Random Search ({n_random_trials} trials)",
            "fixed": {
                "n_jobs": n_jobs,
                "random_state": seed,
                "verbose": -1,
            },
            "candidates": list(
                ParameterSampler(
                    {
                        "n_estimators": [150, 250, 350],
                        "learning_rate": [0.015, 0.025, 0.035, 0.05],
                        "max_depth": [3, 4, 5, 6],
                        "num_leaves": [7, 11, 15, 23, 31],
                        "min_child_samples": [30, 50, 80, 120, 180],
                        "subsample": [0.70, 0.80, 0.90, 1.0],
                        "subsample_freq": [1],
                        "colsample_bytree": [0.55, 0.70, 0.85, 1.0],
                        "reg_alpha": [0.0, 0.5, 2.0, 5.0, 10.0],
                        "reg_lambda": [1.0, 5.0, 15.0, 30.0],
                    },
                    n_iter=n_random_trials,
                    random_state=seed + 1,
                )
            ),
        },
        "HistGradientBoosting": {
            "cls": HistGradientBoostingClassifier,
            "prep_type": "tree",
            "folds": tree_folds,
            "method": f"Random Search ({n_random_trials} trials)",
            "fixed": {
                "random_state": seed,
                "early_stopping": True,
                "validation_fraction": 0.15,
                "n_iter_no_change": 15,
            },
            "candidates": list(
                ParameterSampler(
                    {
                        "max_iter": [150, 250, 350],
                        "learning_rate": [0.015, 0.025, 0.04, 0.06],
                        "max_depth": [3, 4, 5, 6, None],
                        "max_leaf_nodes": [7, 15, 23, 31],
                        "min_samples_leaf": [30, 50, 80, 120, 180],
                        "l2_regularization": [0.1, 1.0, 5.0, 15.0, 30.0],
                        "max_features": [0.6, 0.75, 0.9, 1.0],
                    },
                    n_iter=n_random_trials,
                    random_state=seed + 2,
                )
            ),
        },
        "LogisticRegression": {
            "cls": LogisticRegression,
            "prep_type": "linear",
            "folds": linear_folds,
            "method": "Grid Search (12 combos)",
            "fixed": {
                "solver": "saga",
                "tol": 1e-3,
                "max_iter": 500,
                "random_state": seed,
            },
            "candidates": list(
                ParameterGrid(
                    {
                        "alpha": [1.0, 5.0, 20.0, 80.0],
                        "l1_ratio": [0.0, 0.5, 1.0],
                    }
                )
            ),
        },
    }

    best_params_map: dict[str, dict[str, Any]] = {}
    tuned_verified_list: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []

    print("[進度 3/5] 正在執行跨家族正則化超參數搜尋與端到端複驗...", flush=True)
    for m_name, spec in search_spaces.items():
        t_m0 = time.perf_counter()
        best_score = -1.0
        best_sd = 999.0
        best_trial_params: dict[str, Any] = {}
        total_cands = len(spec["candidates"])

        for idx_c, cand in enumerate(spec["candidates"], start=1):
            full_params = {**spec["fixed"], **cand}
            trial_res = eval_params_on_folds(spec["cls"], full_params, spec["folds"])
            # 依主指標 Val_PR_AUC 排序；分數相同時優先選跨折標準差較小者
            if (trial_res["Val_PR_AUC"] > best_score) or (
                trial_res["Val_PR_AUC"] == best_score and trial_res["Val_PR_SD"] < best_sd
            ):
                best_score = trial_res["Val_PR_AUC"]
                best_sd = trial_res["Val_PR_SD"]
                best_trial_params = full_params
            if idx_c % 5 == 0 or idx_c == total_cands:
                print(
                    f"  - {m_name}: {idx_c}/{total_cands} 組完成 "
                    f"(目前最佳 Val PR-AUC={best_score:.4f})",
                    flush=True,
                )

        best_params_map[m_name] = best_trial_params

        # 4. 以完整端到端 Pipeline 進行 5 折正式複驗 (確保零外洩與產物體積準確)
        verified = verify_end_to_end_pipeline(
            model_name=m_name,
            prep_type=spec["prep_type"],
            estimator_cls=spec["cls"],
            best_params=best_trial_params,
            X_raw=X_raw,
            y=y,
            cv_splits=cv_splits,
            seed=seed,
        )
        print(
            f"  [完成] {m_name} 端到端複驗 PR-AUC={verified['Val_PR_AUC']:.4f} "
            f"(耗時 {time.perf_counter() - t_m0:.1f}s)",
            flush=True,
        )
        verified["Search_Method"] = spec["method"]
        verified["Best_Params"] = best_trial_params
        tuned_verified_list.append(verified)

        d_res = default_diag[m_name]
        comparison_rows.append(
            {
                "Model": m_name,
                "Default_Train_PR": d_res["Train_PR_AUC"],
                "Default_Val_PR": d_res["Val_PR_AUC"],
                "Default_Gap": d_res["Overfit_Gap"],
                "Tuned_Train_PR": verified["Train_PR_AUC"],
                "Tuned_Val_PR": verified["Val_PR_AUC"],
                "Tuned_Val_SD": verified["Val_PR_SD"],
                "Tuned_Gap": verified["Overfit_Gap"],
                "Delta_Val_PR": round(verified["Val_PR_AUC"] - d_res["Val_PR_AUC"], 4),
                "Tuned_Brier": verified["Val_Brier"],
                "Tuned_ROC_AUC": verified["Val_ROC_AUC"],
                "Artifact_KB": verified["Artifact_KB"],
            }
        )

    # 依調校後驗證集 PR-AUC 排序
    tuned_verified_list.sort(key=lambda r: (-r["Val_PR_AUC"], r["Val_PR_SD"]))
    comp_df = (
        pd.DataFrame(comparison_rows)
        .sort_values(["Tuned_Val_PR", "Tuned_Val_SD"], ascending=[False, True])
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------------
    # 5. 繪製最佳 Boosting 模型與線性錨點之學習曲線 (20% ~ 100%)
    # ------------------------------------------------------------------
    print("[進度 4/5] 正在計算最佳 Boosting 與線性錨點之學習曲線...", flush=True)
    best_boost_entry = next(r for r in tuned_verified_list if r["Model"] != "LogisticRegression")
    best_boost_name = best_boost_entry["Model"]
    fractions = [0.20, 0.40, 0.60, 0.80, 1.00]

    lc_boost_df = compute_learning_curve_on_folds(
        estimator_cls=search_spaces[best_boost_name]["cls"],
        params=best_params_map[best_boost_name],
        fold_mats=tree_folds,
        fractions=fractions,
        seed=seed,
    )
    lc_lr_df = compute_learning_curve_on_folds(
        estimator_cls=LogisticRegression,
        params=best_params_map["LogisticRegression"],
        fold_mats=linear_folds,
        fractions=fractions,
        seed=seed,
    )

    fig1_path = figures_dir / "04_03_fig1_fitting_diagnosis_before_after.png"
    fig2_path = figures_dir / "04_03_fig2_learning_curves.png"
    print("[進度 5/5] 正在輸出診斷圖表與完整報告...", flush=True)
    plot_fig1_fitting_diagnosis(comp_df, fig1_path)
    plot_fig2_learning_curves(lc_boost_df, best_boost_name, lc_lr_df, fig2_path)

    # ------------------------------------------------------------------
    # 6. 儲存最佳參數與調校後指標 JSON (供 04-04 校準與門檻最佳化使用)
    # ------------------------------------------------------------------
    metrics_json_path = outputs_dir / "04_03_tuned_metrics.json"
    metrics_json_path.write_text(
        json.dumps(tuned_verified_list, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 7. 自動輸出完整 Markdown 報告至 outputs/04_03_tuning_report.md
    report_path = outputs_dir / "04_03_tuning_report.md"
    param_lines: list[str] = []
    for item in tuned_verified_list:
        p_json = json.dumps(item["Best_Params"], ensure_ascii=False)
        param_lines.append(f"- **{item['Model']}** ({item['Search_Method']}): `{p_json}`")

    md_lines = [
        "# 階段 4 (04-03) 配適診斷與超參數調校自動報告",
        "",
        "> 本報告由 `src/hyperparameter_tuning.py` 於與 `04-01`/`04-02` 完全相同之 5 折 `StratifiedGroupKFold` (`n = 13,604`, `seed = 42`) 上自動產出；所有前處理與超參數搜尋皆嚴格限定於訓練折內執行，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。",
        "",
        "## 1. 調校前後配適診斷與效能增益總表 (Train vs. Val PR-AUC)",
        "",
        dataframe_to_markdown(comp_df),
        "",
        "## 2. 最佳超參數與正則化配置清冊",
        "",
        *param_lines,
        "",
        f"## 3. 學習曲線數據 ({best_boost_name}，訓練樣本量 20% ~ 100%)",
        "",
        dataframe_to_markdown(lc_boost_df.round(4)),
        "",
        "## 4. 產出檔案與視覺化圖表",
        "",
        f"- `{outputs_rel}/04_03_tuned_metrics.json` — 調校後最佳超參數與跨折指標 JSON",
        f"- `{figures_rel}/04_03_fig1_fitting_diagnosis_before_after.png` — 調校前後驗證 PR-AUC 與過擬合落差對照圖",
        f"- `{figures_rel}/04_03_fig2_learning_curves.png` — 最佳 Boosting 與線性錨點學習曲線診斷圖",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 8. 終端機精簡不折行摘要 (寬度 <= 78 字元)
    print("=" * 76)
    print("階段 4 (04-03) 配適診斷與超參數調校精簡摘要")
    print("=" * 76)
    print("驗證框架 / 基準底線 : 5-Fold StratifiedGroupKFold | 04-01 底線=0.2707")
    print("-" * 76)
    print("[調校前後配適診斷 (Default vs. Tuned, 主指標: Tuned_Val_PR)]")
    term_cols = [
        "Model",
        "Default_Val_PR",
        "Default_Gap",
        "Tuned_Val_PR",
        "Tuned_Val_SD",
        "Tuned_Gap",
        "Delta_Val_PR",
    ]
    print(comp_df[term_cols].to_string(index=False))
    print("-" * 76)
    print("[調校後輔助指標與雲端部署體積]")
    aux_cols = ["Model", "Tuned_Val_PR", "Tuned_Brier", "Tuned_ROC_AUC", "Artifact_KB"]
    print(comp_df[aux_cols].to_string(index=False))
    print("-" * 76)
    print(f"最佳調校模型       : {tuned_verified_list[0]['Model']} (PR-AUC={tuned_verified_list[0]['Val_PR_AUC']:.4f})")
    print(f"完整報告已輸出     : {outputs_rel}/04_03_tuning_report.md")
    print(f"2 張診斷圖已輸出   : {figures_rel}/04_03_fig1..fig2.png")
    print("04-03 配適診斷與超參數調校完成 (全程零觸碰 test_sealed/)。")


if __name__ == "__main__":
    try:
        run_fitting_diagnosis_and_tuning()
    except Exception as exc:
        print(f"[ERROR] 04-03 配適診斷與超參數調校失敗：{exc}")
        raise