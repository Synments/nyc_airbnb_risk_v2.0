"""階段 4 (04-02) 候選演算法訓練與系統性比較模組 (Candidate Model Comparison)。

功能說明：
1. 嚴格遵守公平比較協定與防外洩邊界：
   - 複用 src.baselines.load_train_val_for_modeling() 與 get_cv_splits()，
     確保全體候選模型在 100% 相同之 5 折 StratifiedGroupKFold (seed=42) 上競技。
   - 全程僅使用訓練／驗證集 (13,604 筆)，絕不觸碰 data/processed/test_sealed/。
   - 依 03-05 實證結果維持 Unweighted 原始先驗分佈，嚴禁對特定模型提前偷跑調校。
2. 涵蓋五大主流演算法家族 (共 8 個候選模型，專屬前處理管線對齊)：
   - Linear & GLM  : LogisticRegression (linear 37d pipeline)
   - Bagging Trees : RandomForestClassifier, ExtraTreesClassifier (tree 37d pipeline)
   - Boosting Trees: HistGradientBoostingClassifier, LightGBM, XGBoost (tree 37d pipeline)
   - Instance/Kernel: KNeighborsClassifier (linear 37d pipeline)
   - Tabular DNN   : MLPClassifier (linear 37d pipeline)
3. 雙維度評估 (效能穩定度 + 計算與部署成本)：
   - 統計 5 折 PR-AUC (主指標)、Brier Score、ROC-AUC 之 Mean +/- SD (ddof=1) 與 95% CI。
   - 記錄單折平均訓練耗時 (秒)、推論耗時 (毫秒) 與壓縮後 joblib 模型產物大小 (KB)。
4. 統計顯著性檢定：
   - 針對第 1 名模型與其餘候選模型之 5 折配對 PR-AUC 執行 Paired t-test 與 Wilcoxon 符號秩檢定。
5. 雙軌輸出：
   - 終端機精簡不折行排行榜與檢定摘要 (寬度 <= 78 字元)。
   - 完整報告 outputs/04_02_model_comparison_report.md、JSON 指標檔與 2 張視覺化圖表。
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.baselines import (
    dataframe_to_markdown,
    get_cv_splits,
    load_train_val_for_modeling,
    summarize_fold_scores,
)
from src.features import build_full_preprocessing_pipeline
from src.utils import resolve_path, set_global_seed

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:
    raise ImportError(
        "尚未安裝 lightgbm，請先執行：uv add lightgbm xgboost"
    ) from exc

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError(
        "尚未安裝 xgboost，請先執行：uv add lightgbm xgboost"
    ) from exc

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FAMILY_COLORS: dict[str, str] = {
    "Boosting Trees": "#2A9D8F",
    "Bagging Trees": "#457B9D",
    "Linear & GLM": "#8D99AE",
    "Tabular DNN": "#F4A261",
    "Instance & Kernel": "#E76F51",
}


def measure_serialized_kb(fitted_pipeline: Pipeline) -> float:
    """量測單一已擬合端到端管線壓縮序列化 (joblib compress=3) 後之檔案大小 (KB)。"""
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        joblib.dump(fitted_pipeline, tmp_path, compress=3)
        size_kb = tmp_path.stat().st_size / 1024.0
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return float(size_kb)


def evaluate_candidate_cv(
    model_name: str,
    family: str,
    prep_type: str,
    estimator_factory: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> dict[str, Any]:
    """於統一 5 折 StratifiedGroupKFold 上評估單一候選模型之效能與計算成本。"""
    pr_scores: list[float] = []
    roc_scores: list[float] = []
    brier_scores: list[float] = []
    fit_times: list[float] = []
    infer_times_ms: list[float] = []
    artifact_kb = 0.0

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        pipe = Pipeline(
            steps=[
                ("prep", build_full_preprocessing_pipeline(prep_type, random_state=seed)),
                ("clf", estimator_factory()),
            ]
        )

        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_sec = time.perf_counter() - t0
        fit_times.append(fit_sec)

        t1 = time.perf_counter()
        y_prob = pipe.predict_proba(X_va)[:, 1]
        infer_ms = (time.perf_counter() - t1) * 1000.0
        infer_times_ms.append(infer_ms)

        pr_scores.append(float(average_precision_score(y_va, y_prob)))
        roc_scores.append(float(roc_auc_score(y_va, y_prob)))
        brier_scores.append(float(brier_score_loss(y_va, y_prob)))

        # 於第 1 折量測壓縮後產物大小，評估階段 6 Streamlit 雲端部署適用性
        if fold_idx == 0:
            artifact_kb = measure_serialized_kb(pipe)

    pr_m, pr_s, pr_lo, pr_hi = summarize_fold_scores(pr_scores)
    roc_m, roc_s, _, _ = summarize_fold_scores(roc_scores)
    br_m, br_s, _, _ = summarize_fold_scores(brier_scores)

    return {
        "Model": model_name,
        "Family": family,
        "Prep_Type": prep_type,
        "PR_AUC_Mean": round(pr_m, 4),
        "PR_AUC_SD": round(pr_s, 4),
        "PR_AUC_CI95": f"[{pr_lo:.4f}, {pr_hi:.4f}]",
        "PR_AUC_CI_Low": round(pr_lo, 4),
        "PR_AUC_CI_High": round(pr_hi, 4),
        "Brier_Mean": round(br_m, 4),
        "Brier_SD": round(br_s, 4),
        "ROC_AUC_Mean": round(roc_m, 4),
        "ROC_AUC_SD": round(roc_s, 4),
        "Fit_Sec_Mean": round(float(np.mean(fit_times)), 2),
        "Infer_Ms_Mean": round(float(np.mean(infer_times_ms)), 1),
        "Artifact_KB": round(artifact_kb, 1),
        "Fold_PR_AUCs": [round(v, 5) for v in pr_scores],
    }


def compute_paired_significance(ranked_results: list[dict[str, Any]]) -> pd.DataFrame:
    """針對排名第 1 名模型與其餘候選模型之 5 折配對 PR-AUC 執行統計顯著性檢定。"""
    best = ranked_results[0]
    best_scores = np.asarray(best["Fold_PR_AUCs"], dtype=float)

    rows: list[dict[str, Any]] = []
    for cand in ranked_results[1:]:
        cand_scores = np.asarray(cand["Fold_PR_AUCs"], dtype=float)
        diff = best_scores - cand_scores
        mean_diff = float(np.mean(diff))

        if np.allclose(diff, 0.0):
            t_stat, t_p = 0.0, 1.0
            w_p = 1.0
        else:
            t_res = stats.ttest_rel(best_scores, cand_scores)
            t_stat = float(t_res.statistic)
            t_p = float(t_res.pvalue)
            try:
                w_res = stats.wilcoxon(best_scores, cand_scores, zero_method="wilcox")
                w_p = float(w_res.pvalue)
            except ValueError:
                w_p = 1.0

        rows.append(
            {
                "Comparison": f"{best['Model']} vs. {cand['Model']}",
                "Delta_PR_AUC": round(mean_diff, 4),
                "Paired_t_Stat": round(t_stat, 3),
                "Paired_t_p": round(t_p, 4),
                "Wilcoxon_p": round(w_p, 4),
                "Sig_t_0.05": "YES (p<0.05)" if t_p < 0.05 else "NO (Close)",
            }
        )
    return pd.DataFrame(rows)


def plot_fig1_model_leaderboard(
    res_df: pd.DataFrame,
    baseline_floor: float,
    out_path: Path,
) -> None:
    """圖 1：五大演算法家族 5 折 PR-AUC 排行榜 (左) 與 Brier Score 校準對照 (右)。"""
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6))

    plot_df = res_df.iloc[::-1].copy()
    colors = [FAMILY_COLORS.get(fam, "#457B9D") for fam in plot_df["Family"]]

    # 左圖：PR-AUC (Mean +/- SD) 與 04-01 效能底線
    bars = axes[0].barh(
        plot_df["Model"],
        plot_df["PR_AUC_Mean"],
        xerr=plot_df["PR_AUC_SD"],
        color=colors,
        capsize=3.5,
        alpha=0.92,
    )
    axes[0].axvline(
        baseline_floor,
        color="#1D3557",
        linestyle="--",
        linewidth=1.5,
        label=f"04-01 Floor ({baseline_floor:.4f})",
    )
    max_right = float((plot_df["PR_AUC_Mean"] + plot_df["PR_AUC_SD"]).max())
    for bar, m_v, s_v in zip(bars, plot_df["PR_AUC_Mean"], plot_df["PR_AUC_SD"]):
        axes[0].text(
            m_v + s_v + 0.006,
            bar.get_y() + bar.get_height() / 2,
            f"{m_v:.4f} +/- {s_v:.4f}",
            va="center",
            fontsize=8.0,
        )
    axes[0].set_xlim(0.0, max_right * 1.42)
    axes[0].set_xlabel("5-Fold StratifiedGroupKFold PR-AUC (Mean +/- SD)")
    axes[0].set_title("Primary Metric Leaderboard (Higher is Better)", fontsize=10.5)
    axes[0].tick_params(axis="y", labelsize=8.5)
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    # 右圖：Brier Score (越低越佳，機率校準品質對照)
    bars_b = axes[1].barh(
        plot_df["Model"],
        plot_df["Brier_Mean"],
        xerr=plot_df["Brier_SD"],
        color=colors,
        capsize=3.0,
        alpha=0.85,
    )
    max_b = float((plot_df["Brier_Mean"] + plot_df["Brier_SD"]).max())
    for bar, m_v, s_v in zip(bars_b, plot_df["Brier_Mean"], plot_df["Brier_SD"]):
        axes[1].text(
            m_v + s_v + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{m_v:.4f}",
            va="center",
            fontsize=8.0,
        )
    axes[1].set_xlim(0.08, max_b * 1.18)
    axes[1].set_xlabel("5-Fold CV Brier Score (Lower is Better)")
    axes[1].set_title("Calibration Quality Comparison", fontsize=10.5)
    axes[1].tick_params(axis="y", labelsize=8.5)
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    # 底部共用演算法家族圖例
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=c, label=fam) for fam, c in FAMILY_COLORS.items()
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=True,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.01),
    )

    fig.suptitle(
        "Fig 1 (04-02). Candidate Model Comparison Across 5 Algorithm Families (5-Fold Group CV)",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig2_efficiency_tradeoff(res_df: pd.DataFrame, out_path: Path) -> None:
    """圖 2：效能與計算／部署成本權衡散佈圖 (訓練耗時與序列化產物大小)。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # 針對數值相近之模型微調標籤偏移，避免圖表文字重疊
    offsets_left: dict[str, tuple[int, int]] = {
        "LogisticRegression": (7, 4),
        "HistGradientBoosting": (-108, 6),
        "XGBoost": (8, -6),
        "LightGBM": (7, -6),
        "RandomForest": (-82, 7),
        "MLP (64,32)": (7, 4),
        "ExtraTrees": (7, 4),
        "KNN (k=15)": (7, 4),
    }
    offsets_right: dict[str, tuple[int, int]] = {
        "LogisticRegression": (7, 2),
        "HistGradientBoosting": (-110, -14),
        "XGBoost": (7, 4),
        "LightGBM": (7, -10),
        "RandomForest": (-85, -14),
        "MLP (64,32)": (7, -6),
        "ExtraTrees": (-78, 8),
        "KNN (k=15)": (7, -4),
    }

    for _, row in res_df.iterrows():
        c = FAMILY_COLORS.get(row["Family"], "#457B9D")
        m_name = str(row["Model"])
        # 左圖：訓練耗時 (秒) vs. PR-AUC
        axes[0].scatter(
            row["Fit_Sec_Mean"],
            row["PR_AUC_Mean"],
            s=110,
            color=c,
            edgecolors="white",
            linewidth=1.0,
            zorder=3,
        )
        axes[0].annotate(
            m_name,
            (row["Fit_Sec_Mean"], row["PR_AUC_Mean"]),
            textcoords="offset points",
            xytext=offsets_left.get(m_name, (6, 4)),
            fontsize=8.0,
        )

        # 右圖：序列化產物大小 (KB, 對數軸) vs. PR-AUC
        axes[1].scatter(
            row["Artifact_KB"],
            row["PR_AUC_Mean"],
            s=110,
            color=c,
            edgecolors="white",
            linewidth=1.0,
            zorder=3,
        )
        axes[1].annotate(
            f"{m_name}\n({row['Artifact_KB']:.0f} KB)",
            (row["Artifact_KB"], row["PR_AUC_Mean"]),
            textcoords="offset points",
            xytext=offsets_right.get(m_name, (6, -4)),
            fontsize=7.6,
        )

    axes[0].set_xlabel("Mean Training Time per Fold (Seconds)")
    axes[0].set_ylabel("5-Fold CV PR-AUC")
    axes[0].set_title("Performance vs. Training Time", fontsize=10.5)
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].set_xscale("log")
    axes[1].set_xlabel("Compressed Artifact Size (KB, Log Scale)")
    axes[1].set_ylabel("5-Fold CV PR-AUC")
    axes[1].set_title("Performance vs. Streamlit Deployment Size", fontsize=10.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "Fig 2 (04-02). Efficiency & Cloud Deployability Trade-off Analysis",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_model_comparison() -> None:
    """執行 04-02 五大演算法家族候選模型訓練與系統性公平比較。"""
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

    # 讀取 04-01 鎖定之線性效能底線 (PR-AUC = 0.2707)
    baseline_floor = 0.2707
    baseline_json = outputs_dir / "04_01_baseline_metrics.json"
    if baseline_json.exists():
        b_data = json.loads(baseline_json.read_text(encoding="utf-8"))
        baseline_floor = max(float(item["PR_AUC_Mean"]) for item in b_data)

    # 複用與 04-01 100% 相同之 5 折 StratifiedGroupKFold 折分
    cv_splits = get_cv_splits(X_raw, y, groups, n_splits=cv_folds, random_state=seed)

    # 定義五大主流演算法家族之 8 個預設／輕量標準超參數候選模型
    candidates: list[tuple[str, str, str, Any]] = [
        (
            "LogisticRegression",
            "Linear & GLM",
            "linear",
            lambda: LogisticRegression(max_iter=1000, random_state=seed),
        ),
        (
            "RandomForest",
            "Bagging Trees",
            "tree",
            lambda: RandomForestClassifier(
                n_estimators=200,
                n_jobs=n_jobs,
                random_state=seed,
            ),
        ),
        (
            "ExtraTrees",
            "Bagging Trees",
            "tree",
            lambda: ExtraTreesClassifier(
                n_estimators=200,
                n_jobs=n_jobs,
                random_state=seed,
            ),
        ),
        (
            "HistGradientBoosting",
            "Boosting Trees",
            "tree",
            lambda: HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.05,
                random_state=seed,
            ),
        ),
        (
            "LightGBM",
            "Boosting Trees",
            "tree",
            lambda: LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                n_jobs=n_jobs,
                random_state=seed,
                verbose=-1,
            ),
        ),
        (
            "XGBoost",
            "Boosting Trees",
            "tree",
            lambda: XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                n_jobs=n_jobs,
                random_state=seed,
                eval_metric="logloss",
            ),
        ),
        (
            "KNN (k=15)",
            "Instance & Kernel",
            "linear",
            lambda: KNeighborsClassifier(
                n_neighbors=15,
                weights="distance",
                n_jobs=n_jobs,
            ),
        ),
        (
            "MLP (64,32)",
            "Tabular DNN",
            "linear",
            lambda: MLPClassifier(
                hidden_layer_sizes=(64, 32),
                early_stopping=True,
                max_iter=200,
                random_state=seed,
            ),
        ),
    ]

    results: list[dict[str, Any]] = []
    for m_name, fam, prep_type, factory in candidates:
        res = evaluate_candidate_cv(
            model_name=m_name,
            family=fam,
            prep_type=prep_type,
            estimator_factory=factory,
            X=X_raw,
            y=y,
            cv_splits=cv_splits,
            seed=seed,
        )
        results.append(res)

    # 依主要指標 PR_AUC_Mean 降冪排序 (同分時以較小標準差優先)
    results.sort(key=lambda r: (-r["PR_AUC_Mean"], r["PR_AUC_SD"]))
    for rank_idx, item in enumerate(results, start=1):
        item["Rank"] = rank_idx

    res_df = pd.DataFrame(results)
    sig_df = compute_paired_significance(results)

    # 繪製 2 張研究報告級視覺化圖表
    fig1_path = figures_dir / "04_02_fig1_model_leaderboard_pr_auc.png"
    fig2_path = figures_dir / "04_02_fig2_efficiency_tradeoff.png"
    plot_fig1_model_leaderboard(res_df, baseline_floor, fig1_path)
    plot_fig2_efficiency_tradeoff(res_df, fig2_path)

    # 儲存結構化指標 JSON 供 04-03 超參數調校自動讀取
    metrics_json_path = outputs_dir / "04_02_model_comparison_metrics.json"
    metrics_json_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 輸出完整 Markdown 報告至 outputs/04_02_model_comparison_report.md
    full_cols = [
        "Rank",
        "Model",
        "Family",
        "PR_AUC_Mean",
        "PR_AUC_SD",
        "PR_AUC_CI95",
        "Brier_Mean",
        "ROC_AUC_Mean",
        "Fit_Sec_Mean",
        "Infer_Ms_Mean",
        "Artifact_KB",
    ]
    report_path = outputs_dir / "04_02_model_comparison_report.md"
    md_lines = [
        "# 階段 4 (04-02) 候選演算法訓練與系統性比較自動報告",
        "",
        "> 本報告由 `src/model_comparison.py` 於與 `04-01` 完全相同之 5 折 `StratifiedGroupKFold` (`n = 13,604`, `seed = 42`) 上產出，全體 8 個候選模型皆採預設／輕量標準超參數與對應前處理管線，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。",
        "",
        "## 1. 五大演算法家族 5 折 CV 綜合排行榜 (依主指標 `PR-AUC` 排序)",
        "",
        f"- 階段 4 (`04-01`) 鎖定效能底線 (線性基準最高)：`PR-AUC = {baseline_floor:.4f}`",
        "",
        dataframe_to_markdown(res_df[full_cols]),
        "",
        "## 2. 配對統計顯著性檢定 (第 1 名 vs. 其餘候選模型，5 折配對 `PR-AUC`)",
        "",
        dataframe_to_markdown(sig_df),
        "",
        "*(註：5 折交叉驗證下，雙尾 Wilcoxon 符號秩檢定之理論最小可能 p 值為 `0.0625`，故建議同時參考 Paired t-test p 值與跨折效應量 `Delta_PR_AUC`。)*",
        "",
        "## 3. 產出檔案與視覺化圖表",
        "",
        f"- `{outputs_rel}/04_02_model_comparison_metrics.json` — 候選模型跨折指標與成本紀錄",
        f"- `{figures_rel}/04_02_fig1_model_leaderboard_pr_auc.png` — 五大演算法家族 `PR-AUC` 與 `Brier Score` 排行榜",
        f"- `{figures_rel}/04_02_fig2_efficiency_tradeoff.png` — 效能 vs. 訓練耗時與 Streamlit 產物大小權衡圖",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 終端機精簡不折行摘要 (寬度 <= 78 字元)
    print("=" * 76)
    print("階段 4 (04-02) 五大演算法家族候選模型系統性比較精簡摘要")
    print("=" * 76)
    print(f"驗證框架 / 基準底線 : 5-Fold StratifiedGroupKFold | 04-01 底線={baseline_floor:.4f}")
    print("-" * 76)
    print("[5 折 CV 綜合排行榜 (主指標: PR_AUC_Mean, 含訓練耗時與產物大小)]")
    term_cols = [
        "Rank",
        "Model",
        "PR_AUC_Mean",
        "PR_AUC_SD",
        "Brier_Mean",
        "Fit_Sec_Mean",
        "Artifact_KB",
    ]
    print(res_df[term_cols].to_string(index=False))
    print("-" * 76)
    print(f"[配對顯著性檢定 (第 1 名 {results[0]['Model']} vs. 前段班與線性基準)]")
    print(
        sig_df[
            ["Comparison", "Delta_PR_AUC", "Paired_t_p", "Wilcoxon_p", "Sig_t_0.05"]
        ].to_string(index=False)
    )
    print("-" * 76)
    print(f"完整報告已輸出 : {outputs_rel}/04_02_model_comparison_report.md")
    print(f"2 張圖表已輸出 : {figures_rel}/04_02_fig1..fig2.png")
    print("04-02 候選演算法系統性比較完成 (全程零觸碰 test_sealed/)。")


if __name__ == "__main__":
    try:
        run_model_comparison()
    except Exception as exc:
        print(f"[ERROR] 04-02 候選演算法系統性比較失敗：{exc}")
        raise