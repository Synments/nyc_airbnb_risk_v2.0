"""階段 4 (04-01) 交叉驗證策略與基準模型建立模組 (CV Setup & Baselines)。

功能說明：
1. 建立統一、可重用且零折間外洩之 5 折 StratifiedGroupKFold 驗證框架：
   - 僅唯讀載入 data/processed/train_val.parquet (13,604 筆)，絕不觸碰 test_sealed/。
   - 驗證每一折之房東群組 (host_id) 跨折零交集與分層正類比例一致性。
   - 提供 get_cv_splits() 函式供後續 04-02、04-03 多模型訓練與調校完全對齊同一折分。
2. 建立三層遞進基準模型 (嚴格依循階段 1 01-03 規劃與 03-05 Unweighted 策略)：
   - 層級 1A (常數多數類基準)：DummyClassifier(strategy="most_frequent")，揭示 Accuracy Paradox。
   - 層級 1B (先驗機率基準)：DummyClassifier(strategy="prior")，確立 PR-AUC 與 Brier 下界。
   - 層級 2 (領域啟發式規則基準)：DomainHeuristicBaseline (3 條 <= t0 靜態 if-else 規則，
     所有門檻與條件經驗機率僅於訓練折 .fit() 學習，零外洩)。
   - 層級 3A (簡單線性基準 25d)：預設超參數 LogisticRegression 串接 03-03 基礎管線。
   - 層級 3B (簡單線性基準 37d)：預設超參數 LogisticRegression 串接 03-06 端到端 FE 管線。
3. 跨折統計聚合評估：
   - 以樣本標準差 (ddof=1) 計算 Mean +/- SD 與 95% 信賴區間 (t 分配, df=K-1)。
   - 同步記錄 PR-AUC (主指標)、Brier Score、ROC-AUC 與 Accuracy (供對照準確率陷阱)。
4. 雙軌輸出：
   - 終端機精簡不折行摘要 (寬度 <= 78 字元)。
   - 完整報告 outputs/04_01_baselines_report.md、基準指標 JSON 與對照視覺化圖表。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.features import (
    RAW_SERVING_INPUT_COLS,
    DeterministicInputSanitizer,
    build_full_preprocessing_pipeline,
)
from src.preprocessing import build_linear_preprocessor
from src.utils import load_config, resolve_path, set_global_seed

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_train_val_for_modeling() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, Any]]:
    """唯讀載入訓練／驗證集與組態設定，供階段 4 全體模型共用 (零觸碰 test_sealed/)。"""
    cfg = load_config()
    paths_cfg = cfg["paths"]
    processed_rel = (
        paths_cfg.get("processed_data")
        or paths_cfg.get("processed_dir")
        or "data/processed"
    )
    processed_dir = resolve_path(processed_rel)

    train_path = processed_dir / "train_val.parquet"
    train_df = (
        pd.read_parquet(train_path)
        if train_path.exists()
        else pd.read_csv(processed_dir / "train_val.csv", encoding="utf-8")
    )

    target_col = str(cfg["data"]["target_col"])
    group_col = str(cfg["data"]["group_col"])

    X_raw = train_df[RAW_SERVING_INPUT_COLS].copy()
    y = train_df[target_col].to_numpy(dtype=int)
    groups = train_df[group_col].to_numpy()
    return X_raw, y, groups, cfg


def get_cv_splits(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """建立固定 5 折 StratifiedGroupKFold 切分並執行跨折群組零交集斷言。"""
    sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    splits = list(sgkf.split(X, y, groups=groups))

    # 防外洩斷言：確認每一折訓練與驗證之房東群組完全互斥
    for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
        tr_hosts = set(groups[tr_idx])
        va_hosts = set(groups[va_idx])
        overlap = tr_hosts.intersection(va_hosts)
        assert len(overlap) == 0, f"Fold {fold_idx} 發生群組外洩！重疊房東數：{len(overlap)}"

    return splits


class DomainHeuristicBaseline(BaseEstimator, ClassifierMixin):
    """層級 2：領域啟發式規則基準分類器 (僅使用 <= t0 靜態白名單特徵)。

    規則設計 (3 條直觀領域常識規則，門檻與風險率皆僅於 .fit() 從訓練折學習)：
    - 規則 1 (法規豁免風險)：license == "Exempt" (+1 分)
    - 規則 2 (商業代管規模)：calculated_host_listings_count >= 訓練折第 80 百分位數 (+1 分)
    - 規則 3 (高風險房型或異常低價)：room_type 屬 {"Hotel room", "Shared room"} 或
              price < 訓練折同行政區中位數定價 * 0.70 (+1 分)

    累計觸發規則數 s in {0, 1, 2, 3} 後，以訓練折中各分數等級之實際高風險率
    作為平滑預測機率 P(y=1 | score=s)，使本基準能與機器學習模型公平比較 PR-AUC 與 Brier。
    """

    def __init__(self, low_price_ratio: float = 0.70, host_quantile: float = 0.80) -> None:
        self.low_price_ratio = low_price_ratio
        self.host_quantile = host_quantile

    def _compute_rule_score(self, df: pd.DataFrame) -> np.ndarray:
        """依據 .fit() 固化之門檻，對輸入資料逐筆計算觸發規則總分 (0 ~ 3)。"""
        # 規則 1：執照豁免狀態
        lic_str = df["license"].fillna("No License").astype(str).str.strip()
        r1 = (lic_str == "Exempt").astype(int).to_numpy()

        # 規則 2：多房源商業代管門檻 (取訓練折分位數)
        host_cnt = pd.to_numeric(df["calculated_host_listings_count"], errors="coerce").fillna(1.0)
        r2 = (host_cnt >= self.host_threshold_).astype(int).to_numpy()

        # 規則 3：高風險房型或低於同行政區中位數之異常低價
        room_str = df["room_type"].fillna("").astype(str).str.strip()
        borough_str = df["neighbourhood_group"].fillna("").astype(str).str.strip()
        ref_med = borough_str.map(self.borough_price_median_).fillna(self.global_price_median_)
        price_val = pd.to_numeric(df["price"], errors="coerce").fillna(self.global_price_median_)
        r3 = (
            room_str.isin(["Hotel room", "Shared room"])
            | (price_val < ref_med * self.low_price_ratio)
        ).astype(int).to_numpy()

        return r1 + r2 + r3

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> DomainHeuristicBaseline:
        df = pd.DataFrame(X).copy()
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1], dtype=int)

        # 僅於訓練折內學習門檻與經驗風險機率
        self.global_prior_ = float(np.mean(y_arr))
        self.global_price_median_ = float(pd.to_numeric(df["price"], errors="coerce").median())
        self.borough_price_median_ = (
            df.groupby(df["neighbourhood_group"].astype(str).str.strip())["price"]
            .median()
            .to_dict()
        )
        host_cnt = pd.to_numeric(df["calculated_host_listings_count"], errors="coerce").fillna(1.0)
        self.host_threshold_ = max(2.0, float(np.quantile(host_cnt, self.host_quantile)))

        scores = self._compute_rule_score(df)
        self.score_prob_map_: dict[int, float] = {}
        # 使用輕量拉普拉斯平滑 (m=10) 避免極端高分桶樣本過少造成機率震盪
        smooth_m = 10.0
        for s_val in (0, 1, 2, 3):
            mask = scores == s_val
            cnt = int(mask.sum())
            pos = float(y_arr[mask].sum()) if cnt > 0 else 0.0
            self.score_prob_map_[s_val] = (pos + smooth_m * self.global_prior_) / (cnt + smooth_m)

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        df = pd.DataFrame(X).copy()
        scores = self._compute_rule_score(df)
        p1 = np.array([self.score_prob_map_.get(int(s), self.global_prior_) for s in scores], dtype=float)
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)


def summarize_fold_scores(scores: list[float]) -> tuple[float, float, float, float]:
    """計算跨折平均數、樣本標準差 (ddof=1) 與 95% 信賴區間上下界。"""
    arr = np.asarray(scores, dtype=float)
    k = len(arr)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if k > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=k - 1)) if k > 1 else 0.0
    half_width = t_crit * (std_v / np.sqrt(k)) if k > 1 else 0.0
    return mean_v, std_v, mean_v - half_width, mean_v + half_width


def evaluate_model_cv(
    model_name: str,
    tier_label: str,
    pipeline_factory: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """於固定 5 折 StratifiedGroupKFold 評估單一基準模型，嚴守零折間外洩。"""
    pr_scores: list[float] = []
    roc_scores: list[float] = []
    brier_scores: list[float] = []
    acc_scores: list[float] = []

    for tr_idx, va_idx in cv_splits:
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        model = pipeline_factory()
        model.fit(X_tr, y_tr)

        y_prob = model.predict_proba(X_va)[:, 1]
        y_pred = model.predict(X_va)

        pr_scores.append(float(average_precision_score(y_va, y_prob)))
        roc_scores.append(float(roc_auc_score(y_va, y_prob)))
        brier_scores.append(float(brier_score_loss(y_va, y_prob)))
        acc_scores.append(float(accuracy_score(y_va, y_pred)))

    pr_m, pr_s, pr_lo, pr_hi = summarize_fold_scores(pr_scores)
    roc_m, roc_s, _, _ = summarize_fold_scores(roc_scores)
    br_m, br_s, _, _ = summarize_fold_scores(brier_scores)
    acc_m, acc_s, _, _ = summarize_fold_scores(acc_scores)

    return {
        "Tier": tier_label,
        "Model": model_name,
        "PR_AUC_Mean": round(pr_m, 4),
        "PR_AUC_SD": round(pr_s, 4),
        "PR_AUC_CI95": f"[{pr_lo:.4f}, {pr_hi:.4f}]",
        "PR_AUC_CI_Low": round(pr_lo, 4),
        "PR_AUC_CI_High": round(pr_hi, 4),
        "Brier_Mean": round(br_m, 4),
        "Brier_SD": round(br_s, 4),
        "ROC_AUC_Mean": round(roc_m, 4),
        "ROC_AUC_SD": round(roc_s, 4),
        "Acc_Mean": round(acc_m, 4),
        "Acc_SD": round(acc_s, 4),
        "Fold_PR_AUCs": [round(v, 4) for v in pr_scores],
    }


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """以純 Python 將 DataFrame 轉為標準 Markdown 表格。"""
    headers = [str(col) for col in df.columns]
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_lines: list[str] = []
    for row in df.itertuples(index=False, name=None):
        cells = [
            str(val).replace("|", "\\|").replace("\n", " ").replace("\r", " ")
            for val in row
        ]
        body_lines.append("| " + " | ".join(cells) + " |")
    return "\n".join([header_line, separator_line, *body_lines])


def plot_fig1_baseline_comparison(res_df: pd.DataFrame, out_path: Path) -> None:
    """繪製多層次基準模型 PR-AUC 效能底線 (含 95% CI) 與準確率陷阱對照圖。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # 左圖：PR-AUC (含 95% CI 半寬誤差棒)
    plot_df = res_df.iloc[::-1].copy()
    ci_half = (plot_df["PR_AUC_CI_High"] - plot_df["PR_AUC_Mean"]).to_numpy()
    colors = [
        "#2A9D8F" if "Tier 3" in t else "#F4A261" if "Tier 2" in t else "#8D99AE"
        for t in plot_df["Tier"]
    ]

    bars = axes[0].barh(
        plot_df["Model"],
        plot_df["PR_AUC_Mean"],
        xerr=ci_half,
        color=colors,
        capsize=3.5,
        alpha=0.92,
    )
    max_right = float((plot_df["PR_AUC_Mean"] + ci_half).max())
    for bar, m_val, s_val, hw in zip(bars, plot_df["PR_AUC_Mean"], plot_df["PR_AUC_SD"], ci_half):
        axes[0].text(
            m_val + hw + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{m_val:.4f} +/- {s_val:.4f}",
            va="center",
            fontsize=8.2,
        )
    axes[0].set_xlim(0.0, max_right * 1.48)
    axes[0].set_xlabel("5-Fold StratifiedGroupKFold PR-AUC (Mean with 95% CI)")
    axes[0].set_title("Multi-Tier Baseline Performance Floor (PR-AUC)", fontsize=10.5)
    axes[0].tick_params(axis="y", labelsize=8.5)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    # 右圖：Accuracy Paradox 對照 (Accuracy vs. PR-AUC)
    x = np.arange(len(res_df))
    width = 0.36
    b1 = axes[1].bar(x - width / 2, res_df["Acc_Mean"], width, color="#E76F51", label="Accuracy (Trap!)")
    b2 = axes[1].bar(x + width / 2, res_df["PR_AUC_Mean"], width, color="#2A9D8F", label="PR-AUC (Primary)")

    for bars_grp in (b1, b2):
        for bar in bars_grp:
            h = float(bar.get_height())
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    short_labels = [
        "Dummy\nMostFreq",
        "Dummy\nPrior",
        "Heuristic\nRules",
        "LogReg\nBase(25d)",
        "LogReg\nFE(37d)",
    ]
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_labels, fontsize=8.5)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Accuracy Paradox Illustration (86% Acc != Skill)", fontsize=10.5)
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Fig 1 (04-01). Cross-Validation Baseline Establishment (5-Fold Group CV)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_cv_and_baselines() -> None:
    """執行 04-01 交叉驗證結構驗證與多層次基準模型評估。"""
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

    # 1. 建立固定 5 折 StratifiedGroupKFold 並稽核各折結構
    cv_splits = get_cv_splits(X_raw, y, groups, n_splits=cv_folds, random_state=seed)
    fold_summary_rows: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits, start=1):
        tr_hosts = len(set(groups[tr_idx]))
        va_hosts = len(set(groups[va_idx]))
        fold_summary_rows.append(
            {
                "Fold": fold_idx,
                "Train_Rows": len(tr_idx),
                "Val_Rows": len(va_idx),
                "Train_Hosts": tr_hosts,
                "Val_Hosts": va_hosts,
                "Host_Overlap": 0,
                "Val_Pos_Rate_%": round(float(y[va_idx].mean() * 100.0), 2),
            }
        )
    fold_df = pd.DataFrame(fold_summary_rows)

    # 2. 定義三層遞進基準模型 (預設超參數、嚴守 Unweighted 原始先驗分佈)
    baseline_specs: list[tuple[str, str, Any]] = [
        (
            "Tier 1A",
            "Dummy (most_frequent)",
            lambda: DummyClassifier(strategy="most_frequent"),
        ),
        (
            "Tier 1B",
            "Dummy (prior)",
            lambda: DummyClassifier(strategy="prior"),
        ),
        (
            "Tier 2",
            "Heuristic Rules (3 rules)",
            lambda: DomainHeuristicBaseline(low_price_ratio=0.70, host_quantile=0.80),
        ),
        (
            "Tier 3A",
            "LogReg Base (25d, 03-03)",
            lambda: Pipeline(
                steps=[
                    ("sanitizer", DeterministicInputSanitizer()),
                    ("preprocess", build_linear_preprocessor(random_state=seed)),
                    ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
        ),
        (
            "Tier 3B",
            "LogReg FE (37d, 03-06)",
            lambda: Pipeline(
                steps=[
                    ("prep", build_full_preprocessing_pipeline("linear", random_state=seed)),
                    ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
        ),
    ]

    results: list[dict[str, Any]] = []
    for tier_lbl, m_name, factory in baseline_specs:
        results.append(evaluate_model_cv(m_name, tier_lbl, factory, X_raw, y, cv_splits))

    res_df = pd.DataFrame(results)

    # 3. 輸出對照視覺化圖表與 JSON 供後續 04-02 進階模型比較
    fig_path = figures_dir / "04_01_fig1_baseline_comparison.png"
    plot_fig1_baseline_comparison(res_df, fig_path)

    metrics_json_path = outputs_dir / "04_01_baseline_metrics.json"
    metrics_json_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 4. 自動輸出完整 Markdown 報告至 outputs/04_01_baselines_report.md
    display_cols = [
        "Tier",
        "Model",
        "PR_AUC_Mean",
        "PR_AUC_SD",
        "PR_AUC_CI95",
        "Brier_Mean",
        "ROC_AUC_Mean",
        "Acc_Mean",
    ]
    report_path = outputs_dir / "04_01_baselines_report.md"
    md_lines = [
        "# 階段 4 (04-01) 交叉驗證策略與多層次基準模型自動報告",
        "",
        "> 本報告由 `src/baselines.py` 嚴格限定於 `data/processed/train_val.parquet` (`n = 13,604`) 透過 5 折 `StratifiedGroupKFold` (`seed = 42`) 自動產出；所有前處理與規則門檻皆僅於訓練折擬合，全程零觸碰獨立封存測試集 (`data/processed/test_sealed/`)。",
        "",
        "## 1. 5 折 `StratifiedGroupKFold` 結構與零外洩稽核表",
        "",
        dataframe_to_markdown(fold_df),
        "",
        "## 2. 多層次基準模型跨折評估結果 (Mean +/- SD 與 95% 信賴區間)",
        "",
        dataframe_to_markdown(res_df[display_cols]),
        "",
        "## 3. 準確率陷阱 (Accuracy Paradox) 與效能底線觀察",
        "",
        f"- `Dummy (most_frequent)` 完全不使用任何特徵即可取得 `{res_df.loc[0, 'Acc_Mean']*100:.2f}%` 準確率，但 `PR-AUC` 僅 `{res_df.loc[0, 'PR_AUC_Mean']:.4f}`、`ROC-AUC` 僅 `0.5000`，驗證不平衡任務嚴禁以準確率作為評選依據。",
        f"- 層級 2 領域啟發式規則 (`Heuristic Rules`) 將 `PR-AUC` 由 `{res_df.loc[1, 'PR_AUC_Mean']:.4f}` 提升至 `{res_df.loc[2, 'PR_AUC_Mean']:.4f}`，證明靜態白名單屬性確實攜帶基本風險訊號。",
        f"- 層級 3 簡單線性模型 (`LogReg FE 37d`) 將 `PR-AUC` 進一步推進至 `{res_df.loc[4, 'PR_AUC_Mean']:.4f} +/- {res_df.loc[4, 'PR_AUC_SD']:.4f}` (`Brier = {res_df.loc[4, 'Brier_Mean']:.4f}`)，正式確立階段 4 進階非線性模型必須顯著超越之**效能底線 (Performance Floor)**。",
        "",
        "## 4. 產出檔案與圖表",
        "",
        f"- `{outputs_rel}/04_01_baseline_metrics.json` — 基準模型跨折指標 JSON (供 `04-02` 自動讀取比較)",
        f"- `{figures_rel}/04_01_fig1_baseline_comparison.png` — 多層次基準模型 PR-AUC (含 95% CI) 與準確率陷阱對照圖",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 5. 終端機精簡不折行摘要 (寬度 <= 78 字元)
    print("=" * 76)
    print("階段 4 (04-01) 交叉驗證策略與多層次基準模型精簡摘要")
    print("=" * 76)
    print(f"驗證母體 / 折分策略 : {len(y):,} 筆 | {cv_folds}-Fold StratifiedGroupKFold (seed={seed})")
    print("跨折房東交集檢核    : 5/5 折交集皆為 0 (PASS，零群組外洩)")
    print(
        f"各驗證折正類比例範圍: {fold_df['Val_Pos_Rate_%'].min():.2f}% ~ "
        f"{fold_df['Val_Pos_Rate_%'].max():.2f}% (母體: {y.mean()*100:.2f}%)"
    )
    print("-" * 76)
    print("[多層次基準模型 5 折 CV 結果 (ddof=1, 主指標: PR_AUC_Mean)]")
    term_cols = ["Model", "PR_AUC_Mean", "PR_AUC_SD", "Brier_Mean", "ROC_AUC_Mean", "Acc_Mean"]
    print(res_df[term_cols].to_string(index=False))
    print("-" * 76)
    print(f"完整報告已輸出 : {outputs_rel}/04_01_baselines_report.md")
    print(f"對照圖表已輸出 : {figures_rel}/04_01_fig1_baseline_comparison.png")
    print("04-01 交叉驗證框架與基準模型建立完成 (全程零觸碰 test_sealed/)。")


if __name__ == "__main__":
    try:
        run_cv_and_baselines()
    except Exception as exc:
        print(f"[ERROR] 04-01 交叉驗證與基準模型評估失敗：{exc}")
        raise