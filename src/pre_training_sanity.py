"""階段 3 (03-05) 訓練前資料健全性複檢與不平衡處置評估腳本。

功能說明：
1. 嚴格防外洩邊界：
   - 僅唯讀載入 data/processed/train_val.parquet (13,604 筆)，絕不觸碰 test_sealed/。
   - 所有去重、衝突排除與重抽樣操作僅於 5 折 StratifiedGroupKFold 之訓練折內動態執行，
     驗證折嚴格維持原始真實不平衡分佈 (14.00%)。
2. 次生重複與標籤衝突複檢 (Secondary Duplicates & Label Conflicts)：
   - 檢查經過 03-04 DomainFeatureBuilder 與編碼管線後之特徵空間是否產生次生重複列。
   - 區分「完全同質重複樣本 (x 與 y 相同)」與「標籤衝突樣本 (x 相同但 y 不同)」，
     並於 5 折 CV 中驗證訓練折內處置前後之效度差異。
3. 類別不平衡處置系統對照 (演算法層級優先 vs. 資料層級折內重抽樣)：
   - 對照 5 種策略於線性模型 (LogisticRegression) 與樹模型 (RandomForest) 之表現：
     (1) Unweighted (原始先驗分佈，搭配階段 4 門檻調校)
     (2) Algorithm-Level: class_weight='balanced' / 'balanced_subsample'
     (3) Data-Level (In-Fold): Random Oversampling (ROS, 1:1)
     (4) Data-Level (In-Fold): Random Undersampling (RUS, 1:1)
     (5) Data-Level (In-Fold): SMOTE (1:1, k=5，純 NumPy/sklearn 實作零額外相依)
4. 機率校準偏移量化驗證 (Calibration Shift Check)：
   - 同步記錄 PR-AUC (主指標)、Brier Score (校準指標)、ROC-AUC 與平均預測機率，
     量化揭露重抽樣與類別加權對先驗機率 P(y=1) 造成之系統性偏移，銜接階段 4 校準決策。
5. 雙軌輸出：
   - 終端機精簡不折行摘要 (寬度 <= 78 字元)。
   - 完整報告 outputs/03_05_sanity_imbalance_report.md 與 2 張圖表 outputs/figures/03_05_fig1..fig2.png。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors

from src.feature_engineering import (
    ALL_ENGINEERED_COLS,
    DomainFeatureBuilder,
    build_fe_linear_pipeline,
    build_fe_tree_pipeline,
)
from src.preprocessing import BASE_FEATURE_COLS
from src.utils import load_config, resolve_path, set_global_seed

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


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


def audit_secondary_duplicates(
    X_fe_df: pd.DataFrame,
    y: np.ndarray,
    feature_cols: list[str],
) -> dict[str, int]:
    """於特徵工程後之資料空間盤點完全同質重複列與標籤衝突樣本。"""
    work = X_fe_df[feature_cols].copy()
    # 針對浮點數欄位取小數第 6 位避免極微小浮點誤差干擾分組比對
    for col in feature_cols:
        if pd.api.types.is_float_dtype(work[col]):
            work[col] = work[col].round(6)
    work["_y"] = y

    total_rows = len(work)
    exact_same_xy_dups = int(work.duplicated(subset=[*feature_cols, "_y"]).sum())

    # 依特徵向量分組，檢查同一特徵向量是否同時出現 y=0 與 y=1
    grp_stats = work.groupby(feature_cols, dropna=False)["_y"].agg(["size", "nunique"])
    dup_x_groups = grp_stats[grp_stats["size"] > 1]
    conflict_groups = grp_stats[grp_stats["nunique"] > 1]

    conflict_rows = int(conflict_groups["size"].sum()) if not conflict_groups.empty else 0
    homo_dup_groups = int((dup_x_groups["nunique"] == 1).sum()) if not dup_x_groups.empty else 0

    return {
        "total_rows": total_rows,
        "exact_same_xy_dups": exact_same_xy_dups,
        "homo_dup_groups": homo_dup_groups,
        "conflict_groups": int(len(conflict_groups)),
        "conflict_rows": conflict_rows,
    }


def apply_in_fold_dedup_and_conflict_drop(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """僅於訓練折內移除完全同質重複列與標籤衝突群組 (驗證折嚴格不動)。"""
    work = X_tr.copy()
    work["_y"] = y_tr
    feat_cols = list(X_tr.columns)

    # 1. 標記並移除標籤衝突樣本 (x 相同但 y 不同)
    y_nunique = work.groupby(feat_cols, dropna=False)["_y"].transform("nunique")
    clean = work[y_nunique == 1].copy()

    # 2. 移除完全同質重複列 (保留單筆)
    clean = clean.drop_duplicates(subset=[*feat_cols, "_y"]).reset_index(drop=True)
    y_clean = clean.pop("_y").to_numpy(dtype=int)
    return clean, y_clean


def resample_in_fold(
    X_mat: np.ndarray,
    y: np.ndarray,
    strategy: str,
    seed: int,
    n_jobs: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """嚴格於單一訓練折內執行資料層級重抽樣 (ROS / RUS / SMOTE)。"""
    if strategy in ("unweighted", "class_weight"):
        return X_mat, y

    rng = np.random.default_rng(seed)
    idx_maj = np.where(y == 0)[0]
    idx_min = np.where(y == 1)[0]
    n_maj = len(idx_maj)
    n_min = len(idx_min)

    if strategy == "ros":
        # 隨機過抽樣：將少數類抽樣補齊至與多數類 1:1
        extra_idx = rng.choice(idx_min, size=n_maj - n_min, replace=True)
        sel_idx = np.concatenate([idx_maj, idx_min, extra_idx])
        rng.shuffle(sel_idx)
        return X_mat[sel_idx], y[sel_idx]

    if strategy == "rus":
        # 隨機欠抽樣：將多數類不放回縮減至與少數類 1:1
        sub_maj = rng.choice(idx_maj, size=n_min, replace=False)
        sel_idx = np.concatenate([sub_maj, idx_min])
        rng.shuffle(sel_idx)
        return X_mat[sel_idx], y[sel_idx]

    if strategy == "smote":
        # 標準 SMOTE：於少數類樣本與其 k=5 同類近鄰間進行線性內插合成
        # x_new = x_i + lambda * (x_zi - x_i), lambda ~ Uniform(0, 1)
        X_min = X_mat[idx_min]
        n_to_gen = n_maj - n_min
        k_neighbors = min(5, n_min - 1)
        nn = NearestNeighbors(n_neighbors=k_neighbors + 1, n_jobs=n_jobs)
        nn.fit(X_min)
        _, indices = nn.kneighbors(X_min)

        base_choice = rng.integers(0, n_min, size=n_to_gen)
        neighbor_slot = rng.integers(1, k_neighbors + 1, size=n_to_gen)
        neighbor_choice = indices[base_choice, neighbor_slot]
        lam = rng.uniform(0.0, 1.0, size=(n_to_gen, 1))

        X_syn = X_min[base_choice] + lam * (X_min[neighbor_choice] - X_min[base_choice])
        X_res = np.vstack([X_mat, X_syn])
        y_res = np.concatenate([y, np.ones(n_to_gen, dtype=int)])
        perm = rng.permutation(len(y_res))
        return X_res[perm], y_res[perm]

    raise ValueError(f"不支援的重抽樣策略：{strategy}")


def evaluate_imbalance_strategy(
    model_family: str,
    strategy_key: str,
    strategy_label: str,
    X_all: pd.DataFrame,
    y_all: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    n_jobs: int,
    apply_dedup: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """於固定 5 折 StratifiedGroupKFold 評估單一不平衡處置策略，回傳指標與 OOF 機率。"""
    oof_probs = np.zeros(len(y_all), dtype=float)
    pr_list: list[float] = []
    roc_list: list[float] = []
    brier_list: list[float] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
        X_tr = X_all.iloc[tr_idx].copy()
        y_tr = y_all[tr_idx].copy()
        X_va = X_all.iloc[va_idx].copy()
        y_va = y_all[va_idx]

        # 僅於訓練折內測試次生去重與衝突排除 (驗證折嚴格不動)
        if apply_dedup:
            X_tr, y_tr = apply_in_fold_dedup_and_conflict_drop(X_tr, y_tr)

        # 依模型家族於訓練折獨立擬合前處理與特徵工程管線
        if model_family == "LR":
            prep = build_fe_linear_pipeline(random_state=seed, use_pca=False)
        else:
            prep = build_fe_tree_pipeline(random_state=seed)

        X_tr_mat = np.asarray(prep.fit_transform(X_tr, y_tr), dtype=float)
        X_va_mat = np.asarray(prep.transform(X_va), dtype=float)

        # 嚴格於訓練折編碼矩陣內執行重抽樣
        X_fit, y_fit = resample_in_fold(
            X_tr_mat,
            y_tr,
            strategy=strategy_key,
            seed=seed + fold_idx * 17,
            n_jobs=n_jobs,
        )

        # 建置分類器 (依策略決定是否啟用 class_weight)
        if model_family == "LR":
            cw = "balanced" if strategy_key == "class_weight" else None
            clf: Any = LogisticRegression(
                class_weight=cw,
                alpha=2.0,
                max_iter=1000,
                random_state=seed,
            )
        else:
            cw = "balanced_subsample" if strategy_key == "class_weight" else None
            clf = RandomForestClassifier(
                n_estimators=120,
                max_depth=10,
                min_samples_leaf=5,
                class_weight=cw,
                n_jobs=n_jobs,
                random_state=seed,
            )

        clf.fit(X_fit, y_fit)
        va_prob = clf.predict_proba(X_va_mat)[:, 1]
        oof_probs[va_idx] = va_prob

        pr_list.append(float(average_precision_score(y_va, va_prob)))
        roc_list.append(float(roc_auc_score(y_va, va_prob)))
        brier_list.append(float(brier_score_loss(y_va, va_prob)))

    summary = {
        "Model": model_family,
        "Strategy": strategy_label,
        "CV_PR_AUC": round(float(np.mean(pr_list)), 4),
        "PR_AUC_Std": round(float(np.std(pr_list)), 4),
        "CV_ROC_AUC": round(float(np.mean(roc_list)), 4),
        "CV_Brier": round(float(np.mean(brier_list)), 4),
        "Mean_Pred_Prob": round(float(np.mean(oof_probs)), 4),
    }
    return summary, oof_probs


def plot_fig1_strategy_comparison(res_df: pd.DataFrame, out_path: Path) -> None:
    """圖 1：5 種不平衡處置策略之 PR-AUC (左) 與 Brier Score (右) 雙指標對照圖。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    strategies = res_df["Strategy"].unique().tolist()
    x = np.arange(len(strategies))
    width = 0.36

    lr_df = res_df[res_df["Model"] == "LR"].set_index("Strategy").reindex(strategies)
    rf_df = res_df[res_df["Model"] == "RF"].set_index("Strategy").reindex(strategies)

    # 左圖：PR-AUC (越高越佳)
    b1 = axes[0].bar(x - width / 2, lr_df["CV_PR_AUC"], width, label="Logistic Regression", color="#457B9D")
    b2 = axes[0].bar(x + width / 2, rf_df["CV_PR_AUC"], width, label="Random Forest", color="#2A9D8F")
    for bars in (b1, b2):
        for bar in bars:
            h = float(bar.get_height())
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.005,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(strategies, rotation=18, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, float(res_df["CV_PR_AUC"].max()) * 1.22)
    axes[0].set_ylabel("5-Fold CV PR-AUC (Higher is Better)")
    axes[0].set_title("Primary Metric: PR-AUC by Imbalance Strategy", fontsize=10.5)
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # 右圖：Brier Score (越低越佳，直觀暴露機率校準偏移)
    b3 = axes[1].bar(x - width / 2, lr_df["CV_Brier"], width, label="Logistic Regression", color="#E76F51")
    b4 = axes[1].bar(x + width / 2, rf_df["CV_Brier"], width, label="Random Forest", color="#F4A261")
    for bars in (b3, b4):
        for bar in bars:
            h = float(bar.get_height())
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.004,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(strategies, rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, float(res_df["CV_Brier"].max()) * 1.22)
    axes[1].set_ylabel("5-Fold CV Brier Score (Lower is Better)")
    axes[1].set_title("Calibration Quality: Brier Score Shift Warning", fontsize=10.5)
    axes[1].legend(loc="upper left", fontsize=8.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Fig 1 (03-05). Imbalance Handling Efficacy & Calibration Shift (5-Fold CV)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig2_calibration_shift(
    y_true: np.ndarray,
    rf_oof_map: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """圖 2：平均預測機率偏移量 (左) 與隨機森林折外機率校準曲線 (右)。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    true_rate = float(np.mean(y_true))

    # 左圖：各策略平均預測機率 vs. 真實正類先驗 (14.00%)
    labels = list(rf_oof_map.keys())
    mean_probs = [float(np.mean(rf_oof_map[k])) for k in labels]
    bar_colors = ["#2A9D8F" if abs(p - true_rate) < 0.05 else "#E63946" for p in mean_probs]

    bars = axes[0].barh(labels[::-1], mean_probs[::-1], color=bar_colors[::-1], alpha=0.9)
    axes[0].axvline(
        true_rate,
        color="#1D3557",
        linestyle="--",
        linewidth=1.6,
        label=f"True Base Rate ({true_rate:.4f})",
    )
    for bar, val in zip(bars, mean_probs[::-1]):
        axes[0].text(
            val + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(0.0, max(mean_probs) * 1.25)
    axes[0].set_xlabel("Mean OOF Predicted Probability P(y=1)")
    axes[0].set_title("Predicted Probability Shift vs. True Prior (RF)", fontsize=10.5)
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    # 右圖：校準曲線 (Reliability Diagram)
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    palette = ["#2A9D8F", "#457B9D", "#E76F51", "#F4A261", "#9B5DE5"]
    for (name, probs), color in zip(rf_oof_map.items(), palette):
        frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=10, strategy="quantile")
        axes[1].plot(mean_pred, frac_pos, marker="o", linewidth=1.6, color=color, label=name)

    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Observed Positive Fraction")
    axes[1].set_title("OOF Reliability Diagram (Calibration Shift Evidence)", fontsize=10.5)
    axes[1].legend(loc="upper left", fontsize=8.0)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("Fig 2 (03-05). Probability Calibration Shift Under Resampling & Weighting", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_pre_training_sanity_audit() -> None:
    """執行 03-05 訓練前資料健全性複檢與類別不平衡處置對照實驗。"""
    cfg = load_config()
    seed = set_global_seed(int(cfg["reproducibility"]["random_seed"]))
    n_jobs = int(cfg.get("compute", {}).get("n_jobs", 2))

    paths_cfg = cfg["paths"]
    processed_rel = (
        paths_cfg.get("processed_data")
        or paths_cfg.get("processed_dir")
        or "data/processed"
    )
    outputs_rel = paths_cfg.get("outputs") or paths_cfg.get("outputs_dir") or "outputs"
    figures_rel = paths_cfg.get("figures") or paths_cfg.get("figures_dir") or "outputs/figures"

    processed_dir = resolve_path(processed_rel)
    outputs_dir = resolve_path(outputs_rel)
    figures_dir = resolve_path(figures_rel)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    target_col = str(cfg["data"]["target_col"])
    group_col = str(cfg["data"]["group_col"])
    cv_folds = int(cfg["split"].get("cv_folds", 5))

    # 嚴格僅載入訓練／驗證集，絕不觸碰 data/processed/test_sealed/
    train_path = processed_dir / "train_val.parquet"
    train_df = (
        pd.read_parquet(train_path)
        if train_path.exists()
        else pd.read_csv(processed_dir / "train_val.csv", encoding="utf-8")
    )

    X_all = train_df[BASE_FEATURE_COLS].copy()
    y_all = train_df[target_col].to_numpy(dtype=int)
    groups_all = train_df[group_col].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    cv_splits = list(sgkf.split(X_all, y_all, groups=groups_all))

    # ------------------------------------------------------------------
    # 1. 次生重複與標籤衝突複檢 (針對 03-04 特徵工程後之特徵空間)
    # ------------------------------------------------------------------
    fe_builder = DomainFeatureBuilder()
    X_fe_df = fe_builder.fit_transform(X_all, y_all)
    fe_check_cols = [*BASE_FEATURE_COLS, *ALL_ENGINEERED_COLS]
    dup_audit = audit_secondary_duplicates(X_fe_df, y_all, fe_check_cols)

    # 對照測試：訓練折內執行去重與衝突排除 vs. 保留原訓練折 (以 RF Unweighted 檢驗)
    rf_raw_summary, _ = evaluate_imbalance_strategy(
        "RF",
        "unweighted",
        "Unweighted (Raw)",
        X_all,
        y_all,
        cv_splits,
        seed,
        n_jobs,
        apply_dedup=False,
    )
    rf_dedup_summary, _ = evaluate_imbalance_strategy(
        "RF",
        "unweighted",
        "Unweighted + InFold_Dedup",
        X_all,
        y_all,
        cv_splits,
        seed,
        n_jobs,
        apply_dedup=True,
    )
    dedup_compare_df = pd.DataFrame([rf_raw_summary, rf_dedup_summary])

    # ------------------------------------------------------------------
    # 2. 類別不平衡 5 大處置策略系統對照 (演算法層級優先 vs. 折內重抽樣)
    # ------------------------------------------------------------------
    strategy_specs = [
        ("unweighted", "1. Unweighted (Prior)"),
        ("class_weight", "2. Class Weight (Bal)"),
        ("ros", "3. In-Fold ROS (1:1)"),
        ("rus", "4. In-Fold RUS (1:1)"),
        ("smote", "5. In-Fold SMOTE (1:1)"),
    ]

    eval_rows: list[dict[str, Any]] = []
    rf_oof_map: dict[str, np.ndarray] = {}

    for model_family in ("LR", "RF"):
        for s_key, s_label in strategy_specs:
            summary, oof_probs = evaluate_imbalance_strategy(
                model_family=model_family,
                strategy_key=s_key,
                strategy_label=s_label,
                X_all=X_all,
                y_all=y_all,
                cv_splits=cv_splits,
                seed=seed,
                n_jobs=n_jobs,
                apply_dedup=False,
            )
            eval_rows.append(summary)
            if model_family == "RF":
                rf_oof_map[s_label] = oof_probs

    eval_df = pd.DataFrame(eval_rows)

    # ------------------------------------------------------------------
    # 3. 繪製 2 張對照圖表 (效度與校準偏移實證)
    # ------------------------------------------------------------------
    fig1_path = figures_dir / "03_05_fig1_imbalance_strategy_comparison.png"
    fig2_path = figures_dir / "03_05_fig2_calibration_shift_check.png"
    plot_fig1_strategy_comparison(eval_df, fig1_path)
    plot_fig2_calibration_shift(y_all, rf_oof_map, fig2_path)

    # ------------------------------------------------------------------
    # 4. 自動輸出完整報告至 outputs/03_05_sanity_imbalance_report.md
    # ------------------------------------------------------------------
    report_path = outputs_dir / "03_05_sanity_imbalance_report.md"
    true_rate = float(np.mean(y_all))

    md_lines = [
        "# 階段 3 (03-05) 訓練前資料健全性複檢與不平衡處置自動報告",
        "",
        "> 本報告由 `src/pre_training_sanity.py` 嚴格限定於訓練／驗證集 (`n = 13,604`) 透過 5 折 `StratifiedGroupKFold` 自動產出；所有去重與重抽樣操作僅於各訓練折內執行，驗證折維持真實不平衡分佈 (`14.00%`)，全程零觸碰獨立封存測試集。",
        "",
        "## 1. 特徵工程後次生重複與標籤衝突複檢 (訓練集 `n = 13,604`)",
        "",
        "| 複檢項目 | 實測筆數 / 組數 | 佔訓練集比例 |",
        "| --- | :---: | :---: |",
        f"| 完全同質重複列 (`x` 與 `y` 皆相同) | `{dup_audit['exact_same_xy_dups']}` 筆 (`{dup_audit['homo_dup_groups']}` 組) | `{dup_audit['exact_same_xy_dups']/dup_audit['total_rows']*100:.3f}%` |",
        f"| 標籤衝突群組 (`x` 相同但 `y` 不同) | `{dup_audit['conflict_rows']}` 筆 (`{dup_audit['conflict_groups']}` 組) | `{dup_audit['conflict_rows']/dup_audit['total_rows']*100:.3f}%` |",
        "",
        "### 訓練折內去重與衝突排除效度對照 (Random Forest Unweighted)",
        "",
        dataframe_to_markdown(dedup_compare_df),
        "",
        "## 2. 類別不平衡 5 大處置策略對照 (演算法層級 vs. 折內資料層級重抽樣)",
        "",
        f"- 訓練集真實正類先驗機率：`P(y = 1) = {true_rate:.4f}` (`14.00%`，類別比 `6.14 : 1`，屬中度不平衡)",
        "- 評估原則：主要指標 `CV_PR_AUC` (越高越佳)、校準診斷指標 `CV_Brier` (越低越佳)、平均預測機率 `Mean_Pred_Prob` (越接近 `0.1400` 代表越無先驗偏移)",
        "",
        dataframe_to_markdown(eval_df),
        "",
        "## 3. 產出視覺化圖表",
        "",
        f"1. `{figures_rel}/03_05_fig1_imbalance_strategy_comparison.png` — 不平衡處置策略之 PR-AUC 與 Brier Score 對照圖",
        f"2. `{figures_rel}/03_05_fig2_calibration_shift_check.png` — 平均預測機率偏移與折外校準曲線 (Reliability Diagram)",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 5. 終端機精簡不折行摘要 (寬度 <= 78 字元)
    # ------------------------------------------------------------------
    print("=" * 76)
    print("階段 3 (03-05) 訓練前健全性複檢與不平衡處置精簡摘要")
    print("=" * 76)
    print(f"分析母體 (嚴格限訓練集) : {len(y_all):,} 筆 | 真實正類先驗: {true_rate:.4f} (14.00%)")
    print(
        f"次生同質重複 (x,y 同)   : {dup_audit['exact_same_xy_dups']} 筆 "
        f"({dup_audit['homo_dup_groups']} 組)"
    )
    print(
        f"次生標籤衝突 (x同, y異) : {dup_audit['conflict_rows']} 筆 "
        f"({dup_audit['conflict_groups']} 組)"
    )
    print(
        f"折內去重/排衝突影響(RF) : PR-AUC {rf_raw_summary['CV_PR_AUC']:.4f} -> "
        f"{rf_dedup_summary['CV_PR_AUC']:.4f}"
    )
    print("-" * 76)
    print("[5 折 StratifiedGroupKFold 不平衡策略對照 (驗證折維持 14.00% 真實分佈)]")
    print(
        eval_df[
            ["Model", "Strategy", "CV_PR_AUC", "CV_ROC_AUC", "CV_Brier", "Mean_Pred_Prob"]
        ].to_string(index=False)
    )
    print("-" * 76)
    print(f"完整報告已輸出 : {outputs_rel}/03_05_sanity_imbalance_report.md")
    print(f"2 張圖表已輸出 : {figures_rel}/03_05_fig1..fig2.png")
    print("03-05 訓練前健全性複檢與不平衡評估完成 (全程零觸碰 test_sealed/)。")


if __name__ == "__main__":
    try:
        run_pre_training_sanity_audit()
    except Exception as exc:
        print(f"[ERROR] 03-05 訓練前健全性複檢失敗：{exc}")
        raise