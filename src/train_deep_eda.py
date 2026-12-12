"""階段 3 (03-02) 訓練集深度探索性資料分析腳本 (Training Set Deep EDA)。

功能說明：
1. 嚴格遵守防資料外洩邊界：
   - 僅唯讀載入 data/processed/train_val.parquet (13,604 筆)。
   - 絕對不讀取 data/processed/test_sealed/ 內任何測試集資料。
2. 單變量分佈與資料缺陷診斷：
   - 連續數值特徵：五數摘要、平均數、標準差、IQR、偏態、峰度與 1.5xIQR 離群界限計數。
   - 離散類別特徵：基數評估、頻率分佈與出現率 < 1% 稀有類別盤點。
   - 缺失機制檢視 (baths 缺失組 vs. 非缺失組差異) 與補值基準記錄。
3. 多變量關聯與多重共線性檢定：
   - 計算 Pearson 與 Spearman 相關矩陣，標記 |r| > 0.85 之高相關特徵對。
   - 以 scikit-learn 線性迴歸計算各數值特徵之 VIF (標記 VIF > 10)。
   - 以卡方獨立性檢定與 Cramér's V 評估類別特徵間相依程度。
4. 特徵與目標 (X--y) 關聯挖掘與預測力初篩：
   - 數值特徵依 is_high_risk (0 vs. 1) 比較中位數／平均數，輔以 Welch t-test 與 Mann-Whitney U。
   - 類別特徵計算各類別高風險率 (mean(y)) 與卡方檢定 p-value。
   - 計算全體 14 項特徵對目標之互資訊量 (Mutual Information, MI) 排序。
5. 雙軌輸出與視覺化素材：
   - 終端機顯示精簡不折行摘要。
   - 完整量化表格報告輸出至 outputs/03_02_train_eda_report.md。
   - 產出 5 張研究報告探索圖表至 outputs/figures/03_02_fig1..fig5.png。
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LinearRegression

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


def load_train_val_dataset(processed_dir: Path) -> pd.DataFrame:
    """載入訓練／驗證集 (優先讀取 Parquet，若無則讀取 CSV)。"""
    parquet_path = processed_dir / "train_val.parquet"
    csv_path = processed_dir / "train_val.csv"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path, encoding="utf-8")
    raise FileNotFoundError(
        f"找不到訓練／驗證集檔案：{parquet_path} 或 {csv_path}，請先執行 src.clean_and_split。"
    )


def compute_vif_table(df_num: pd.DataFrame) -> pd.DataFrame:
    """不依賴 statsmodels，使用線性迴歸計算各數值特徵之變異數膨脹因子 (VIF)。"""
    # 僅供診斷性 VIF 計算：於訓練集副本內以訓練集中位數暫補極少數 NaN
    work_df = df_num.copy()
    for col in work_df.columns:
        if work_df[col].isna().any():
            work_df[col] = work_df[col].fillna(work_df[col].median())

    vif_rows: list[dict[str, object]] = []
    cols = list(work_df.columns)
    for col in cols:
        other_cols = [c for c in cols if c != col]
        X_other = work_df[other_cols].to_numpy(dtype=float)
        y_col = work_df[col].to_numpy(dtype=float)

        reg = LinearRegression()
        reg.fit(X_other, y_col)
        r2 = float(reg.score(X_other, y_col))
        vif_val = np.inf if r2 >= 0.999999 else 1.0 / (1.0 - r2)
        vif_rows.append(
            {
                "Feature": col,
                "R2_with_Others": round(r2, 4),
                "VIF": round(vif_val, 2) if np.isfinite(vif_val) else "inf",
                "High_VIF_Flag": "HIGH (>10)" if vif_val > 10.0 else "OK",
            }
        )

    return pd.DataFrame(vif_rows).sort_values("R2_with_Others", ascending=False).reset_index(drop=True)


def compute_cramers_v(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """計算兩類別欄位之卡方檢定 p-value 與 Cramér's V 相依係數。"""
    ct = pd.crosstab(x, y)
    chi2, p_val, _, _ = stats.chi2_contingency(ct)
    n = ct.to_numpy().sum()
    min_dim = min(ct.shape) - 1
    if n == 0 or min_dim <= 0:
        return 0.0, 1.0
    cramers_v = float(np.sqrt(chi2 / (n * min_dim)))
    return cramers_v, float(p_val)


def plot_fig1_numeric_distributions(df: pd.DataFrame, num_cols: list[str], out_path: Path) -> None:
    """圖 1：訓練集 9 項連續數值特徵分佈圖 (直方圖 + KDE，極端右偏採 P99 視窗以利閱讀)。"""
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 9.5))
    axes_flat = axes.ravel()
    skew_clip_cols = {"price", "minimum_nights", "calculated_host_listings_count"}

    for ax, col in zip(axes_flat, num_cols):
        s = df[col].dropna()
        skew_val = float(s.skew())
        if col in skew_clip_cols:
            upper = float(s.quantile(0.99))
            plot_s = s[s <= upper]
            title_suffix = f" (<=P99={upper:.0f}, skew={skew_val:.2f})"
        else:
            plot_s = s
            title_suffix = f" (skew={skew_val:.2f})"

        sns.histplot(plot_s, bins=30, kde=True, color="#457B9D", ax=ax, edgecolor="white")
        ax.set_title(f"{col}{title_suffix}", fontsize=9.5)
        ax.set_xlabel("")
        ax.set_ylabel("Count", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Fig 1 (03-02). Training Set Univariate Numeric Distributions (n = 13,604)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig2_categorical_distributions(df: pd.DataFrame, out_path: Path) -> None:
    """圖 2：訓練集離散類別特徵頻率分配圖 (含 Top 15 細分社區與 1% 稀有線)。"""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    n_train = len(df)
    one_pct_line = n_train * 0.01

    low_card_cols = [
        ("neighbourhood_group", "Borough (neighbourhood_group)", axes[0, 0]),
        ("room_type", "Room Type (room_type)", axes[0, 1]),
        ("license", "License Status (license)", axes[1, 0]),
    ]
    for col, title, ax in low_card_cols:
        vc = df[col].value_counts()
        bars = ax.bar(vc.index.astype(str), vc.values, color="#2A9D8F", width=0.58)
        ax.axhline(one_pct_line, color="#E63946", linestyle="--", linewidth=1.2, label="1% Rare Line")
        for bar, v in zip(bars, vc.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + vc.max() * 0.02,
                f"{v:,}\n({v/n_train*100:.1f}%)",
                ha="center",
                fontsize=8,
            )
        ax.set_ylim(0, vc.max() * 1.2)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Listing Count")
        ax.tick_params(axis="x", labelsize=8.5)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    # 右下：前 15 大細分社區
    ax_nb = axes[1, 1]
    top_nb = df["neighbourhood"].value_counts().head(15).iloc[::-1]
    ax_nb.barh(top_nb.index, top_nb.values, color="#264653")
    ax_nb.axvline(one_pct_line, color="#E63946", linestyle="--", linewidth=1.2, label="1% Rare Threshold")
    ax_nb.set_title("Top 15 Neighbourhoods (Total Unique in Train)", fontsize=10)
    ax_nb.set_xlabel("Listing Count")
    ax_nb.tick_params(axis="y", labelsize=8)
    ax_nb.legend(loc="lower right", fontsize=8)
    ax_nb.grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Fig 2 (03-02). Training Set Categorical Frequency Distributions", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig3_correlation_heatmaps(
    pearson_corr: pd.DataFrame,
    spearman_corr: pd.DataFrame,
    out_path: Path,
) -> None:
    """圖 3：訓練集數值特徵 Pearson 與 Spearman 相關矩陣熱力圖。"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    mask = np.triu(np.ones_like(pearson_corr, dtype=bool), k=1)

    sns.heatmap(
        pearson_corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        annot_kws={"size": 7.5},
        ax=axes[0],
    )
    axes[0].set_title("Pearson Correlation (Linear)", fontsize=11)
    axes[0].tick_params(axis="x", rotation=40, labelsize=8.5)
    axes[0].tick_params(axis="y", labelsize=8.5)

    sns.heatmap(
        spearman_corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        annot_kws={"size": 7.5},
        ax=axes[1],
    )
    axes[1].set_title("Spearman Correlation (Monotonic)", fontsize=11)
    axes[1].tick_params(axis="x", rotation=40, labelsize=8.5)
    axes[1].tick_params(axis="y", labelsize=8.5)

    fig.suptitle("Fig 3 (03-02). Training Set Numeric Feature Correlation Heatmaps", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig4_target_numeric_boxplots(df: pd.DataFrame, target_col: str, out_path: Path) -> None:
    """圖 4：關鍵數值特徵對目標類別 (is_high_risk: 0 vs 1) 分組盒鬚圖。"""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8))
    plot_specs = [
        ("price", "log1p(price)", True),
        ("minimum_nights", "log1p(minimum_nights)", True),
        ("calculated_host_listings_count", "log1p(host_listings_count)", True),
        ("availability_365", "availability_365 (Days)", False),
        ("latitude", "latitude", False),
        ("longitude", "longitude", False),
    ]

    plot_df = df.copy()
    plot_df["_risk_label"] = plot_df[target_col].map({0: "Low Risk (0)", 1: "High Risk (1)"})
    palette = {"Low Risk (0)": "#4C9F70", "High Risk (1)": "#E63946"}

    for ax, (col, ylabel, use_log1p) in zip(axes.ravel(), plot_specs):
        y_vals = np.log1p(plot_df[col]) if use_log1p else plot_df[col]
        temp_df = pd.DataFrame({"Risk": plot_df["_risk_label"], "Value": y_vals})
        sns.boxplot(
            data=temp_df,
            x="Risk",
            y="Value",
            hue="Risk",
            palette=palette,
            legend=False,
            width=0.5,
            fliersize=2,
            ax=ax,
        )
        ax.set_title(f"{col} by Risk Class", fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Fig 4 (03-02). Key Numeric Features vs. Target Class (Training Set Only)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig5_target_categorical_and_mi(
    df: pd.DataFrame,
    target_col: str,
    mi_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """圖 5：類別特徵高風險率對照圖 (左) 與全特徵 Mutual Information 排序圖 (右)。"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    base_rate = float(df[target_col].mean() * 100.0)

    # 左圖：關鍵低基數類別特徵各組高風險率 (%)
    cat_summary_rows: list[tuple[str, float, int]] = []
    for col in ["neighbourhood_group", "room_type", "license"]:
        grp = df.groupby(col)[target_col].agg(["mean", "count"]).sort_values("mean", ascending=False)
        for cat_val, row in grp.iterrows():
            cat_summary_rows.append((f"{col}: {cat_val}", float(row["mean"] * 100.0), int(row["count"])))

    cat_plot_df = pd.DataFrame(cat_summary_rows, columns=["Category", "Risk_Rate_%", "Count"])
    cat_plot_df = cat_plot_df.iloc[::-1].reset_index(drop=True)

    colors = ["#E63946" if r > base_rate else "#457B9D" for r in cat_plot_df["Risk_Rate_%"]]
    bars = axes[0].barh(cat_plot_df["Category"], cat_plot_df["Risk_Rate_%"], color=colors)
    axes[0].axvline(
        base_rate,
        color="#1D3557",
        linestyle="--",
        linewidth=1.5,
        label=f"Train Base Rate ({base_rate:.2f}%)",
    )
    for bar, r in zip(bars, cat_plot_df["Risk_Rate_%"]):
        axes[0].text(r + 0.4, bar.get_y() + bar.get_height() / 2, f"{r:.1f}%", va="center", fontsize=8)

    axes[0].set_xlim(0, max(cat_plot_df["Risk_Rate_%"]) * 1.18)
    axes[0].set_xlabel("High Risk Rate (%)")
    axes[0].set_title("High Risk Rate by Categorical Subgroups", fontsize=10.5)
    axes[0].tick_params(axis="y", labelsize=8.5)
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    # 右圖：Mutual Information (MI) 預測力初篩排序
    mi_plot = mi_df.iloc[::-1].copy()
    bars_mi = axes[1].barh(mi_plot["Feature"], mi_plot["MI_Score"], color="#2A9D8F")
    for bar, v in zip(bars_mi, mi_plot["MI_Score"]):
        axes[1].text(v + mi_plot["MI_Score"].max() * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8)

    axes[1].set_xlim(0, mi_plot["MI_Score"].max() * 1.2)
    axes[1].set_xlabel("Mutual Information Score (nats)")
    axes[1].set_title("Mutual Information Ranking vs. is_high_risk", fontsize=10.5)
    axes[1].tick_params(axis="y", labelsize=8.5)
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    fig.suptitle("Fig 5 (03-02). Subgroup Risk Rates & Mutual Information Screening (Training Set)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_train_deep_eda() -> None:
    """執行 03-02 訓練集深度探索性資料分析。"""
    cfg = load_config()
    seed = set_global_seed(int(cfg["reproducibility"]["random_seed"]))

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

    # 嚴格僅載入訓練／驗證集，絕不觸碰 test_sealed/
    train_df = load_train_val_dataset(processed_dir)
    n_train = len(train_df)
    pos_cnt = int(train_df[target_col].sum())
    pos_rate = float(train_df[target_col].mean() * 100.0)

    num_cols = [
        "latitude",
        "longitude",
        "price",
        "minimum_nights",
        "calculated_host_listings_count",
        "availability_365",
        "bedrooms",
        "beds",
        "baths",
    ]
    cat_cols = ["neighbourhood_group", "neighbourhood", "room_type", "license", "is_studio"]
    all_feature_cols = [*num_cols, *cat_cols]

    # ------------------------------------------------------------------
    # 1. 單變量診斷：連續數值特徵 (五數摘要、偏態、峰度、IQR 離群界限)
    # ------------------------------------------------------------------
    num_stats_rows: list[dict[str, object]] = []
    for col in num_cols:
        s = train_df[col].dropna()
        q1 = float(s.quantile(0.25))
        med = float(s.quantile(0.50))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        outlier_cnt = int(((s < lower_fence) | (s > upper_fence)).sum())
        skew_val = float(s.skew())
        kurt_val = float(s.kurt())

        if skew_val > 1.0:
            plan = "log1p / Power + Robust/Std"
            imp_ref = f"Median ({med:.2f})"
        elif abs(skew_val) <= 0.5:
            plan = "StandardScaler"
            imp_ref = f"Mean ({float(s.mean()):.2f})"
        else:
            plan = "RobustScaler / Tree-native"
            imp_ref = f"Median ({med:.2f})"

        num_stats_rows.append(
            {
                "Feature": col,
                "Missing": int(train_df[col].isna().sum()),
                "Mean": round(float(s.mean()), 3),
                "Std": round(float(s.std()), 3),
                "Min": round(float(s.min()), 3),
                "Q1": round(q1, 3),
                "Median": round(med, 3),
                "Q3": round(q3, 3),
                "Max": round(float(s.max()), 3),
                "IQR": round(iqr, 3),
                "Skew": round(skew_val, 2),
                "Kurt": round(kurt_val, 2),
                "IQR_Outliers": outlier_cnt,
                "Outlier_%": round(outlier_cnt / len(s) * 100.0, 2),
                "Suggested_Transform": plan,
                "Impute_Ref": imp_ref,
            }
        )
    num_stats_df = pd.DataFrame(num_stats_rows)

    # ------------------------------------------------------------------
    # 2. 單變量診斷：離散類別特徵 (基數與 <1% 稀有類別)
    # ------------------------------------------------------------------
    cat_stats_rows: list[dict[str, object]] = []
    for col in cat_cols:
        vc = train_df[col].value_counts(dropna=False)
        freq = vc / n_train
        rare_cats = freq[freq < 0.01]
        n_unique = int(len(vc))
        enc_plan = "One-Hot (<=10)" if n_unique <= 10 else "Rare->Other + Freq/Target Enc (>10)"
        top_cat = f"{vc.index[0]} ({freq.iloc[0]*100:.1f}%)"
        cat_stats_rows.append(
            {
                "Feature": col,
                "Nunique_Train": n_unique,
                "Top_Category": top_cat,
                "Rare_Cats_<1%": int(len(rare_cats)),
                "Rare_Rows_%": round(float(rare_cats.sum() * 100.0), 2),
                "Encoding_Plan": enc_plan,
            }
        )
    cat_stats_df = pd.DataFrame(cat_stats_rows)

    # ------------------------------------------------------------------
    # 3. 缺失機制診斷 (檢視訓練集中 baths 缺失樣本特性)
    # ------------------------------------------------------------------
    baths_na_mask = train_df["baths"].isna()
    baths_na_cnt = int(baths_na_mask.sum())
    if baths_na_cnt > 0:
        baths_na_risk = float(train_df.loc[baths_na_mask, target_col].mean() * 100.0)
        baths_ok_risk = float(train_df.loc[~baths_na_mask, target_col].mean() * 100.0)
        baths_na_rooms = train_df.loc[baths_na_mask, "room_type"].value_counts().to_dict()
    else:
        baths_na_risk = 0.0
        baths_ok_risk = pos_rate
        baths_na_rooms = {}

    # ------------------------------------------------------------------
    # 4. 多變量關聯與多重共線性檢定 (Pearson, Spearman, VIF, Cramér's V)
    # ------------------------------------------------------------------
    pearson_corr = train_df[num_cols].corr(method="pearson")
    spearman_corr = train_df[num_cols].corr(method="spearman")

    high_corr_pairs: list[dict[str, object]] = []
    for c1, c2 in combinations(num_cols, 2):
        r_p = float(pearson_corr.loc[c1, c2])
        r_s = float(spearman_corr.loc[c1, c2])
        if abs(r_p) > 0.50 or abs(r_s) > 0.50:
            high_corr_pairs.append(
                {
                    "Feature_1": c1,
                    "Feature_2": c2,
                    "Pearson_r": round(r_p, 3),
                    "Spearman_rho": round(r_s, 3),
                    "Collinear_Flag": "ALERT (>0.85)" if (abs(r_p) > 0.85 or abs(r_s) > 0.85) else "Moderate",
                }
            )
    high_corr_df = pd.DataFrame(high_corr_pairs)

    vif_df = compute_vif_table(train_df[num_cols])

    cat_assoc_rows: list[dict[str, object]] = []
    for c1, c2 in combinations(["neighbourhood_group", "room_type", "license", "is_studio"], 2):
        cv, pval = compute_cramers_v(train_df[c1], train_df[c2])
        cat_assoc_rows.append(
            {
                "Cat_1": c1,
                "Cat_2": c2,
                "Cramers_V": round(cv, 4),
                "Chi2_p_value": f"{pval:.2e}",
            }
        )
    cat_assoc_df = pd.DataFrame(cat_assoc_rows).sort_values("Cramers_V", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 5. 特徵與目標 (X--y) 關聯挖掘與 Mutual Information 排序
    # ------------------------------------------------------------------
    num_target_rows: list[dict[str, object]] = []
    for col in num_cols:
        g0 = train_df.loc[train_df[target_col] == 0, col].dropna()
        g1 = train_df.loc[train_df[target_col] == 1, col].dropna()
        _, t_pval = stats.ttest_ind(g0, g1, equal_var=False)
        _, u_pval = stats.mannwhitneyu(g0, g1, alternative="two-sided")
        num_target_rows.append(
            {
                "Feature": col,
                "Median_y0": round(float(g0.median()), 3),
                "Median_y1": round(float(g1.median()), 3),
                "Mean_y0": round(float(g0.mean()), 3),
                "Mean_y1": round(float(g1.mean()), 3),
                "Welch_t_p": f"{t_pval:.2e}",
                "MannWhitney_p": f"{u_pval:.2e}",
            }
        )
    num_target_df = pd.DataFrame(num_target_rows)

    cat_target_rows: list[dict[str, object]] = []
    for col in cat_cols:
        cv, pval = compute_cramers_v(train_df[col], train_df[target_col])
        grp = train_df.groupby(col)[target_col].agg(["mean", "count"])
        # 篩選樣本數 >= 30 之類別呈現最高與最低風險率，避免極小樣本誤導
        grp_stable = grp[grp["count"] >= 30]
        if not grp_stable.empty:
            max_cat = grp_stable["mean"].idxmax()
            min_cat = grp_stable["mean"].idxmin()
            range_txt = (
                f"Max: {max_cat} ({grp_stable.loc[max_cat, 'mean']*100:.1f}%) | "
                f"Min: {min_cat} ({grp_stable.loc[min_cat, 'mean']*100:.1f}%)"
            )
        else:
            range_txt = "N/A"
        cat_target_rows.append(
            {
                "Feature": col,
                "Cramers_V_vs_y": round(cv, 4),
                "Chi2_p_value": f"{pval:.2e}",
                "Subgroup_Risk_Span (n>=30)": range_txt,
            }
        )
    cat_target_df = pd.DataFrame(cat_target_rows).sort_values("Cramers_V_vs_y", ascending=False).reset_index(drop=True)

    # Mutual Information 排序 (僅於訓練集內估算，類別欄先做整數編碼並標記 discrete_features)
    mi_work = train_df[all_feature_cols].copy()
    discrete_mask: list[bool] = []
    for col in all_feature_cols:
        if col in num_cols:
            if mi_work[col].isna().any():
                mi_work[col] = mi_work[col].fillna(mi_work[col].median())
            discrete_mask.append(False)
        else:
            mi_work[col] = mi_work[col].astype("category").cat.codes
            discrete_mask.append(True)

    mi_scores = mutual_info_classif(
        mi_work.to_numpy(dtype=float),
        train_df[target_col].to_numpy(dtype=int),
        discrete_features=discrete_mask,
        random_state=seed,
    )
    mi_df = (
        pd.DataFrame({"Feature": all_feature_cols, "MI_Score": np.round(mi_scores, 5)})
        .sort_values("MI_Score", ascending=False)
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------------
    # 6. 繪製 5 張研究報告探索性圖表 (僅使用訓練集)
    # ------------------------------------------------------------------
    plot_fig1_numeric_distributions(train_df, num_cols, figures_dir / "03_02_fig1_numeric_distributions.png")
    plot_fig2_categorical_distributions(train_df, figures_dir / "03_02_fig2_categorical_distributions.png")
    plot_fig3_correlation_heatmaps(pearson_corr, spearman_corr, figures_dir / "03_02_fig3_correlation_heatmaps.png")
    plot_fig4_target_numeric_boxplots(train_df, target_col, figures_dir / "03_02_fig4_target_numeric_boxplots.png")
    plot_fig5_target_categorical_and_mi(train_df, target_col, mi_df, figures_dir / "03_02_fig5_target_categorical_mi.png")

    # ------------------------------------------------------------------
    # 7. 輸出完整 Markdown 報告至 outputs/03_02_train_eda_report.md
    # ------------------------------------------------------------------
    report_path = outputs_dir / "03_02_train_eda_report.md"
    high_corr_md = (
        dataframe_to_markdown(high_corr_df)
        if not high_corr_df.empty
        else "無任何特徵對之 |Pearson r| 或 |Spearman rho| > 0.50。"
    )

    md_lines = [
        "# 階段 3 (03-02) 訓練集深度探索性資料分析自動報告",
        "",
        "> 本報告由 `src/train_deep_eda.py` 嚴格限定於 `data/processed/train_val.parquet` (`n = 13,604`) 執行產出，未觸碰任何獨立測試集資料。",
        "",
        "## 1. 訓練集母體與缺失機制診斷摘要",
        "",
        "| 項目 | 訓練集實測數值 |",
        "| --- | --- |",
        f"| 訓練集樣本數 | `{n_train:,}` 筆 |",
        f"| 訓練集正類 (`{target_col} = 1`) 筆數 (佔比) | `{pos_cnt:,}` 筆 (`{pos_rate:.2f}%`) |",
        f"| 訓練集 `baths` 缺失筆數 (佔比) | `{baths_na_cnt}` 筆 (`{baths_na_cnt/n_train*100:.3f}%`) |",
        f"| `baths` 缺失組 vs. 非缺失組高風險率 | `{baths_na_risk:.2f}%` vs. `{baths_ok_risk:.2f}%` |",
        f"| `baths` 缺失樣本房型分佈 | `{baths_na_rooms}` |",
        "",
        "## 2. 連續數值特徵單變量診斷 (五數摘要、偏態、峰度與 1.5xIQR 離群統計)",
        "",
        dataframe_to_markdown(num_stats_df),
        "",
        "## 3. 離散類別特徵基數與稀有類別 (<1%) 診斷",
        "",
        dataframe_to_markdown(cat_stats_df),
        "",
        "## 4. 多重共線性與特徵相依性檢定",
        "",
        "### 4.1 數值特徵高相關特徵對 (|r| > 0.50 或警戒 > 0.85)",
        "",
        high_corr_md,
        "",
        "### 4.2 數值特徵變異數膨脹因子 (VIF，警戒門檻 > 10)",
        "",
        dataframe_to_markdown(vif_df),
        "",
        "### 4.3 類別特徵相依性 (卡方檢定與 Cramér's V)",
        "",
        dataframe_to_markdown(cat_assoc_df),
        "",
        "## 5. 特徵與目標變數 (X--y) 關聯挖掘",
        "",
        "### 5.1 數值特徵依目標分組比較 (Welch t-test & Mann-Whitney U)",
        "",
        dataframe_to_markdown(num_target_df),
        "",
        "### 5.2 類別特徵與目標關聯度 (Cramér's V 與次群體高風險率跨度)",
        "",
        dataframe_to_markdown(cat_target_df),
        "",
        "### 5.3 全體 14 項特徵 Mutual Information (MI) 預測力初篩排序",
        "",
        dataframe_to_markdown(mi_df),
        "",
        "## 6. 產出之研究報告探索性視覺化圖表清單",
        "",
        f"1. `{figures_rel}/03_02_fig1_numeric_distributions.png` — 連續數值特徵單變量分佈 (直方圖 + KDE)",
        f"2. `{figures_rel}/03_02_fig2_categorical_distributions.png` — 離散類別特徵頻率分佈與 1% 稀有警戒線",
        f"3. `{figures_rel}/03_02_fig3_correlation_heatmaps.png` — 數值特徵 Pearson 與 Spearman 相關熱力圖",
        f"4. `{figures_rel}/03_02_fig4_target_numeric_boxplots.png` — 關鍵數值特徵對目標類別分組盒鬚圖",
        f"5. `{figures_rel}/03_02_fig5_target_categorical_mi.png` — 類別次群體高風險率對照與 MI 排序圖",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 8. 終端機精簡不折行摘要輸出 (寬度 <= 78 字元)
    # ------------------------------------------------------------------
    right_skewed = num_stats_df[num_stats_df["Skew"] > 1.0]["Feature"].tolist()
    high_vif_cols = vif_df[vif_df["High_VIF_Flag"] != "OK"]["Feature"].tolist()
    alert_corr_cnt = (
        int((high_corr_df["Collinear_Flag"] == "ALERT (>0.85)").sum())
        if not high_corr_df.empty
        else 0
    )

    print("=" * 76)
    print("階段 3 (03-02) 訓練集深度探索性資料分析 (Deep EDA) 精簡摘要")
    print("=" * 76)
    print(f"分析母體 (嚴格限訓練集) : {n_train:,} 筆 | 正類佔比: {pos_rate:.2f}% ({pos_cnt:,} 筆)")
    print(f"嚴重右偏特徵 (Skew>1)   : {len(right_skewed)} 項 ({', '.join(right_skewed)})")
    print(f"baths 缺失數 (訓練集)   : {baths_na_cnt} 筆 (缺失組風險率 {baths_na_risk:.1f}% vs {baths_ok_risk:.1f}%)")
    print(f"共線性警報 (|r|>0.85)   : {alert_corr_cnt} 對 | VIF > 10 特徵數: {len(high_vif_cols)} ({high_vif_cols})")
    print("-" * 76)
    print("[Mutual Information 預測力初篩前 8 名]")
    print(mi_df.head(8).to_string(index=False))
    print("-" * 76)
    print("[類別特徵基數與 <1% 稀有類別概況]")
    print(cat_stats_df[["Feature", "Nunique_Train", "Rare_Cats_<1%", "Rare_Rows_%"]].to_string(index=False))
    print("-" * 76)
    print(f"完整報告已輸出 : {outputs_rel}/03_02_train_eda_report.md")
    print(f"5 張探索圖輸出 : {figures_rel}/03_02_fig1..fig5.png")
    print("03-02 訓練集深度 EDA 完成 (全程零觸碰 test_sealed/)。")


if __name__ == "__main__":
    try:
        run_train_deep_eda()
    except Exception as exc:
        print(f"[ERROR] 03-02 訓練集深度 EDA 失敗：{exc}")
        raise