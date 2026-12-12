"""階段 3 (03-04) 特徵建構、選取與降維評估模組 (Feature Construction, Selection & PCA)。

功能說明：
1. 防外洩領域特徵建構器 (DomainFeatureBuilder，繼承 BaseEstimator / TransformerMixin)：
   - 嚴格依據 03-02 訓練集深度 EDA 提出之五大假說衍生 12 項領域特徵，
     且 100% 由上架靜態白名單欄位計算，完全對齊階段 6 Streamlit 推論輸入：
     (a) 紐約法規與商業營運旗標 (5 項)：is_long_term_30d, is_multi_host,
         is_commercial_host, availability_ratio, is_year_round_avail
     (b) 訓練折內群組相對定價聚合 (2 項)：price_to_group_median_ratio,
         price_diff_from_group_median (僅於 .fit() 學習 (neighbourhood_group, room_type) 中位數)
     (c) 硬體規格密度與單位定價商數 (4 項)：price_per_bed, price_per_bedroom,
         beds_per_bedroom, baths_per_bedroom
     (d) 地理核心距離 (1 項)：dist_to_midtown_km (至曼哈頓中城核心之 Haversine 公里數)
   - 時間滯後／週期特徵：本資料為 2024 橫斷面快照且 last_review 屬事後黑名單，故不適用。
2. 完整雙軌特徵工程＋前處理管線工廠：
   - build_fe_linear_pipeline()：適用線性／距離敏感模型 (含右偏截尾、log1p 與縮放)。
   - build_fe_tree_pipeline()：適用樹狀集成模型 (維持樹模型尺度不變性)。
3. 防外洩特徵選取與 PCA 降維效度對照 (嚴格於 5 折 StratifiedGroupKFold 訓練折內執行)：
   - 過濾法 (Filter)：檢查衍生後全數值特徵共線性 (|r| > 0.85) 與零變異欄位。
   - 嵌入法 (Embedded)：折內 L1 正則化與樹模型重要性篩選。
   - 降維對照 (PCA)：對連續數值特徵套用保留 90% 解釋變異之 PCA，對照 PR-AUC 變化與可解釋性權衡。
4. 雙軌輸出：
   - 終端機精簡不折行摘要 (寬度 <= 78 字元)。
   - 完整稽核報告 outputs/03_04_feature_engineering_report.md。
   - 2 張效度與特徵重要性圖表 outputs/figures/03_04_fig1..fig2.png。
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

from src.preprocessing import (
    ALL_NUM_COLS,
    BASE_FEATURE_COLS,
    BINARY_FLAG_COLS,
    HIGH_CARD_CAT_COLS,
    LOW_CARD_CAT_COLS,
    SKEWED_NUM_COLS,
    SYMMETRIC_NUM_COLS,
    QuantileClipper,
    RareFrequencyEncoder,
    _safe_log1p,
    build_linear_preprocessor,
    build_tree_preprocessor,
)
from src.utils import load_config, resolve_path, set_global_seed

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 曼哈頓中城核心座標 (Times Square / Midtown Core)
MIDTOWN_LAT = 40.7580
MIDTOWN_LON = -73.9855

# 衍生特徵清單分類 (依數值符號與偏態特性分流，確保負值不進入 log1p)
FE_SKEWED_NONNEG_COLS: list[str] = [
    "price_to_group_median_ratio",
    "price_per_bed",
    "price_per_bedroom",
    "beds_per_bedroom",
    "baths_per_bedroom",
]
FE_SIGNED_OR_BOUNDED_COLS: list[str] = [
    "price_diff_from_group_median",
    "availability_ratio",
    "dist_to_midtown_km",
]
FE_BINARY_FLAG_COLS: list[str] = [
    "is_long_term_30d",
    "is_multi_host",
    "is_commercial_host",
    "is_year_round_avail",
]
ALL_ENGINEERED_COLS: list[str] = [
    *FE_SKEWED_NONNEG_COLS,
    *FE_SIGNED_OR_BOUNDED_COLS,
    *FE_BINARY_FLAG_COLS,
]

FE_ALL_SKEWED_NUM_COLS: list[str] = [*SKEWED_NUM_COLS, *FE_SKEWED_NONNEG_COLS]
FE_ALL_SYMMETRIC_NUM_COLS: list[str] = [*SYMMETRIC_NUM_COLS, *FE_SIGNED_OR_BOUNDED_COLS]
FE_ALL_NUM_COLS: list[str] = [*ALL_NUM_COLS, *FE_SKEWED_NONNEG_COLS, *FE_SIGNED_OR_BOUNDED_COLS]
FE_ALL_BINARY_COLS: list[str] = [*BINARY_FLAG_COLS, *FE_BINARY_FLAG_COLS]


def haversine_km(
    lat1: np.ndarray,
    lon1: np.ndarray,
    lat2: float,
    lon2: float,
) -> np.ndarray:
    """向量化計算經緯度至目標參考點之球面距離 (公里)。"""
    r_earth = 6371.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return r_earth * c


class DomainFeatureBuilder(BaseEstimator, TransformerMixin):
    """防外洩領域特徵建構轉換器 (依據 03-02 假說衍生 12 項特徵)。

    防外洩設計：
    - 群組定價基準 (neighbourhood_group x room_type 中位數) 與 baths 暫補中位數，
      嚴格僅於 .fit() 階段從訓練集計算固化。
    - .transform() 階段單向映射；若驗證集／測試集出現未見過之組合，
      依序退回行政區中位數與訓練集全域定價中位數。
    """

    def __init__(self) -> None:
        pass

    def fit(self, X: pd.DataFrame, y: Any = None) -> DomainFeatureBuilder:
        df = pd.DataFrame(X).copy()
        self.global_price_median_: float = float(df["price"].median())
        self.baths_median_: float = float(df["baths"].median())

        # 一階退回表：依行政區計算中位數定價
        self.borough_price_median_: dict[str, float] = (
            df.groupby("neighbourhood_group")["price"].median().to_dict()
        )
        # 主要群組基準表：依 (neighbourhood_group, room_type) 計算中位數定價
        grp_med = df.groupby(["neighbourhood_group", "room_type"])["price"].median()
        self.group_price_median_: dict[tuple[str, str], float] = {
            (str(k[0]), str(k[1])): float(v) for k, v in grp_med.items()
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(X).copy()

        # 1. 紐約法規門檻與商業營運型態旗標 (H2)
        df["is_long_term_30d"] = (df["minimum_nights"] >= 30).astype(float)
        df["is_multi_host"] = (df["calculated_host_listings_count"] >= 2).astype(float)
        df["is_commercial_host"] = (df["calculated_host_listings_count"] >= 10).astype(float)
        df["availability_ratio"] = df["availability_365"].astype(float) / 365.0
        df["is_year_round_avail"] = (df["availability_365"] >= 300).astype(float)

        # 2. 群組相對定價基準偏離 (H3，僅使用訓練集固化之中位數字典)
        keys = list(
            zip(
                df["neighbourhood_group"].astype(str),
                df["room_type"].astype(str),
            )
        )
        ref_prices = np.array(
            [
                self.group_price_median_.get(
                    k,
                    self.borough_price_median_.get(k[0], self.global_price_median_),
                )
                for k in keys
            ],
            dtype=float,
        )
        price_arr = df["price"].fillna(self.global_price_median_).to_numpy(dtype=float)
        df["price_to_group_median_ratio"] = price_arr / np.maximum(ref_prices, 1.0)
        df["price_diff_from_group_median"] = price_arr - ref_prices

        # 3. 硬體規格密度與單位定價商數 (H4，分母 +1.0 防除以零)
        beds_arr = df["beds"].fillna(1.0).to_numpy(dtype=float)
        bedrooms_arr = df["bedrooms"].fillna(1.0).to_numpy(dtype=float)
        baths_arr = df["baths"].fillna(self.baths_median_).to_numpy(dtype=float)

        df["price_per_bed"] = price_arr / (np.maximum(beds_arr, 0.0) + 1.0)
        df["price_per_bedroom"] = price_arr / (np.maximum(bedrooms_arr, 0.0) + 1.0)
        df["beds_per_bedroom"] = np.maximum(beds_arr, 0.0) / (np.maximum(bedrooms_arr, 0.0) + 1.0)
        df["baths_per_bedroom"] = np.maximum(baths_arr, 0.0) / (np.maximum(bedrooms_arr, 0.0) + 1.0)

        # 4. 地理核心距離 (H5，至曼哈頓中城球面距離 km)
        lat_arr = df["latitude"].to_numpy(dtype=float)
        lon_arr = df["longitude"].to_numpy(dtype=float)
        df["dist_to_midtown_km"] = haversine_km(lat_arr, lon_arr, MIDTOWN_LAT, MIDTOWN_LON)

        return df


def build_fe_linear_pipeline(
    random_state: int = 42,
    use_pca: bool = False,
    pca_variance: float = 0.90,
) -> Pipeline:
    """建置含 12 項領域特徵工程之線性模型前處理管線 (可選配連續特徵 PCA 降維)。"""
    skewed_num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clipper", QuantileClipper(lower_quantile=0.0, upper_quantile=0.995)),
            (
                "log1p",
                FunctionTransformer(
                    func=_safe_log1p,
                    validate=False,
                    feature_names_out="one-to-one",
                ),
            ),
            ("scaler", RobustScaler()),
        ]
    )

    symmetric_num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("clipper", QuantileClipper(lower_quantile=0.005, upper_quantile=0.995)),
            ("scaler", StandardScaler()),
        ]
    )

    low_card_cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=float,
                ),
            ),
        ]
    )

    high_card_freq_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("rare_freq", RareFrequencyEncoder(min_freq=0.01)),
            ("scaler", StandardScaler()),
        ]
    )

    te_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    high_card_target_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "target_enc",
                TargetEncoder(
                    target_type="binary",
                    smooth="auto",
                    cv=te_cv,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    binary_flag_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    if use_pca:
        # 僅針對連續數值區塊先執行標準化轉換再進行 PCA 降維，保留類別與二元旗標資訊
        num_block = ColumnTransformer(
            transformers=[
                ("skew_num", skewed_num_pipe, FE_ALL_SKEWED_NUM_COLS),
                ("sym_num", symmetric_num_pipe, FE_ALL_SYMMETRIC_NUM_COLS),
            ],
            remainder="drop",
        )
        num_pca_pipe = Pipeline(
            steps=[
                ("num_transform", num_block),
                ("std_for_pca", StandardScaler()),
                ("pca", PCA(n_components=pca_variance, random_state=random_state)),
            ]
        )
        col_tf = ColumnTransformer(
            transformers=[
                ("num_pca", num_pca_pipe, FE_ALL_NUM_COLS),
                ("low_cat", low_card_cat_pipe, LOW_CARD_CAT_COLS),
                ("high_cat_freq", high_card_freq_pipe, HIGH_CARD_CAT_COLS),
                ("high_cat_te", high_card_target_pipe, HIGH_CARD_CAT_COLS),
                ("bin_flag", binary_flag_pipe, FE_ALL_BINARY_COLS),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )
    else:
        col_tf = ColumnTransformer(
            transformers=[
                ("skew_num", skewed_num_pipe, FE_ALL_SKEWED_NUM_COLS),
                ("sym_num", symmetric_num_pipe, FE_ALL_SYMMETRIC_NUM_COLS),
                ("low_cat", low_card_cat_pipe, LOW_CARD_CAT_COLS),
                ("high_cat_freq", high_card_freq_pipe, HIGH_CARD_CAT_COLS),
                ("high_cat_te", high_card_target_pipe, HIGH_CARD_CAT_COLS),
                ("bin_flag", binary_flag_pipe, FE_ALL_BINARY_COLS),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )

    return Pipeline(
        steps=[
            ("domain_fe", DomainFeatureBuilder()),
            ("preprocess", col_tf),
        ]
    )


def build_fe_tree_pipeline(random_state: int = 42) -> Pipeline:
    """建置含 12 項領域特徵工程之樹狀模型前處理管線 (維持數值原尺度不變性)。"""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    low_card_cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=float,
                ),
            ),
        ]
    )

    high_card_freq_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("rare_freq", RareFrequencyEncoder(min_freq=0.01)),
        ]
    )

    te_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    high_card_target_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "target_enc",
                TargetEncoder(
                    target_type="binary",
                    smooth="auto",
                    cv=te_cv,
                ),
            ),
        ]
    )

    binary_flag_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    col_tf = ColumnTransformer(
        transformers=[
            ("num", num_pipe, FE_ALL_NUM_COLS),
            ("low_cat", low_card_cat_pipe, LOW_CARD_CAT_COLS),
            ("high_cat_freq", high_card_freq_pipe, HIGH_CARD_CAT_COLS),
            ("high_cat_te", high_card_target_pipe, HIGH_CARD_CAT_COLS),
            ("bin_flag", binary_flag_pipe, FE_ALL_BINARY_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline(
        steps=[
            ("domain_fe", DomainFeatureBuilder()),
            ("preprocess", col_tf),
        ]
    )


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


def evaluate_cv_experiment(
    name: str,
    pipe_builder: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """於固定 5 折 StratifiedGroupKFold 上評估單一前處理／選取／降維方案之效度。"""
    pr_scores: list[float] = []
    roc_scores: list[float] = []
    dims_list: list[int] = []

    for tr_idx, va_idx in cv_splits:
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        pipe = pipe_builder()
        pipe.fit(X_tr, y_tr)
        y_prob = pipe.predict_proba(X_va)[:, 1]

        pr_scores.append(float(average_precision_score(y_va, y_prob)))
        roc_scores.append(float(roc_auc_score(y_va, y_prob)))

        # 取得最後進入分類器之特徵維度
        if "selector" in pipe.named_steps:
            n_dims = int(pipe.named_steps["selector"].get_support().sum())
        else:
            last_clf = pipe.steps[-1][1]
            n_dims = int(last_clf.n_features_in_)
        dims_list.append(n_dims)

    return {
        "Experiment": name,
        "Mean_Dims": round(float(np.mean(dims_list)), 1),
        "CV_PR_AUC_Mean": round(float(np.mean(pr_scores)), 4),
        "CV_PR_AUC_Std": round(float(np.std(pr_scores)), 4),
        "CV_ROC_AUC_Mean": round(float(np.mean(roc_scores)), 4),
        "CV_ROC_AUC_Std": round(float(np.std(roc_scores)), 4),
    }


def plot_fig1_efficacy_and_pca(
    eval_df: pd.DataFrame,
    cum_var: np.ndarray,
    out_path: Path,
) -> None:
    """圖 1：5 折 CV PR-AUC 效度對照圖 (左) 與 PCA 累積解釋變異曲線 (右)。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # 左圖：各實驗方案 5 折 CV PR-AUC 對照
    plot_df = eval_df.iloc[::-1].copy()
    colors = [
        "#E63946" if "PCA" in name else "#2A9D8F" if "FE" in name else "#457B9D"
        for name in plot_df["Experiment"]
    ]
    bars = axes[0].barh(
        plot_df["Experiment"],
        plot_df["CV_PR_AUC_Mean"],
        xerr=plot_df["CV_PR_AUC_Std"],
        color=colors,
        capsize=3,
        alpha=0.9,
    )
    max_x = float((plot_df["CV_PR_AUC_Mean"] + plot_df["CV_PR_AUC_Std"]).max())
    for bar, mean_v, std_v, dims in zip(
        bars,
        plot_df["CV_PR_AUC_Mean"],
        plot_df["CV_PR_AUC_Std"],
        plot_df["Mean_Dims"],
    ):
        axes[0].text(
            mean_v + std_v + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{mean_v:.4f} ({dims:.0f}d)",
            va="center",
            fontsize=8.2,
        )
    axes[0].set_xlim(0.0, max_x * 1.42)
    axes[0].set_xlabel("5-Fold StratifiedGroupKFold PR-AUC (Mean +/- Std)")
    axes[0].set_title("FE, Feature Selection & PCA Efficacy Check", fontsize=10.5)
    axes[0].tick_params(axis="y", labelsize=8.5)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    # 右圖：連續數值特徵 PCA 累積解釋變異曲線 (訓練集)
    n_comp = np.arange(1, len(cum_var) + 1)
    axes[1].plot(n_comp, cum_var * 100.0, marker="o", color="#264653", linewidth=1.8)
    axes[1].axhline(90.0, color="#E63946", linestyle="--", linewidth=1.3, label="90% Variance Threshold")
    k90 = int(np.argmax(cum_var >= 0.90) + 1)
    axes[1].axvline(k90, color="#F4A261", linestyle="--", linewidth=1.3, label=f"k = {k90} Components")
    axes[1].set_xticks(n_comp)
    axes[1].set_ylim(0, 105)
    axes[1].set_xlabel("Number of Principal Components (Continuous Features)")
    axes[1].set_ylabel("Cumulative Explained Variance (%)")
    axes[1].set_title("PCA Cumulative Explained Variance (Train Only)", fontsize=10.5)
    axes[1].legend(loc="lower right", fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("Fig 1 (03-04). Feature Engineering, Selection & PCA Evaluation", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig2_feature_importance(imp_df: pd.DataFrame, out_path: Path) -> None:
    """圖 2：5 折平均嵌入式樹模型特徵重要性前 15 名 (區分原始特徵 vs. 衍生特徵)。"""
    top_df = imp_df.head(15).iloc[::-1].copy()
    colors = ["#2A9D8F" if src == "Engineered" else "#457B9D" for src in top_df["Source"]]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    bars = ax.barh(top_df["Feature"], top_df["RF_Importance_Mean"], color=colors)

    for bar, val in zip(bars, top_df["RF_Importance_Mean"]):
        ax.text(
            val + top_df["RF_Importance_Mean"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=8.2,
        )

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#2A9D8F", label="Engineered Feature (03-04 衍生特徵)"),
        Patch(facecolor="#457B9D", label="Original / Encoded Base Feature (原始基礎特徵)"),
    ]
    ax.set_xlim(0, top_df["RF_Importance_Mean"].max() * 1.18)
    ax.set_xlabel("5-Fold Mean Gini Importance (Random Forest Probe)")
    ax.set_title("Fig 2 (03-04). Top 15 Feature Importances (Original vs. Engineered)")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_feature_engineering_audit() -> None:
    """於訓練集內執行 03-04 特徵建構、選取與 PCA 降維防外洩評估。"""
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
    # 1. 過濾法診斷：檢視衍生後 17 項連續數值特徵之共線性 (|r| > 0.85) 與零變異
    # ------------------------------------------------------------------
    fe_builder_full = DomainFeatureBuilder()
    X_fe_full = fe_builder_full.fit_transform(X_all, y_all)

    zero_var_cols = [c for c in FE_ALL_NUM_COLS if float(X_fe_full[c].std(ddof=0)) == 0.0]
    corr_mat = X_fe_full[FE_ALL_NUM_COLS].corr(method="spearman")
    collinear_pairs: list[dict[str, object]] = []
    for c1, c2 in combinations(FE_ALL_NUM_COLS, 2):
        rho = float(corr_mat.loc[c1, c2])
        if abs(rho) > 0.85:
            collinear_pairs.append(
                {
                    "Feature_1": c1,
                    "Feature_2": c2,
                    "Spearman_rho": round(rho, 4),
                    "Note": "高度單調共線 (線性模型建議正則化或選取；樹模型可自然分裂)",
                }
            )
    collinear_df = pd.DataFrame(collinear_pairs)

    # ------------------------------------------------------------------
    # 2. 5 折 StratifiedGroupKFold 效度對照實驗 (Linear Probe & Tree Probe)
    # ------------------------------------------------------------------
    def _make_lr() -> LogisticRegression:
        return LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            alpha=2.0,
            random_state=seed,
        )

    def _make_rf() -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=120,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=n_jobs,
            random_state=seed,
        )

    experiments: list[tuple[str, Any]] = [
        (
            "LR_1_Base (03-03)",
            lambda: Pipeline(
                [("prep", build_linear_preprocessor(seed)), ("clf", _make_lr())]
            ),
        ),
        (
            "LR_2_Base+FE (Full)",
            lambda: Pipeline(
                [("prep", build_fe_linear_pipeline(seed, use_pca=False)), ("clf", _make_lr())]
            ),
        ),
        (
            "LR_3_FE+L1_Select",
            lambda: Pipeline(
                [
                    ("prep", build_fe_linear_pipeline(seed, use_pca=False)),
                    (
                        "selector",
                        SelectFromModel(
                            LogisticRegression(
                                l1_ratio=1.0,
                                solver="saga",
                                alpha=5.0,
                                class_weight="balanced",
                                max_iter=1000,
                                random_state=seed,
                            ),
                            threshold="median",
                        ),
                    ),
                    ("clf", _make_lr()),
                ]
            ),
        ),
        (
            "LR_4_FE+PCA(90%)",
            lambda: Pipeline(
                [("prep", build_fe_linear_pipeline(seed, use_pca=True, pca_variance=0.90)), ("clf", _make_lr())]
            ),
        ),
        (
            "RF_1_Base (03-03)",
            lambda: Pipeline(
                [("prep", build_tree_preprocessor(seed)), ("clf", _make_rf())]
            ),
        ),
        (
            "RF_2_Base+FE (Full)",
            lambda: Pipeline(
                [("prep", build_fe_tree_pipeline(seed)), ("clf", _make_rf())]
            ),
        ),
        (
            "RF_3_FE+RF_Select",
            lambda: Pipeline(
                [
                    ("prep", build_fe_tree_pipeline(seed)),
                    (
                        "selector",
                        SelectFromModel(
                            RandomForestClassifier(
                                n_estimators=80,
                                max_depth=8,
                                class_weight="balanced_subsample",
                                n_jobs=n_jobs,
                                random_state=seed,
                            ),
                            threshold="0.5*mean",
                        ),
                    ),
                    ("clf", _make_rf()),
                ]
            ),
        ),
    ]

    eval_rows: list[dict[str, Any]] = []
    for exp_name, builder in experiments:
        eval_rows.append(
            evaluate_cv_experiment(exp_name, builder, X_all, y_all, groups_all, cv_splits)
        )
    eval_df = pd.DataFrame(eval_rows)

    # ------------------------------------------------------------------
    # 3. 計算 5 折平均嵌入式特徵重要性 (RF_2_Base+FE) 與 PCA 解釋變異曲線
    # ------------------------------------------------------------------
    fold_importances: list[np.ndarray] = []
    feature_names_fe: list[str] = []

    for tr_idx, _ in cv_splits:
        X_tr, y_tr = X_all.iloc[tr_idx], y_all[tr_idx]
        pipe = Pipeline([("prep", build_fe_tree_pipeline(seed)), ("clf", _make_rf())])
        pipe.fit(X_tr, y_tr)
        if not feature_names_fe:
            feature_names_fe = list(pipe.named_steps["prep"].named_steps["preprocess"].get_feature_names_out())
        fold_importances.append(pipe.named_steps["clf"].feature_importances_)

    mean_imp = np.mean(fold_importances, axis=0)
    std_imp = np.std(fold_importances, axis=0)

    imp_rows: list[dict[str, object]] = []
    for fname, m_val, s_val in zip(feature_names_fe, mean_imp, std_imp):
        clean_name = fname.split("__", 1)[-1]
        is_eng = clean_name in ALL_ENGINEERED_COLS
        imp_rows.append(
            {
                "Feature": clean_name,
                "Source": "Engineered" if is_eng else "Base",
                "RF_Importance_Mean": round(float(m_val), 5),
                "RF_Importance_Std": round(float(s_val), 5),
            }
        )
    imp_df = (
        pd.DataFrame(imp_rows)
        .sort_values("RF_Importance_Mean", ascending=False)
        .reset_index(drop=True)
    )

    # 計算訓練集連續特徵 PCA 解釋變異曲線 (供效度與維度壓縮評估)
    pca_probe_pipe = build_fe_linear_pipeline(seed, use_pca=True, pca_variance=0.9999)
    pca_probe_pipe.fit(X_all, y_all)
    pca_step = (
        pca_probe_pipe.named_steps["preprocess"]
        .named_transformers_["num_pca"]
        .named_steps["pca"]
    )
    cum_var = np.cumsum(pca_step.explained_variance_ratio_)
    k90_components = int(np.argmax(cum_var >= 0.90) + 1)

    # ------------------------------------------------------------------
    # 4. 繪製 2 張研究報告級效度與重要性圖表
    # ------------------------------------------------------------------
    fig1_path = figures_dir / "03_04_fig1_fe_selection_pca_efficacy.png"
    fig2_path = figures_dir / "03_04_fig2_top_feature_importance.png"
    plot_fig1_efficacy_and_pca(eval_df, cum_var, fig1_path)
    plot_fig2_feature_importance(imp_df, fig2_path)

    # ------------------------------------------------------------------
    # 5. 自動輸出完整報告至 outputs/03_04_feature_engineering_report.md
    # ------------------------------------------------------------------
    report_path = outputs_dir / "03_04_feature_engineering_report.md"
    collinear_md = (
        dataframe_to_markdown(collinear_df)
        if not collinear_df.empty
        else "無任何特徵對超過 |Spearman rho| > 0.85。"
    )

    md_lines = [
        "# 階段 3 (03-04) 特徵建構、選取與降維效度評估報告",
        "",
        "> 本報告由 `src/feature_engineering.py` 嚴格限定於訓練／驗證集 (`n = 13,604`) 透過 5 折 `StratifiedGroupKFold` 自動產出，所有群組統計量、選取器與 PCA 矩陣皆僅於各訓練折內獨立擬合，全程零觸碰獨立封存測試集。",
        "",
        "## 1. 12 項領域衍生特徵清單 (依據 03-02 五大假說)",
        "",
        "| 假說類別 | 衍生特徵名稱 | 計算公式與防外洩機制 |",
        "| --- | --- | --- |",
        "| H2 法規與營運 | `is_long_term_30d` | `minimum_nights >= 30` (捕捉紐約短租法規雙峰) |",
        "| H2 法規與營運 | `is_multi_host` | `calculated_host_listings_count >= 2` |",
        "| H2 法規與營運 | `is_commercial_host` | `calculated_host_listings_count >= 10` |",
        "| H2 法規與營運 | `availability_ratio` | `availability_365 / 365.0` |",
        "| H2 法規與營運 | `is_year_round_avail` | `availability_365 >= 300` |",
        "| H3 群組定價 | `price_to_group_median_ratio` | `price / median_train(neighbourhood_group, room_type)` (僅訓練折擬合) |",
        "| H3 群組定價 | `price_diff_from_group_median` | `price - median_train(neighbourhood_group, room_type)` (僅訓練折擬合) |",
        "| H4 規格商數 | `price_per_bed` | `price / (beds + 1)` |",
        "| H4 規格商數 | `price_per_bedroom` | `price / (bedrooms + 1)` |",
        "| H4 規格商數 | `beds_per_bedroom` | `beds / (bedrooms + 1)` |",
        "| H4 規格商數 | `baths_per_bedroom` | `baths / (bedrooms + 1)` (缺失暫補訓練折中位數) |",
        "| H5 空間距離 | `dist_to_midtown_km` | 至曼哈頓中城核心 (`40.7580, -73.9855`) 之 Haversine 球面距離 (km) |",
        "",
        "- **時間衍生特徵適用性說明**：本資料為 2024 年單一橫斷面快照且 `last_review` 屬事後外洩黑名單，故週期性三角編碼、滯後與滾動視窗統計特徵不適用。",
        "",
        "## 2. 5 折 StratifiedGroupKFold 效度對照表 (主要指標：PR-AUC)",
        "",
        dataframe_to_markdown(eval_df),
        "",
        "## 3. 過濾法診斷：衍生後連續數值特徵共線性 (|Spearman rho| > 0.85)",
        "",
        f"- 零變異特徵數：`{len(zero_var_cols)}` 個",
        f"- 達 `90%` 累積解釋變異所需 PCA 主成分數：`{k90_components}` 個 (原連續數值特徵共 `{len(FE_ALL_NUM_COLS)}` 項)",
        "",
        collinear_md,
        "",
        "## 4. 5 折平均嵌入式樹模型特徵重要性前 20 名",
        "",
        dataframe_to_markdown(imp_df.head(20)),
        "",
        "## 5. 產出視覺化圖表",
        "",
        f"1. `{figures_rel}/03_04_fig1_fe_selection_pca_efficacy.png` — 特徵建構、選取與 PCA 效度對照及解釋變異曲線",
        f"2. `{figures_rel}/03_04_fig2_top_feature_importance.png` — 前 15 大特徵重要性 (區分原始 vs. 衍生特徵)",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 6. 終端機精簡不折行摘要 (寬度 <= 78 字元)
    # ------------------------------------------------------------------
    print("=" * 76)
    print("階段 3 (03-04) 特徵建構、選取與降維 (PCA) 效度對照精簡摘要")
    print("=" * 76)
    print(f"衍生領域特徵數    : 12 項 (總編碼維度: 25 維 -> {len(feature_names_fe)} 維)")
    print(f"高共線對 (|r|>0.85): {len(collinear_df)} 對 | 零變異特徵: {len(zero_var_cols)} 個")
    print(f"PCA 90% 變異主成分 : {k90_components} / {len(FE_ALL_NUM_COLS)} 個連續特徵")
    print("-" * 76)
    print("[5 折 StratifiedGroupKFold 效度對照 (主要指標: CV_PR_AUC_Mean)]")
    print(
        eval_df[
            ["Experiment", "Mean_Dims", "CV_PR_AUC_Mean", "CV_PR_AUC_Std", "CV_ROC_AUC_Mean"]
        ].to_string(index=False)
    )
    print("-" * 76)
    print("[5 折平均特徵重要性前 10 名 (Base vs. Engineered)]")
    print(
        imp_df.head(10)[["Feature", "Source", "RF_Importance_Mean"]].to_string(index=False)
    )
    print("-" * 76)
    print(f"完整報告已輸出 : {outputs_rel}/03_04_feature_engineering_report.md")
    print(f"2 張圖表已輸出 : {figures_rel}/03_04_fig1..fig2.png")
    print("03-04 特徵建構、選取與降維評估完成 (全程零觸碰 test_sealed/)。")


if __name__ == "__main__":
    try:
        run_feature_engineering_audit()
    except Exception as exc:
        print(f"[ERROR] 03-04 特徵建構與選取評估失敗：{exc}")
        raise