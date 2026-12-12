"""階段 3 (03-03) 防外洩統計型清洗與資料轉換模組 (Leakage-Free Preprocessing)。

功能說明：
1. 嚴格落實單向擬合鐵律 (Fit on Train Fold Only, Transform on Val/Test)：
   - 所有跨樣本統計量 (中位數補值、百分位截尾門檻、縮放參數、頻率表與平滑目標編碼)
     皆封裝於 scikit-learn BaseEstimator / TransformerMixin 與 ColumnTransformer 中。
2. 雙軌演算法適配管線工廠：
   - build_linear_preprocessor()：適用線性／距離敏感模型 (含截尾、log1p 與縮放)。
   - build_tree_preprocessor()：適用樹狀集成模型 (維持數值原尺度，僅補值與類別編碼)。
3. 類別編碼特例與防維度爆炸設計：
   - room_type 完整保留 4 類 (不將高風險率 35.6% 之 Hotel room 併入 Other)。
   - 高基數 neighbourhood (214 類) 採雙軌安全編碼：訓練折頻率編碼 (含 <1% 稀有標記)
     ＋ scikit-learn 原生折外平滑目標編碼 (TargetEncoder)。
4. 內建 5 折 StratifiedGroupKFold 防外洩自檢：
   - 僅唯讀載入 data/processed/train_val.parquet，絕不觸碰 data/processed/test_sealed/。
   - 驗證零 NaN/inf、筆數守恆、跨折欄位維度一致與未知類別容錯，
     並產出 outputs/03_03_preprocessing_audit.md 與偏態改善對照圖。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

from src.utils import (
    assert_feature_columns_match,
    assert_row_count_match,
    load_config,
    resolve_path,
    set_global_seed,
)

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 依 03-02 訓練集深度 EDA 鎖定之特徵分組清冊
SKEWED_NUM_COLS: list[str] = [
    "price",
    "minimum_nights",
    "calculated_host_listings_count",
    "bedrooms",
    "beds",
    "baths",
]
SYMMETRIC_NUM_COLS: list[str] = [
    "latitude",
    "longitude",
    "availability_365",
]
ALL_NUM_COLS: list[str] = [*SKEWED_NUM_COLS, *SYMMETRIC_NUM_COLS]
LOW_CARD_CAT_COLS: list[str] = [
    "neighbourhood_group",
    "room_type",
    "license",
]
HIGH_CARD_CAT_COLS: list[str] = [
    "neighbourhood",
]
BINARY_FLAG_COLS: list[str] = [
    "is_studio",
]
BASE_FEATURE_COLS: list[str] = [
    *ALL_NUM_COLS,
    *LOW_CARD_CAT_COLS,
    *HIGH_CARD_CAT_COLS,
    *BINARY_FLAG_COLS,
]


def _safe_log1p(x: np.ndarray) -> np.ndarray:
    """對非負數值陣列執行安全 log1p 轉換 (先以 0 作為下界防呆)。"""
    arr = np.asarray(x, dtype=float)
    return np.log1p(np.clip(arr, a_min=0.0, a_max=None))


class QuantileClipper(BaseEstimator, TransformerMixin):
    """防外洩分位數截尾轉換器 (Winsorization / Clipping)。

    僅於 .fit() 階段從訓練集計算各欄位之上下分位數門檻，
    於 .transform() 階段單向將超出範圍之極端值壓平，不刪除任何樣本。
    """

    def __init__(self, lower_quantile: float = 0.0, upper_quantile: float = 0.995) -> None:
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: np.ndarray | pd.DataFrame, y: Any = None) -> QuantileClipper:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        self.n_features_in_ = arr.shape[1]
        self.lower_bounds_ = np.nanquantile(arr, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_quantile, axis=0)
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return np.clip(arr, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class RareFrequencyEncoder(BaseEstimator, TransformerMixin):
    """防外洩高基數類別頻率與稀有標記轉換器。

    於 .fit() 階段統計訓練集各類別相對頻率：
    - 產出第 1 維：類別在訓練集之相對出現頻率 (未知類別安全填補為 0.0)。
    - 產出第 2 維：是否屬於訓練集出現率 < min_freq 之稀有類別或未知類別 (0/1 旗標)。
    """

    def __init__(self, min_freq: float = 0.01) -> None:
        self.min_freq = min_freq

    def fit(self, X: np.ndarray | pd.DataFrame, y: Any = None) -> RareFrequencyEncoder:
        df = pd.DataFrame(X)
        self.n_features_in_ = df.shape[1]
        self.freq_maps_: list[dict[str, float]] = []
        self.rare_sets_: list[set[str]] = []

        for col_idx in range(df.shape[1]):
            s = df.iloc[:, col_idx].fillna("Missing").astype(str)
            vc = s.value_counts(normalize=True)
            freq_map = {str(k): float(v) for k, v in vc.items()}
            rare_set = {k for k, v in freq_map.items() if v < self.min_freq}
            self.freq_maps_.append(freq_map)
            self.rare_sets_.append(rare_set)
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        df = pd.DataFrame(X)
        out_cols: list[np.ndarray] = []
        for col_idx in range(df.shape[1]):
            s = df.iloc[:, col_idx].fillna("Missing").astype(str)
            freq_map = self.freq_maps_[col_idx]
            rare_set = self.rare_sets_[col_idx]

            freq_vals = s.map(freq_map).fillna(0.0).to_numpy(dtype=float)
            # 若類別在訓練集屬稀有 (<min_freq) 或為測試集未見之新類別，皆標記為 1.0
            is_rare = np.where(
                (~s.isin(freq_map)) | (s.isin(rare_set)),
                1.0,
                0.0,
            )
            out_cols.append(freq_vals)
            out_cols.append(is_rare)

        return np.column_stack(out_cols)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        base_names = (
            list(input_features)
            if input_features is not None
            else [f"x{i}" for i in range(self.n_features_in_)]
        )
        names: list[str] = []
        for name in base_names:
            names.append(f"{name}_freq")
            names.append(f"{name}_is_rare")
        return np.asarray(names, dtype=object)


def build_linear_preprocessor(random_state: int = 42) -> ColumnTransformer:
    """建置適用線性／距離敏感模型 (如 Logistic Regression) 之防外洩前處理管線。"""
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
            ("scaler", StandardScaler()),
        ]
    )

    # 低基數類別完整保留 room_type 4 類 (特例保留高風險率 35.6% 之 Hotel room)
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

    # 高基數 neighbourhood 雙軌防外洩編碼：折內頻率/稀有旗標 ＋ 折外平滑目標編碼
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

    return ColumnTransformer(
        transformers=[
            ("skew_num", skewed_num_pipe, SKEWED_NUM_COLS),
            ("sym_num", symmetric_num_pipe, SYMMETRIC_NUM_COLS),
            ("low_cat", low_card_cat_pipe, LOW_CARD_CAT_COLS),
            ("high_cat_freq", high_card_freq_pipe, HIGH_CARD_CAT_COLS),
            ("high_cat_te", high_card_target_pipe, HIGH_CARD_CAT_COLS),
            ("bin_flag", binary_flag_pipe, BINARY_FLAG_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_tree_preprocessor(random_state: int = 42) -> ColumnTransformer:
    """建置適用樹狀集成模型 (如 Random Forest / LightGBM) 之防外洩前處理管線。

    樹模型具備尺度不變性，數值特徵僅執行訓練集中位數補值，不強加縮放與對數轉換；
    高基數 neighbourhood 同樣採頻率/稀有旗標與原生平滑目標編碼。
    """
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

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, ALL_NUM_COLS),
            ("low_cat", low_card_cat_pipe, LOW_CARD_CAT_COLS),
            ("high_cat_freq", high_card_freq_pipe, HIGH_CARD_CAT_COLS),
            ("high_cat_te", high_card_target_pipe, HIGH_CARD_CAT_COLS),
            ("bin_flag", binary_flag_pipe, BINARY_FLAG_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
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


def plot_skew_comparison(
    raw_train_df: pd.DataFrame,
    transformed_skew_df: pd.DataFrame,
    out_path: Path,
) -> pd.DataFrame:
    """繪製 6 項嚴重右偏特徵於截尾 + log1p + RobustScaler 前後之偏態對照圖 (限訓練集)。"""
    rows: list[dict[str, object]] = []
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))

    for ax, col in zip(axes.ravel(), SKEWED_NUM_COLS):
        raw_s = raw_train_df[col].dropna()
        trans_s = transformed_skew_df[f"skew_num__{col}"]

        raw_skew = float(raw_s.skew())
        trans_skew = float(trans_s.skew())
        rows.append(
            {
                "Feature": col,
                "Skew_Before": round(raw_skew, 2),
                "Skew_After_Log1p_Robust": round(trans_skew, 2),
                "Clip_P99.5_Train": round(float(raw_s.quantile(0.995)), 2),
            }
        )

        ax.hist(trans_s, bins=30, color="#2A9D8F", alpha=0.85, edgecolor="white")
        ax.set_title(f"{col}\nSkew: {raw_skew:.2f} -> {trans_skew:.2f}", fontsize=9.5)
        ax.set_xlabel("Transformed Value (Clip + log1p + Robust)")
        ax.set_ylabel("Count", fontsize=8.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Fig 1 (03-03). Skewness Reduction After Leakage-Free Transformation (Train Only)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return pd.DataFrame(rows)


def run_preprocessing_self_audit() -> None:
    """於訓練集內執行 5 折 StratifiedGroupKFold 防外洩壓力測試與轉換稽核。"""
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
    group_col = str(cfg["data"]["group_col"])
    cv_folds = int(cfg["split"].get("cv_folds", 5))

    # 嚴格僅載入訓練／驗證集，絕不觸碰 test_sealed/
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

    fold_audit_rows: list[dict[str, object]] = []
    expected_linear_cols: list[str] | None = None
    expected_tree_cols: list[str] | None = None

    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(X_all, y_all, groups=groups_all), start=1):
        X_tr, X_va = X_all.iloc[tr_idx], X_all.iloc[va_idx]
        y_tr = y_all[tr_idx]

        # 記錄驗證折出現但訓練折未曾見過之細分社區數 (測試未知類別容錯能力)
        unseen_nb_cnt = len(set(X_va["neighbourhood"].unique()) - set(X_tr["neighbourhood"].unique()))

        # 1. 驗證線性模型管線 (僅於訓練折 .fit_transform，驗證折單向 .transform)
        lin_prep = build_linear_preprocessor(random_state=seed)
        X_tr_lin = lin_prep.fit_transform(X_tr, y_tr)
        X_va_lin = lin_prep.transform(X_va)
        lin_cols = list(lin_prep.get_feature_names_out())

        assert_row_count_match(X_tr, pd.DataFrame(X_tr_lin), f"Fold{fold_idx}-Linear-Train")
        assert_row_count_match(X_va, pd.DataFrame(X_va_lin), f"Fold{fold_idx}-Linear-Val")
        assert np.isfinite(X_tr_lin).all() and np.isfinite(X_va_lin).all(), "線性管線輸出含 NaN 或 Inf！"

        if expected_linear_cols is None:
            expected_linear_cols = lin_cols
        else:
            assert_feature_columns_match(expected_linear_cols, lin_cols, f"Fold{fold_idx}-Linear")

        # 2. 驗證樹模型管線
        tree_prep = build_tree_preprocessor(random_state=seed)
        X_tr_tree = tree_prep.fit_transform(X_tr, y_tr)
        X_va_tree = tree_prep.transform(X_va)
        tree_cols = list(tree_prep.get_feature_names_out())

        assert_row_count_match(X_tr, pd.DataFrame(X_tr_tree), f"Fold{fold_idx}-Tree-Train")
        assert_row_count_match(X_va, pd.DataFrame(X_va_tree), f"Fold{fold_idx}-Tree-Val")
        assert np.isfinite(X_tr_tree).all() and np.isfinite(X_va_tree).all(), "樹模型管線輸出含 NaN 或 Inf！"

        if expected_tree_cols is None:
            expected_tree_cols = tree_cols
        else:
            assert_feature_columns_match(expected_tree_cols, tree_cols, f"Fold{fold_idx}-Tree")

        fold_audit_rows.append(
            {
                "Fold": fold_idx,
                "Train_Rows": len(X_tr),
                "Val_Rows": len(X_va),
                "Unseen_Val_Neighbourhoods": unseen_nb_cnt,
                "Linear_Dims": len(lin_cols),
                "Tree_Dims": len(tree_cols),
                "Finite_Check": "PASS",
            }
        )

    fold_audit_df = pd.DataFrame(fold_audit_rows)

    # 於全訓練集 (13,604 筆) 擬合線性管線以繪製偏態改善對照圖 (嚴格僅限訓練集)
    full_lin_prep = build_linear_preprocessor(random_state=seed)
    X_full_lin = full_lin_prep.fit_transform(X_all, y_all)
    full_lin_df = pd.DataFrame(X_full_lin, columns=full_lin_prep.get_feature_names_out())

    fig_path = figures_dir / "03_03_fig1_skew_before_after.png"
    skew_compare_df = plot_skew_comparison(X_all, full_lin_df, fig_path)

    # 確認 Hotel room 確實獨立保留為 One-Hot 欄位
    assert expected_linear_cols is not None
    hotel_col_exists = any("Hotel room" in c for c in expected_linear_cols)
    assert hotel_col_exists, "特例保留失敗：room_type 中之 Hotel room 未保留為獨立欄位！"

    # 產出完整 Markdown 報告至 outputs/03_03_preprocessing_audit.md
    report_path = outputs_dir / "03_03_preprocessing_audit.md"
    md_lines = [
        "# 階段 3 (03-03) 防外洩統計型清洗與資料轉換稽核報告",
        "",
        "> 本報告由 `src/preprocessing.py` 於訓練／驗證集 (`n = 13,604`) 執行 5 折 `StratifiedGroupKFold` 防外洩壓力測試自動產出，全程零觸碰獨立封存測試集。",
        "",
        "## 1. 雙軌前處理管線架構與特徵維度摘要",
        "",
        "| 管線名稱 | 適用演算法家族 | 輸出維度 | 核心處置步驟 |",
        "| --- | --- | :---: | --- |",
        f"| `build_linear_preprocessor()` | 線性／距離敏感模型 (如 Logistic Regression) | `{len(expected_linear_cols)}` 維 | 中位數補值 + 99.5% 截尾 + `log1p` + `RobustScaler`/`StandardScaler` + One-Hot + 折內頻率/稀有標記 + 折外平滑目標編碼 |",
        f"| `build_tree_preprocessor()` | 樹狀集成模型 (如 Random Forest / LightGBM) | `{len(expected_tree_cols or [])}` 維 | 中位數補值 (維持原尺度) + One-Hot + 折內頻率/稀有標記 + 折外平滑目標編碼 |",
        "",
        "## 2. 6 項嚴重右偏特徵轉換前後偏態對照 (訓練集)",
        "",
        dataframe_to_markdown(skew_compare_df),
        "",
        "## 3. 5 折 StratifiedGroupKFold 折內防外洩壓力測試結果",
        "",
        dataframe_to_markdown(fold_audit_df),
        "",
        "## 4. 關鍵防錯與特例檢核結果",
        "",
        f"- `room_type: Hotel room` 獨立保留檢核：`{'PASS' if hotel_col_exists else 'FAIL'}`",
        "- 驗證折遭遇未見過社區 (`Unseen_Val_Neighbourhoods > 0`) 容錯檢核：`PASS` (零報錯、零 `NaN`/`Inf`)",
        f"- 跨折輸出特徵名稱與順序 100% 一致檢核：`PASS` (`{len(expected_linear_cols)}` 維)",
        "",
        "## 5. 輸出特徵欄位清冊 (線性與樹模型管線共同對齊)",
        "",
        "\n".join([f"{idx}. `{col}`" for idx, col in enumerate(expected_linear_cols, start=1)]),
        "",
        "## 6. 產出視覺化圖表",
        "",
        f"- `{figures_rel}/03_03_fig1_skew_before_after.png` — 6 項嚴重右偏特徵截尾與對數轉換後分佈圖",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 終端機精簡不折行摘要 (寬度 <= 78 字元)
    print("=" * 76)
    print("階段 3 (03-03) 防外洩統計型清洗與資料轉換自檢精簡摘要")
    print("=" * 76)
    print(f"驗證母體 (嚴格限訓練集) : {len(X_all):,} 筆 | 5 折 StratifiedGroupKFold")
    print(f"線性管線 / 樹管線維度   : {len(expected_linear_cols)} 維 / {len(expected_tree_cols or [])} 維")
    print(f"Hotel room 特例保留檢核 : {'PASS' if hotel_col_exists else 'FAIL'}")
    print("-" * 76)
    print("[6 項右偏特徵轉換前後偏態改善]")
    print(skew_compare_df.to_string(index=False))
    print("-" * 76)
    print("[5 折防外洩壓力測試 (含未見社區容錯與零 NaN/Inf 檢核)]")
    print(fold_audit_df.to_string(index=False))
    print("-" * 76)
    print(f"完整報告已輸出 : {outputs_rel}/03_03_preprocessing_audit.md")
    print(f"偏態對照圖輸出 : {figures_rel}/03_03_fig1_skew_before_after.png")
    print("03-03 防外洩前處理管線自檢全數通過 (全程零觸碰 test_sealed/)。")


if __name__ == "__main__":
    try:
        run_preprocessing_self_audit()
    except Exception as exc:
        print(f"[ERROR] 03-03 防外洩前處理管線自檢失敗：{exc}")
        raise