"""階段 2 (02-02) 切分前結構與品質健檢腳本 (Pre-Split Structural & Quality Audit)。

功能說明：
1. 嚴格遵守「切分前防資料外洩鐵律」：
   - 禁止計算全體數值特徵之平均數、標準差、分位數、偏態或繪製直方圖、盒鬚圖。
   - 禁止執行任何特徵 (X) 與目標變數 (y) 之關聯統計或交叉分析。
2. 執行切分前結構與品質完整性審計：
   - 常數欄位、字串格式空白掃描、高基數類別與特殊混合編碼盤點。
   - 主鍵唯一性、完全重複樣本、真矛盾衝突與自然不可約雜訊區分。
   - 物理與領域硬邊界違規筆數統計 (僅計數，不輸出統計分佈)。
   - 顯式 NaN 與隱藏缺失記號盤點。
   - 切分策略偵察 (時間軸紀錄筆數覆蓋、房東群組重疊結構、目標類別佔比)。
3. 產出 5+1 張切分前完全合規之品管圖表至 outputs/figures/。
4. 雙軌輸出：終端機顯示精簡不折行摘要，完整表格報告自動寫入 outputs/02_02_pre_split_audit_report.md。
5. 全程唯讀，絕不對 data/raw/ 進行任何寫入或覆寫。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import load_config, resolve_path

# 使用非互動式後端，避免無圖形介面或終端機執行時跳出視窗阻塞流程
matplotlib.use("Agg")

# 設定中文字型 (Windows 10 優先使用微軟正黑體，跨平臺自動退回無襯線字型)
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 常見文字型隱藏缺失記號 (小寫比對用)
HIDDEN_MISSING_TOKENS = {
    "",
    "na",
    "n/a",
    "null",
    "none",
    "nan",
    "unknown",
    "not specified",
    "no rating",
    "new",
}


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """以純 Python 將 DataFrame 轉為標準 Markdown 表格 (無須額外安裝 tabulate)。"""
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


def detect_hidden_missing_mask(series: pd.Series, col_name: str) -> pd.Series:
    """回傳布林遮罩，標記該欄位屬於「隱藏缺失記號」之資料列。"""
    if pd.api.types.is_numeric_dtype(series):
        # 數值欄檢查常見異常佔位碼 (-999, 9999)
        return series.isin([-999, -9999, 9999, 99999])

    # 字串／物件欄進行去空白與小寫化比對
    lowered = series.astype(str).str.strip().str.lower()
    mask = (~series.isna()) & lowered.isin(HIDDEN_MISSING_TOKENS)

    # rating 欄位額外檢查任何無法轉為合法浮點數的非空字串 (例如 "New" 或其他文字標籤)
    if col_name == "rating":
        parsed = pd.to_numeric(series, errors="coerce")
        non_numeric_mask = (~series.isna()) & parsed.isna()
        mask = mask | non_numeric_mask

    return mask


def detect_hard_bound_error_mask(df: pd.DataFrame, col_name: str) -> pd.Series:
    """依領域常識硬邊界回傳違規資料列之布林遮罩 (絕不使用統計分佈或 IQR)。"""
    n_rows = len(df)
    false_mask = pd.Series(False, index=df.index)
    s = df[col_name]

    if col_name == "latitude":
        return (~s.isna()) & ((s < 40.45) | (s > 40.95))
    if col_name == "longitude":
        return (~s.isna()) & ((s < -74.30) | (s > -73.65))
    if col_name == "price":
        # 每晚定價 <= 0 屬明顯錯誤；> 10000 標記為領域極端高價待查
        return (~s.isna()) & ((s <= 0) | (s > 10000))
    if col_name == "minimum_nights":
        return (~s.isna()) & ((s < 1) | (s > 365))
    if col_name == "availability_365":
        return (~s.isna()) & ((s < 0) | (s > 365))
    if col_name == "calculated_host_listings_count":
        return (~s.isna()) & (s < 1)
    if col_name == "beds":
        return (~s.isna()) & (s < 0)
    if col_name == "bedrooms":
        # Studio 視為 0 臥室，檢查其他無法解析或小於 0 之值
        mapped = s.astype(str).str.strip().replace({"Studio": "0"})
        parsed = pd.to_numeric(mapped, errors="coerce")
        return (~s.isna()) & (parsed.isna() | (parsed < 0))
    if col_name == "baths":
        # 先排除已知隱藏缺失 Not specified，檢查其餘無法解析或小於 0 之值
        is_hidden = detect_hidden_missing_mask(s, col_name)
        parsed = pd.to_numeric(s, errors="coerce")
        return (~s.isna()) & (~is_hidden) & (parsed.isna() | (parsed < 0))
    if col_name == "rating":
        is_hidden = detect_hidden_missing_mask(s, col_name)
        parsed = pd.to_numeric(s, errors="coerce")
        return (~s.isna()) & (~is_hidden) & ((parsed < 0.0) | (parsed > 5.0))
    if col_name in ("number_of_reviews", "number_of_reviews_ltm", "reviews_per_month"):
        return (~s.isna()) & (s < 0)

    return pd.Series([False] * n_rows, index=df.index)


def plot_fig1_column_quality(quality_df: pd.DataFrame, out_path: Path) -> None:
    """圖 1：欄位品質組成 100% 堆疊長條圖。"""
    plot_df = quality_df.iloc[::-1].copy()
    y_pos = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(10, 7.5))
    valid_pct = plot_df["Valid_%"].to_numpy()
    nan_pct = plot_df["Explicit_NaN_%"].to_numpy()
    hidden_pct = plot_df["Hidden_Missing_%"].to_numpy()
    bound_pct = plot_df["Hard_Bound_Err_%"].to_numpy()

    ax.barh(y_pos, valid_pct, color="#4C9F70", label="Valid (合規值)")
    ax.barh(y_pos, nan_pct, left=valid_pct, color="#E07A5F", label="Explicit NaN (顯式缺失)")
    ax.barh(
        y_pos,
        hidden_pct,
        left=valid_pct + nan_pct,
        color="#F2CC8F",
        label="Hidden Missing (隱藏缺失記號)",
    )
    ax.barh(
        y_pos,
        bound_pct,
        left=valid_pct + nan_pct + hidden_pct,
        color="#D62828",
        label="Hard Bound Error (硬邊界異常)",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["Column"], fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentage (%)")
    ax.set_title("Fig 1. Column Quality Composition (Pre-Split Audit)")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig2_missingness_matrix(missing_matrix: pd.DataFrame, out_path: Path) -> None:
    """圖 2：遺漏位置矩陣條碼圖 (含顯式 NaN 與隱藏缺失，依原始匯入順序排列)。"""
    # 僅繪製矩陣：0 = 有值 (深藍灰)，1 = 缺失／隱藏缺失 (亮黃)
    mat = missing_matrix.to_numpy(dtype=np.uint8)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.imshow(mat, aspect="auto", cmap="cividis", interpolation="nearest", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(missing_matrix.columns)))
    ax.set_xticklabels(missing_matrix.columns, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("Row Index (Original Import Order)")
    ax.set_title("Fig 2. Missingness Matrix (Explicit NaN + Hidden Missing Highlighted)")

    # 手動加入圖例說明色塊意義
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=plt.cm.cividis(0.0), label="Present (有值)"),
        Patch(facecolor=plt.cm.cividis(1.0), label="Explicit or Hidden Missing (缺失／隱藏缺失)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig3_categorical_cardinality(df: pd.DataFrame, out_path: Path) -> None:
    """圖 3：類別／文字欄位基數對照圖 (對數軸)。"""
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    card_df = pd.DataFrame(
        {"Column": cat_cols, "Nunique": [int(df[c].nunique(dropna=True)) for c in cat_cols]}
    ).sort_values("Nunique", ascending=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    colors = ["#D62828" if v > 100 else "#F4A261" if v > 20 else "#2A9D8F" for v in card_df["Nunique"]]
    bars = ax.barh(card_df["Column"], card_df["Nunique"], color=colors)

    ax.set_xscale("log")
    ax.axvline(20, color="#F4A261", linestyle="--", linewidth=1.2, label="Moderate Cardinality (20)")
    ax.axvline(100, color="#D62828", linestyle="--", linewidth=1.2, label="High Cardinality Alert (100)")

    for bar, val in zip(bars, card_df["Nunique"]):
        ax.text(
            val * 1.12,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,}",
            va="center",
            fontsize=8.5,
        )

    ax.set_xlim(1, max(card_df["Nunique"]) * 3.5)
    ax.set_xlabel("Unique Value Count (Log Scale)")
    ax.set_title("Fig 3. Categorical & String Column Cardinality")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig4_temporal_coverage(df: pd.DataFrame, out_path: Path) -> None:
    """圖 4：時間軸紀錄筆數覆蓋圖 (以 last_review 年度純筆數檢視，嚴禁顯示目標平均值)。"""
    parsed_dt = pd.to_datetime(df["last_review"], errors="coerce")
    year_counts = parsed_dt.dt.year.value_counts().sort_index()
    year_labels = [str(int(y)) for y in year_counts.index]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bars = ax.bar(year_labels, year_counts.values, color="#457B9D", width=0.65)
    for bar, val in zip(bars, year_counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(year_counts.values) * 0.015,
            f"{val:,}",
            ha="center",
            fontsize=8.5,
        )

    ax.set_xlabel("Year of last_review (Pure Row Volume, Blacklisted for Modeling)")
    ax.set_ylabel("Row Count")
    ax.set_ylim(0, max(year_counts.values) * 1.15)
    ax.set_title("Fig 4. Temporal Coverage Volume by Year (Cross-Sectional Snapshot Audit)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig5_host_multiplicity(df: pd.DataFrame, group_col: str, out_path: Path) -> None:
    """圖 5：實體群組重疊結構圖 (檢視同一房東持有多筆房源之分佈，決定 Group Split)。"""
    host_counts = df[group_col].value_counts()
    bins = [0, 1, 5, 20, np.inf]
    labels = ["1 Listing", "2-5 Listings", "6-20 Listings", ">20 Listings"]
    binned_hosts = pd.cut(host_counts, bins=bins, labels=labels)

    host_dist = binned_hosts.value_counts().reindex(labels, fill_value=0)
    listing_dist = (
        host_counts.groupby(binned_hosts, observed=False).sum().reindex(labels, fill_value=0)
    )

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    b1 = ax.bar(x - width / 2, host_dist.values, width, color="#264653", label="Unique Hosts (房東數)")
    b2 = ax.bar(x + width / 2, listing_dist.values, width, color="#2A9D8F", label="Total Listings (涵蓋房源數)")

    max_val = max(host_dist.max(), listing_dist.max())
    for bars in (b1, b2):
        for bar in bars:
            h = int(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + max_val * 0.015,
                f"{h:,}",
                ha="center",
                fontsize=8.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Count")
    ax.set_ylim(0, max_val * 1.18)
    ax.set_title(f"Fig 5. Entity Multiplicity by {group_col} (Group Split Evidence)")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig6_target_balance(
    low_risk_cnt: int,
    high_risk_cnt: int,
    cold_start_cnt: int,
    threshold: float,
    out_path: Path,
) -> None:
    """圖 6：目標類別佔比長條圖 (作為啟動分層切分之視覺依據)。"""
    valid_total = low_risk_cnt + high_risk_cnt
    all_total = valid_total + cold_start_cnt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    # 左圖：全體母體切分 (有評分建模母體 vs. 無評分冷啟動對象)
    labels_left = ["Valid Rating\n(Modeling Pool)", "Non-Numeric / No Rating\n(Cold-Start Pool)"]
    vals_left = [valid_total, cold_start_cnt]
    bars_l = axes[0].bar(labels_left, vals_left, color=["#457B9D", "#A8DADC"], width=0.52)
    for bar, v in zip(bars_l, vals_left):
        pct = (v / all_total) * 100.0 if all_total > 0 else 0.0
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            v + all_total * 0.02,
            f"{v:,}\n({pct:.2f}%)",
            ha="center",
            fontsize=9,
        )
    axes[0].set_ylim(0, max(vals_left) * 1.22)
    axes[0].set_ylabel("Listing Count")
    axes[0].set_title("All Listings Breakdown (N = {:,})".format(all_total))
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # 右圖：建模母體目標類別佔比 (is_high_risk: 0 vs 1)
    labels_right = [
        f"Class 0: Low Risk\n(rating >= {threshold})",
        f"Class 1: High Risk\n(rating < {threshold})",
    ]
    vals_right = [low_risk_cnt, high_risk_cnt]
    bars_r = axes[1].bar(labels_right, vals_right, color=["#4C9F70", "#E63946"], width=0.52)
    for bar, v in zip(bars_r, vals_right):
        pct = (v / valid_total) * 100.0 if valid_total > 0 else 0.0
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            v + valid_total * 0.02,
            f"{v:,}\n({pct:.2f}%)",
            ha="center",
            fontsize=9,
        )
    axes[1].set_ylim(0, max(vals_right) * 1.22)
    axes[1].set_ylabel("Listing Count")
    axes[1].set_title(f"Target Class Balance in Modeling Pool (n = {valid_total:,})")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Fig 6. Target Class Balance & Cold-Start Pool Overview", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_pre_split_audit() -> None:
    """執行 02-02 切分前結構與品質健檢，輸出終端摘要、Markdown 報告與 5+1 品管圖。"""
    cfg = load_config()
    paths_cfg = cfg.get("paths", {})
    raw_path = resolve_path(paths_cfg["raw_data"])
    outputs_rel = paths_cfg.get("outputs") or paths_cfg.get("outputs_dir") or "outputs"
    figures_rel = paths_cfg.get("figures") or paths_cfg.get("figures_dir") or "outputs/figures"
    outputs_dir = resolve_path(outputs_rel)
    figures_dir = resolve_path(figures_rel)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg.get("data", {})
    group_col = data_cfg.get("group_col") or "host_id"
    threshold = float(data_cfg.get("risk_rating_threshold") or 4.5)
    default_whitelist = [
        "neighbourhood_group",
        "neighbourhood",
        "latitude",
        "longitude",
        "room_type",
        "price",
        "minimum_nights",
        "calculated_host_listings_count",
        "availability_365",
        "license",
        "bedrooms",
        "beds",
        "baths",
    ]
    whitelist = list(data_cfg.get("feature_whitelist") or default_whitelist)

    df = pd.read_csv(raw_path, encoding="utf-8")
    n_rows, n_cols = df.shape

    # ------------------------------------------------------------------
    # 1. 常數欄位、字串空白格式與逐欄品質組成盤點
    # ------------------------------------------------------------------
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    whitespace_issues: list[dict[str, object]] = []
    quality_records: list[dict[str, object]] = []
    missing_matrix_dict: dict[str, pd.Series] = {}

    for col in df.columns:
        s = df[col]
        is_nan = s.isna()
        is_hidden = detect_hidden_missing_mask(s, col)
        is_bound_err = detect_hard_bound_error_mask(df, col)

        nan_cnt = int(is_nan.sum())
        hidden_cnt = int(is_hidden.sum())
        bound_cnt = int(is_bound_err.sum())
        valid_cnt = n_rows - int((is_nan | is_hidden | is_bound_err).sum())

        quality_records.append(
            {
                "Column": col,
                "Dtype": str(s.dtype),
                "Nunique": int(s.nunique(dropna=True)),
                "Explicit_NaN": nan_cnt,
                "Hidden_Missing": hidden_cnt,
                "Hard_Bound_Err": bound_cnt,
                "Valid_%": round(valid_cnt / n_rows * 100.0, 2),
                "Explicit_NaN_%": round(nan_cnt / n_rows * 100.0, 2),
                "Hidden_Missing_%": round(hidden_cnt / n_rows * 100.0, 2),
                "Hard_Bound_Err_%": round(bound_cnt / n_rows * 100.0, 2),
            }
        )
        missing_matrix_dict[col] = (is_nan | is_hidden).astype(np.uint8)

        # 檢查字串前後空白
        if not pd.api.types.is_numeric_dtype(s):
            non_null_str = s.dropna().astype(str)
            ws_cnt = int((non_null_str != non_null_str.str.strip()).sum())
            if ws_cnt > 0:
                whitespace_issues.append({"Column": col, "Leading_Trailing_WS_Count": ws_cnt})

    quality_df = pd.DataFrame(quality_records)
    missing_matrix_df = pd.DataFrame(missing_matrix_dict)

    # ------------------------------------------------------------------
    # 2. 特殊混合編碼欄位唯一值清點 (rating 非數值、bedrooms、baths、license 類型)
    # ------------------------------------------------------------------
    rating_parsed = pd.to_numeric(df["rating"], errors="coerce")
    non_numeric_rating_vc = (
        df.loc[rating_parsed.isna(), "rating"].value_counts(dropna=False).reset_index()
    )
    non_numeric_rating_vc.columns = ["Non_Numeric_Rating_Token", "Count"]

    bedrooms_vc = df["bedrooms"].value_counts(dropna=False).reset_index()
    bedrooms_vc.columns = ["bedrooms_value", "Count"]

    baths_vc = df["baths"].value_counts(dropna=False).reset_index()
    baths_vc.columns = ["baths_value", "Count"]

    license_group = np.where(
        df["license"].isin(["No License", "Exempt"]),
        df["license"],
        "Registered_License_Code",
    )
    license_vc = pd.Series(license_group).value_counts().reset_index()
    license_vc.columns = ["license_category", "Count"]
    license_vc["Ratio_%"] = (license_vc["Count"] / n_rows * 100.0).round(2)

    # ------------------------------------------------------------------
    # 3. 主鍵唯一性、完全重複樣本、真矛盾衝突與不可約雜訊盤點
    # ------------------------------------------------------------------
    exact_dup_rows = int(df.duplicated().sum())
    pk_dup_rows = int(df["id"].duplicated().sum())
    true_conflict_ids = int(
        (df.groupby("id")["rating"].nunique(dropna=False) > 1).sum()
    )

    # 檢視相同 13 個白名單靜態特徵卻對應不同 rating 標籤 (屬自然不可約雜訊，切忌刪除)
    valid_df = df.loc[rating_parsed.notna()].copy()
    valid_df["_y_tmp"] = (rating_parsed.loc[rating_parsed.notna()] < threshold).astype(int)
    dup_feature_groups = valid_df.groupby(whitelist, dropna=False)["_y_tmp"].nunique()
    irreducible_noise_groups = int((dup_feature_groups > 1).sum())

    # ------------------------------------------------------------------
    # 4. 切分策略偵察 (時序覆蓋、房東群組重疊、目標類別佔比)
    # ------------------------------------------------------------------
    parsed_dt = pd.to_datetime(df["last_review"], errors="coerce")
    invalid_date_cnt = int(parsed_dt.isna().sum())
    min_year = int(parsed_dt.dt.year.min())
    max_year = int(parsed_dt.dt.year.max())

    host_counts = df[group_col].value_counts()
    unique_hosts = int(len(host_counts))
    multi_hosts = int((host_counts > 1).sum())
    multi_host_listings = int(host_counts[host_counts > 1].sum())
    multi_host_listing_pct = round(multi_host_listings / n_rows * 100.0, 2)

    valid_total = int(rating_parsed.notna().sum())
    cold_start_cnt = int(rating_parsed.isna().sum())
    high_risk_cnt = int((rating_parsed < threshold).sum())
    low_risk_cnt = int((rating_parsed >= threshold).sum())
    high_risk_pct = round(high_risk_cnt / valid_total * 100.0, 2) if valid_total > 0 else 0.0
    low_risk_pct = round(low_risk_cnt / valid_total * 100.0, 2) if valid_total > 0 else 0.0

    # 硬邊界異常細項計數 (僅計數，不輸出統計分佈)
    hard_bound_details = [
        ("price <= 0", int((df["price"] <= 0).sum())),
        ("price > 10000 (領域極端高價旗標)", int((df["price"] > 10000).sum())),
        ("minimum_nights < 1", int((df["minimum_nights"] < 1).sum())),
        ("minimum_nights > 365", int((df["minimum_nights"] > 365).sum())),
        ("availability_365 越界 (<0 或 >365)", int(((df["availability_365"] < 0) | (df["availability_365"] > 365)).sum())),
        ("latitude 越界 (<40.45 或 >40.95)", int(((df["latitude"] < 40.45) | (df["latitude"] > 40.95)).sum())),
        ("longitude 越界 (<-74.30 或 >-73.65)", int(((df["longitude"] < -74.30) | (df["longitude"] > -73.65)).sum())),
        ("rating 有效數值越界 (<0 或 >5)", int(((rating_parsed < 0) | (rating_parsed > 5)).sum())),
    ]
    hard_bound_df = pd.DataFrame(hard_bound_details, columns=["Hard_Bound_Rule", "Violation_Count"])

    # ------------------------------------------------------------------
    # 5. 繪製 5+1 張切分前完全合規之品管視覺化圖表
    # ------------------------------------------------------------------
    fig_paths = {
        "fig1": figures_dir / "02_02_fig1_column_quality.png",
        "fig2": figures_dir / "02_02_fig2_missingness_matrix.png",
        "fig3": figures_dir / "02_02_fig3_categorical_cardinality.png",
        "fig4": figures_dir / "02_02_fig4_temporal_coverage.png",
        "fig5": figures_dir / "02_02_fig5_host_multiplicity.png",
        "fig6": figures_dir / "02_02_fig6_target_balance.png",
    }
    plot_fig1_column_quality(quality_df, fig_paths["fig1"])
    plot_fig2_missingness_matrix(missing_matrix_df, fig_paths["fig2"])
    plot_fig3_categorical_cardinality(df, fig_paths["fig3"])
    plot_fig4_temporal_coverage(df, fig_paths["fig4"])
    plot_fig5_host_multiplicity(df, group_col, fig_paths["fig5"])
    plot_fig6_target_balance(
        low_risk_cnt=low_risk_cnt,
        high_risk_cnt=high_risk_cnt,
        cold_start_cnt=cold_start_cnt,
        threshold=threshold,
        out_path=fig_paths["fig6"],
    )

    # ------------------------------------------------------------------
    # 6. 輸出完整 Markdown 報告至 outputs/02_02_pre_split_audit_report.md
    # ------------------------------------------------------------------
    report_path = outputs_dir / "02_02_pre_split_audit_report.md"
    ws_md = (
        dataframe_to_markdown(pd.DataFrame(whitespace_issues))
        if whitespace_issues
        else "無任何欄位檢出前後空白字元。"
    )

    md_lines = [
        "# 階段 2 (02-02) 切分前結構與品質健檢自動報告",
        "",
        "> 本報告由 `src/pre_split_audit.py` 唯讀掃描自動產出，嚴格遵守切分前防資料外洩鐵律 (零數值統計分佈、零 X--y 關聯探索)。",
        "",
        "## 1. 核心結構與切分策略偵察摘要",
        "",
        "| 審計維度 | 實測結果 |",
        "| --- | --- |",
        f"| 總樣本數 x 欄位數 | `{n_rows:,}` 筆 x `{n_cols}` 欄 |",
        f"| 常數欄位 (nunique <= 1) | `{len(constant_cols)}` 個 ({constant_cols}) |",
        f"| 完全重複資料列 | `{exact_dup_rows}` 筆 |",
        f"| 主鍵 (`id`) 重複筆數 / 真矛盾衝突 | `{pk_dup_rows}` 筆 / `{true_conflict_ids}` 筆 |",
        f"| 相同白名單靜態特徵但不同標籤群組 (不可約雜訊) | `{irreducible_noise_groups}` 組 (不可刪除) |",
        f"| `last_review` 年度覆蓋範圍 / 無效日期數 | `{min_year} - {max_year}` / `{invalid_date_cnt}` 筆 |",
        f"| 獨立房東數 (`{group_col}`) / 多房源房東數 | `{unique_hosts:,}` 位 / `{multi_hosts:,}` 位 |",
        f"| 隸屬多房源房東之房源筆數 (佔比) | `{multi_host_listings:,}` 筆 (`{multi_host_listing_pct}%`) |",
        f"| 有評分建模母體 / 無評分冷啟動母體 | `{valid_total:,}` 筆 (`{round(valid_total/n_rows*100, 2)}%`) / `{cold_start_cnt:,}` 筆 (`{round(cold_start_cnt/n_rows*100, 2)}%`) |",
        f"| 建模母體正類 (`rating < {threshold}`) 筆數 (佔比) | `{high_risk_cnt:,}` 筆 (**`{high_risk_pct}%`**) |",
        f"| 建模母體負類 (`rating >= {threshold}`) 筆數 (佔比) | `{low_risk_cnt:,}` 筆 (**`{low_risk_pct}%`**) |",
        "",
        "## 2. 逐欄品質組成與缺失／硬邊界總表",
        "",
        dataframe_to_markdown(quality_df),
        "",
        "## 3. 硬邊界異常細項計數 (Hard Domain Bounds)",
        "",
        dataframe_to_markdown(hard_bound_df),
        "",
        "## 4. 字串前後空白格式掃描",
        "",
        ws_md,
        "",
        "## 5. 特殊混合編碼欄位唯一值盤點",
        "",
        "### 5.1 `rating` 非數值標記清單",
        "",
        dataframe_to_markdown(non_numeric_rating_vc),
        "",
        "### 5.2 `bedrooms` 唯一值清單",
        "",
        dataframe_to_markdown(bedrooms_vc),
        "",
        "### 5.3 `baths` 唯一值清單",
        "",
        dataframe_to_markdown(baths_vc),
        "",
        "### 5.4 `license` 狀態歸類概況",
        "",
        dataframe_to_markdown(license_vc),
        "",
        "## 6. 產出之 5+1 合規品管圖表清單",
        "",
        "1. `outputs/figures/02_02_fig1_column_quality.png` — 欄位品質組成堆疊長條圖",
        "2. `outputs/figures/02_02_fig2_missingness_matrix.png` — 遺漏位置矩陣條碼圖",
        "3. `outputs/figures/02_02_fig3_categorical_cardinality.png` — 類別欄位基數對照圖",
        "4. `outputs/figures/02_02_fig4_temporal_coverage.png` — 時間軸紀錄筆數覆蓋圖",
        "5. `outputs/figures/02_02_fig5_host_multiplicity.png` — 實體群組重疊結構圖",
        "6. `outputs/figures/02_02_fig6_target_balance.png` — 目標類別佔比長條圖",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 7. 終端機精簡不折行摘要輸出 (寬度控制在 80 字元內)
    # ------------------------------------------------------------------
    print("=" * 76)
    print("階段 2 (02-02) 切分前結構與品質健檢精簡摘要")
    print("=" * 76)
    print(f"常數欄位數        : {len(constant_cols)} ({constant_cols})")
    print(f"完全重複列 / id重 : {exact_dup_rows} / {pk_dup_rows} (真矛盾衝突: {true_conflict_ids})")
    print(f"不可約雜訊特徵組  : {irreducible_noise_groups} 組 (屬真實常態，不可刪除)")
    print(f"多房源房東涵蓋率  : {multi_host_listings:,} / {n_rows:,} 筆 ({multi_host_listing_pct}%)")
    print(f"有效評分建模母體  : {valid_total:,} 筆 | 冷啟動非數值: {cold_start_cnt:,} 筆")
    print(f"正類 (rating<{threshold}) : {high_risk_cnt:,} 筆 ({high_risk_pct}%) | 負類: {low_risk_cnt:,} 筆 ({low_risk_pct}%)")
    print("-" * 76)

    # 終端機只印出「有異常或隱藏缺失」的欄位，畫面乾淨不折行
    flagged_df = quality_df[
        (quality_df["Explicit_NaN"] > 0)
        | (quality_df["Hidden_Missing"] > 0)
        | (quality_df["Hard_Bound_Err"] > 0)
    ][["Column", "Explicit_NaN", "Hidden_Missing", "Hard_Bound_Err"]]

    print("[檢出顯式缺失 / 隱藏缺失 / 硬邊界異常之欄位]")
    if flagged_df.empty:
        print("無異常欄位。")
    else:
        print(flagged_df.to_string(index=False))

    print("-" * 76)
    print("[rating 非數值標記清單]")
    print(non_numeric_rating_vc.to_string(index=False))
    print("-" * 76)
    print(f"完整報告已輸出 : {outputs_rel}/02_02_pre_split_audit_report.md")
    print(f"5+1 品管圖輸出 : {figures_rel}/02_02_fig1..fig6.png")
    print("健檢完成 (全程唯讀，嚴守切分前零統計量外洩鐵律)。")


if __name__ == "__main__":
    try:
        run_pre_split_audit()
    except Exception as exc:
        print(f"[ERROR] 切分前結構與品質健檢失敗：{exc}")
        raise