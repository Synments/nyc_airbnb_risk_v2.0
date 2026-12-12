"""階段 2 (02-03) 目標變數品質審查與外洩排查腳本 (Target Audit & Leakage Screening)。

功能說明：
1. 嚴格遵守「切分前防資料外洩鐵律」：
   - 僅審查目標變數 (rating / is_high_risk) 之單變量品質、分佈與門檻邊界。
   - 嚴禁計算任何特徵 (X) 與目標變數 (y) 之相關係數或交叉統計。
2. 執行隱性目標外洩掃描：
   - 針對高基數文字欄位 (如 name) 掃描是否暗藏星等符號或評分字串，提供強制排除之實證。
   - 逐欄核對 configs/config.yaml 之白名單、黑名單、群組鍵與 PII 角色完整性。
3. 執行標籤品質進階盤點：
   - 盤點右設限冷啟動母體 (No rating / New) 與建模母體間之房東重疊概況。
   - 盤點建模母體之評論數成熟度層級 (純單變量筆數統計，不交叉 y)，作為雜訊標籤意識依據。
4. 雙軌輸出：終端機顯示精簡不折行摘要，完整表格輸出至 outputs/02_03_target_leakage_report.md，
   並繪製純目標變數分佈圖至 outputs/figures/02_03_fig1_target_rating_dist.png。
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import load_config, resolve_path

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


def plot_target_rating_distribution(
    valid_ratings: pd.Series,
    threshold: float,
    out_path: Path,
) -> None:
    """繪製純目標來源欄位 (rating) 之分佈與 4.5 風險門檻切分示意圖。"""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))

    bins = np.arange(0.0, 5.1, 0.1)
    low_part = valid_ratings[valid_ratings < threshold]
    high_part = valid_ratings[valid_ratings >= threshold]

    ax.hist(
        low_part,
        bins=bins,
        color="#E63946",
        alpha=0.85,
        edgecolor="white",
        label=f"Class 1: High Risk (rating < {threshold}, n={len(low_part):,})",
    )
    ax.hist(
        high_part,
        bins=bins,
        color="#4C9F70",
        alpha=0.85,
        edgecolor="white",
        label=f"Class 0: Low Risk (rating >= {threshold}, n={len(high_part):,})",
    )
    ax.axvline(
        threshold,
        color="#1D3557",
        linestyle="--",
        linewidth=1.8,
        label=f"Risk Threshold = {threshold}",
    )

    ax.set_xlim(1.0, 5.05)
    ax.set_xlabel("Numeric Rating (Target Source Variable)")
    ax.set_ylabel("Listing Count")
    ax.set_title("Fig 1 (02-03). Univariate Distribution of Valid Ratings & Risk Cutoff")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_target_leakage_audit() -> None:
    """執行 02-03 目標變數品質審查與外洩排查。"""
    cfg = load_config()
    paths_cfg = cfg.get("paths", {})
    raw_path = resolve_path(paths_cfg["raw_data"])
    outputs_rel = paths_cfg.get("outputs") or "outputs"
    figures_rel = paths_cfg.get("figures") or "outputs/figures"
    outputs_dir = resolve_path(outputs_rel)
    figures_dir = resolve_path(figures_rel)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg.get("data", {})
    threshold = float(data_cfg.get("risk_rating_threshold") or 4.5)
    group_col = str(data_cfg.get("group_col") or "host_id")
    whitelist = list(data_cfg.get("feature_whitelist") or [])
    excl_cfg = (
        data_cfg.get("excluded_columns_skeleton")
        or data_cfg.get("excluded_columns")
        or {}
    )

    df = pd.read_csv(raw_path, encoding="utf-8")
    n_rows, n_cols = df.shape

    # ------------------------------------------------------------------
    # 1. 目標變數 (rating / is_high_risk) 單變量品質與門檻邊界審查
    # ------------------------------------------------------------------
    rating_clean_str = df["rating"].astype(str).str.strip()
    rating_num = pd.to_numeric(rating_clean_str, errors="coerce")

    valid_mask = rating_num.notna()
    valid_ratings = rating_num[valid_mask]
    n_valid = int(valid_mask.sum())
    n_cold_start = int((~valid_mask).sum())

    high_risk_cnt = int((valid_ratings < threshold).sum())
    low_risk_cnt = int((valid_ratings >= threshold).sum())
    imbalance_ratio = round(low_risk_cnt / high_risk_cnt, 2) if high_risk_cnt > 0 else 0.0

    # 檢視門檻 4.5 附近之樣本聚集度 (協助理解邊界敏感度)
    near_below_cnt = int(((valid_ratings >= threshold - 0.1) & (valid_ratings < threshold)).sum())
    near_above_cnt = int(((valid_ratings >= threshold) & (valid_ratings < threshold + 0.1)).sum())
    exact_threshold_cnt = int((valid_ratings == threshold).sum())
    exact_five_cnt = int((valid_ratings == 5.0).sum())

    # 單變量目標分佈圖 (僅針對 target variable，符合 02-03 規範)
    fig_path = figures_dir / "02_03_fig1_target_rating_dist.png"
    plot_target_rating_distribution(valid_ratings, threshold, fig_path)

    # ------------------------------------------------------------------
    # 2. 隱性目標外洩掃描：檢查 name 文字欄位是否內嵌星等符號 (★) 或評分
    # ------------------------------------------------------------------
    name_str = df["name"].astype(str)
    star_symbol_mask = name_str.str.contains("★", na=False)
    star_symbol_cnt = int(star_symbol_mask.sum())
    star_symbol_pct = round(star_symbol_cnt / n_rows * 100.0, 2)

    # 擷取 3 筆含星等符號之 name 範例 (作為強制隔離實證)
    star_samples = name_str[star_symbol_mask].head(3).tolist()

    # ------------------------------------------------------------------
    # 3. 標籤成熟度與雜訊意識盤點 (僅統計建模母體之評論數級距，不交叉 y)
    # ------------------------------------------------------------------
    valid_reviews = df.loc[valid_mask, "number_of_reviews"]
    rev_bins = [-1, 0, 1, 2, 5, 20, np.inf]
    rev_labels = ["0 reviews", "1 review", "2 reviews", "3-5 reviews", "6-20 reviews", ">20 reviews"]
    rev_binned = pd.cut(valid_reviews, bins=rev_bins, labels=rev_labels)
    rev_dist = rev_binned.value_counts().reindex(rev_labels, fill_value=0).reset_index()
    rev_dist.columns = ["Review_Maturity_Tier", "Listing_Count"]
    rev_dist["Ratio_%"] = (rev_dist["Listing_Count"] / n_valid * 100.0).round(2)

    low_maturity_cnt = int((valid_reviews <= 2).sum())
    low_maturity_pct = round(low_maturity_cnt / n_valid * 100.0, 2)

    # ------------------------------------------------------------------
    # 4. 建模母體與冷啟動母體之房東群組結構盤點
    # ------------------------------------------------------------------
    modeling_hosts = set(df.loc[valid_mask, group_col].unique())
    cold_start_hosts = set(df.loc[~valid_mask, group_col].unique())
    overlap_hosts = modeling_hosts.intersection(cold_start_hosts)

    modeling_host_counts = df.loc[valid_mask, group_col].value_counts()
    modeling_multi_hosts = int((modeling_host_counts > 1).sum())
    modeling_multi_listings = int(modeling_host_counts[modeling_host_counts > 1].sum())
    modeling_multi_pct = round(modeling_multi_listings / n_valid * 100.0, 2)

    # ------------------------------------------------------------------
    # 5. 全 22 欄對照 t0 外洩與角色隔離總表核對
    # ------------------------------------------------------------------
    target_source_set = set(excl_cfg.get("target_source") or ["rating"])
    post_event_set = set(
        excl_cfg.get("post_event_leakage")
        or excl_cfg.get("post_event_blacklist")
        or [
            "number_of_reviews",
            "last_review",
            "reviews_per_month",
            "number_of_reviews_ltm",
        ]
    )
    identifier_pii_set = set(
        excl_cfg.get("identifiers_and_pii")
        or excl_cfg.get("identifiers_pii")
        or ["id", "name", "host_name"]
    )
    whitelist_set = set(whitelist)
    sensitive_set = {"neighbourhood_group", "price"}

    screening_rows: list[dict[str, str]] = []
    unassigned_cols: list[str] = []

    for col in df.columns:
        if col in whitelist_set:
            role = "輸入特徵白名單 (X)"
            t0_status = "<= t0 可觀測"
            action = "納入特徵池 (敏感切片註記)" if col in sensitive_set else "納入特徵池"
        elif col in target_source_set:
            role = "目標變數來源 (y Source)"
            t0_status = "> t0 (結果本身)"
            action = "僅供轉換目標 y，嚴禁入 X"
        elif col in post_event_set:
            role = "事後外洩黑名單"
            t0_status = "> t0 (事後營運累積)"
            action = "強制排除"
        elif col == group_col:
            role = "群組切分鍵 (Group Key)"
            t0_status = "<= t0 實體識別"
            action = "不入 X，專供 StratifiedGroupKFold"
        elif col in identifier_pii_set:
            if col == "host_name":
                role = "PII 個人識別資訊"
                t0_status = "隱私排除"
                action = "強制排除"
            elif col == "name":
                role = "高基數文字 + 隱性星等外洩"
                t0_status = "> t0 內嵌評分風險"
                action = "強制排除 (含 ★ 星等字串)"
            else:
                role = "高基數無效識別欄"
                t0_status = "流水編號"
                action = "強制排除"
        else:
            role = "未歸類"
            t0_status = "待確認"
            action = "需檢查"
            unassigned_cols.append(col)

        screening_rows.append(
            {
                "Column": col,
                "Role_Classification": role,
                "t0_Timing_Audit": t0_status,
                "Stage3_Action": action,
            }
        )

    screening_df = pd.DataFrame(screening_rows)

    # ------------------------------------------------------------------
    # 6. 輸出完整 Markdown 報告至 outputs/02_03_target_leakage_report.md
    # ------------------------------------------------------------------
    report_path = outputs_dir / "02_03_target_leakage_report.md"
    samples_md = "\n".join([f"- `{s}`" for s in star_samples]) if star_samples else "- 無"

    md_lines = [
        "# 階段 2 (02-03) 目標變數品質審查與外洩排查自動報告",
        "",
        "> 本報告由 `src/target_leakage_audit.py` 唯讀掃描自動產出，嚴格遵守切分前零 X--y 關聯窺探原則。",
        "",
        "## 1. 目標變數品質、不平衡比例與邊界審查",
        "",
        "| 審查指標 | 實測數值 |",
        "| --- | --- |",
        f"| 總樣本筆數 | `{n_rows:,}` 筆 |",
        f"| 有效數值評分建模母體 | `{n_valid:,}` 筆 (`{round(n_valid / n_rows * 100, 2)}%`) |",
        f"| 無評分／右設限冷啟動母體 (`No rating` + `New`) | `{n_cold_start:,}` 筆 (`{round(n_cold_start / n_rows * 100, 2)}%`) |",
        f"| 有效評分值域 (`min` ~ `max`) | `{valid_ratings.min():.2f}` ~ `{valid_ratings.max():.2f}` |",
        f"| 正類 `is_high_risk = 1` (`rating < {threshold}`) | `{high_risk_cnt:,}` 筆 (**`{round(high_risk_cnt / n_valid * 100, 2)}%`**) |",
        f"| 負類 `is_high_risk = 0` (`rating >= {threshold}`) | `{low_risk_cnt:,}` 筆 (**`{round(low_risk_cnt / n_valid * 100, 2)}%`**) |",
        f"| 類別不平衡比 (`Class 0 : Class 1`) | **`{imbalance_ratio} : 1`** |",
        f"| 滿分 `rating == 5.0` 筆數 (佔建模母體) | `{exact_five_cnt:,}` 筆 (`{round(exact_five_cnt / n_valid * 100, 2)}%`) |",
        f"| 門檻邊界聚集：`[4.4, 4.5)` / `== 4.5` / `[4.5, 4.6)` | `{near_below_cnt:,}` / `{exact_threshold_cnt:,}` / `{near_above_cnt:,}` 筆 |",
        "",
        "## 2. 隱性目標外洩實證掃描 (`name` 欄位)",
        "",
        f"- 檢出內嵌星等符號 `★` 之房源標題筆數：**`{star_symbol_cnt:,}` 筆 (`{star_symbol_pct}%`)**",
        "- 結論：`name` 欄位並非單純房源標題，而是直接內嵌了事後評分結果 (如 `★4.85` 或 `★New`)，屬嚴重的**直接目標外洩 (Target Leakage)**，強制排除於任何特徵工程與建模流程之外。",
        "",
        "### 抽樣實證 (前 3 筆含 `★` 之 `name` 字串)",
        samples_md,
        "",
        "## 3. 標籤成熟度與雜訊意識盤點 (建模母體，純單變量統計)",
        "",
        dataframe_to_markdown(rev_dist),
        "",
        f"- 低評論數高雜訊風險樣本 (`number_of_reviews <= 2`)：**`{low_maturity_cnt:,}` 筆 (`{low_maturity_pct}%`)**",
        "- 備註：此類樣本之平均星等易受單一偶發評價劇烈波動，屬典型主觀標籤雜訊；本階段嚴禁窺視其與 y 之關聯，亦不提前刪除，將於階段 5 誤差分析與折外預測 (OOF) 檢視其影響。",
        "",
        "## 4. 建模母體與冷啟動母體房東群組結構",
        "",
        "| 群組統計項目 | 實測數值 |",
        "| --- | --- |",
        f"| 建模母體 (`n={n_valid:,}`) 獨立房東數 | `{len(modeling_hosts):,}` 位 |",
        f"| 建模母體多房源房東數 / 涵蓋房源數 (佔比) | `{modeling_multi_hosts:,}` 位 / `{modeling_multi_listings:,}` 筆 (`{modeling_multi_pct}%`) |",
        f"| 冷啟動母體 (`n={n_cold_start:,}`) 獨立房東數 | `{len(cold_start_hosts):,}` 位 |",
        f"| 同時出現在建模母體與冷啟動母體之重疊房東數 | `{len(overlap_hosts):,}` 位 |",
        "",
        "## 5. 全 22 欄對照 t0 外洩排查與隔離清冊",
        "",
        dataframe_to_markdown(screening_df),
        "",
        f"- 未歸類欄位檢查：`{len(unassigned_cols)}` 個 ({unassigned_cols})",
        "",
        "## 6. 產出圖表",
        "",
        f"- `{figures_rel}/02_03_fig1_target_rating_dist.png` — 純目標來源欄位 (`rating`) 單變量分佈與 4.5 切分門檻圖",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # ------------------------------------------------------------------
    # 7. 終端機精簡不折行摘要輸出 (寬度 <= 78 字元)
    # ------------------------------------------------------------------
    print("=" * 76)
    print("階段 2 (02-03) 目標變數品質審查與外洩排查精簡摘要")
    print("=" * 76)
    print(f"有效建模母體 / 冷啟動 : {n_valid:,} 筆 / {n_cold_start:,} 筆 (右設限不標為負類)")
    print(f"有效評分值域          : {valid_ratings.min():.2f} ~ {valid_ratings.max():.2f} (滿分 5.0: {exact_five_cnt:,} 筆)")
    print(f"正類 / 負類           : {high_risk_cnt:,} ({high_risk_cnt/n_valid*100:.2f}%) / {low_risk_cnt:,} ({low_risk_cnt/n_valid*100:.2f}%)")
    print(f"類別不平衡比 (0 : 1)  : {imbalance_ratio} : 1")
    print(f"門檻邊界 [4.4,4.5)    : {near_below_cnt:,} 筆 | ==4.5: {exact_threshold_cnt:,} 筆 | [4.5,4.6): {near_above_cnt:,} 筆")
    print("-" * 76)
    print(f"[隱性外洩掃描] name 含 '★' 符號 : {star_symbol_cnt:,} / {n_rows:,} 筆 ({star_symbol_pct}%)")
    print(f"[雜訊標籤意識] 建模母體 <=2 則評論: {low_maturity_cnt:,} 筆 ({low_maturity_pct}%)")
    print(f"[建模母體群組] 多房源房東涵蓋率   : {modeling_multi_listings:,} / {n_valid:,} 筆 ({modeling_multi_pct}%)")
    print(f"[跨母體重疊]   同時有評分與無評分房東: {len(overlap_hosts):,} 位")
    print(f"[22 欄歸類檢查] 未歸類欄位數      : {len(unassigned_cols)}")
    print("-" * 76)
    print(f"完整報告已輸出 : {outputs_rel}/02_03_target_leakage_report.md")
    print(f"目標分佈圖輸出 : {figures_rel}/02_03_fig1_target_rating_dist.png")
    print("審查完成 (全程唯讀，嚴守零 X--y 關聯窺探鐵律)。")


if __name__ == "__main__":
    try:
        run_target_leakage_audit()
    except Exception as exc:
        print(f"[ERROR] 目標變數品質審查與外洩排查失敗：{exc}")
        raise