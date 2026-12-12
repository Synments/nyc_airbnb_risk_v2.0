"""階段 2 (02-01) 原始資料唯讀載入與基礎檢核腳本。

功能說明：
1. 透過 configs/config.yaml 與 src.utils 跨平臺相對路徑唯讀載入原始資料集。
2. 驗證 UTF-8 編碼、資料筆數 (Rows)、欄位數 (Columns) 與記憶體佔用 (MB)。
3. 逐欄盤點資料型態、缺失值筆數與比例、唯一值數量 (nunique) 與抽樣範例值。
4. 終端機輸出精簡不折行摘要，並自動將完整表格寫入 outputs/02_01_inspection_report.md。
5. 嚴格遵守邊界防護守則：全程唯讀，絕不對 data/raw/ 進行任何寫入或覆寫。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils import load_config, resolve_path


def format_sample_values(series: pd.Series, max_items: int = 3, max_len: int = 24) -> str:
    """擷取欄位前幾個非空唯一值作為範例，並截斷過長字串以利終端機閱讀。"""
    non_null_unique = series.dropna().unique()[:max_items]
    formatted: list[str] = []
    for val in non_null_unique:
        text = str(val).replace("\n", " ").replace("\r", " ").strip()
        if len(text) > max_len:
            text = text[: max_len - 3] + "..."
        formatted.append(text)
    return ", ".join(formatted)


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


def write_markdown_report(
    report_path: Path,
    raw_rel_path: str,
    file_size_mb: float,
    encoding_used: str,
    n_rows: int,
    n_cols: int,
    mem_usage_mb: float,
    summary_df: pd.DataFrame,
    rating_tables: list[tuple[str, str, pd.DataFrame]],
) -> None:
    """將完整盤點結果輸出為排版整齊之 Markdown 報告檔，供 VS Code 預覽檢視。"""
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        "# 階段 2 (02-01) 原始資料載入與基礎檢核報告",
        "",
        "> 本報告由 `src/data_inspection.py` 唯讀掃描自動產出，全程未對 `data/raw/` 進行任何寫入。",
        "",
        "## 1. 檔案與載入基礎驗證",
        "",
        "| 檢核項目 | 實測結果 |",
        "| --- | --- |",
        f"| 檔案路徑 (相對) | `{raw_rel_path}` |",
        f"| 檔案大小 (磁碟) | `{file_size_mb:.2f} MB` |",
        f"| 驗證編碼格式 | `{encoding_used}` |",
        f"| 資料維度 (形狀) | `{n_rows:,}` 筆資料 (Rows) x `{n_cols}` 個欄位 (Columns) |",
        f"| 記憶體佔用大小 | `{mem_usage_mb:.2f} MB` |",
        "",
        "## 2. 逐欄結構盤點清單 (全 22 欄含範例值)",
        "",
        dataframe_to_markdown(summary_df),
        "",
    ]

    if rating_tables:
        lines.extend(
            [
                "## 3. 評分相關欄位編碼概況 (前 10 大常見值)",
                "",
            ]
        )
        for col_name, col_dtype, vc_df in rating_tables:
            lines.append(f"### 欄位：`{col_name}` (`dtype={col_dtype}`)")
            lines.append("")
            lines.append(dataframe_to_markdown(vc_df))
            lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def inspect_raw_dataset() -> None:
    """唯讀載入原始 CSV 並輸出 02-01 基礎驗證與資料字典盤點資訊。"""
    cfg = load_config()
    raw_path: Path = resolve_path(cfg["paths"]["raw_data"])

    if not raw_path.exists():
        raise FileNotFoundError(f"找不到原始資料檔案：{raw_path}")

    file_size_mb = raw_path.stat().st_size / (1024 * 1024)

    # 嘗試以 UTF-8 編碼唯讀載入 (預設不自動把特定字串覆寫外之原始狀態)
    encoding_used = "utf-8"
    try:
        df = pd.read_csv(raw_path, encoding=encoding_used)
    except UnicodeDecodeError:
        encoding_used = "utf-8-sig"
        df = pd.read_csv(raw_path, encoding=encoding_used)

    n_rows, n_cols = df.shape
    mem_usage_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)

    print("=" * 72)
    print("階段 2 (02-01) 原始資料載入與基礎檢核報告")
    print("=" * 72)
    print(f"檔案路徑 (相對) : {cfg['paths']['raw_data']}")
    print(f"檔案大小 (磁碟) : {file_size_mb:.2f} MB")
    print(f"驗證編碼格式    : {encoding_used}")
    print(f"資料維度 (形狀) : {n_rows:,} 筆資料 (Rows) x {n_cols} 個欄位 (Columns)")
    print(f"記憶體佔用大小  : {mem_usage_mb:.2f} MB")
    print("=" * 72)

    # 逐欄盤點結構資訊
    records: list[dict[str, object]] = []
    for idx, col in enumerate(df.columns, start=1):
        s = df[col]
        missing_cnt = int(s.isna().sum())
        missing_pct = (missing_cnt / n_rows) * 100.0 if n_rows > 0 else 0.0
        records.append(
            {
                "No": idx,
                "Column": col,
                "Dtype": str(s.dtype),
                "Missing": missing_cnt,
                "Missing_%": round(missing_pct, 2),
                "Nunique": int(s.nunique(dropna=True)),
                "Samples": format_sample_values(s),
            }
        )

    summary_df = pd.DataFrame(records)

    # 終端機僅顯示精簡 6 欄 (總寬度約 75 字元)，避免在 PowerShell 中折行跑版
    terminal_cols = ["No", "Column", "Dtype", "Missing", "Missing_%", "Nunique"]
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 100)

    print("\n[逐欄結構精簡摘要 (完整含範例值表格已輸出至 Markdown 報告)]")
    print(summary_df[terminal_cols].to_string(index=False))

    # 額外檢視名稱包含 rating 的欄位之特殊字串與分佈概況 (確認無評分編碼方式)
    rating_cols = [c for c in df.columns if "rating" in c.lower()]
    rating_tables: list[tuple[str, str, pd.DataFrame]] = []
    if rating_cols:
        print("\n" + "=" * 72)
        print("[評分相關欄位編碼概況 (前 10 大常見值)]")
        for col in rating_cols:
            vc_series = df[col].value_counts(dropna=False).head(10)
            vc_df = vc_series.reset_index()
            vc_df.columns = [col, "Count"]
            vc_df["Ratio_%"] = (vc_df["Count"] / n_rows * 100.0).round(2)
            rating_tables.append((col, str(df[col].dtype), vc_df))

            print(f"\n欄位：{col} (dtype={df[col].dtype})")
            print(vc_df.to_string(index=False))

    # 自動寫出完整 Markdown 檢核報告至 outputs/
    outputs_rel = cfg.get("paths", {}).get("outputs", "outputs")
    report_path = resolve_path(outputs_rel) / "02_01_inspection_report.md"
    write_markdown_report(
        report_path=report_path,
        raw_rel_path=cfg["paths"]["raw_data"],
        file_size_mb=file_size_mb,
        encoding_used=encoding_used,
        n_rows=n_rows,
        n_cols=n_cols,
        mem_usage_mb=mem_usage_mb,
        summary_df=summary_df,
        rating_tables=rating_tables,
    )

    print("\n" + "=" * 72)
    print(f"完整報告已輸出 : {outputs_rel}/02_01_inspection_report.md")
    print("閱讀建議       : 於 VS Code 開啟報告檔後按 Ctrl + Shift + V 預覽排版表格")
    print("檢核完成 (全程唯讀，未對 data/raw/ 進行任何寫入)。")


if __name__ == "__main__":
    try:
        inspect_raw_dataset()
    except Exception as exc:
        print(f"[ERROR] 原始資料載入檢核失敗：{exc}")
        raise