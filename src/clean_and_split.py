"""階段 3 (03-01) 決定性清洗、資料切分與防外洩邊界確立腳本。

功能說明：
1. 切分前決定性清洗 (Deterministic Cleaning — 僅執行逐筆獨立規則，零跨樣本統計量)：
   - 唯讀載入 data/raw/new_york_listings_2024.csv，絕不覆寫原始檔案。
   - 移除完全重複資料列，並剔除階段 2 鎖定之事後外洩黑名單、PII 與無效識別欄。
   - 清理所有白名單字串前後空白與不可見控制字元。
   - 解析 bedrooms ('Studio' -> 0.0 並衍生決定性旗標 is_studio)。
   - 解析 baths ('Not specified' -> NaN，嚴禁於切分前補值)。
   - 收斂 license 為低基數狀態 ('No License' / 'Exempt' / 'Registered')。
   - 執行硬性領域邊界校驗 (僅標記明顯物理違規為 NaN，不執行統計離群裁切)。
   - 清洗 rating：將非數值樣本 ('No rating' / 'New') 獨立分離為冷啟動推論母體，
     有效評分母體依 rating < 4.5 轉換為二元目標 is_high_risk 後移除原始 rating。
2. 無外洩群組分層切分 (StratifiedGroupKFold)：
   - 使用 configs/config.yaml 鎖定之 random_seed=42 與 cv_folds=5。
   - 依 host_id 群組隔離、is_high_risk 分層，取第 0 折 (約 20%) 為獨立測試集，
     其餘 4 折 (約 80%) 為訓練／驗證集。
3. 防外洩斷言與測試集物理封存：
   - 嚴格斷言樣本總數守恆、房東 (host_id) 跨集零交集、房源 (id) 跨集零交集與目標零缺失。
   - 匯出固化 train_idx.parquet、test_idx.parquet、train_val.parquet 與 cold_start_pool.parquet。
   - 將獨立測試集物理封存於 data/processed/test_sealed/ 並設為唯讀屬性。
   - 產出終端機精簡摘要與完整報告 outputs/03_01_cleaning_split_report.md。
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils import (
    assert_no_missing_target,
    load_config,
    resolve_path,
    set_global_seed,
)


def sanitize_string_series(series: pd.Series) -> pd.Series:
    """逐筆清除字串前後空白與不可見控制字元 (\\n, \\r, \\t)。"""
    cleaned = (
        series.astype(str)
        .str.replace(r"[\r\n\t]+", " ", regex=True)
        .str.strip()
    )
    # 保留原本的缺失值狀態，避免將 NaN 誤轉為字串 "nan"
    return cleaned.where(~series.isna(), other=np.nan)


def save_dataframe_parquet_or_csv(df: pd.DataFrame, target_parquet_path: Path) -> Path:
    """優先以 Parquet 格式儲存資料表；若環境缺少 pyarrow 則安全退回 CSV。"""
    target_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    # 若目標檔案先前已設為唯讀，於重跑更新前先解除唯讀權限
    if target_parquet_path.exists():
        os.chmod(target_parquet_path, stat.S_IWRITE | stat.S_IREAD)

    try:
        df.to_parquet(target_parquet_path, index=False)
        return target_parquet_path
    except ImportError:
        fallback_path = target_parquet_path.with_suffix(".csv")
        if fallback_path.exists():
            os.chmod(fallback_path, stat.S_IWRITE | stat.S_IREAD)
        df.to_csv(fallback_path, index=False, encoding="utf-8")
        print(f"[WARN] 環境未安裝 pyarrow，已自動退回儲存為：{fallback_path.name}")
        return fallback_path


def set_file_readonly(file_path: Path) -> None:
    """將封存檔案設定為作業系統唯讀屬性，降低意外覆寫風險。"""
    if file_path.exists():
        os.chmod(file_path, stat.S_IREAD)


def deterministic_clean(
    raw_df: pd.DataFrame,
    whitelist: list[str],
    group_col: str,
    target_col: str,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """執行切分前決定性清洗 (100% 逐筆獨立，零跨樣本統計量)。

    回傳：
        modeling_df: 具備有效評分之建模母體 (含 id, host_id, 白名單清洗特徵, is_studio, is_high_risk)
        cold_start_df: 無評分之冷啟動推論母體 (含 id, host_id, 白名單清洗特徵, is_studio)
        audit_counts: 清洗過程之筆數稽核字典
    """
    df = raw_df.copy()
    initial_rows = len(df)

    # 1. 移除完全重複資料列 (防禦性決定性清洗)
    df = df.drop_duplicates().reset_index(drop=True)
    dedup_removed = initial_rows - len(df)

    # 2. 僅保留主鍵 id、群組切分鍵 host_id、白名單特徵與目標來源欄 rating
    #    此步驟同步剔除事後外洩黑名單 (4 欄)、PII (host_name) 與含 ★ 外洩之 name
    keep_cols = ["id", group_col, *whitelist, "rating"]
    missing_expected = [c for c in keep_cols if c not in df.columns]
    if missing_expected:
        raise ValueError(f"原始資料缺少預期欄位：{missing_expected}")
    df = df[keep_cols].copy()

    # 3. 逐筆清除字串欄位前後空白與不可見控制字元
    str_cols = [
        "neighbourhood_group",
        "neighbourhood",
        "room_type",
        "license",
        "bedrooms",
        "baths",
        "rating",
    ]
    for col in str_cols:
        df[col] = sanitize_string_series(df[col])

    # 4. 決定性解析 bedrooms：'Studio' -> 0.0，並保留套房布林旗標 is_studio
    df["is_studio"] = (df["bedrooms"] == "Studio").astype("int8")
    bedrooms_mapped = df["bedrooms"].replace({"Studio": "0"})
    df["bedrooms"] = pd.to_numeric(bedrooms_mapped, errors="coerce").astype("float64")

    # 5. 決定性解析 baths：'Not specified' 轉為標準 NaN (嚴禁於切分前補值)
    baths_hidden_tokens = {"Not specified", "NA", "N/A", "NULL", "None", ""}
    baths_cleaned = df["baths"].where(~df["baths"].isin(baths_hidden_tokens), other=np.nan)
    df["baths"] = pd.to_numeric(baths_cleaned, errors="coerce").astype("float64")
    baths_nan_count = int(df["baths"].isna().sum())

    # 6. 決定性收斂 license 為三類低基數狀態 (100% 對齊階段 6 Streamlit 下拉選單)
    df["license"] = np.where(
        df["license"].isin(["No License", "Exempt"]),
        df["license"],
        "Registered",
    )

    # 7. 硬性領域邏輯衝突校驗 (僅將明顯違反物理常理之硬錯誤標為 NaN，不做統計離群裁切)
    hard_err_count = 0
    hard_rules = [
        ("price", df["price"] <= 0),
        ("minimum_nights", df["minimum_nights"] < 1),
        ("availability_365", (df["availability_365"] < 0) | (df["availability_365"] > 365)),
        ("latitude", (df["latitude"] < 40.45) | (df["latitude"] > 40.95)),
        ("longitude", (df["longitude"] < -74.30) | (df["longitude"] > -73.65)),
        ("calculated_host_listings_count", df["calculated_host_listings_count"] < 1),
        ("beds", df["beds"] < 0),
        ("bedrooms", df["bedrooms"] < 0),
        ("baths", df["baths"] < 0),
    ]
    for col, violation_mask in hard_rules:
        n_viol = int(violation_mask.sum())
        if n_viol > 0:
            df.loc[violation_mask, col] = np.nan
            hard_err_count += n_viol

    # 8. 目標變數轉換與右設限冷啟動母體分離
    rating_num = pd.to_numeric(df["rating"], errors="coerce")
    valid_rating_mask = rating_num.notna() & (rating_num >= 0.0) & (rating_num <= 5.0)

    # 無評分／非數值樣本獨立歸入冷啟動推論池 (嚴禁預設標為負類)
    feature_cols_final = [*whitelist, "is_studio"]
    cold_start_df = df.loc[~valid_rating_mask, ["id", group_col, *feature_cols_final]].copy()
    cold_start_df = cold_start_df.reset_index(drop=True)

    # 有效評分建模母體：生成二元目標 is_high_risk 並移除原始 rating 避免洩漏
    modeling_df = df.loc[valid_rating_mask, ["id", group_col, *feature_cols_final]].copy()
    modeling_df[target_col] = (rating_num.loc[valid_rating_mask] < threshold).astype("int8")
    modeling_df = modeling_df.reset_index(drop=True)

    assert_no_missing_target(modeling_df[target_col], stage_name="03-01 決定性清洗後")

    audit_counts = {
        "initial_rows": initial_rows,
        "dedup_removed": dedup_removed,
        "baths_nan_count": baths_nan_count,
        "hard_err_marked_nan": hard_err_count,
        "modeling_rows": len(modeling_df),
        "cold_start_rows": len(cold_start_df),
    }
    return modeling_df, cold_start_df, audit_counts


def run_cleaning_and_splitting() -> None:
    """執行 03-01 決定性清洗、群組分層切分、防外洩斷言與獨立測試集封存。"""
    cfg = load_config()
    seed = set_global_seed(int(cfg["reproducibility"]["random_seed"]))

    paths_cfg = cfg["paths"]
    raw_path = resolve_path(paths_cfg["raw_data"])
    processed_rel = (
        paths_cfg.get("processed_data")
        or paths_cfg.get("processed_dir")
        or "data/processed"
    )
    processed_dir = resolve_path(processed_rel)
    sealed_test_dir = processed_dir / "test_sealed"
    outputs_rel = paths_cfg.get("outputs") or paths_cfg.get("outputs_dir") or "outputs"
    outputs_dir = resolve_path(outputs_rel)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg["data"]
    target_col = str(data_cfg["target_col"])
    group_col = str(data_cfg["group_col"])
    threshold = float(data_cfg["risk_rating_threshold"])
    whitelist = list(data_cfg["feature_whitelist"])

    split_cfg = cfg["split"]
    cv_folds = int(split_cfg.get("cv_folds", 5))

    # 1. 唯讀載入原始資料集
    raw_df = pd.read_csv(raw_path, encoding="utf-8")

    # 2. 執行切分前決定性清洗
    modeling_df, cold_start_df, audit = deterministic_clean(
        raw_df=raw_df,
        whitelist=whitelist,
        group_col=group_col,
        target_col=target_col,
        threshold=threshold,
    )

    # 3. 執行 StratifiedGroupKFold 群組分層切分 (外層取第 0 折約 20% 作為獨立測試集)
    sgkf = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    X_dummy = modeling_df.drop(columns=[target_col])
    y_all = modeling_df[target_col]
    groups_all = modeling_df[group_col]

    train_pos_idx, test_pos_idx = next(sgkf.split(X_dummy, y_all, groups=groups_all))
    train_val_df = modeling_df.iloc[train_pos_idx].reset_index(drop=True)
    test_df = modeling_df.iloc[test_pos_idx].reset_index(drop=True)

    # 4. 嚴格防外洩斷言檢核 (Zero-Leakage Assertions)
    assert len(train_val_df) + len(test_df) == len(modeling_df), "切分前後總筆數不守恆！"

    train_hosts = set(train_val_df[group_col].unique())
    test_hosts = set(test_df[group_col].unique())
    host_overlap = train_hosts.intersection(test_hosts)
    assert len(host_overlap) == 0, f"偵測到群組外洩！跨集重疊房東數：{len(host_overlap)}"

    train_ids = set(train_val_df["id"].unique())
    test_ids = set(test_df["id"].unique())
    id_overlap = train_ids.intersection(test_ids)
    assert len(id_overlap) == 0, f"偵測到樣本外洩！跨集重疊房源 ID 數：{len(id_overlap)}"

    assert "rating" not in train_val_df.columns, "外洩警報：原始 rating 欄位未移除！"
    assert "rating" not in test_df.columns, "外洩警報：原始 rating 欄位未移除！"
    assert_no_missing_target(train_val_df[target_col], stage_name="訓練／驗證集")
    assert_no_missing_target(test_df[target_col], stage_name="獨立測試集")

    # 5. 固化子集資料與唯一索引，並將獨立測試集物理封存且設為唯讀
    train_val_path = save_dataframe_parquet_or_csv(
        train_val_df, processed_dir / "train_val.parquet"
    )
    train_idx_path = save_dataframe_parquet_or_csv(
        train_val_df[["id", group_col]].copy(), processed_dir / "train_idx.parquet"
    )
    cold_start_path = save_dataframe_parquet_or_csv(
        cold_start_df, processed_dir / "cold_start_pool.parquet"
    )

    test_sealed_path = save_dataframe_parquet_or_csv(
        test_df, sealed_test_dir / "test.parquet"
    )
    test_idx_path = save_dataframe_parquet_or_csv(
        test_df[["id", group_col]].copy(), sealed_test_dir / "test_idx.parquet"
    )

    # 物理封存保護：將 test_sealed 內檔案設為作業系統唯讀
    set_file_readonly(test_sealed_path)
    set_file_readonly(test_idx_path)

    # 6. 彙整切分品質指標 (僅計算樣本數、房東群組數與正類比例，絕不計算測試集特徵統計量)
    n_mod = len(modeling_df)
    n_train = len(train_val_df)
    n_test = len(test_df)

    mod_pos_rate = float(modeling_df[target_col].mean() * 100.0)
    train_pos_cnt = int(train_val_df[target_col].sum())
    train_pos_rate = float(train_val_df[target_col].mean() * 100.0)
    test_pos_cnt = int(test_df[target_col].sum())
    test_pos_rate = float(test_df[target_col].mean() * 100.0)

    # 7. 自動輸出完整 Markdown 稽核報告至 outputs/03_01_cleaning_split_report.md
    report_path = outputs_dir / "03_01_cleaning_split_report.md"
    md_lines = [
        "# 階段 3 (03-01) 決定性清洗、資料切分與防外洩驗證自動報告",
        "",
        "> 本報告由 `src/clean_and_split.py` 自動產出。所有清洗規則皆為逐筆獨立之決定性轉換 (零跨樣本統計量)，且獨立測試集已物理封存於 `data/processed/test_sealed/` 並設為唯讀，未檢視任何測試集特徵分佈。",
        "",
        "## 1. 切分前決定性清洗稽核摘要",
        "",
        "| 稽核項目 | 實測數值 | 說明 |",
        "| --- | --- | --- |",
        f"| 原始資料載入筆數 | `{audit['initial_rows']:,}` 筆 | 唯讀載入 `data/raw/new_york_listings_2024.csv` |",
        f"| 移除完全重複列數 | `{audit['dedup_removed']}` 筆 | 執行 `drop_duplicates()` 防禦性去重 |",
        f"| `baths` 轉標準 `NaN` 筆數 | `{audit['baths_nan_count']}` 筆 | `Not specified` 轉為 `NaN`，留待階段 3 訓練集擬合補值 |",
        f"| 物理硬邊界違規標記 `NaN` 數 | `{audit['hard_err_marked_nan']}` 筆 | 經緯度、價格 `<= 0`、最低天數 `< 1` 等硬邊界檢核 |",
        f"| 獨立分離之冷啟動無評分母體 | `{audit['cold_start_rows']:,}` 筆 | `No rating` + `New`，獨立存於 `cold_start_pool` |",
        f"| 有效評分建模母體筆數 | `{audit['modeling_rows']:,}` 筆 | 轉換為二元目標 `is_high_risk` (`rating < {threshold}`)，並移除 `rating` |",
        "",
        "## 2. 無外洩群組分層切分結果 (`StratifiedGroupKFold`)",
        "",
        "| 子集名稱 | 樣本筆數 (佔建模母體%) | 獨立房東數 (`host_id`) | 正類筆數 (`is_high_risk=1`) | 正類佔比 (%) |",
        "| --- | --- | --- | --- | --- |",
        f"| 建模母體總計 | `{n_mod:,}` (`100.00%`) | `{modeling_df[group_col].nunique():,}` | `{int(modeling_df[target_col].sum()):,}` | `{mod_pos_rate:.2f}%` |",
        f"| **訓練／驗證集 (`train_val`)** | `{n_train:,}` (`{n_train / n_mod * 100:.2f}%`) | `{len(train_hosts):,}` | `{train_pos_cnt:,}` | `{train_pos_rate:.2f}%` |",
        f"| **封存測試集 (`test_sealed`)** | `{n_test:,}` (`{n_test / n_mod * 100:.2f}%`) | `{len(test_hosts):,}` | `{test_pos_cnt:,}` | `{test_pos_rate:.2f}%` |",
        "",
        "## 3. 防外洩斷言檢核結果 (Zero-Leakage Assertions)",
        "",
        "| 斷言項目 | 實測結果 | 狀態 |",
        "| --- | --- | --- |",
        f"| 切分前後樣本總數守恆 (`{n_train:,} + {n_test:,} == {n_mod:,}`) | 吻合 | PASS |",
        f"| 跨集房東 (`{group_col}`) 交集數 | `{len(host_overlap)}` 位 | PASS (零群組外洩) |",
        f"| 跨集房源 (`id`) 交集數 | `{len(id_overlap)}` 筆 | PASS (零樣本重疊) |",
        "| 原始評分欄位 (`rating`) 移除確認 | 已移除 | PASS (零目標外洩) |",
        "| 訓練與測試目標變數缺失數 | `0` 筆 | PASS |",
        "| 獨立測試集檔案唯讀封存屬性 | 已設定唯讀 | PASS (直至階段 5 解封) |",
        "",
        "## 4. 固化輸出檔案清冊 (位於 `data/processed/`，受 `.gitignore` 隔離)",
        "",
        f"- 訓練／驗證集：`{train_val_path.relative_to(resolve_path('.'))}`",
        f"- 訓練／驗證集索引：`{train_idx_path.relative_to(resolve_path('.'))}`",
        f"- 冷啟動推論母體：`{cold_start_path.relative_to(resolve_path('.'))}`",
        f"- 物理封存測試集 (唯讀)：`{test_sealed_path.relative_to(resolve_path('.'))}`",
        f"- 物理封存測試集索引 (唯讀)：`{test_idx_path.relative_to(resolve_path('.'))}`",
        "",
    ]
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 8. 終端機精簡不折行摘要輸出 (寬度 <= 78 字元)
    print("=" * 76)
    print("階段 3 (03-01) 決定性清洗、資料切分與防外洩驗證精簡摘要")
    print("=" * 76)
    print(f"隨機種子 / 切分策略 : seed={seed} | StratifiedGroupKFold (n_splits={cv_folds})")
    print(f"原始筆數 / 去重移除 : {audit['initial_rows']:,} 筆 / {audit['dedup_removed']} 筆")
    print(f"建模母體 / 冷啟動池 : {n_mod:,} 筆 / {audit['cold_start_rows']:,} 筆")
    print(f"baths 轉 NaN 筆數   : {audit['baths_nan_count']} 筆 (切分前不補值)")
    print("-" * 76)
    print(f"訓練／驗證集 (train): {n_train:,} 筆 ({n_train/n_mod*100:.2f}%) | 房東: {len(train_hosts):,} | 正類: {train_pos_rate:.2f}%")
    print(f"封存測試集 (test)   : {n_test:,} 筆 ({n_test/n_mod*100:.2f}%) | 房東: {len(test_hosts):,} | 正類: {test_pos_rate:.2f}%")
    print("-" * 76)
    print(f"[斷言驗證] 房東跨集交集 : {len(host_overlap)} (PASS)")
    print(f"[斷言驗證] 房源跨集交集 : {len(id_overlap)} (PASS)")
    print("[物理封存] 獨立測試集已存至 data/processed/test_sealed/ 並設為唯讀")
    print(f"完整報告已輸出      : {outputs_rel}/03_01_cleaning_split_report.md")
    print("03-01 執行完成 (全程零測試集統計量外洩)。")


if __name__ == "__main__":
    try:
        run_cleaning_and_splitting()
    except Exception as exc:
        print(f"[ERROR] 03-01 決定性清洗與資料切分失敗：{exc}")
        raise