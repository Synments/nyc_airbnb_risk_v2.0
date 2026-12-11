"""專案共用工具模組 (對應 ML Universal SOP v3.0 卡片 00-03)。

提供跨平臺相對路徑解析、YAML 組態檔讀取、全域隨機種子鎖定，
以及機器學習關鍵節點之輕量斷言檢核 (Lightweight Sanity Assertions)。
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml


def get_project_root() -> Path:
    """回傳專案根目錄的絕對路徑 (依據本檔案位於 src/utils.py 向上推算一層)。"""
    return Path(__file__).resolve().parent.parent


def resolve_path(relative_path: str | Path) -> Path:
    """將組態檔中的相對路徑轉換為跨平臺 Path 物件。"""
    return get_project_root() / Path(relative_path)


def load_config(config_rel_path: str = "configs/config.yaml") -> dict[str, Any]:
    """讀取集中式 YAML 組態檔。"""
    config_file = resolve_path(config_rel_path)
    if not config_file.exists():
        raise FileNotFoundError(f"找不到組態檔：{config_file}")
    with config_file.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_global_seed(seed: int = 42) -> int:
    """統一鎖定 Python 內建亂數與 NumPy 全域隨機種子。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed


# ============================================================
# 機器學習關鍵節點輕量斷言檢核 (Lightweight Sanity Assertions)
# ============================================================


def assert_row_count_match(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    step_name: str = "資料轉換",
) -> None:
    """檢核轉換前後樣本筆數是否完全一致，防止隱性遺漏或膨脹。"""
    assert len(before_df) == len(after_df), (
        f"[{step_name}] 樣本筆數不一致：轉換前 {len(before_df)} 筆，轉換後 {len(after_df)} 筆。"
    )


def assert_no_missing_target(
    y: pd.Series | np.ndarray,
    stage_name: str = "建模前檢核",
) -> None:
    """檢核目標變數 y 不含任何缺失值 (NaN / None)。"""
    missing_count = int(pd.isna(y).sum())
    assert missing_count == 0, (
        f"[{stage_name}] 目標變數仍包含 {missing_count} 筆缺失值，請先於決定性清洗階段排除。"
    )


def assert_feature_columns_match(
    expected_cols: Sequence[str],
    actual_cols: Sequence[str],
    context: str = "推論輸入檢核",
) -> None:
    """檢核特徵欄位名稱與順序是否與訓練階段 100% 一致。"""
    expected_list = list(expected_cols)
    actual_list = list(actual_cols)
    assert expected_list == actual_list, (
        f"[{context}] 特徵欄位或順序不符！\n"
        f"預期欄位 ({len(expected_list)} 欄)：{expected_list}\n"
        f"實際欄位 ({len(actual_list)} 欄)：{actual_list}"
    )


if __name__ == "__main__":
    # 卡片 00-03 輕量自我檢核：驗證組態讀取、隨機種子重現性、斷言與相對路徑
    cfg = load_config()
    project_name = cfg["project"]["name"]
    seed = set_global_seed(cfg["reproducibility"]["random_seed"])

    r1 = round(float(np.random.rand()), 6)
    set_global_seed(seed)
    r2 = round(float(np.random.rand()), 6)
    assert r1 == r2, "隨機種子重現性驗證失敗！"

    assert_feature_columns_match(["a", "b"], ["a", "b"], context="階段0自檢")
    raw_exists = resolve_path(cfg["paths"]["raw_data"]).exists()

    print(
        f"OK | {project_name} | seed: {seed} | "
        f"r1==r2: {r1 == r2} ({r1}) | raw_exists: {raw_exists}"
    )