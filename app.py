"""階段 6 (06-02) Streamlit 互動式線上原型應用程式 (NYC Airbnb 冷啟動品質風險預警)。

架構與防呆設計原則：
1. 前端零重複前處理邏輯 (Zero Training-Serving Skew)：
   - 所有輸入檢核、欄位對齊、前處理轉換、模型機率推論、固定門檻判定與單筆 TreeSHAP 解釋，
     一律呼叫統一介面 src/inference.py，本檔案僅負責 UI 互動與結果視覺化。
2. 雲端記憶體快取 (@st.cache_resource)：
   - 僅於伺服器啟動時載入一次 InferenceBundle (183.4 KB)，適配免費雲端 1 GB RAM 上限，
     且完全不依賴受 .gitignore 排除之 data/ 目錄。
3. 嚴格沿用階段 4 鎖定決策門檻：
   - 直接套用 configs/config.yaml 中鎖定之 decision_threshold = 0.165 (uncalibrated)。
4. 跨平臺圖表字型防呆：
   - 網頁介面使用繁體中文 (由瀏覽器渲染)；Matplotlib 圖表標籤統一採用 ASCII 英文，
     徹底避免 Linux 雲端容器缺少中文字型產生方框亂碼。
"""

from __future__ import annotations

import io
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.inference import (
    DEFAULT_SAMPLE_INPUT,
    HARD_BOUNDS,
    VALID_BOROUGHS,
    VALID_LICENSE_UI_OPTIONS,
    VALID_ROOM_TYPES,
    InferenceBundle,
    InputValidationError,
    explain_single,
    load_inference_bundle,
    predict_batch,
    predict_single,
)

matplotlib.use("Agg")

# ------------------------------------------------------------------------------
# 頁面基礎組態與資源快取
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="NYC Airbnb 冷啟動品質風險預警系統",
    page_icon="🗽",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="正在載入定案模型與推論組件...")
def get_cached_bundle() -> InferenceBundle:
    """透過 @st.cache_resource 確保定案模型與背景矩陣僅於啟動時載入記憶體一次。"""
    return load_inference_bundle()


# 簡報與互動展示用快速情境預設值 (100% 符合 t0 靜態白名單規格)
PRESET_SCENARIOS: dict[str, dict[str, Any]] = {
    "標準預設房源 (Manhattan Midtown)": dict(DEFAULT_SAMPLE_INPUT),
    "高風險商業短租範例 (Hotel / Exempt / 25 間代管)": {
        "neighbourhood_group": "Manhattan",
        "neighbourhood": "Hell's Kitchen",
        "latitude": 40.7638,
        "longitude": -73.9918,
        "room_type": "Hotel room",
        "price": 145.0,
        "minimum_nights": 1,
        "calculated_host_listings_count": 25,
        "availability_365": 360,
        "license": "Exempt",
        "bedrooms": 0.0,
        "beds": 1,
        "baths": 1.0,
    },
    "低風險合規自營範例 (Brooklyn Williamsburg / Registered)": {
        "neighbourhood_group": "Brooklyn",
        "neighbourhood": "Williamsburg",
        "latitude": 40.7081,
        "longitude": -73.9571,
        "room_type": "Entire home/apt",
        "price": 240.0,
        "minimum_nights": 2,
        "calculated_host_listings_count": 1,
        "availability_365": 60,
        "license": "Registered",
        "bedrooms": 2.0,
        "beds": 2,
        "baths": 1.5,
    },
}


# ------------------------------------------------------------------------------
# 視覺化繪圖函式 (全 ASCII 英文標籤，確保 Linux 雲端零亂碼)
# ------------------------------------------------------------------------------
def render_risk_gauge(prob: float, locked_tau: float) -> plt.Figure:
    """繪製簡潔水平風險機率量尺與階段 4 鎖定門檻標記線。"""
    fig, ax = plt.subplots(figsize=(7.6, 1.35))
    ax.barh([0], [1.0], color="#E9ECEF", height=0.45)

    bar_color = "#E63946" if prob >= locked_tau else "#2A9D8F"
    ax.barh([0], [min(prob, 1.0)], color=bar_color, height=0.45, alpha=0.92)
    ax.axvline(locked_tau, color="#1D3557", linestyle="--", linewidth=2.0)

    ax.text(
        locked_tau,
        0.34,
        f"Locked tau = {locked_tau:.3f}",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#1D3557",
    )
    ax.text(
        min(prob + 0.015, 0.88),
        0.0,
        f"{prob * 100:.2f}%",
        ha="left",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#1D3557",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.45, 0.65)
    ax.set_yticks([])
    ax.set_xlabel("Predicted High-Risk Probability P(rating < 4.5)", fontsize=8.8)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    fig.tight_layout()
    return fig


def render_local_shap_chart(shap_result: dict[str, Any], pred_prob: float) -> plt.Figure:
    """繪製單筆即時 TreeSHAP 正負貢獻水平長條圖 (機率空間)。"""
    contribs = shap_result["top_contributions"][::-1]
    labels = [f"{r['feature']} ({r['encoded_value']:.2f})" for r in contribs]
    vals = [float(r["shap_contribution"]) for r in contribs]
    colors = ["#E63946" if v > 0 else "#457B9D" for v in vals]

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    bars = ax.barh(labels, vals, color=colors, alpha=0.90)
    ax.axvline(0.0, color="#1D3557", linestyle="--", linewidth=1.1)

    max_abs = max(max((abs(v) for v in vals), default=0.02), 0.02)
    for bar, v in zip(bars, vals):
        offset = max_abs * 0.035 if v >= 0 else -max_abs * 0.035
        ha = "left" if v >= 0 else "right"
        ax.text(
            v + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{v:+.4f}",
            va="center",
            ha=ha,
            fontsize=8.2,
        )

    ax.set_xlim(-max_abs * 1.35, max_abs * 1.35)
    ax.set_xlabel("TreeSHAP Contribution to High-Risk Probability (Red: +Risk, Blue: -Risk)", fontsize=8.8)
    ax.set_title(
        f"Local TreeSHAP Breakdown | Base={shap_result['base_value']:.4f} -> Pred={pred_prob:.4f}",
        fontsize=10.2,
    )
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def render_batch_risk_hist(probs: np.ndarray, locked_tau: float) -> plt.Figure:
    """繪製批次推論結果之預測風險機率分佈直方圖。"""
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    ax.hist(probs, bins=min(25, max(6, len(probs) // 2)), color="#457B9D", edgecolor="white", alpha=0.88)
    ax.axvline(
        locked_tau,
        color="#E63946",
        linestyle="--",
        linewidth=1.8,
        label=f"Locked Threshold tau = {locked_tau:.3f}",
    )
    ax.set_xlabel("Predicted High-Risk Probability")
    ax.set_ylabel("Listing Count")
    ax.set_title("Batch Risk Probability Distribution", fontsize=10.2)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def build_batch_template_csv() -> bytes:
    """產出符合 t0 靜態白名單 13 欄規格之批次 CSV 範本 (含 3 筆代表範例)。"""
    sample_rows = list(PRESET_SCENARIOS.values())
    df_tmpl = pd.DataFrame(sample_rows)
    buf = io.StringIO()
    df_tmpl.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8-sig")


# ------------------------------------------------------------------------------
# 側邊欄：模型規格、鎖定門檻與研究邊界警語
# ------------------------------------------------------------------------------
def render_sidebar(bundle: InferenceBundle) -> None:
    """渲染側邊欄系統資訊、鎖定後處理參數與研究邊界警語。"""
    with st.sidebar:
        st.title("🗽 NYC Airbnb Risk v2.0")
        st.caption("無評分與新上架房源品質風險預測原型")
        st.divider()

        st.subheader("定案模型與鎖定組態")
        st.markdown(
            f"""
- **定案架構**：`SoftBlend (0.5 XGB + 0.5 LGB)`
- **推論產物體積**：`{bundle.model_size_kb:.1f} KB`
- **機率校準決議**：`{bundle.calibration_method}`
- **鎖定決策門檻**：`tau = {bundle.locked_threshold:.3f}`
- **預測時間點 ($t_0$)**：房源剛上架、零評論瞬間
"""
        )

        st.subheader("階段 5 獨立盲測成績 (n = 3,402)")
        c1, c2 = st.columns(2)
        c1.metric("PR-AUC", "0.2713")
        c2.metric("ROC-AUC", "0.7169")
        c3, c4 = st.columns(2)
        c3.metric("Brier", "0.1122")
        c4.metric("Recall@0.165", "54.2%")

        st.divider()
        st.warning(
            "**適用範圍與研究邊界警語**\n\n"
            "1. 本模型係以 2024 年紐約市橫斷面資料建置，僅適用紐約市房源冷啟動初篩，不可直接外推至其他城市。\n"
            "2. 僅使用上架靜態屬性，未涵蓋屋況實景、清潔度與房東即時溝通品質。\n"
            "3. 依階段 5 公平性審計，平價房源 (`<=$82`) 誤報率較高，無評分冷啟動池之商業代管佔比亦較高。\n"
            "4. TreeSHAP 歸因僅反映模型內部預測關聯與敏感度，**不等同於真實世界因果關係**。"
        )


# ------------------------------------------------------------------------------
# 主程式入口
# ------------------------------------------------------------------------------
def main() -> None:
    bundle = get_cached_bundle()
    render_sidebar(bundle)

    st.title("紐約市 Airbnb 無評分與新上架房源品質風險預警系統")
    st.markdown(
        "本原型依循 **ML Universal SOP v3.0** 建置，僅依據房源上架當下 ($t_0$) 可觀測之 **13 項靜態屬性**，"
        "即時預測房源未來落入低評分高風險 (`rating < 4.5`) 之機率，並套用階段 4 鎖定門檻 "
        f"`tau = {bundle.locked_threshold:.3f}` 提供風控覆核建議。"
    )

    tab_single, tab_batch, tab_about = st.tabs(
        [
            "🔍 單筆房源風險評估 (含即時 TreeSHAP)",
            "📂 批次 CSV 上傳推論",
            "📑 模型規格與研究邊界",
        ]
    )

    # ==========================================================================
    # Tab 1：單筆特徵互動輸入表單 + 即時 TreeSHAP 局部可解釋性
    # ==========================================================================
    with tab_single:
        # 快速帶入情境控制 (置於表單上方，便於簡報現場一鍵切換高／低風險範例)
        st.subheader("1. 選擇範例情境或自訂地理區位")
        col_pre, col_btn = st.columns([3, 1])
        preset_choice = col_pre.selectbox(
            "簡報展示快速情境 (選擇後點右側按鈕套用至下方表單)",
            options=list(PRESET_SCENARIOS.keys()),
            index=0,
        )
        if "form_defaults" not in st.session_state:
            st.session_state["form_defaults"] = dict(DEFAULT_SAMPLE_INPUT)
        if col_btn.button("套用範例情境", use_container_width=True):
            st.session_state["form_defaults"] = dict(PRESET_SCENARIOS[preset_choice])
            st.rerun()

        cur_def = st.session_state["form_defaults"]

        # 行政區與細分社區連動 (置於 st.form 外以即時更新合法社區選單與中位數預設座標)
        borough_nb_map: dict[str, list[str]] = bundle.ui_catalog.get("borough_neighbourhoods", {})
        nb_defaults_map: dict[str, dict[str, float]] = bundle.ui_catalog.get("neighbourhood_defaults", {})

        c_geo1, c_geo2 = st.columns(2)
        default_borough_idx = (
            VALID_BOROUGHS.index(cur_def["neighbourhood_group"])
            if cur_def["neighbourhood_group"] in VALID_BOROUGHS
            else 0
        )
        selected_borough = c_geo1.selectbox(
            "行政區 (neighbourhood_group)",
            options=list(VALID_BOROUGHS),
            index=default_borough_idx,
        )

        nb_options = borough_nb_map.get(selected_borough, ["Midtown"])
        default_nb_idx = (
            nb_options.index(cur_def["neighbourhood"])
            if cur_def["neighbourhood"] in nb_options
            else 0
        )
        selected_nb = c_geo2.selectbox(
            "細分社區 (neighbourhood)",
            options=nb_options,
            index=default_nb_idx,
            help="選單依訓練集該行政區出現頻率排序；切換社區將自動更新下方參考經緯度。",
        )

        # 若使用者切換了行政區或社區，預設座標自動對齊該社區中位數
        nb_ref = nb_defaults_map.get(selected_nb, {})
        if selected_nb == cur_def.get("neighbourhood"):
            init_lat = float(cur_def["latitude"])
            init_lon = float(cur_def["longitude"])
        else:
            init_lat = float(nb_ref.get("latitude", cur_def["latitude"]))
            init_lon = float(nb_ref.get("longitude", cur_def["longitude"]))

        st.subheader("2. 填寫上架靜態規格與營運參數 (t0 輸入規格)")
        with st.form(key="single_prediction_form"):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**房型與空間硬體規格**")
                room_idx = (
                    VALID_ROOM_TYPES.index(cur_def["room_type"])
                    if cur_def["room_type"] in VALID_ROOM_TYPES
                    else 0
                )
                room_type = st.selectbox("房型 (room_type)", options=list(VALID_ROOM_TYPES), index=room_idx)
                bedrooms = st.number_input(
                    "臥室數 (bedrooms，0 代表 Studio 套房)",
                    min_value=float(HARD_BOUNDS["bedrooms"][0]),
                    max_value=float(HARD_BOUNDS["bedrooms"][1]),
                    value=float(cur_def["bedrooms"]),
                    step=1.0,
                )
                beds = st.number_input(
                    "床位數 (beds，張)",
                    min_value=int(HARD_BOUNDS["beds"][0]),
                    max_value=int(HARD_BOUNDS["beds"][1]),
                    value=int(cur_def["beds"]),
                    step=1,
                )
                baths = st.number_input(
                    "衛浴數 (baths，間，支援 0.5 半套)",
                    min_value=float(HARD_BOUNDS["baths"][0]),
                    max_value=float(HARD_BOUNDS["baths"][1]),
                    value=float(cur_def["baths"]),
                    step=0.5,
                )

            with col2:
                st.markdown("**定價、入住規則與營運規模**")
                price = st.number_input(
                    "每晚定價 (price，USD 美元)",
                    min_value=float(HARD_BOUNDS["price"][0]),
                    max_value=float(HARD_BOUNDS["price"][1]),
                    value=float(cur_def["price"]),
                    step=5.0,
                    help=f"該社區訓練集中位數定價參考：${nb_ref.get('median_price', 150.0):.0f} USD",
                )
                minimum_nights = st.number_input(
                    "最低入住天數 (minimum_nights，晚)",
                    min_value=int(HARD_BOUNDS["minimum_nights"][0]),
                    max_value=int(HARD_BOUNDS["minimum_nights"][1]),
                    value=int(cur_def["minimum_nights"]),
                    step=1,
                    help="紐約市短租法規重要分界為 30 晚。",
                )
                host_listings = st.number_input(
                    "房東持有房源總數 (calculated_host_listings_count，間)",
                    min_value=int(HARD_BOUNDS["calculated_host_listings_count"][0]),
                    max_value=int(HARD_BOUNDS["calculated_host_listings_count"][1]),
                    value=int(cur_def["calculated_host_listings_count"]),
                    step=1,
                    help=">= 10 間歸類為大型商業代管房東。",
                )
                availability_365 = st.slider(
                    "年度可預訂開放天數 (availability_365，天/年)",
                    min_value=int(HARD_BOUNDS["availability_365"][0]),
                    max_value=int(HARD_BOUNDS["availability_365"][1]),
                    value=int(cur_def["availability_365"]),
                    step=1,
                )

            with col3:
                st.markdown("**合規狀態與精確地理座標**")
                lic_idx = (
                    VALID_LICENSE_UI_OPTIONS.index(cur_def["license"])
                    if cur_def["license"] in VALID_LICENSE_UI_OPTIONS
                    else 0
                )
                license_status = st.selectbox(
                    "短租執照狀態 (license)",
                    options=list(VALID_LICENSE_UI_OPTIONS),
                    index=lic_idx,
                    help="No License (無執照)、Exempt (法規豁免)、Registered (已合法註冊)。",
                )
                latitude = st.number_input(
                    "緯度 (latitude，度)",
                    min_value=float(HARD_BOUNDS["latitude"][0]),
                    max_value=float(HARD_BOUNDS["latitude"][1]),
                    value=float(np.clip(init_lat, HARD_BOUNDS["latitude"][0], HARD_BOUNDS["latitude"][1])),
                    step=0.001,
                    format="%.5f",
                )
                longitude = st.number_input(
                    "經度 (longitude，度)",
                    min_value=float(HARD_BOUNDS["longitude"][0]),
                    max_value=float(HARD_BOUNDS["longitude"][1]),
                    value=float(np.clip(init_lon, HARD_BOUNDS["longitude"][0], HARD_BOUNDS["longitude"][1])),
                    step=0.001,
                    format="%.5f",
                )
                enable_shap = st.checkbox(
                    "同步計算即時 TreeSHAP 單筆風險因子拆解 (約需 1~2 秒)",
                    value=True,
                )

            submitted = st.form_submit_button(
                "🚀 執行品質風險評估",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            payload = {
                "neighbourhood_group": selected_borough,
                "neighbourhood": selected_nb,
                "latitude": latitude,
                "longitude": longitude,
                "room_type": room_type,
                "price": price,
                "minimum_nights": minimum_nights,
                "calculated_host_listings_count": host_listings,
                "availability_365": availability_365,
                "license": license_status,
                "bedrooms": "Studio" if bedrooms == 0.0 else bedrooms,
                "beds": beds,
                "baths": baths,
            }
            st.session_state["form_defaults"] = {**payload, "bedrooms": bedrooms}

            try:
                res = predict_single(payload, bundle=bundle)
                st.divider()
                st.subheader("3. 品質風險推論結果")

                if res["is_high_risk"] == 1:
                    st.error(
                        f"**判定結果：{res['prediction_label']}** — "
                        f"預測高風險機率 **{res['risk_probability'] * 100:.2f}%** "
                        f"已達到或超過鎖定決策門檻 **{res['locked_threshold'] * 100:.1f}%**。"
                    )
                else:
                    st.success(
                        f"**判定結果：{res['prediction_label']}** — "
                        f"預測高風險機率 **{res['risk_probability'] * 100:.2f}%** "
                        f"低於鎖定決策門檻 **{res['locked_threshold'] * 100:.1f}%**。"
                    )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("預測高風險機率", f"{res['risk_probability'] * 100:.2f}%")
                m2.metric("鎖定決策門檻 (tau)", f"{res['locked_threshold'] * 100:.1f}%")
                m3.metric("風險分級提示", res["risk_tier"].split(" ")[0])
                m4.metric("推論延遲", f"{res['infer_ms']:.1f} ms")

                fig_gauge = render_risk_gauge(res["risk_probability"], res["locked_threshold"])
                st.pyplot(fig_gauge, clear_figure=True)
                plt.close(fig_gauge)

                if res["warnings"]:
                    for w_msg in res["warnings"]:
                        st.info(f"防呆提示：{w_msg}")

                if enable_shap:
                    with st.spinner("正在計算機率空間精確 TreeSHAP 風險因子貢獻..."):
                        shap_res = explain_single(payload, bundle=bundle, top_k=8)

                    st.subheader("4. 單筆即時 TreeSHAP 局部風險因子解析")
                    st.caption(
                        f"基準風險機率 (Base Value) = {shap_res['base_value'] * 100:.2f}% | "
                        f"SHAP 重建機率 = {shap_res['reconstructed_prob'] * 100:.2f}% | "
                        "註：SHAP 數值反映模型內部關聯與敏感度，不等同因果關係。"
                    )
                    fig_shap = render_local_shap_chart(shap_res, res["risk_probability"])
                    st.pyplot(fig_shap, clear_figure=True)
                    plt.close(fig_shap)

                    with st.expander("檢視前 8 大特徵貢獻明細表"):
                        st.dataframe(
                            pd.DataFrame(shap_res["top_contributions"]),
                            use_container_width=True,
                            hide_index=True,
                        )

            except InputValidationError as err:
                st.error("輸入資料未通過 t0 規格檢核，請修正以下項目：")
                for e_msg in err.errors:
                    st.markdown(f"- {e_msg}")
            except Exception as exc:
                st.error(f"推論過程發生未預期錯誤：{exc}")

    # ==========================================================================
    # Tab 2：批次 CSV 上傳推論 (選配增強)
    # ==========================================================================
    with tab_batch:
        st.subheader("批次新上架房源風險篩檢 (CSV 上傳)")
        st.markdown(
            "上傳包含標準 **13 項 $t_0$ 靜態白名單欄位** 之 CSV 檔案 (支援欄位亂序自動重排、`"
            "`Studio` 與 `Not specified` 容錯解析)，系統將統一透過 `src/inference.py` 執行整批推論。"
        )

        st.download_button(
            label="📥 下載標準 13 欄批次範例檔 (template_nyc_airbnb_t0.csv)",
            data=build_batch_template_csv(),
            file_name="template_nyc_airbnb_t0.csv",
            mime="text/csv",
        )

        uploaded_file = st.file_uploader(
            "請選擇要評估之房源 CSV 檔案",
            type=["csv"],
            help="建議單次上傳不超過 5,000 筆以維持雲端容器記憶體充裕。",
        )

        if uploaded_file is not None:
            try:
                batch_raw_df = pd.read_csv(uploaded_file)
                st.caption(f"已讀取檔案：`{uploaded_file.name}` ({len(batch_raw_df):,} 筆 x {batch_raw_df.shape[1]} 欄)")

                if st.button("🚀 開始執行批次推論", type="primary"):
                    with st.spinner("正在執行輸入檢核與批次風險推論..."):
                        out_df, batch_warns = predict_batch(batch_raw_df, bundle=bundle)

                    n_total = len(out_df)
                    n_high = int(out_df["is_high_risk"].sum())
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("總評估房源數", f"{n_total:,}")
                    k2.metric("高風險預警筆數", f"{n_high:,}")
                    k3.metric("高風險預警比例", f"{n_high / n_total * 100:.2f}%")
                    k4.metric("平均預測風險機率", f"{out_df['risk_probability'].mean() * 100:.2f}%")

                    if batch_warns:
                        with st.expander(f"檢視批次推論防呆提示 ({len(batch_warns)} 則)"):
                            for w_msg in batch_warns:
                                st.markdown(f"- {w_msg}")

                    fig_hist = render_batch_risk_hist(
                        out_df["risk_probability"].to_numpy(dtype=float),
                        bundle.locked_threshold,
                    )
                    st.pyplot(fig_hist, clear_figure=True)
                    plt.close(fig_hist)

                    st.dataframe(out_df.head(50), use_container_width=True)

                    out_csv_bytes = out_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="📤 下載完整批次風險預測結果 (CSV)",
                        data=out_csv_bytes,
                        file_name="nyc_airbnb_risk_predictions.csv",
                        mime="text/csv",
                    )

            except InputValidationError as err:
                st.error("上傳之 CSV 未通過 t0 欄位或物理硬邊界檢核：")
                for e_msg in err.errors:
                    st.markdown(f"- {e_msg}")
            except Exception as exc:
                st.error(f"讀取或推論批次檔案失敗：{exc}")

    # ==========================================================================
    # Tab 3：模型規格、獨立測試績效與研究限制透明揭露
    # ==========================================================================
    with tab_about:
        st.subheader("模型方法論與階段 5 獨立盲測摘要")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(
                """
**核心建模與防外洩架構**
- **問題定義**：二元分類 (`is_high_risk = 1` if `rating < 4.5`)，嚴格排除評論數、最後評論日與含 `★` 星等之標題文字。
- **切分與驗證**：依 `host_id` 執行 `StratifiedGroupKFold` (跨集房東零交集)，訓練／驗證集 `13,604` 筆、物理封存獨立測試集 `3,402` 筆。
- **定案模型**：`SoftBlend (0.5 XGBoost + 0.5 LightGBM)` 整合 37 維端到端前處理與領域特徵管線 (`138.3 KB`)。
- **後處理鎖定**：維持原始先驗 (`uncalibrated`, Test `Brier = 0.11218`)，於驗證集不對稱成本曲線谷底鎖定唯一門檻 `tau = 0.165`。
"""
            )
        with col_b:
            st.markdown(
                """
**獨立封存測試集單次盲測成績 (n = 3,402)**
- **主要指標 `PR-AUC`**：`0.2713` (Boot 95% CI: `[0.2394, 0.3074]`，隨機先驗 `1.94` 倍)
- **輔助指標 `ROC-AUC`**：`0.7169`
- **校準品質**：`Brier = 0.11218`、`ECE = 0.01818`
- **固定門檻 (`tau = 0.165`) 績效**：`Recall = 54.20%`、`Precision = 26.27%`、`F1 = 0.3539`、`Alert Rate = 28.87%`
"""
            )

        st.divider()
        st.subheader("已量化之研究限制與演算法公平性揭露")
        st.markdown(
            """
1. **行政區與定價區間公平性差距**：於單一全域門檻 `0.165` 下，`Budget (<=$82)` 切片誤報率達 `46.95%`，而 `Brooklyn` 因基率較低致召回率僅 `27.64%` (`EOD = 44.20%`)。本系統僅適合作為「人工覆核優先排序輔助工具」，不應作為全自動下架依據。
2. **冷啟動選擇偏誤 (Selection Bias)**：無評分冷啟動池 (`n = 3,752`) 中大型商業房東 (`>=10` 間) 佔比高達 `33.66%` (為訓練母體之 `2.51` 倍)，致實際冷啟動預警率高於歷史驗證基準 (`45.74%` vs. `28.23%`)。
3. **未觀測軟性體驗盲區**：純靜態表單無法觀測屋況實景整潔度、隔音與溝通回應速度，部分高信心漏報 (`FN`) 亦源於鄰近 `4.5` 分之邊界標籤雜訊 (`32.57%`)。
4. **歸因不等同因果**：所有 TreeSHAP 貢獻度皆反映模型預測關聯與敏感度，不可解讀為真實世界因果效應。
"""
        )


if __name__ == "__main__":
    main()