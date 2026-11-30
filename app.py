"""
美股 11 大行業與子行業 ETF 資金流向及均線距離 Dashboard (Streamlit)
嚴格規則：任何缺失數據一律顯示為 NA，絕不假定或以 0 替代。
"""

import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="美股行業 ETF 資金流向與均線 Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_DIR = "data"
ETF_FILE = os.path.join(DATA_DIR, "etf_summary.parquet")
HOLDINGS_FILE = os.path.join(DATA_DIR, "holdings_detail.parquet")
META_FILE = os.path.join(DATA_DIR, "metadata.json")


def fmt_val(val, suffix="", decimals=2, signed=False):
    """格式化數值；若為 NaN / None 則嚴格回傳 'NA'。"""
    if val is None or pd.isna(val):
        return "NA"
    try:
        num = float(val)
        if np.isnan(num) or np.isinf(num):
            return "NA"
        sign = "+" if (signed and num > 0) else ""
        return f"{sign}{num:.{decimals}f}{suffix}"
    except (ValueError, TypeError):
        return "NA"


def fmt_text(val):
    if val is None or pd.isna(val) or str(val).strip() == "":
        return "NA"
    return str(val).strip()


def style_ma_dist(val):
    """均線距離視覺高亮：0% ~ +3% 起漲區標綠；> +15% 過熱標橙紅；< -10% 弱勢標深紅。"""
    if pd.isna(val):
        return "color: #888888;"
    if 0.0 <= val <= 3.0:
        return "background-color: #d4edda; color: #155724; font-weight: bold;"
    if val > 15.0:
        return "background-color: #f8d7da; color: #721c24; font-weight: bold;"
    if val < -10.0:
        return "color: #b71c1c;"
    return ""


def style_cmf(val):
    if pd.isna(val):
        return "color: #888888;"
    if val >= 0.10:
        return "background-color: #d4edda; color: #155724; font-weight: bold;"
    if val <= -0.10:
        return "background-color: #f8d7da; color: #721c24; font-weight: bold;"
    return ""


@st.cache_data(ttl=600)
def load_data():
    if not (os.path.exists(ETF_FILE) and os.path.exists(HOLDINGS_FILE)):
        return None, None, None
    etf_df = pd.read_parquet(ETF_FILE)
    holdings_df = pd.read_parquet(HOLDINGS_FILE)
    meta = {}
    if os.path.exists(META_FILE):
        with open(META_FILE, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return etf_df, holdings_df, meta


etf_df, holdings_df, meta = load_data()

st.title("📊 美股行業 ETF 資金流向與均線距離")

if etf_df is None or holdings_df is None:
    st.warning("尚未找到預計算數據檔（`data/etf_summary.parquet`）。請先在 GitHub Actions 執行一次「Update ETF Dashboard Data」排程，完成後重新整理此頁面。")
    st.stop()

updated_str = fmt_text(meta.get("updated_utc"))
spy_date = fmt_text(meta.get("spy_last_date"))
spy_5d = fmt_val(meta.get("spy_ret_5d_pct"), "%", 2, signed=True)
spy_20d = fmt_val(meta.get("spy_ret_20d_pct"), "%", 2, signed=True)

st.caption(f"數據更新時間：{updated_str} ｜ 基準 SPY 最新交易日：{spy_date}（5日: {spy_5d} / 20日: {spy_20d}）")

tab1, tab2 = st.tabs(["🌐 行業資金流向總覽", "🔍 單一 ETF 成份股下鑽"])

# ==========================================
# Tab 1: 行業資金流向總覽
# ==========================================
with tab1:
    sectors = ["全部行業"] + sorted([s for s in etf_df["sector"].dropna().unique().tolist()])
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        selected_sector = st.selectbox("篩選 11 大行業", sectors, index=0)
    with col_f2:
        sort_options = {
            "CMF(20) 資金流向 (由高至低)": ("cmf_20", False),
            "20日相對強弱 RS vs SPY": ("rs_20d_vs_spy", False),
            "5日相對強弱 RS vs SPY": ("rs_5d_vs_spy", False),
            "RVOL 量比 (由高至低)": ("rvol_20", False),
            "距 50MA 偏離率 (由低至高)": ("dist_50ma_pct", True),
            "板塊廣度 % > 50MA (由高至低)": ("breadth_above_50ma_pct", False),
        }
        sort_label = st.selectbox("排序依據", list(sort_options.keys()), index=0)

    filtered = etf_df.copy()
    if selected_sector != "全部行業":
        filtered = filtered[filtered["sector"] == selected_sector]

    sort_col, sort_asc = sort_options[sort_label]
    filtered = filtered.sort_values(by=sort_col, ascending=sort_asc, na_position="last")

    # 互動散點圖（僅繪製 X/Y 均有效之標的，絕不對缺失數據補 0）
    st.subheader("板塊趨勢位置 vs 資金流向散點圖")
    plot_df = filtered.dropna(subset=["dist_50ma_pct", "cmf_20"]).copy()
    omitted_cnt = len(filtered) - len(plot_df)
    if len(plot_df) > 0:
        plot_df["sector_label"] = plot_df["sector"].apply(fmt_text)
        plot_df["sub_sector_label"] = plot_df["sub_sector"].apply(fmt_text)
        plot_df["breadth_50_str"] = plot_df["breadth_above_50ma_pct"].apply(lambda x: fmt_val(x, "%", 1))
        plot_df["rvol_str"] = plot_df["rvol_20"].apply(lambda x: fmt_val(x, "x", 2))
        plot_df["rs20_str"] = plot_df["rs_20d_vs_spy"].apply(lambda x: fmt_val(x, "%", 2, signed=True))

        # 氣泡大小僅供視覺呈現：若廣度為 NA，設最小固定點尺寸 8（懸停仍顯示 NA）
        plot_df["_marker_size"] = plot_df["breadth_above_50ma_pct"].apply(
            lambda x: max(float(x), 10.0) if pd.notna(x) else 8.0
        )

        fig = px.scatter(
            plot_df,
            x="dist_50ma_pct",
            y="cmf_20",
            size="_marker_size",
            color="sector_label",
            text="etf_code",
            hover_name="etf_code",
            hover_data={
                "sub_sector_label": True,
                "dist_50ma_pct": ":.2f",
                "cmf_20": ":.3f",
                "breadth_50_str": True,
                "rvol_str": True,
                "rs20_str": True,
                "_marker_size": False,
                "sector_label": False,
            },
            labels={
                "dist_50ma_pct": "距 50MA 偏離率 (%)",
                "cmf_20": "CMF(20) 資金流向",
                "sub_sector_label": "子行業",
                "breadth_50_str": "成份股 >50MA",
                "rvol_str": "RVOL 量比",
                "rs20_str": "20日 RS vs SPY",
                "sector_label": "11大行業",
            },
            height=460,
        )
        fig.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.6)
        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.6)
        fig.update_traces(textposition="top center", textfont_size=10)
        fig.update_layout(margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, use_container_width=True)
        if omitted_cnt > 0:
            st.caption(f"註：另有 {omitted_cnt} 隻 ETF 因缺少 50MA 或 CMF(20) 數據（NA）而未繪製於散點圖，請見下方總表。")
    else:
        st.info("目前篩選條件下沒有同時具備 50MA 偏離率與 CMF(20) 的有效數據（皆為 NA）。")

    # ETF 總覽明細表
    st.subheader(f"ETF 總覽清單（共 {len(filtered)} 隻）")
    display_cols = [
        "etf_code", "sub_sector", "price", "chg_1d_pct",
        "dist_20ma_pct", "dist_50ma_pct", "dist_200ma_pct",
        "cmf_20", "rvol_20", "rs_5d_vs_spy", "rs_20d_vs_spy",
        "breadth_above_50ma_pct", "breadth_above_200ma_pct", "holdings_as_of"
    ]
    tbl = filtered[display_cols].copy()
    tbl["sub_sector"] = tbl["sub_sector"].apply(fmt_text)
    tbl["holdings_as_of"] = tbl["holdings_as_of"].apply(fmt_text)

    tbl.columns = [
        "ETF", "子行業", "現價", "日漲跌%",
        "距20MA%", "距50MA%", "距200MA%",
        "CMF(20)", "RVOL", "5日RS%", "20日RS%",
        "廣度>50MA%", "廣度>200MA%", "持倉基準日"
    ]

    styled_tbl = (
        tbl.style
        .format(
            {
                "現價": lambda x: fmt_val(x, "", 2),
                "日漲跌%": lambda x: fmt_val(x, "%", 2, signed=True),
                "距20MA%": lambda x: fmt_val(x, "%", 2, signed=True),
                "距50MA%": lambda x: fmt_val(x, "%", 2, signed=True),
                "距200MA%": lambda x: fmt_val(x, "%", 2, signed=True),
                "CMF(20)": lambda x: fmt_val(x, "", 3, signed=True),
                "RVOL": lambda x: fmt_val(x, "x", 2),
                "5日RS%": lambda x: fmt_val(x, "%", 2, signed=True),
                "20日RS%": lambda x: fmt_val(x, "%", 2, signed=True),
                "廣度>50MA%": lambda x: fmt_val(x, "%", 1),
                "廣度>200MA%": lambda x: fmt_val(x, "%", 1),
            },
            na_rep="NA",
        )
        .map(style_ma_dist, subset=["距20MA%", "距50MA%", "距200MA%"])
        .map(style_cmf, subset=["CMF(20)"])
    )
    st.dataframe(styled_tbl, use_container_width=True, hide_index=True, height=520)

# ==========================================
# Tab 2: 單一 ETF 成份股下鑽
# ==========================================
with tab2:
    etf_options = etf_df["etf_code"].tolist()
    etf_labels = {
        row["etf_code"]: f"{row['etf_code']} — {fmt_text(row['sub_sector'])} ({fmt_text(row['sector'])})"
        for _, row in etf_df.iterrows()
    }
    selected_etf = st.selectbox(
        "選擇要查看成份股的 ETF",
        options=etf_options,
        format_func=lambda x: etf_labels.get(x, x),
    )

    etf_info = etf_df[etf_df["etf_code"] == selected_etf].iloc[0]

    c1, c2 = st.columns(2)
    with c1:
        st.metric(
            label=f"{selected_etf} 現價（日漲跌）",
            value=fmt_val(etf_info["price"], "", 2),
            delta=None if pd.isna(etf_info["chg_1d_pct"]) else fmt_val(etf_info["chg_1d_pct"], "%", 2, signed=True),
        )
        st.metric(
            label="距 20MA / 50MA / 200MA",
            value=f"{fmt_val(etf_info['dist_20ma_pct'], '%', 1, True)} / {fmt_val(etf_info['dist_50ma_pct'], '%', 1, True)} / {fmt_val(etf_info['dist_200ma_pct'], '%', 1, True)}",
        )
    with c2:
        st.metric(
            label="CMF(20) / RVOL 量比",
            value=f"{fmt_val(etf_info['cmf_20'], '', 3, True)} / {fmt_val(etf_info['rvol_20'], 'x', 2)}",
        )
        valid_50 = int(etf_info["valid_50ma_cnt"]) if pd.notna(etf_info["valid_50ma_cnt"]) else 0
        total_h = int(etf_info["holdings_total"]) if pd.notna(etf_info["holdings_total"]) else 0
        st.metric(
            label=f"成份股 >50MA 廣度（有效 {valid_50}/{total_h}）",
            value=fmt_val(etf_info["breadth_above_50ma_pct"], "%", 1),
        )

    st.caption(
        f"持倉基準日：{fmt_text(etf_info['holdings_as_of'])} ｜ 數據來源：{fmt_text(etf_info['api_source'])} ｜ 最後交易日：{fmt_text(etf_info['last_date'])}"
    )

    h_df = holdings_df[holdings_df["etf_code"] == selected_etf].copy()
    col_h1, col_h2 = st.columns(2)
    with col_h1:
        h_sort_map = {
            "權重 % (由高至低)": ("weight_pct", False),
            "距 20MA % (由低至高，搵回踩起漲)": ("dist_20ma_pct", True),
            "距 50MA % (由低至高)": ("dist_50ma_pct", True),
            "今日漲跌幅 % (由高至低)": ("chg_1d_pct", False),
            "RVOL 量比 (由高至低)": ("rvol_20", False),
            "CMF(20) 資金流向 (由高至低)": ("cmf_20", False),
        }
        h_sort_label = st.selectbox("成份股排序", list(h_sort_map.keys()), index=0)
    with col_h2:
        search_kw = st.text_input("搜尋代碼或公司名", value="", placeholder="例如 NVDA")

    if search_kw.strip():
        kw = search_kw.strip().lower()
        h_df = h_df[
            h_df["stock_ticker"].fillna("").str.lower().str.contains(kw)
            | h_df["name"].fillna("").str.lower().str.contains(kw)
        ]

    h_sort_col, h_sort_asc = h_sort_map[h_sort_label]
    h_df = h_df.sort_values(by=h_sort_col, ascending=h_sort_asc, na_position="last")

    h_cols = [
        "stock_ticker", "name", "weight_pct", "price", "chg_1d_pct",
        "dist_20ma_pct", "dist_50ma_pct", "dist_200ma_pct", "rvol_20", "cmf_20"
    ]
    h_tbl = h_df[h_cols].copy()
    h_tbl["stock_ticker"] = h_tbl["stock_ticker"].apply(fmt_text)
    h_tbl["name"] = h_tbl["name"].apply(fmt_text)
    h_tbl.columns = [
        "EODHD Ticker", "公司名稱", "權重%", "現價", "日漲跌%",
        "距20MA%", "距50MA%", "距200MA%", "RVOL", "CMF(20)"
    ]

    styled_h = (
        h_tbl.style
        .format(
            {
                "權重%": lambda x: fmt_val(x, "%", 2),
                "現價": lambda x: fmt_val(x, "", 2),
                "日漲跌%": lambda x: fmt_val(x, "%", 2, signed=True),
                "距20MA%": lambda x: fmt_val(x, "%", 2, signed=True),
                "距50MA%": lambda x: fmt_val(x, "%", 2, signed=True),
                "距200MA%": lambda x: fmt_val(x, "%", 2, signed=True),
                "RVOL": lambda x: fmt_val(x, "x", 2),
                "CMF(20)": lambda x: fmt_val(x, "", 3, signed=True),
            },
            na_rep="NA",
        )
        .map(style_ma_dist, subset=["距20MA%", "距50MA%", "距200MA%"])
        .map(style_cmf, subset=["CMF(20)"])
    )
    st.dataframe(styled_h, use_container_width=True, hide_index=True, height=550)
