"""
美股行業 ETF 與成份股指標計算引擎 (EODHD All-in-One + Google Sheets)
嚴格規則：任何缺失或日數不足的數據一律保留為 NaN (前端顯示為 NA)，絕不假定或補 0。
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import gspread
import numpy as np
import pandas as pd
import requests
from google.oauth2.service_account import Credentials

# ==========================================
# 環境變數設定 (透過 GitHub Secrets 注入)
# ==========================================
EODHD_API_TOKEN = os.environ.get("EODHD_API_TOKEN", "").strip()
SPREADSHEET_ID = os.environ.get("TARGET_SPREADSHEET_ID", "").strip()
GOOGLE_CREDENTIALS_JSON = os.environ.get("GOOGLE_CREDENTIALS_JSON", "").strip()

SUMMARY_SHEET_NAME = os.environ.get("SUMMARY_SHEET_NAME", "Summary")
OUTPUT_DIR = "data"
LOOKBACK_DAYS = 420  # 約 280+ 交易日，確保 200MA 計算充足
MAX_WORKERS = 8      # 併發數，兼顧速度與 EODHD 每分鐘 1,000 requests 上限

US_EXCHANGES = {
    "US", "USA", "NASDAQ", "NYSE", "NYSE ARCA", "ARCA",
    "NYSE MKT", "AMEX", "BATS", "CBOE", "OTC", "OTCQX", "OTCQB", "PINK"
}

EXCHANGE_ALIAS_MAP = {
    "TOKYO": "TSE", "JPX": "TSE", "TSE": "TSE",
    "HKEX": "HK", "HKG": "HK", "HK": "HK",
    "LONDON": "LSE", "LSE": "LSE",
    "TORONTO": "TO", "TSX": "TO",
    "XETRA": "XETRA", "FRA": "F",
    "EURONEXT PARIS": "PA", "EPA": "PA",
    "SIX": "SW", "ASX": "AU", "KRX": "KO", "TWSE": "TW"
}


def format_eodhd_ticker(code: str, exchange: str, country: str) -> str:
    """將代碼與交易所轉換為 EODHD 標準格式 (例如 NVDA.US, 6861.TSE)。"""
    clean_code = str(code or "").strip()
    if not clean_code:
        return ""
    if "." in clean_code:
        return clean_code

    ex = str(exchange or "").strip().upper()
    ctry = str(country or "").strip().upper()

    if ex in US_EXCHANGES:
        return f"{clean_code}.US"
    if ex in EXCHANGE_ALIAS_MAP:
        return f"{clean_code}.{EXCHANGE_ALIAS_MAP[ex]}"
    if ex:
        return f"{clean_code}.{ex}"
    if ctry in {"USA", "UNITED STATES", "US"}:
        return f"{clean_code}.US"
    return clean_code


def sanitize_sheet_name(name: str) -> str:
    for ch in ["[", "]", "*", "?", "/", chr(92), ":"]:
        name = name.replace(ch, "_")
    return name[:99]


def connect_google_sheet():
    if not GOOGLE_CREDENTIALS_JSON or not SPREADSHEET_ID:
        raise ValueError("缺少 GOOGLE_CREDENTIALS_JSON 或 TARGET_SPREADSHEET_ID 環境變數。")
    creds_dict = json.loads(GOOGLE_CREDENTIALS_JSON)
    scopes = [
        "https://www.googleapis.com/auth/spreadsheets.readonly",
        "https://www.googleapis.com/auth/drive.readonly",
    ]
    creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
    gc = gspread.authorize(creds)
    return gc.open_by_key(SPREADSHEET_ID)


def load_master_data(ss):
    """使用批次讀取 (values_batch_get) 一次過讀取所有 ETF 分頁，避免觸發 Google 60次/分鐘 限流。"""
    summary_ws = ss.worksheet(SUMMARY_SHEET_NAME)
    summary_raw = summary_ws.get_all_values()
    if len(summary_raw) < 2:
        raise ValueError("Summary 工作表沒有任何數據。")

    etf_records = []
    valid_etf_codes = []

    for row in summary_raw[1:]:
        row = row + [""] * max(0, 13 - len(row))
        etf_code = row[0].strip()
        eodhd_code = row[1].strip() or (f"{etf_code}.US" if etf_code else "")
        sector = row[2].strip() or None
        sub_sector = row[3].strip() or None
        status = row[4].strip()
        api_source = row[5].strip() or None
        as_of_date = row[7].strip() or None

        if not etf_code or "❌" in status:
            continue

        etf_records.append({
            "etf_code": etf_code,
            "eodhd_ticker": eodhd_code,
            "sector": sector,
            "sub_sector": sub_sector,
            "api_source": api_source,
            "holdings_as_of": as_of_date,
        })
        valid_etf_codes.append(etf_code)

    # 取得試算表內實際存在的分頁名稱，避免 batch_get 因個別缺失分頁報錯
    existing_titles = {ws.title for ws in ss.worksheets()}
    target_pairs = []
    for code in valid_etf_codes:
        sname = sanitize_sheet_name(code)
        if sname in existing_titles:
            target_pairs.append((code, sname))

    ranges = [f"'{sname}'!A2:I" for _, sname in target_pairs]
    holdings_records = []

    if ranges:
        # 一次過批次拉取所有 ETF 分頁（只計 1 次 API Read 請求！）
        batch_res = ss.values_batch_get(ranges=ranges)
        value_ranges = batch_res.get("valueRanges", [])

        for (etf_code, _), vr in zip(target_pairs, value_ranges):
            h_rows = vr.get("values", [])
            for hr in h_rows:
                hr = hr + [""] * max(0, 9 - len(hr))
                raw_code = hr[1].strip()
                if not raw_code:
                    continue
                exchange = hr[2].strip()
                name = hr[3].strip() or None
                h_sector = hr[4].strip() or None
                h_industry = hr[5].strip() or None
                country = hr[6].strip() or None
                weight_str = hr[8].strip().replace("%", "")
                try:
                    weight = float(weight_str) if weight_str != "" else np.nan
                except ValueError:
                    weight = np.nan

                ticker = format_eodhd_ticker(raw_code, exchange, country)
                holdings_records.append({
                    "etf_code": etf_code,
                    "stock_ticker": ticker,
                    "raw_code": raw_code,
                    "exchange": exchange or None,
                    "name": name,
                    "stock_sector": h_sector,
                    "stock_industry": h_industry,
                    "country": country,
                    "weight_pct": weight,
                })

    etf_df = pd.DataFrame(etf_records)
    holdings_df = pd.DataFrame(holdings_records)
    return etf_df, holdings_df


def fetch_eod_history(ticker: str, from_date: str, session: requests.Session):
    """透過 EODHD Historical EOD API 抓取單一標的日線 OHLCV（支援美股及全球交易所）。"""
    url = f"https://eodhd.com/api/eod/{ticker}"
    params = {
        "api_token": EODHD_API_TOKEN,
        "from": from_date,
        "fmt": "json",
    }
    for attempt in range(3):
        try:
            resp = session.get(url, params=params, timeout=20)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list) and len(data) > 0:
                    return ticker, data
                return ticker, None
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            return ticker, None
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return ticker, None


def compute_metrics_from_ohlcv(ohlcv_list: list) -> dict:
    """
    嚴格計算技術指標：
    - 若交易日數不足（例如 < 200 日），對應均線與距離一律回傳 np.nan（絕不估算）。
    - 若成交量缺失或為 0，對應 RVOL / CMF 一律回傳 np.nan。
    """
    empty = {
        "last_date": None,
        "price": np.nan,
        "chg_1d_pct": np.nan,
        "ret_5d_pct": np.nan,
        "ret_20d_pct": np.nan,
        "sma_20": np.nan,
        "sma_50": np.nan,
        "sma_200": np.nan,
        "dist_20ma_pct": np.nan,
        "dist_50ma_pct": np.nan,
        "dist_200ma_pct": np.nan,
        "volume": np.nan,
        "dollar_vol": np.nan,
        "rvol_20": np.nan,
        "cmf_20": np.nan,
    }
    if not ohlcv_list:
        return empty

    df = pd.DataFrame(ohlcv_list)
    required_cols = {"date", "high", "low", "close", "adjusted_close", "volume"}
    if not required_cols.issubset(df.columns):
        return empty

    df = df.sort_values("date").reset_index(drop=True)
    for col in ["high", "low", "close", "adjusted_close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["adjusted_close", "close"]).reset_index(drop=True)
    df = df[df["adjusted_close"] > 0].reset_index(drop=True)
    n = len(df)
    if n == 0:
        return empty

    adj = df["adjusted_close"]
    close = df["close"]
    vol = df["volume"]

    last_date = str(df.loc[n - 1, "date"])
    last_adj = float(adj.iloc[-1])
    last_close = float(close.iloc[-1])
    last_vol = float(vol.iloc[-1]) if pd.notna(vol.iloc[-1]) and vol.iloc[-1] > 0 else np.nan
    last_dollar_vol = (last_close * last_vol) if pd.notna(last_vol) else np.nan

    chg_1d = ((last_adj / adj.iloc[-2]) - 1.0) * 100.0 if n >= 2 and adj.iloc[-2] > 0 else np.nan
    ret_5d = ((last_adj / adj.iloc[-6]) - 1.0) * 100.0 if n >= 6 and adj.iloc[-6] > 0 else np.nan
    ret_20d = ((last_adj / adj.iloc[-21]) - 1.0) * 100.0 if n >= 21 and adj.iloc[-21] > 0 else np.nan

    # 移動平均線（嚴格要求達標交易日數，不足即為 NaN）
    sma_20 = float(adj.iloc[-20:].mean()) if n >= 20 else np.nan
    sma_50 = float(adj.iloc[-50:].mean()) if n >= 50 else np.nan
    sma_200 = float(adj.iloc[-200:].mean()) if n >= 200 else np.nan

    dist_20 = ((last_adj - sma_20) / sma_20) * 100.0 if pd.notna(sma_20) and sma_20 > 0 else np.nan
    dist_50 = ((last_adj - sma_50) / sma_50) * 100.0 if pd.notna(sma_50) and sma_50 > 0 else np.nan
    dist_200 = ((last_adj - sma_200) / sma_200) * 100.0 if pd.notna(sma_200) and sma_200 > 0 else np.nan

    # RVOL (當日美元成交額 / 過去 20 日平均美元成交額；須 20 日均具正成交量)
    rvol_20 = np.nan
    if n >= 20 and pd.notna(last_dollar_vol):
        dv_series = close * vol.where(vol > 0, np.nan)
        last_20_dv = dv_series.iloc[-20:]
        if last_20_dv.notna().sum() == 20:
            avg_dv_20 = last_20_dv.mean()
            if pd.notna(avg_dv_20) and avg_dv_20 > 0:
                rvol_20 = float(last_dollar_vol / avg_dv_20)

    # CMF(20) - Chaikin Money Flow
    cmf_20 = np.nan
    if n >= 20:
        sub = df.iloc[-20:]
        if sub[["high", "low", "close", "volume"]].notna().all().all():
            hl_range = sub["high"] - sub["low"]
            mfm = np.where(
                hl_range > 0,
                ((sub["close"] - sub["low"]) - (sub["high"] - sub["close"])) / hl_range,
                0.0,
            )
            mfv = mfm * sub["volume"]
            vol_sum = sub["volume"].sum()
            if vol_sum > 0:
                cmf_20 = float(mfv.sum() / vol_sum)

    return {
        "last_date": last_date,
        "price": last_close,
        "chg_1d_pct": chg_1d,
        "ret_5d_pct": ret_5d,
        "ret_20d_pct": ret_20d,
        "sma_20": sma_20,
        "sma_50": sma_50,
        "sma_200": sma_200,
        "dist_20ma_pct": dist_20,
        "dist_50ma_pct": dist_50,
        "dist_200ma_pct": dist_200,
        "volume": last_vol,
        "dollar_vol": last_dollar_vol,
        "rvol_20": rvol_20,
        "cmf_20": cmf_20,
    }


def main():
    if not EODHD_API_TOKEN:
        raise ValueError("缺少 EODHD_API_TOKEN 環境變數。")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("1. 正在連接 Google Sheet 批次讀取 ETF 與成份股總庫...")
    ss = connect_google_sheet()
    etf_df, holdings_df = load_master_data(ss)
    print(f"   成功讀取 {len(etf_df)} 隻 ETF，共 {len(holdings_df)} 筆持
