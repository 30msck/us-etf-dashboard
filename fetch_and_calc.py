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
LOOKBACK_DAYS = 420
MAX_WORKERS = 8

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
    clean_code = str(code or "").strip()
    if not clean_code:
        return ""
    if "." in clean_code:
        return clean_code

    ex = str(exchange or "").strip().upper()
    ctry = str(country or "").strip().upper()

    if ex in US_EXCHANGES:
        return clean_code + ".US"
    if ex in EXCHANGE_ALIAS_MAP:
        return clean_code + "." + EXCHANGE_ALIAS_MAP[ex]
    if ex:
        return clean_code + "." + ex
    if ctry in {"USA", "UNITED STATES", "US"}:
        return clean_code + ".US"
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
        eodhd_code = row[1].strip() or (etf_code + ".US" if etf_code else "")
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

    existing_titles = {ws.title for ws in ss.worksheets()}
    target_pairs = []
    for code in valid_etf_codes:
        sname = sanitize_sheet_name(code)
        if sname in existing_titles:
            target_pairs.append((code, sname))

    ranges = ["'" + sname + "'!A2:I" for _, sname in target_pairs]
    holdings_records = []

    if ranges:
        batch_res = ss.values_batch_get(ranges=ranges)
        value_ranges = batch_res.get("valueRanges", [])

        for (etf_code, _), vr in zip(target_pairs, value_ranges):
            h_rows = vr.get("values", [])
            for hr in h_rows:
                hr = hr + [""] * max(0, 9 - len(
