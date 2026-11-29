#!/usr/bin/env python3
"""
MOEX Banking Sector Stock Dataset Builder & Quality Auditor
Parses all available hourly, daily, and weekly historical data for Russian banking sector stocks
and benchmarks from the Moscow Exchange (MOEX ISS), retaining past-only indicators.
"""

import os
import sys
import time
import json
import calendar
from datetime import datetime, date, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from market_time import add_time_returns
from dataset_io import atomic_parquet, normalize_msk, closed_candles

MOEX_CA_BUNDLE = Path(__file__).resolve().with_name("moex_ca_bundle.pem")
MOEX_TLS_VERIFY = str(MOEX_CA_BUNDLE) if MOEX_CA_BUNDLE.is_file() else True

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "DatasetLocal"
RAW_DIR = OUTPUT_DIR / "raw"
HOURLY_DIR = OUTPUT_DIR / "hourly"
DAILY_DIR = OUTPUT_DIR / "daily"
WEEKLY_DIR = OUTPUT_DIR / "weekly"


# Definition of Banking Sector stocks and Benchmarks on MOEX
SECURITIES_TO_DOWNLOAD = [
    # Top Banking Stocks
    {"ticker": "SBER",  "name": "Сбербанк (обыкновенные)", "engine": "stock", "market": "shares", "board": "TQBR", "start_year": 2011},
    {"ticker": "SBERP", "name": "Сбербанк (привилегированные)", "engine": "stock", "market": "shares", "board": "TQBR", "start_year": 2011},
    {"ticker": "VTBR",  "name": "Банк ВТБ (обыкновенные)", "engine": "stock", "market": "shares", "board": "TQBR", "start_year": 2013},
    {"ticker": "T",     "name": "Т-Технологии / Т-Банк (обыкновенные)", "engine": "stock", "market": "shares", "board": "TQBR", "start_year": 2024},
    {"ticker": "TCSG",  "name": "TCS Group Holding (ГДР, история до редомициляции)", "engine": "stock", "market": "shares", "board": "TQBR", "start_year": 2019},
    {"ticker": "CBOM",  "name": "Московский кредитный банк (МКБ)", "engine": "stock", "market": "shares", "board": "TQBR", "start_year": 2015},
    {"ticker": "SVCB",  "name": "Совкомбанк", "engine": "stock", "market": "shares", "board": "TQBR", "start_year": 2023},
    {"ticker": "BSPB",  "name": "Банк Санкт-Петербург (обыкновенные)", "engine": "stock", "market": "shares", "board": "TQBR", "start_year": 2013},
    {"ticker": "BSPBP", "name": "Банк Санкт-Петербург (привилегированные)", "engine": "stock", "market": "shares", "board": "TQBR", "start_year": 2013},
    # Additional Listed Russian Banks
    {"ticker": "USBN",  "name": "Банк Уралсиб", "engine": "stock", "market": "shares", "board": "TQBR", "start_year": 2013},
    {"ticker": "ROSB",  "name": "Росбанк", "engine": "stock", "market": "shares", "board": "TQBR", "start_year": 2013},
    {"ticker": "AVAN",  "name": "АКБ Авангард", "engine": "stock", "market": "shares", "board": "TQBR", "start_year": 2013},
    # Sector & Market Benchmarks
    {"ticker": "IMOEX", "name": "Индекс Мосбиржи", "engine": "stock", "market": "index", "board": None, "start_year": 2011},
    {"ticker": "MOEXFN", "name": "Индекс Финансов Мосбиржи (банковский сектор)", "engine": "stock", "market": "index", "board": None, "start_year": 2011},
]

# Non-traded Banks Status Reference
NON_TRADED_BANKS = [
    {"bank": "Газпромбанк", "reason": "Непубличное АО. 100% акций распределены среди закрытого круга акционеров; обращаются только биржевые облигации."},
    {"bank": "Альфа-Банк", "reason": "Крупнейший частный банк РФ (АО). Акции на бирже не обращаются; обращаются многочисленные выпуски облигаций."},
    {"bank": "Банк ПСБ (Промсвязьбанк)", "reason": "Государственный опорный банк оборонного сектора. Акции делистингованы в 2018 г.; на бирже обращаются только облигации."},
    {"bank": "Россельхозбанк (РСХБ)", "reason": "100% акций принадлежат государству (Росимущество). Акции на бирже не торгуются; обращаются облигации."},
    {"bank": "Банк ДОМ.РФ", "reason": "100% дочерний банк госкомпании АО «ДОМ.РФ». Акции банка на бирже не обращаются; обращаются облигации."},
    {"bank": "Райффайзенбанк", "reason": "100% дочерняя структура Raiffeisen Bank International AG (Австрия). Акции в РФ не обращаются; только локальные облигации."},
    {"bank": "ЮниКредит Банк", "reason": "100% дочерняя структура UniCredit S.p.A. (Италия). Акции на MOEX не обращаются; только локальные облигации."},
    {"bank": "Новиком (Новикомбанк)", "reason": "100% дочерний банк ГК «Ростех». Акции на бирже не обращаются; обращаются облигации."},
    {"bank": "Банк «Россия»", "reason": "Закрытое непубличное АО. Акции на бирже не обращаются."},
    {"bank": "Ак Барс Банк", "reason": "Крупнейший региональный банк Татарстана. Акции не включены в обращение на TQBR; обращаются облигации."},
]

def create_moex_session():
    session = requests.Session()
    session.verify = MOEX_TLS_VERIFY
    retry_strategy = Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=10, pool_maxsize=10)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MOEX-Banks-ML/2.0",
        "Accept": "application/json"
    })
    return session

def fetch_month_candles(session, sec, year, month, interval=60):
    """Fetch every page in a calendar month; failures never mean completeness."""
    _, last_day = calendar.monthrange(year, month)
    return fetch_candle_range(session, sec, f"{year}-{month:02d}-01",
                              f"{year}-{month:02d}-{last_day:02d}", interval)


def fetch_candle_range(session, sec, date_from, date_till, interval=60):
    """Fetch an inclusive ISS time range, advancing until an explicit empty page."""
    
    ticker = sec["ticker"]
    engine = sec["engine"]
    market = sec["market"]
    board = sec.get("board")
    
    if board:
        base_url = f"https://iss.moex.com/iss/engines/{engine}/markets/{market}/boards/{board}/securities/{ticker}/candles.json"
    else:
        base_url = f"https://iss.moex.com/iss/engines/{engine}/markets/{market}/securities/{ticker}/candles.json"
        
    all_rows = []
    cols = None
    offset = 0
    
    while True:
        params = {
            "iss.meta": "off",
            "interval": interval,
            "from": date_from,
            "till": date_till,
            "start": offset
        }
        
        response = session.get(
            base_url, params=params, timeout=(7, 14), verify=MOEX_TLS_VERIFY
        )
        response.raise_for_status()
        candles_block = response.json()["candles"]
        page_columns = [c.lower() for c in candles_block["columns"]]
        if cols is None:
            cols = page_columns
        elif page_columns != cols:
            raise ValueError(f"{ticker}: candle columns changed at {offset}")
        rows = candles_block["data"]
        if not rows:
            break
        if not cols:
            raise ValueError(f"{ticker}: nonempty candles without columns")
            
        all_rows.extend(rows)
        offset += len(rows)
        
            
    if cols:
        df = pd.DataFrame(all_rows, columns=cols)
        df["ticker"] = ticker
        df["sec_name"] = sec["name"]
        return df
    raise ValueError(f"{ticker}: candle response has no schema")

def download_security_history(session, sec, current_year=None, current_month=None):
    now = normalize_msk()
    current_year = now.year if current_year is None else current_year
    current_month = now.month if current_month is None else current_month
    ticker = sec["ticker"]
    cache_path = RAW_DIR / f"{ticker}_hourly_raw.parquet"
    if cache_path.exists():
        print(f"[{ticker}] Loading cached raw data from {cache_path}...")
        return pd.read_parquet(cache_path)
        
    start_year = sec["start_year"]
    dfs = []
    print(f"[{ticker}] Downloading hourly candles from {start_year} to {current_year}-{current_month:02d}...")
    
    t_start = time.time()
    months_count = 0
    
    for y in range(start_year, current_year + 1):
        m_end = current_month if y == current_year else 12
        for m in range(1, m_end + 1):
            df_m = fetch_month_candles(session, sec, y, m, interval=60)
            if not df_m.empty:
                dfs.append(df_m)
            months_count += 1
            # Rate limiting pause
            time.sleep(0.08)
            
        print(f"  {ticker}: {y} completed ({len(dfs)} months with data)", flush=True)
        
    print(f"\n[{ticker}] Finished: {months_count} months queried in {time.time()-t_start:.1f}s")
    
    if dfs:
        df = pd.concat(dfs, ignore_index=True)
        # Ensure correct column types
        for col in ["open", "close", "high", "low", "value", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df["begin"] = pd.to_datetime(df["begin"])
        df["end"] = pd.to_datetime(df["end"])
        df = df.sort_values("begin").drop_duplicates(subset=["begin"]).reset_index(drop=True)
        df = closed_candles(df, now)
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        atomic_parquet(df, cache_path)
        print(f"[{ticker}] Saved {len(df)} candles to {cache_path}")
        return df
    else:
        print(f"[{ticker}] WARNING: No data retrieved!")
        return pd.DataFrame()

def validate_and_audit(df, ticker):
    """Comprehensive validation checks on OHLCV data."""
    qa = {
        "ticker": ticker,
        "total_candles": len(df),
        "date_min": str(df["begin"].min()) if not df.empty else None,
        "date_max": str(df["begin"].max()) if not df.empty else None,
        "null_count": int(df.reindex(columns=["open", "high", "low", "close"]).isna().sum().sum()),
        "invalid_ohlc_invariants": 0,
        "duplicate_timestamps": int(df.get("begin", pd.Series(dtype="datetime64[ns]")).duplicated().sum()),
        "zero_or_negative_prices": 0,
        "negative_volume": 0,
        "large_hourly_jumps_gt30pct": 0,
        "status": "PASS"
    }
    
    if df.empty:
        qa["status"] = "EMPTY"
        return qa
        
    prices = df.reindex(columns=["open", "high", "low", "close"])
    o, h, l, c = (prices[column] for column in ("open", "high", "low", "close"))
    
    # Invariants
    bad_hl = (h < l)
    bad_ho = (h < o - 1e-6)
    bad_hc = (h < c - 1e-6)
    bad_lo = (l > o + 1e-6)
    bad_lc = (l > c + 1e-6)
    inv_errors = bad_hl | bad_ho | bad_hc | bad_lo | bad_lc
    qa["invalid_ohlc_invariants"] = int(inv_errors.sum())
    
    # Positive prices
    qa["zero_or_negative_prices"] = int(((o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)).sum())
    
    # Volume
    if "volume" in df.columns:
        qa["negative_volume"] = int((df["volume"] < 0).sum())
        
    # Jump check
    returns = c.pct_change(fill_method=None).abs()
    qa["large_hourly_jumps_gt30pct"] = int((returns > 0.30).sum())
    
    if qa["null_count"] > 0 or qa["invalid_ohlc_invariants"] > 0 or qa["zero_or_negative_prices"] > 0:
        qa["status"] = "FAIL"
    elif qa["large_hourly_jumps_gt30pct"] > 5:
        qa["status"] = "WARNING"
        
    return qa

def calculate_ml_features(df):
    """Stable, label-free past-only indicator schema, including short histories."""
    df = add_time_returns(df)
    if "ticker" in df and df.ticker.nunique() > 1:
        return pd.concat([calculate_ml_features(group) for _, group in df.groupby("ticker", sort=True)],
                         ignore_index=True)
    missing = pd.Series(np.nan, index=df.index, dtype=float)
    c = pd.to_numeric(df.get("close", missing), errors="coerce")
    h = pd.to_numeric(df.get("high", missing), errors="coerce")
    l = pd.to_numeric(df.get("low", missing), errors="coerce")
    v = pd.to_numeric(df.get("volume", missing), errors="coerce")
    df["sma_10"] = c.rolling(10).mean()
    df["sma_20"] = c.rolling(20).mean()
    df["sma_50"] = c.rolling(50).mean()
    df["ema_10"] = c.ewm(span=10, adjust=False).mean()
    df["ema_20"] = c.ewm(span=20, adjust=False).mean()
    df["dist_sma_20"] = (c - df["sma_20"]) / df["sma_20"]
    df["dist_sma_50"] = (c - df["sma_50"]) / df["sma_50"]
    df["ma_trend_cross"] = (df["sma_10"] > df["sma_20"]).astype(float).where(
        df["sma_10"].notna() & df["sma_20"].notna())
    
    # 3. Volatility & Bands
    rolling_std = c.rolling(20).std()
    df["bollinger_mid"] = df["sma_20"]
    df["bollinger_upper"] = df["bollinger_mid"] + 2 * rolling_std
    df["bollinger_lower"] = df["bollinger_mid"] - 2 * rolling_std
    df["bollinger_width"] = (df["bollinger_upper"] - df["bollinger_lower"]) / (df["bollinger_mid"] + 1e-9)
    df["bollinger_pct_b"] = (c - df["bollinger_lower"]) / (df["bollinger_upper"] - df["bollinger_lower"] + 1e-9)
    
    # 4. ATR (Average True Range)
    tr1 = h - l
    tr2 = (h - c.shift(1)).abs()
    tr3 = (l - c.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1).where(h.notna() & l.notna())
    df["atr_14"] = tr.rolling(14).mean()
    df["natr_14"] = df["atr_14"] / c  # Normalized ATR (%)
    
    # 5. RSI (Relative Strength Index)
    delta = c.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    df["rsi_14"] = 100 - (100 / (1 + rs))
    
    # 6. ADX (Average Directional Index - Trend Confidence/Strength)
    up_move = h - h.shift(1)
    down_move = l.shift(1) - l
    known_moves = up_move.notna() & down_move.notna()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
                        index=df.index).where(known_moves)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
                         index=df.index).where(known_moves)
    tr_14 = tr.rolling(14).sum() + 1e-9
    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(14).sum() / tr_14
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(14).sum() / tr_14
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    df["adx_14"] = dx.rolling(14).mean()
    df["trend_strength_confidence"] = np.clip(df["adx_14"] / 50.0, 0.0, 1.0) # 0 to 1 scale
    
    df["volume_ratio_20"] = v / v.rolling(20).mean().replace(0, np.nan)
    
    return df

def aggregate_daily_and_weekly(df_hourly):
    """Generates daily and weekly datasets from clean hourly data."""
    if df_hourly.empty:
        return pd.DataFrame(), pd.DataFrame()
        
    df = df_hourly.copy()
    df["begin"] = pd.to_datetime(df["begin"])
    df = df.sort_values(["ticker", "begin"])
    for column in ("open", "high", "low", "close", "volume", "value"):
        if column not in df:
            df[column] = np.nan
    df["date"] = df["begin"].dt.date
    df["year_week"] = df["begin"].dt.strftime("%Y-W%U")
    
    # Daily aggregation
    daily = df.groupby(["ticker", "sec_name", "date"]).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", lambda values: values.iloc[-1]),
        volume=("volume", lambda values: values.sum(min_count=1)),
        value=("value", lambda values: values.sum(min_count=1)),
        hourly_bars=("begin", "count"),
        day_begin=("begin", "min"),
        day_end=("end", "max")
    ).reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values(["ticker", "date"]).reset_index(drop=True)
    
    # Weekly aggregation
    weekly = df.groupby(["ticker", "sec_name", "year_week"]).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", lambda values: values.iloc[-1]),
        volume=("volume", lambda values: values.sum(min_count=1)),
        value=("value", lambda values: values.sum(min_count=1)),
        hourly_bars=("begin", "count"),
        week_begin=("begin", "min"),
        week_end=("end", "max")
    ).reset_index()
    weekly = weekly.sort_values(["ticker", "week_begin"]).reset_index(drop=True)
    
    return daily, weekly

def main():
    for directory in (OUTPUT_DIR, RAW_DIR, HOURLY_DIR, DAILY_DIR, WEEKLY_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print(f"MOEX Banking Sector Full Historical Dataset Collector (through {normalize_msk():%Y-%m})")
    print("=" * 70)
    
    session = create_moex_session()
    all_hourly_dfs = []
    audit_reports = []
    
    for sec in SECURITIES_TO_DOWNLOAD:
        ticker = sec["ticker"]
        df_sec = download_security_history(session, sec)
        if not df_sec.empty:
            # QA check on raw data
            qa = validate_and_audit(df_sec, ticker)
            audit_reports.append(qa)
            print(f"[{ticker}] QA Status: {qa['status']} (Candles: {qa['total_candles']}, Invariant errors: {qa['invalid_ohlc_invariants']}, Range: {qa['date_min'][:10]} - {qa['date_max'][:10]})")
            
            # Feature engineering
            df_feat = calculate_ml_features(df_sec)
            
            # Save individual ticker file
            ticker_hourly_path = HOURLY_DIR / f"{ticker}_hourly.parquet"
            ticker_csv_path = HOURLY_DIR / f"{ticker}_hourly.csv.gz"
            df_feat.to_parquet(ticker_hourly_path, index=False)
            df_feat.to_csv(ticker_csv_path, index=False, compression="gzip")
            
            all_hourly_dfs.append(df_feat)
            
    if all_hourly_dfs:
        print("\nMerging unified datasets...")
        master_hourly = pd.concat(all_hourly_dfs, ignore_index=True)
        master_hourly = master_hourly.sort_values(["ticker", "begin"]).reset_index(drop=True)
        
        # Save master hourly
        master_hourly.to_parquet(OUTPUT_DIR / "moex_banks_hourly_master.parquet", index=False)
        master_hourly.to_csv(OUTPUT_DIR / "moex_banks_hourly_master.csv.gz", index=False, compression="gzip")
        print(f"Master hourly dataset: {len(master_hourly):,} rows across {master_hourly['ticker'].nunique()} instruments.")
        
        # Generate daily and weekly datasets
        daily_dfs = []
        weekly_dfs = []
        for ticker in master_hourly["ticker"].unique():
            sub = master_hourly[master_hourly["ticker"] == ticker]
            d, w = aggregate_daily_and_weekly(sub)
            if not d.empty:
                daily_dfs.append(calculate_ml_features(d))
            if not w.empty:
                weekly_dfs.append(calculate_ml_features(w))
                
        if daily_dfs:
            master_daily = pd.concat(daily_dfs, ignore_index=True)
            master_daily.to_parquet(OUTPUT_DIR / "moex_banks_daily_master.parquet", index=False)
            master_daily.to_csv(OUTPUT_DIR / "moex_banks_daily_master.csv.gz", index=False, compression="gzip")
            print(f"Master daily dataset: {len(master_daily):,} rows saved.")
            
        if weekly_dfs:
            master_weekly = pd.concat(weekly_dfs, ignore_index=True)
            master_weekly.to_parquet(OUTPUT_DIR / "moex_banks_weekly_master.parquet", index=False)
            master_weekly.to_csv(OUTPUT_DIR / "moex_banks_weekly_master.csv.gz", index=False, compression="gzip")
            print(f"Master weekly dataset: {len(master_weekly):,} rows saved.")
            
    # Save audit report
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_instruments_probed": len(SECURITIES_TO_DOWNLOAD),
        "total_hourly_candles": sum(a["total_candles"] for a in audit_reports),
        "securities_audits": audit_reports,
        "non_traded_banks_documentation": NON_TRADED_BANKS
    }
    with open(OUTPUT_DIR / "DATASET_AUDIT_REPORT.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        
    print("\nDataset generation and verification completed successfully!")

if __name__ == "__main__":
    main()
