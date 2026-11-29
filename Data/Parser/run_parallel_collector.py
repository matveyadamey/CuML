#!/usr/bin/env python3
"""
Parallel Multi-Worker MOEX Banking Sector Dataset Collector
Downloads all Russian banking sector stocks & benchmarks with 3 worker threads,
handles retries, validates OHLCV data, calculates ML indicators, and creates master datasets.
"""

import os
import sys
import time
import json
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from build_moex_banks_dataset import (
    create_moex_session, fetch_month_candles, calculate_ml_features,
    SECURITIES_TO_DOWNLOAD, NON_TRADED_BANKS, aggregate_daily_and_weekly, validate_and_audit,
)
from dataset_io import atomic_parquet, normalize_msk, closed_candles

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "DatasetLocal"
RAW_DIR = OUTPUT_DIR / "raw"
HOURLY_DIR = OUTPUT_DIR / "hourly"
DAILY_DIR = OUTPUT_DIR / "daily"
WEEKLY_DIR = OUTPUT_DIR / "weekly"



def make_session():
    session = create_moex_session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MOEX-ML-Dataset/2.0",
    })
    return session

def fetch_month(session, sec, year, month):
    """Use the common complete-month ISS pagination and verified transport."""
    return fetch_month_candles(session, sec, year, month, interval=60)

def download_ticker_task(sec, current_year=None, current_month=None):
    now = normalize_msk()
    current_year = now.year if current_year is None else current_year
    current_month = now.month if current_month is None else current_month
    ticker = sec["ticker"]
    cache_file = RAW_DIR / f"{ticker}_hourly_raw.parquet"
    if cache_file.exists():
        print(f"[{ticker}] Found existing cache: {cache_file}, loading...", flush=True)
        return pd.read_parquet(cache_file)
        
    session = make_session()
    start_year = sec["start_year"]
    dfs = []
    t0 = time.time()
    
    print(f"[{ticker}] Starting download ({start_year} -> {current_year}-{current_month:02d})...", flush=True)
    for y in range(start_year, current_year + 1):
        m_end = current_month if y == current_year else 12
        for m in range(1, m_end + 1):
            df_m = fetch_month(session, sec, y, m)
            if not df_m.empty:
                dfs.append(df_m)
            time.sleep(0.06)
            
        elapsed = time.time() - t0
        print(f"[{ticker}] Year {y} done ({len(dfs)} months total, elapsed: {elapsed:.1f}s)", flush=True)
        
    if dfs:
        df = pd.concat(dfs, ignore_index=True)
        for col in ["open", "close", "high", "low", "value", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df["begin"] = pd.to_datetime(df["begin"])
        df["end"] = pd.to_datetime(df["end"])
        df = df.sort_values("begin").drop_duplicates(subset=["begin"]).reset_index(drop=True)
        df = closed_candles(df, now)
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        atomic_parquet(df, cache_file)
        print(f"[{ticker}] SUCCESS! Saved {len(df):,} candles in {time.time()-t0:.1f}s -> {cache_file}", flush=True)
        return df
    else:
        print(f"[{ticker}] WARNING: No data retrieved!", flush=True)
        return pd.DataFrame()



def main():
    for directory in (OUTPUT_DIR, RAW_DIR, HOURLY_DIR, DAILY_DIR, WEEKLY_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("PARALLEL MOEX Banking Sector Dataset Builder (3 Workers)")
    print("=" * 70)
    
    results = {}
    with ThreadPoolExecutor(max_workers=3) as executor:
        future_to_sec = {executor.submit(download_ticker_task, sec): sec for sec in SECURITIES_TO_DOWNLOAD}
        for future in as_completed(future_to_sec):
            sec = future_to_sec[future]
            ticker = sec["ticker"]
            try:
                df = future.result()
                results[ticker] = (sec, df)
            except Exception as e:
                raise RuntimeError(f"[{ticker}] Download failed; no partial master dataset saved") from e
                
    all_hourly_dfs = []
    audit_reports = []
    
    print("\nValidating and calculating ML indicators...")
    for sec in SECURITIES_TO_DOWNLOAD:
        ticker = sec["ticker"]
        _, df_sec = results.get(ticker, (sec, pd.DataFrame()))
        if not df_sec.empty:
            qa = validate_and_audit(df_sec, ticker)
            audit_reports.append(qa)
            print(f"[{ticker}] QA: {qa['status']} | {qa['total_candles']:,} bars | {qa['date_min'][:10]} to {qa['date_max'][:10]}")
            
            df_feat = calculate_ml_features(df_sec)
            
            p_hourly = HOURLY_DIR / f"{ticker}_hourly.parquet"
            c_hourly = HOURLY_DIR / f"{ticker}_hourly.csv.gz"
            df_feat.to_parquet(p_hourly, index=False)
            df_feat.to_csv(c_hourly, index=False, compression="gzip")
            all_hourly_dfs.append(df_feat)
            
    if all_hourly_dfs:
        print("\nCreating Unified Master Datasets...")
        master_hourly = pd.concat(all_hourly_dfs, ignore_index=True)
        master_hourly = master_hourly.sort_values(["ticker", "begin"]).reset_index(drop=True)
        master_hourly.to_parquet(OUTPUT_DIR / "moex_banks_hourly_master.parquet", index=False)
        master_hourly.to_csv(OUTPUT_DIR / "moex_banks_hourly_master.csv.gz", index=False, compression="gzip")
        print(f"  -> Hourly Master: {len(master_hourly):,} rows across {master_hourly['ticker'].nunique()} tickers")
        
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
            print(f"  -> Daily Master: {len(master_daily):,} rows")
            
        if weekly_dfs:
            master_weekly = pd.concat(weekly_dfs, ignore_index=True)
            master_weekly.to_parquet(OUTPUT_DIR / "moex_banks_weekly_master.parquet", index=False)
            master_weekly.to_csv(OUTPUT_DIR / "moex_banks_weekly_master.csv.gz", index=False, compression="gzip")
            print(f"  -> Weekly Master: {len(master_weekly):,} rows")
            
    summary = {
        "generated_at_utc": datetime.utcnow().isoformat(),
        "total_instruments_probed": len(SECURITIES_TO_DOWNLOAD),
        "total_hourly_candles": sum(a["total_candles"] for a in audit_reports),
        "securities_audits": audit_reports,
        "non_traded_banks_documentation": NON_TRADED_BANKS
    }
    with open(OUTPUT_DIR / "DATASET_AUDIT_REPORT.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nPARALLEL SCRIPT COMPLETED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
