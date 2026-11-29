#!/usr/bin/env python3
"""
MOEX Macro & Commodities Downloader:
- GLDRUB_TOM (Gold in RUB, precious metals / currency market)
- CNYRUB_TOM (Chinese Yuan in RUB, currency market)
- RGBI (Russian Government Bond Index / OFZ)
Saves to moex_banking_dataset/macro/
"""

import time
import sys
from pathlib import Path
from datetime import datetime
import pandas as pd
from build_moex_banks_dataset import create_moex_session, fetch_month_candles
from dataset_io import atomic_parquet, normalize_msk, closed_candles

MACRO_DIR = Path(__file__).resolve().parents[1] / "DatasetLocal" / "macro"

INSTRUMENTS = [
    {"secid": "GLDRUB_TOM", "name": "Золото за рубли (MOEX Gold)", "engine": "currency", "market": "selt", "start_year": 2014},
    {"secid": "CNYRUB_TOM", "name": "Китайский юань / рубль", "engine": "currency", "market": "selt", "start_year": 2014},
    {"secid": "RGBI", "name": "Индекс государственных облигаций РФ (RGBI)", "engine": "stock", "market": "index", "start_year": 2011},
]

def fetch_month(session, inst, year, month):
    """Fetch every ISS page; preserve the macro downloader's secid schema."""
    security = {
        "ticker": inst["secid"],
        "name": inst["name"],
        "engine": inst["engine"],
        "market": inst["market"],
    }
    frame = fetch_month_candles(session, security, year, month, interval=60)
    if frame.empty:
        return frame
    return frame.drop(columns="sec_name").rename(columns={"ticker": "secid"})

def download_all(current_year=None, current_month=None):
    now = normalize_msk()
    current_year = now.year if current_year is None else current_year
    current_month = now.month if current_month is None else current_month
    MACRO_DIR.mkdir(parents=True, exist_ok=True)
    session = create_moex_session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) MOEX-Macro/1.0"})
    
    for inst in INSTRUMENTS:
        secid = inst["secid"]
        cache_path = MACRO_DIR / f"{secid}_hourly.parquet"
        if cache_path.exists():
            print(f"[{secid}] Found existing cache: {cache_path}, skipping.", flush=True)
            continue
            
        print(f"[{secid}] Downloading {inst['name']} ({inst['start_year']} - {current_year})...", flush=True)
        dfs = []
        for y in range(inst["start_year"], current_year + 1):
            m_end = current_month if y == current_year else 12
            for m in range(1, m_end + 1):
                df_m = fetch_month(session, inst, y, m)
                if not df_m.empty:
                    dfs.append(df_m)
                time.sleep(0.06)
            sys.stdout.write(f"\r  {secid}: {y} done ({len(dfs)} months with data)")
            sys.stdout.flush()
            
        if dfs:
            df = pd.concat(dfs, ignore_index=True)
            for c in ["open", "close", "high", "low", "value", "volume"]:
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            df["begin"] = pd.to_datetime(df["begin"])
            df = df.sort_values("begin").drop_duplicates(subset=["begin"]).reset_index(drop=True)
            df = closed_candles(df, now)
            atomic_parquet(df, cache_path)
            df.to_csv(MACRO_DIR / f"{secid}_hourly.csv.gz", index=False, compression="gzip")
            print(f"\n[{secid}] SUCCESS! Saved {len(df):,} hourly candles to {cache_path}", flush=True)

if __name__ == "__main__":
    download_all()
