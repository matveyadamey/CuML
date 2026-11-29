#!/usr/bin/env python3
"""Restore actual reusable source inputs without downloading the original archive.

The preserved archive supplies OHLCV only. Completed monthly ISS responses are
reused; refreshes upsert keys and never discard untouched original observations.
"""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from build_moex_banks_dataset import create_moex_session, fetch_month_candles, SECURITIES_TO_DOWNLOAD
from dataset_io import atomic_json, atomic_parquet, closed_candles, normalize_msk, upsert_observations
from parse_smartlab_fundamentals import TARGET_BANKS, parse_bank_fundamentals

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "DatasetLocal"
RAW_COLS = ["open", "close", "high", "low", "value", "volume", "begin", "end", "ticker", "sec_name"]
MACRO_SECURITIES = [
    dict(ticker="GLDRUB_TOM", name="MOEX Gold", engine="currency", market="selt"),
    dict(ticker="CNYRUB_TOM", name="CNY/RUB", engine="currency", market="selt"),
    dict(ticker="RGBI", name="Government bond index", engine="stock", market="index", start_year=2011),
]


def numeric(text):
    text = re.sub(r"\s+", "", text).replace(",", ".").replace("−", "-")
    return float(text) if text not in {"", "-", "—"} else np.nan


def dated_rows(html):
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table", class_="data")
    if table is None:
        raise ValueError("CBR response has no source data table")
    for row in table.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["td", "th"])]
        if cells and re.fullmatch(r"\d{2}\.\d{2}\.\d{4}", cells[0]):
            yield cells


def parse_curve_html(html):
    table = BeautifulSoup(html, "html.parser").find("table", class_="data")
    if table is None:
        raise ValueError("Missing CBR curve table")
    values = list(dated_rows(html))
    maturity = None
    for row in table.find_all("tr"):
        cells = [c.get_text(strip=True) for c in row.find_all(["td", "th"])]
        # Current source has a rowspan date cell absent from the maturity row.
        numeric_cells = [s.replace(",", "_").replace(".", "_") for s in cells
                         if re.fullmatch(r"\d+(?:[,.]\d+)?", s)]
        if numeric_cells and {"1", "5", "10"} <= set(numeric_cells):
            maturity = numeric_cells
            break
    if maturity is None:
        raise ValueError("Unexpected CBR curve maturity header")
    cols = ["date"] + [f"ofz_yield_{m}y" for m in maturity]
    if any(len(row) != len(cols) for row in values):
        raise ValueError("Unexpected CBR curve row schema")
    frame = pd.DataFrame(values, columns=cols)
    frame["date"] = pd.to_datetime(frame.date, format="%d.%m.%Y")
    for col in cols[1:]:
        frame[col] = frame[col].map(numeric).astype(float)
    return frame


def _load(path):
    return pd.read_parquet(path) if Path(path).exists() else pd.DataFrame()


def _read_state(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def persist_versioned_source(incoming, path, keys, observed_at, *, existing=None):
    """Persist current observations and all distinct versions before checkpoints.

    Existing records absent from a response remain intact. Changed records become
    available no earlier than their real retrieval, not their original report date.
    """
    path = Path(path)
    old = _load(path) if existing is None else existing.copy()
    revisions_path = path.with_name(path.stem + "_revisions.parquet")
    snapshots = _load(revisions_path)
    if not snapshots.empty:
        # Snapshots commit first. Recover their latest versions if the following
        # current-file write failed, before allocating another revision number.
        for frame in (old, snapshots):
            if "revision_count" not in frame:
                frame["revision_count"] = 0
            frame["revision_count"] = frame.revision_count.fillna(0).astype("int64")
        latest = snapshots.sort_values("revision_count", kind="stable").drop_duplicates(keys, keep="last")
        old = pd.concat([latest, old], ignore_index=True) if not old.empty else latest.copy()
        old = old.sort_values("revision_count", kind="stable").drop_duplicates(keys, keep="last")
    merged = upsert_observations(old, incoming, keys, observed_at)
    if merged.empty:
        return merged
    if "revision_count" not in merged:
        merged["revision_count"] = 0
    if "available_from" not in merged:
        merged["available_from"] = pd.NaT
    for index, row in merged.iterrows():
        revision = row.get("revision_observed_at", pd.NaT)
        if pd.notna(revision):
            previous_available = row.get("available_from", pd.NaT)
            merged.loc[index, "available_from"] = max(
                normalize_msk(revision), normalize_msk(previous_available)) if pd.notna(previous_available) else normalize_msk(revision)
        elif pd.isna(row.get("available_from")) and "date" in row:
            delay = 0 if "key_rate" in path.stem else 1
            merged.loc[index, "available_from"] = normalize_msk(row["date"]) + pd.Timedelta(days=delay)
    if snapshots.empty and not old.empty:
        baseline = old.copy()
        if "available_from" not in baseline and "date" in baseline:
            delay = 0 if "key_rate" in path.stem else 1
            baseline["available_from"] = pd.to_datetime(baseline.date) + pd.Timedelta(days=delay)
        elif "available_from" not in baseline and "begin" in baseline:
            baseline["available_from"] = pd.to_datetime(baseline.begin) + pd.Timedelta(hours=1)
        snapshots = baseline
    # Append only unseen key/version identities; identical polls add no snapshots.
    identity = keys + ["revision_count"]
    if not snapshots.empty:
        if "revision_count" not in snapshots:
            snapshots["revision_count"] = 0
        snapshots["revision_count"] = snapshots.revision_count.fillna(0).astype("int64")
        known = snapshots.set_index(identity).index
        additions = merged.loc[~merged.set_index(identity).index.isin(known)]
    else:
        additions = merged
    if not additions.empty:
        snapshots = pd.concat([snapshots, additions], ignore_index=True) if not snapshots.empty else additions.copy()
    if not additions.empty or not revisions_path.exists():
        atomic_parquet(snapshots.sort_values(identity), revisions_path)
    atomic_parquet(merged, path)
    return merged


def persist_daily_source(incoming, path, observed_at):
    incoming = incoming.copy()
    if "available_from" not in incoming:
        delay = 0 if "key_rate" in Path(path).stem else 1
        incoming["available_from"] = pd.to_datetime(incoming.date) + pd.Timedelta(days=delay)
    return persist_versioned_source(incoming, path, ["date"], observed_at)


def persist_hourly_source(incoming, path, observed_at, *, existing=None):
    """Version hourly macro candles with nominal-close availability."""
    old = _load(path) if existing is None else existing.copy()
    incoming = incoming.copy()
    for frame in (old, incoming):
        if frame.empty:
            continue
        if "ticker" not in frame and "secid" in frame:
            frame.rename(columns={"secid": "ticker"}, inplace=True)
        frame["begin"] = pd.to_datetime(frame.begin.map(normalize_msk))
        if "end" in frame:
            frame["end"] = pd.to_datetime(frame.end.map(normalize_msk))
        if "available_from" not in frame:
            frame["available_from"] = frame.begin + pd.Timedelta(hours=1)
    return persist_versioned_source(incoming, path, ["ticker", "begin"], observed_at, existing=old)




def restore_cbr(macro, cutoff, *, history_start=None, observed_at=None):
    """Repair requested OFZ prefix before bounded refresh/checkpoint shortcuts."""
    macro = Path(macro)
    macro.mkdir(parents=True, exist_ok=True)
    cutoff = min(normalize_msk(cutoff), normalize_msk()).normalize()
    observed_at = normalize_msk(observed_at)
    state_path = macro / "cbr_source_state.json"
    state = _read_state(state_path)
    manifest = []
    history_start = normalize_msk(history_start if history_start is not None else
                                  pd.Timestamp(min(s.get("start_year", 2011) for s in SECURITIES_TO_DOWNLOAD), 1, 1)).normalize()
    specs = [
        ("KeyRate", "2013-01-01", "cbr_key_rate_daily.parquet", "key_rate_pct"),
        ("bliquidity", "2014-01-01", "cbr_banking_liquidity_daily.parquet", "liquidity_deficit_surplus_bln_rub"),
        ("zcyc_params", history_start - pd.Timedelta(days=35), "cbr_ofz_zcyc_daily.parquet", None),
    ]
    with create_moex_session() as session:
        for slug, first, filename, value_col in specs:
            path = macro / filename
            old = _load(path)
            checkpoint = state.get(slug)
            target = normalize_msk(state.get("ofz_prefix_target_until",
                                    pd.to_datetime(old.date).min() if not old.empty else cutoff))
            checked = normalize_msk(state.get("ofz_prefix_checked_until",
                                      target if state.get("ofz_history_start") else history_start - pd.Timedelta(days=35)))
            required_stop = min(cutoff, target)
            prefix = value_col is None and (old.empty or not state.get("ofz_history_start") or
                                            normalize_msk(state["ofz_history_start"]) > history_start or checked < required_stop)
            if prefix:
                # Retain the original upper gap boundary across partial-cutoff
                # runs: min(old.date) moves earlier as observations are added.
                state["ofz_prefix_target_until"] = target.isoformat()
                atomic_json(state, state_path)
                prefix_stop = required_stop
                lower = history_start - pd.Timedelta(days=35)
                parts = []
                while True:
                    parts.extend(_fetch_cbr_range(session, slug, None, lower, prefix_stop))
                    incoming = pd.concat(parts, ignore_index=True).drop_duplicates("date", keep="last")
                    prior = incoming.loc[incoming.date < history_start]
                    if len(prior) >= 6 or lower <= pd.Timestamp("2003-01-01"):
                        break
                    prefix_stop = lower - pd.Timedelta(days=1)
                    lower = max(pd.Timestamp("2003-01-01"), lower - pd.Timedelta(days=35))
                if incoming.empty:
                    raise ValueError("No OFZ observations returned for requested history")
                if not old.empty:
                    incoming = incoming.loc[~incoming.date.isin(old.date)]
                old = persist_daily_source(incoming, path, observed_at)
                state["ofz_history_start"] = history_start.isoformat()
                state["ofz_prefix_checked_until"] = required_stop.isoformat()
                atomic_json(state, state_path)
            if checkpoint and normalize_msk(checkpoint) >= cutoff and path.exists():
                continue
            start = normalize_msk(first)
            if checkpoint:
                start = max(start, normalize_msk(checkpoint) - pd.Timedelta(days=35))
            elif not old.empty:
                start = max(start, pd.to_datetime(old.date).max() - pd.Timedelta(days=35))
            if start > cutoff:
                continue
            parts = _fetch_cbr_range(session, slug, value_col, start, cutoff)
            incoming = pd.concat(parts, ignore_index=True).drop_duplicates("date", keep="last")
            if incoming.empty and old.empty:
                raise ValueError(f"No CBR observations returned for initial source {slug}")
            result = persist_daily_source(incoming, path, observed_at)
            state[slug] = cutoff.isoformat()
            atomic_json(state, state_path)
            manifest.append(dict(url=f"https://www.cbr.ru/hd_base/{slug}/", file=filename,
                                 rows=len(result), checked_until=cutoff.isoformat()))
    return manifest


def _fetch_cbr_range(session, slug, value_col, start, stop):
    """Fetch complete year-sized CBR tables; callers commit only on success."""
    parts = []
    url = f"https://www.cbr.ru/hd_base/{slug}/"
    for year in range(start.year, stop.year + 1):
        lower = max(start, pd.Timestamp(year, 1, 1))
        upper = min(stop, pd.Timestamp(year, 12, 31))
        params = {"UniDbQuery.Posted": "True", "UniDbQuery.From": lower.strftime("%d.%m.%Y"),
                  "UniDbQuery.To": upper.strftime("%d.%m.%Y")}
        response = session.get(url, params=params, timeout=40)
        response.raise_for_status()
        if value_col is None:
            frame = parse_curve_html(response.text)
        else:
            table = BeautifulSoup(response.text, "html.parser").find("table", class_="data")
            header = table.get_text(" ", strip=True) if table is not None else ""
            expected = "ставк" if slug == "KeyRate" else "ликвидност"
            if "Дата" not in header or expected not in header.lower():
                raise ValueError(f"Unexpected CBR source table for {slug}")
            rows = list(dated_rows(response.text))
            if any(len(row) < 2 for row in rows):
                raise ValueError(f"Unexpected CBR schema: {url}")
            frame = pd.DataFrame([{"date": pd.to_datetime(row[0], format="%d.%m.%Y"),
                                   value_col: numeric(row[1])} for row in rows], columns=["date", value_col])
        frame = frame.loc[(frame.date >= lower) & (frame.date <= upper)].copy()
        frame["source_url"] = url
        parts.append(frame)
    return parts


def refresh_fundamentals(smartlab, cutoff, *, observed_at=None):
    """Check annual reports once per cutoff day; retain omitted older reports."""
    smartlab = Path(smartlab)
    smartlab.mkdir(parents=True, exist_ok=True)
    cutoff = min(normalize_msk(cutoff), normalize_msk())
    observed_at = normalize_msk(observed_at)
    state_path = smartlab / "smartlab_source_state.json"
    state = _read_state(state_path)
    path = smartlab / "smartlab_bank_fundamentals_history.parquet"
    old = _load(path)
    for ticker in TARGET_BANKS:
        if state.get(ticker) and normalize_msk(state[ticker]) >= cutoff.normalize() and path.exists():
            continue
        records = parse_bank_fundamentals(ticker, as_of=cutoff)
        incoming = pd.DataFrame(records)
        if incoming.empty or not {"ticker", "year", "available_from"} <= set(incoming):
            raise ValueError(f"Missing annual report schema for {ticker}")
        old = persist_versioned_source(incoming, path, ["ticker", "year"], observed_at)
        state[ticker] = cutoff.normalize().isoformat()
        atomic_json(state, state_path)
    return old


def fetch_cached_month(root, sec, year, month, as_of=None):
    root = Path(root)
    path = root / f"{sec['ticker']}_{year}-{month:02d}.parquet"
    meta_path = path.with_suffix(".json")
    cutoff = min(normalize_msk(as_of), normalize_msk())
    next_month = pd.Timestamp(year, month, 1) + pd.offsets.MonthBegin(1)
    closed = next_month <= cutoff
    meta = _read_state(meta_path)
    # Legacy closed-month caches were written only after full pagination succeeded.
    if path.exists() and closed and meta.get("complete", True):
        return pd.read_parquet(path)
    with create_moex_session() as session:
        frame = fetch_month_candles(session, sec, year, month)
    if not frame.empty:
        frame = closed_candles(frame, cutoff)
    previous = closed_candles(_load(path), normalize_msk())
    frame = upsert_observations(previous, frame, ["ticker", "begin"], normalize_msk())
    # Mark the transaction incomplete first: a crash between data and metadata
    # must never make a partial current month look like a legacy complete cache.
    atomic_json({"complete": False, "fetched_at": normalize_msk().isoformat(),
                 "checked_until": None}, meta_path)
    atomic_parquet(frame, path)
    atomic_json({"complete": bool(closed), "fetched_at": normalize_msk().isoformat(),
                 "checked_until": cutoff.isoformat() if closed else None}, meta_path)
    return frame


def restore_hourly_prefix(sec, path, cache, history_start, cutoff):
    """Fill a known source's omitted lower prefix, not arbitrary trading gaps.

    First discoveries use nominal hour-close availability, not historical-vintage
    claims. Existing keys and their revision timestamps are never overwritten.
    Each source owns its own coverage file; monthly cache commits survive failure.
    """
    path, cache = Path(path), Path(cache)
    old = _load(path)
    state_path = path.with_name(path.stem + "_coverage.json")
    state = _read_state(state_path)
    requested = normalize_msk(history_start)
    cutoff = normalize_msk(cutoff)
    target = normalize_msk(state.get("prefix_target_until", state.get("prefix_checked_until",
                               pd.to_datetime(old.begin).min() if not old.empty else cutoff)))
    stop = min(cutoff, target)
    if (not old.empty and state.get("history_start") and normalize_msk(state["history_start"]) <= requested
            and normalize_msk(state["prefix_checked_until"]) >= stop):
        return old
    state["prefix_target_until"] = target.isoformat()
    if "source_start" not in state:
        url = (f"https://iss.moex.com/iss/engines/{sec['engine']}/markets/"
               f"{sec['market']}/securities/{sec['ticker']}/candleborders.json")
        with create_moex_session() as session:
            response = session.get(url, params={"iss.meta": "off"}, timeout=40)
            response.raise_for_status()
            block = response.json()["borders"]
        borders = pd.DataFrame(block["data"], columns=block["columns"])
        hourly = borders.loc[pd.to_numeric(borders.interval).eq(60)]
        if hourly.empty:
            raise ValueError(f"No verified hourly source boundary for {sec['ticker']}")
        state["source_start"] = pd.to_datetime(hourly.begin).min().isoformat()
        state["source_url"] = url
        atomic_json(state, state_path)
    atomic_json(state, state_path)
    lower = max(requested, normalize_msk(state["source_start"]))
    if state.get("history_start") and normalize_msk(state["history_start"]) <= requested:
        lower = max(lower, normalize_msk(state["prefix_checked_until"]))
    parts = []
    if lower < stop:
        for month in pd.period_range(lower.to_period("M"), (stop - pd.Timedelta(nanoseconds=1)).to_period("M"), freq="M"):
            frame = fetch_cached_month(cache, sec, month.year, month.month, cutoff)
            if not frame.empty:
                frame = frame.loc[(pd.to_datetime(frame.begin) >= lower) & (pd.to_datetime(frame.begin) < stop)]
                if not frame.empty:
                    parts.append(frame)
    if parts:
        old = persist_hourly_source(pd.concat(parts, ignore_index=True), path, normalize_msk(), existing=old)
    if old.empty and lower < cutoff:
        raise ValueError(f"No actual hourly source data for {sec['ticker']}")
    if not old.empty:
        state["history_start"] = requested.isoformat()
        state["prefix_checked_until"] = stop.isoformat()
        atomic_json(state, state_path)
    return old


def restore_inputs(source, dataset_dir, workers=4, until=None):
    dataset_dir = Path(dataset_dir)
    source = Path(source)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    macro, smartlab, cache = [dataset_dir / name for name in ("macro", "smartlab", "collection_cache")]
    for folder in (macro, smartlab, cache):
        folder.mkdir(exist_ok=True)
    cutoff = normalize_msk(until)
    original = pd.read_parquet(source, columns=RAW_COLS)
    original["begin"] = pd.to_datetime(original.begin.map(normalize_msk))
    original["end"] = pd.to_datetime(original.end.map(normalize_msk))
    original["source_archive"] = str(source.resolve())
    master_path = dataset_dir / "moex_banks_hourly_master.parquet"
    existing = _load(master_path)
    if not existing.empty:
        existing = existing[[c for c in existing if c in RAW_COLS or c in {
            "available_from", "revision_count"} or c.startswith(("source_", "provenance_", "retrieval_")) or c.endswith("_at")]]
        existing["begin"] = pd.to_datetime(existing.begin.map(normalize_msk))
        existing["end"] = pd.to_datetime(existing.end.map(normalize_msk))
        original = pd.concat([original, existing], ignore_index=True).drop_duplicates(["ticker", "begin"], keep="last")
    dates = original.begin.dt.normalize()
    stock_dates = set(dates[~original.ticker.isin(["IMOEX", "MOEXFN"])])
    index_dates = set(dates[original.ticker.eq("IMOEX")])
    missing_months = {(d.year, d.month) for d in stock_dates - index_dates if d.weekday() < 5}
    specs = {sec["ticker"]: sec for sec in SECURITIES_TO_DOWNLOAD}
    jobs = {("IMOEX", year, month) for year, month in missing_months}
    invalid = ((original.low > original.high) | (original.close < original.low) |
               (original.close > original.high) | (original.open < original.low) | (original.open > original.high))
    for row in original.loc[invalid, ["ticker", "begin"]].itertuples(index=False):
        jobs.add((row.ticker, row.begin.year, row.begin.month))
    for sec in MACRO_SECURITIES:
        specs[sec["ticker"]] = sec
        if sec["ticker"] != "RGBI":
            restore_hourly_prefix(sec, macro / f"{sec['ticker']}_hourly.parquet",
                                  cache, original.begin.min(), cutoff)
        first = max(original.begin.min().normalize(), pd.Timestamp(sec.get("start_year", 2011), 1, 1)).to_period("M")
        existing_macro = _load(macro / f"{sec['ticker']}_hourly.parquet")
        if not existing_macro.empty:
            first = pd.to_datetime(existing_macro.begin).min().to_period("M")
        for month in pd.period_range(first, cutoff.to_period("M"), freq="M"):
            jobs.add((sec["ticker"], month.year, month.month))
    result = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(fetch_cached_month, cache, specs[ticker], year, month, cutoff): (ticker, year, month)
                   for ticker, year, month in sorted(jobs)}
        for future in as_completed(futures):
            result[futures[future]] = closed_candles(future.result(), cutoff)
    repaired = original.copy()
    for (ticker, _, _), frame in result.items():
        if ticker not in {sec["ticker"] for sec in MACRO_SECURITIES} and not frame.empty:
            repaired = upsert_observations(repaired, frame, ["ticker", "begin"], normalize_msk())
    repaired = repaired.sort_values(["ticker", "begin"]).drop_duplicates(["ticker", "begin"], keep="last")
    atomic_parquet(repaired, master_path)
    for sec in MACRO_SECURITIES:
        frames = [frame for (ticker, _, _), frame in result.items() if ticker == sec["ticker"] and not frame.empty]
        if not frames:
            raise ValueError(f"No actual hourly source data for {sec['ticker']}")
        path = macro / f"{sec['ticker']}_hourly.parquet"
        persist_hourly_source(pd.concat(frames, ignore_index=True), path, normalize_msk())
    cbr_sources = restore_cbr(macro, cutoff, history_start=original.begin.min())
    fundamentals = refresh_fundamentals(smartlab, cutoff)
    manifest = dict(source_feature_store=str(source.resolve()), cutoff=cutoff.isoformat(),
                    source_rows=len(original), restored_hourly_rows=len(repaired),
                    repaired_months=sorted(jobs), cbr_sources=cbr_sources, fundamental_reports=len(fundamentals),
                    limitations=["Original observed OHLCV retained; source inconsistencies are not fabricated away.",
                                 "Latest Smart-Lab values are not archived publication vintages."])
    atomic_json(manifest, dataset_dir / "source_manifest.json")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_DIR / "original/feature_store_v2/moex_banks_v2_feature_store.parquet")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--until")
    args = parser.parse_args()
    restore_inputs(args.source, args.dataset_dir, args.workers, args.until)
