#!/usr/bin/env python3
"""Incrementally refresh real sources, then rebuild the same label-free V2 store.

Usage: update_dataset.py --dataset-dir DIR [--until ISO] [--workers N]
       [--overlap-hours 48]
No archive is downloaded. Missing initial inputs may be restored only from an
already present local original archive. A source checkpoint follows durable data;
feature generation occurs only after every requested source update succeeds.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from build_moex_banks_dataset import SECURITIES_TO_DOWNLOAD, create_moex_session, fetch_candle_range
from dataset_io import atomic_json, atomic_parquet, closed_candles, normalize_msk, upsert_observations
from restore_dataset_inputs import (
    DEFAULT_DIR, RAW_COLS, MACRO_SECURITIES, refresh_fundamentals, restore_cbr,
    restore_inputs, fetch_cached_month, persist_hourly_source, restore_hourly_prefix,
)


def source_range(sec, existing, checkpoint, cutoff, overlap_hours=48):
    """Use query progress, not last trade, so closed markets don't replay years."""
    cutoff = normalize_msk(cutoff)
    lower_bound = pd.Timestamp(sec.get("start_year", 2011), 1, 1)
    inactive = normalize_msk(sec["active_until"]) if sec.get("active_until") else None
    if checkpoint and inactive is not None and normalize_msk(checkpoint) >= inactive:
        return None
    stop = min(cutoff, inactive) if inactive is not None else cutoff
    if checkpoint:
        anchor = normalize_msk(checkpoint)
    elif not existing.empty:
        anchor = pd.to_datetime(existing.begin).max()
    else:
        anchor = lower_bound
    start = max(lower_bound, anchor.floor("h") - pd.Timedelta(hours=overlap_hours))
    return (start, stop) if start < stop else None


def fetch_source_range(sec, start, stop):
    """Complete ISS pagination in a bounded time range (including revisions)."""
    with create_moex_session() as session:
        frame = fetch_candle_range(session, sec, start.strftime("%Y-%m-%d %H:%M:%S"),
                                   stop.strftime("%Y-%m-%d %H:%M:%S"))
    required = {"open", "high", "low", "close", "begin", "end", "ticker"}
    if not required <= set(frame):
        raise ValueError(f"Missing OHLC candle schema for {sec['ticker']}: {required - set(frame)}")
    if frame.empty:
        return frame
    frame = closed_candles(frame, min(normalize_msk(stop), normalize_msk()))
    frame = frame.loc[frame.begin >= start].reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume", "value"):
        if col in frame:
            frame[col] = pd.to_numeric(frame[col], errors="raise")
    board = f"/boards/{sec['board']}" if sec.get("board") else ""
    frame["source_url"] = (f"https://iss.moex.com/iss/engines/{sec['engine']}/markets/"
                            f"{sec['market']}{board}/securities/{sec['ticker']}/candles.json")
    return frame


def update_hourly_source(sec, path, state, cutoff, overlap_hours=48, *, history_start=None):
    """Persist a ticker before mutating its checkpoint; safe to replay after failure."""
    path = Path(path)
    cutoff = min(normalize_msk(cutoff), normalize_msk())
    existing = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    if not existing.empty:
        existing = existing.rename(columns={"secid": "ticker"}) if "ticker" not in existing else existing
        existing = existing[[c for c in existing if c in RAW_COLS or c in {
            "available_from", "revision_count"} or c.startswith(("source_", "provenance_", "retrieval_")) or c.endswith("_at")]]
        existing = closed_candles(existing, normalize_msk())
    if path.parent.name == "macro" and sec["ticker"] in {"CNYRUB_TOM", "GLDRUB_TOM"}:
        requested = history_start if history_start is not None else pd.Timestamp(
            min(s.get("start_year", 2011) for s in SECURITIES_TO_DOWNLOAD), 1, 1)
        existing = restore_hourly_prefix(sec, path, path.parent.parent / "collection_cache", requested, cutoff)
    if existing.empty:
        directory = path.parent.parent
        cache = directory / "collection_cache"
        if cache.exists() and any(cache.glob(f"{sec['ticker']}_*.parquet")):
            frames = []
            first = pd.Timestamp(sec.get("start_year", 2011), 1, 1).to_period("M")
            for month in pd.period_range(first, cutoff.to_period("M"), freq="M"):
                frame = fetch_cached_month(cache, sec, month.year, month.month, cutoff)
                if not frame.empty:
                    frames.append(closed_candles(frame, cutoff))
            if frames:
                existing = pd.concat(frames, ignore_index=True).sort_values("begin").drop_duplicates(
                    ["ticker", "begin"], keep="last")
                atomic_parquet(existing, path)
    bounds = source_range(sec, existing, state.get(sec["ticker"]), cutoff, overlap_hours)
    if bounds is None:
        if path.parent.name == "macro" and not existing.empty:
            return persist_hourly_source(pd.DataFrame(), path, normalize_msk(), existing=existing)
        return existing
    incoming = fetch_source_range(sec, *bounds)
    if not incoming.empty:
        incoming = closed_candles(incoming, cutoff)
        incoming = incoming.loc[(incoming.begin >= bounds[0]) & (incoming.begin < bounds[1])]
    if incoming.empty and existing.empty and not sec.get("active_until"):
        raise ValueError(f"No initial hourly data returned for active source {sec['ticker']}")
    if path.parent.name == "macro":
        merged = persist_hourly_source(incoming, path, normalize_msk(), existing=existing)
    else:
        merged = upsert_observations(existing, incoming, ["ticker", "begin"], normalize_msk())
        atomic_parquet(merged, path)
    previous = normalize_msk(state[sec["ticker"]]) if state.get(sec["ticker"]) else cutoff
    state[sec["ticker"]] = max(previous, cutoff).isoformat()
    return merged


def _inactive_metadata(sec, directory):
    """Read ISS board status once for the two known discontinued source symbols."""
    if sec["ticker"] not in {"TCSG", "ROSB"}:
        return sec
    path = directory / f"{sec['ticker']}_status.json"
    if path.exists():
        metadata = json.loads(path.read_text(encoding="utf-8"))
    else:
        url = f"https://iss.moex.com/iss/securities/{sec['ticker']}.json"
        with create_moex_session() as session:
            response = session.get(url, params={"iss.meta": "off", "iss.only": "boards"}, timeout=30)
            response.raise_for_status()
            block = response.json()["boards"]
        boards = pd.DataFrame(block["data"], columns=[c.lower() for c in block["columns"]])
        required = {"boardid", "is_traded", "history_till"}
        if not required <= set(boards):
            raise ValueError(f"Missing ISS listing status schema for {sec['ticker']}")
        matches = boards.loc[boards.boardid.eq(sec.get("board", "TQBR"))]
        if matches.empty:
            raise ValueError(f"No ISS listing metadata for {sec['ticker']} on {sec.get('board')}")
        row = matches.iloc[-1]
        metadata = dict(source_url=url, observed_at=normalize_msk().isoformat(),
                        is_traded=int(row.is_traded), history_till=row.history_till)
        if not metadata["is_traded"] and pd.isna(metadata["history_till"]):
            raise ValueError(f"Inactive ISS symbol lacks a history boundary: {sec['ticker']}")
        atomic_json(metadata, path)
    if not metadata["is_traded"]:
        return dict(sec, active_until=(normalize_msk(metadata["history_till"]).normalize() + pd.Timedelta(days=1)).isoformat())
    return sec


def update_dataset(dataset_dir=DEFAULT_DIR, until=None, workers=4, overlap_hours=48):
    if workers < 1 or overlap_hours < 0:
        raise ValueError("workers must be positive and overlap-hours nonnegative")
    directory = Path(dataset_dir)
    directory.mkdir(parents=True, exist_ok=True)
    cutoff = normalize_msk(until)
    master_path = directory / "moex_banks_hourly_master.parquet"
    if not master_path.exists():
        archive = directory / "original/feature_store_v2/moex_banks_v2_feature_store.parquet"
        if archive.exists():
            restore_inputs(archive, directory, workers=workers, until=cutoff)
        # Otherwise real sources initialize from their declared start years below.
    master = pd.read_parquet(master_path) if master_path.exists() else pd.DataFrame()
    raw = directory / "raw"
    raw.mkdir(exist_ok=True)
    metadata_dir = directory / "source_metadata"
    metadata_dir.mkdir(exist_ok=True)
    state_path = directory / "update_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    checkpoints = state.setdefault("hourly", {})
    jobs = []
    for security in SECURITIES_TO_DOWNLOAD:
        sec = _inactive_metadata(security, metadata_dir)
        path = raw / f"{sec['ticker']}_hourly_raw.parquet"
        if not master.empty:
            selection = master.loc[master.ticker.eq(sec["ticker"])]
            if not selection.empty:
                # A repaired master can contain hours absent from an older raw
                # cache. Preserve their union; newest actual revision wins ties.
                columns = [c for c in selection if c in RAW_COLS or c in {
                    "available_from", "revision_count"} or c.startswith(("source_", "provenance_", "retrieval_")) or c.endswith("_at")]
                selection = selection[columns]
                if path.exists():
                    existing = pd.read_parquet(path)
                    selection = pd.concat([selection, existing], ignore_index=True)
                    revision = pd.to_datetime(selection.get("revision_observed_at", pd.Series(pd.NaT, index=selection.index)))
                    observed = pd.to_datetime(selection.get("observed_at", pd.Series(pd.NaT, index=selection.index)))
                    selection["_version_time"] = revision.fillna(observed)
                    selection = selection.sort_values("_version_time", kind="stable", na_position="first")
                    selection = selection.drop_duplicates(["ticker", "begin"], keep="last").drop(columns="_version_time")
                atomic_parquet(selection.sort_values("begin"), path)
        jobs.append((sec, path))
    for sec in MACRO_SECURITIES:
        jobs.append((sec, directory / "macro" / f"{sec['ticker']}_hourly.parquet"))
    results = {}
    history_start = pd.to_datetime(master.begin).min() if not master.empty else pd.Timestamp(
        min(s.get("start_year", 2011) for s in SECURITIES_TO_DOWNLOAD), 1, 1)
    def run(sec, path):
        local_state = dict(checkpoints)
        frame = update_hourly_source(sec, path, local_state, cutoff, overlap_hours,
                                     history_start=history_start)
        return frame, local_state.get(sec["ticker"])
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run, sec, path): sec for sec, path in jobs}
        for future in as_completed(futures):
            sec = futures[future]
            frame, checkpoint = future.result()
            results[sec["ticker"]] = frame
            if checkpoint is not None:
                checkpoints[sec["ticker"]] = checkpoint
                atomic_json(state, state_path)
    stock_frames = [results[sec["ticker"]] for sec in SECURITIES_TO_DOWNLOAD if not results[sec["ticker"]].empty]
    if not stock_frames:
        raise ValueError("No actual stock/index observations available")
    combined = pd.concat(stock_frames, ignore_index=True)
    # Preserve unknown original symbols rather than silently dropping their rows.
    if not master.empty:
        untouched = master.loc[~master.ticker.isin([sec["ticker"] for sec in SECURITIES_TO_DOWNLOAD])]
        if not untouched.empty:
            untouched = untouched[[c for c in untouched if c in RAW_COLS or c in {
                "available_from", "revision_count"} or c.startswith(("source_", "provenance_", "retrieval_")) or c.endswith("_at")]]
            combined = pd.concat([combined, untouched], ignore_index=True)
    combined = combined.sort_values(["ticker", "begin"]).drop_duplicates(["ticker", "begin"], keep="last")
    atomic_parquet(combined, master_path)
    restore_cbr(directory / "macro", cutoff, history_start=pd.to_datetime(combined.begin).min())
    refresh_fundamentals(directory / "smartlab", cutoff)
    # Import late: a source failure must never trigger output-building side effects.
    from build_v2_expert_feature_store import build_v2_feature_store
    result = build_v2_feature_store(dataset_dir=directory, as_of=cutoff)
    state["last_complete_cutoff"] = cutoff.isoformat()
    atomic_json(state, state_path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--until", help="Naive Moscow or timezone-aware ISO timestamp; default now in Moscow")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overlap-hours", type=int, default=48)
    args = parser.parse_args()
    update_dataset(args.dataset_dir, args.until, args.workers, args.overlap_hours)
