"""Atomic local dataset writes and observation-preserving source upserts."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROVENANCE = {"observed_at", "revision_observed_at", "revision_count", "retrieved_at",
              "available_from", "source_url", "source_archive"}


def normalize_msk(value=None):
    """Return a timezone-naive Moscow wall-clock timestamp."""
    stamp = pd.Timestamp.now(tz="Europe/Moscow") if value is None else pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("A valid cutoff timestamp is required")
    return stamp.tz_convert("Europe/Moscow").tz_localize(None) if stamp.tzinfo is not None else stamp


def _atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(handle)
    try:
        writer(Path(temporary))
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_parquet(frame, path):
    _atomic(path, lambda temporary: frame.to_parquet(temporary, index=False))


def atomic_json(payload, path):
    _atomic(path, lambda temporary: temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"))


def closed_candles(frame, as_of):
    result = frame.copy()
    if result.empty:
        return result
    result["begin"] = pd.to_datetime(result["begin"].map(normalize_msk))
    if "end" in result:
        result["end"] = pd.to_datetime(result["end"].map(normalize_msk))
    return result.loc[result.begin + pd.Timedelta(hours=1) <= normalize_msk(as_of)].reset_index(drop=True)


def upsert_observations(existing, incoming, keys, observed_at):
    """Incoming keys revise values, never delete untouched original observations.

    Retrieval time is stable on identical repeats. Revision metadata records the
    first observation of changed values, not the source's original event time.
    """
    old, new = existing.copy(), incoming.copy()
    stamp = normalize_msk(observed_at)
    if new.empty:
        return old.sort_values(keys).reset_index(drop=True) if not old.empty else old
    if new[keys].isna().any().any():
        raise ValueError(f"Missing source keys: {keys}")
    new = new.drop_duplicates(keys, keep="last")
    if old.empty:
        new["observed_at"] = pd.Series(stamp, index=new.index, dtype="datetime64[ns]")
        new["revision_observed_at"] = pd.NaT
        new["revision_count"] = 0
        return new.sort_values(keys).reset_index(drop=True)
    old = old.drop_duplicates(keys, keep="last")
    if "observed_at" not in old:
        old["observed_at"] = pd.NaT
    if "revision_observed_at" not in old:
        old["revision_observed_at"] = pd.NaT
    if "revision_count" not in old:
        old["revision_count"] = 0
    old["revision_count"] = old.revision_count.fillna(0).astype("int64")
    compare = [c for c in new if c not in PROVENANCE and c not in keys]
    for col in compare:
        if col not in old:
            old[col] = pd.Series(index=old.index, dtype=new[col].dtype)
    indexed = old.set_index(keys, drop=False)
    proposed = new.set_index(keys, drop=False)
    matched = proposed.index.isin(indexed.index)
    for col in ("source_url", "source_archive"):
        if col in proposed:
            if col not in indexed:
                indexed[col] = pd.Series(index=indexed.index, dtype=object)
            missing_metadata = matched & indexed[col].reindex(proposed.index).isna().to_numpy()
            metadata_keys = proposed.index[missing_metadata]
            if len(metadata_keys):
                indexed.loc[metadata_keys, col] = proposed.loc[metadata_keys, col].to_numpy()
    previous = indexed.reindex(proposed.index)[compare]
    equal = previous.eq(proposed[compare]) | (previous.isna() & proposed[compare].isna())
    changed = proposed.index[matched & ~equal.all(axis=1).to_numpy()]
    for col in compare:
        if len(changed):
            indexed.loc[changed, col] = proposed.loc[changed, col].to_numpy()
    if len(changed):
        indexed.loc[changed, "revision_observed_at"] = stamp
        indexed.loc[changed, "revision_count"] += 1
    additions = proposed.loc[~matched].copy()
    if not additions.empty:
        additions["observed_at"] = stamp
        additions["revision_observed_at"] = pd.NaT
        additions["revision_count"] = 0
    result = indexed.reset_index(drop=True)
    for frame in (result, additions):
        for column in ("observed_at", "revision_observed_at"):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column]).astype("datetime64[ns]")
    if not additions.empty:
        result = pd.concat([result, additions.reset_index(drop=True)], ignore_index=True)
    result["revision_count"] = result["revision_count"].astype("int64")
    return result.sort_values(keys).reset_index(drop=True)
