import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CANDLE, HORIZONS, check_horizon, evaluable_mask, feature_columns, load_dataset, normalize_timestamp, prepare

SPLITS = [("train", None, "2023-01-01"), ("val", "2023-01-01", "2025-01-01"), ("test", "2025-01-01", None)]


def build_labels(df: pd.DataFrame, horizons: tuple[str, ...] = HORIZONS, as_of: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """
    Вход: df со свечами и close, horizons, as_of - момент среза (иначе последняя observation_time)
    Выход: копия после prepare() с target_dir / price / date / known_at / status для каждого горизонта:
           1d - закрытие следующей даты торгов любого инструмента, известно в полночь после неё;
           1w - закрытие последней даты торгов следующей недели (пн-вс), известно в понедельник после неё;
           календарь и цены берутся только из свечей, закрытых к as_of;
           status: OK | MISSING - срок прошёл, но нет валидной цены входа или выхода | UNAVAILABLE - таргет ещё не известен
    """
    for h in horizons:
        check_horizon(h)
    if "close" not in df:
        raise ValueError("для разметки нужна колонка close")

    out = prepare(df)
    out["observation_time"] = out["begin"] + CANDLE
    cutoff = out["observation_time"].max() if as_of is None else normalize_timestamp(as_of)
    seen = out["observation_time"] <= cutoff
    day = out["begin"].dt.normalize()
    dates = pd.DatetimeIndex(day[seen].unique()).sort_values()
    price = pd.to_numeric(out["close"], errors="coerce")
    entry_ok = np.isfinite(price) & price.gt(0)

    closes = pd.DataFrame({"ticker": out.loc[seen, "ticker"], "date": day[seen], "price": price[seen]})
    closes = closes.drop_duplicates(["ticker", "date"], keep="last").set_index(["ticker", "date"])["price"]
    next_date = pd.Series(dates[1:], index=dates[:-1])
    week_last = pd.Series(dates, index=dates - pd.to_timedelta(dates.dayofweek, unit="D")).groupby(level=0).max()
    week = day - pd.to_timedelta(day.dt.dayofweek, unit="D")

    for h in horizons:
        if h == "1d":
            date = day.map(next_date)
            known = date + pd.Timedelta(days=1)
        else:
            date = (week + pd.Timedelta(days=7)).map(week_last)
            known = week + pd.Timedelta(days=14)
        mature = seen & date.notna() & (known <= cutoff)
        date = date.where(mature)
        exit_price = pd.Series(closes.reindex(pd.MultiIndex.from_arrays([out["ticker"], date])).to_numpy(), index=out.index)
        exit_ok = np.isfinite(exit_price) & exit_price.gt(0)
        ok = mature & entry_ok & exit_ok

        out[f"target_dir_{h}"] = exit_price.gt(price).astype(float).where(ok)
        out[f"target_price_{h}"] = exit_price.where(mature & exit_ok)
        out[f"target_date_{h}"] = date
        out[f"target_known_at_{h}"] = known.where(mature)
        out[f"target_status_{h}"] = np.select([ok, mature], ["OK", "MISSING"], "UNAVAILABLE")

    return out


def sha256(path: Path) -> str:
    """
    Вход: path
    Выход: SHA-256 файла
    """
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export_labeled_dataset(source: str | Path, output_dir: str | Path) -> Path:
    """
    Вход: source - исходный Parquet без таргетов, output_dir - новая папка
    Выход: output_dir с labeled.parquet (вся история с индексами), {split}_{horizon}.parquet (акции, таргет известен до конца периода) и manifest.json
    """
    source, out = Path(source).resolve(), Path(output_dir).resolve()
    labeled = build_labels(load_dataset("full", data_path=source))
    cutoff = labeled["observation_time"].max()
    stocks = ~labeled["ticker"].isin(["IMOEX", "MOEXFN"])

    out.mkdir(parents=True, exist_ok=False)
    labeled.to_parquet(out / "labeled.parquet", index=False, compression="zstd")
    splits = {}
    for h in HORIZONS:
        for name, lo, hi in SPLITS:
            now = cutoff if hi is None else min(cutoff, pd.Timestamp(hi))
            mask = stocks & evaluable_mask(labeled, h, now=now)
            if lo is not None:
                mask &= labeled["observation_time"] >= pd.Timestamp(lo)
            if hi is not None:
                mask &= labeled["observation_time"] < pd.Timestamp(hi)
            part = labeled[mask].astype({f"target_dir_{h}": "int8"})
            part.to_parquet(out / f"{name}_{h}.parquet", index=False, compression="zstd")
            splits[f"{name}_{h}.parquet"] = {"rows": len(part), "target": f"target_dir_{h}", "labels_known_by": str(now)}

    manifest = {
        "source": str(source),
        "source_sha256": sha256(source),
        "master_rows": len(labeled),
        "master_columns": len(labeled.columns),
        "as_of": str(cutoff),
        "training_performed": False,
        "targets": {
            "target_dir_1d": "1 if next observed market day's close > current close else 0",
            "target_dir_1w": "1 if last observed close of next calendar week > current close else 0",
        },
        "prediction": "CatBoost predict_proba -> p_up in [0,1]; training targets are binary, not probabilities",
        "features": feature_columns(labeled),
        "splits": splits,
        "sha256": {p.name: sha256(p) for p in sorted(out.glob("*.parquet"))},
        "unknown_targets": "Retained as NaN in master; excluded from supervised splits. No price filling.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    return out
