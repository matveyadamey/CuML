"""Build one labeled CuML dataset with MOEX, expanded and Polymarket features."""
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.data import feature_columns, load_source, trainable_mask
from src.labels import build_labels, sha256

ROOT = Path(__file__).resolve().parents[2]
LOCAL = ROOT / "Data" / "DatasetLocal"
MOEX = LOCAL / "feature_store_v2" / "moex_banks_v2_feature_store.parquet"
MOEX_URL = "https://drive.usercontent.google.com/download?id=1fe0y-_rO9INamcEAKvGpjKrx1K7sKdfD&export=download&confirm=t"
MOEX_SHA = "72cab430f29f84957faeec038c6138891a07eb30b11443437608cc7c74269534"
SNAPSHOT = LOCAL / "CuML_PM_1_1_verified.zip"
SNAPSHOT_URL = "https://github.com/matveyadamey/CuML/releases/download/polymarket-v1.1/CuML_PM_1_1_verified.zip"
SNAPSHOT_SHA = "cabf658dd45bb2ec34d80d4e8c350cc096b00bc19cdf61ada54c05d0636d58b3"
INPUT_NAMES = ("pm_registry.parquet", "pm_fills.parquet", "pm_market_audit.parquet",
               "pm_source_audit.csv", "quarantined_times.json")

TOPICS = ("peace", "sanctions", "sanctions_lift", "negotiations", "cbr",
          "escalation", "oil", "fed", "recession")
BASIC = ("present", "p", "days_left", "d3h", "d24h", "d7d", "dlogit24h", "age_h",
         "log_usd24h", "fills24h", "wallets24h", "neff24h", "top1_24h", "quality", "qd24h")
CROSS = ("qd24h_x_gap", "qd24h_x_peerlag")
FEATURES = [f"pm_{topic}_{field}" for topic in TOPICS for field in BASIC + CROSS]
DETAIL_COLUMNS = [
    "condition_id", "cut_utc", "topic", "rules_hash", "deadline_utc", "last_seen_utc",
    "latest_input_utc", "state", *BASIC,
]
KEYS = ["ticker", "begin", "observation_time"]
INDEX_TICKERS = ("IMOEX", "MOEXFN")
HOUR = 3600
DAY = 24 * HOUR
LATENCY = 900
TTL = 6 * HOUR
ARCHIVE_START = 1669060169
LAGS = ((3, "d3h"), (24, "d24h"), (168, "d7d"))


def get_input(local: Path | None, standard: Path, url: str, digest: str, temp: Path) -> Path:
    """Use a pinned local file if present, otherwise download the published snapshot."""
    if local is not None:
        path = local
    elif standard.is_file():
        path = standard
    else:
        path = temp / standard.name
        print(f"Downloading {path.name}", flush=True)
        request = Request(url, headers={"User-Agent": "CuML dataset builder"})
        with urlopen(request, timeout=90) as response, path.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
    actual = sha256(path)
    if actual != digest:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}. Expected {digest}.")
    return path


def extract_inputs(snapshot: Path, staging: Path) -> None:
    with ZipFile(snapshot) as archive:
        for name in INPUT_NAMES:
            with archive.open(f"CuML_PM_1_1/{name}") as source, (staging / name).open("wb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)


def write_table(output: Path, name: str, frame: pd.DataFrame, **kwargs) -> None:
    frame.to_parquet(output / f"{name}.parquet", index=False, compression="zstd", **kwargs)


def write_json(output: Path, name: str, data: dict) -> None:
    (output / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                               encoding="utf-8")


def odds(probability: float) -> float:
    probability = np.clip(probability, 0.001, 0.999)
    return np.log(probability / (1 - probability))


def contract_hours(market, fills: pd.DataFrame, quarantined: np.ndarray,
                   grid: np.ndarray, forecast_hours: set) -> tuple[list, list]:
    opened = int(market.opened_utc.timestamp())
    stop = int(market.excluded_from_utc.timestamp())
    valid_times = grid[(grid >= opened) & (grid < stop)]
    times = fills.trade_utc.dt.as_unit("s").astype("int64").to_numpy()
    prices = np.where(fills.token_id.eq(market.yes_id), fills.price, 1 - fills.price)
    wallets = fills.wallet_key.to_numpy()
    turnover = fills.usd.to_numpy(dtype=float)
    left_bounds = times.searchsorted(valid_times - DAY, side="right")
    right_bounds = times.searchsorted(valid_times - LATENCY, side="right")
    has_bad_trade = (
        quarantined.searchsorted(valid_times - DAY, side="right")
        != quarantined.searchsorted(valid_times - LATENCY, side="right")
    )
    complete = (np.maximum(valid_times - DAY, opened) >= ARCHIVE_START) & ~has_bad_trade

    prices_by_hour = {}
    coverage, details = [], []
    left = right = 0
    balances = defaultdict(float)
    wallet_counts = defaultdict(int)
    for cut, start, stop, covered in zip(valid_times, left_bounds, right_bounds, complete, strict=True):
        for i in range(right, stop):
            balances[wallets[i]] += turnover[i]
            wallet_counts[wallets[i]] += 1
        right = stop
        for i in range(left, start):
            wallet = wallets[i]
            wallet_counts[wallet] -= 1
            if wallet_counts[wallet] == 0:
                del wallet_counts[wallet]
                del balances[wallet]
            else:
                balances[wallet] -= turnover[i]
        left = start
        timestamp = pd.Timestamp(cut, unit="s", tz="UTC")
        coverage.append((market.condition_id, timestamp, int(covered)))
        record = dict(condition_id=market.condition_id, cut_utc=timestamp, topic=market.topic,
                      rules_hash=market.rules_hash, deadline_utc=market.deadline_utc,
                      last_seen_utc=pd.NaT, latest_input_utc=market.opened_utc,
                      state="gap", present=0, days_left=(int(market.deadline_utc.timestamp()) - cut) / DAY)
        if covered:
            record.update(state="empty", log_usd24h=0.0, fills24h=0.0, wallets24h=0.0)
        if covered and stop > start:
            volume = float(turnover[start:stop].sum())
            shares = np.fromiter(balances.values(), dtype="float64") / volume
            if not np.isclose(shares.sum(), 1.0, atol=1e-7):
                raise ValueError(f"Inconsistent trading volume for {market.condition_id} at {timestamp}")
            age = cut - times[stop - 1]
            effective_wallets = 1.0 / np.dot(shares, shares)
            record.update(
                state="stale", age_h=age / HOUR, log_usd24h=np.log1p(volume),
                fills24h=float(stop - start), wallets24h=float(len(shares)),
                neff24h=effective_wallets, top1_24h=float(shares.max()),
                last_seen_utc=pd.Timestamp(times[stop - 1], unit="s", tz="UTC"),
                latest_input_utc=max(
                    market.opened_utc, pd.Timestamp(times[stop - 1] + LATENCY, unit="s", tz="UTC")
                ),
            )
            if age <= TTL:
                price = prices[stop - 1]
                quality = effective_wallets / (effective_wallets + 10) * 2 ** (-age / (3 * HOUR))
                prices_by_hour[cut] = price
                record.update(state="ok", present=1, p=price, quality=quality)
                for lag_hours, field in LAGS:
                    previous = prices_by_hour.get(cut - lag_hours * HOUR)
                    if previous is not None:
                        record[field] = price - previous
                        if lag_hours == 24:
                            record["dlogit24h"] = odds(price) - odds(previous)
                            record["qd24h"] = quality * (price - previous)
        if cut in forecast_hours:
            details.append(record)
    return coverage, details


def build_features(base: pd.DataFrame, output: Path) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Compute contract and topic features, then attach them on the CuML clock."""
    audit = pd.read_parquet(output / "pm_market_audit.parquet")
    registry = pd.read_parquet(output / "pm_registry.parquet")
    tape = pd.read_parquet(output / "pm_fills.parquet")
    quarantined = json.loads((output / "quarantined_times.json").read_text(encoding="utf-8"))
    # The pinned audit includes the v1.1 cutoffs at deadlines, platform closures and rate meetings.
    markets = audit.loc[audit.included].merge(
        registry.loc[registry.status.eq("open"), ["condition_id", "rules_hash", "yes_id", "no_id"]],
        on="condition_id", validate="one_to_one",
    )
    if not base.observation_time.eq(base.begin + pd.Timedelta(hours=1)).all():
        raise ValueError("Expected observation_time = begin + 1 hour")
    cuts_utc = base.observation_time.dt.tz_localize("Europe/Moscow").dt.tz_convert("UTC")
    first_available = tape.available_utc.min()
    cuts = pd.DatetimeIndex(cuts_utc[cuts_utc.ge(first_available)].unique()).sort_values()
    cuts_seconds = cuts.as_unit("s").asi8
    grid = np.unique(np.concatenate([cuts_seconds - shift * HOUR for shift in (0, 3, 24, 168)]))
    forecast_hours = set(cuts_seconds)

    groups = tape.groupby("condition_id", sort=False).indices
    coverage, details = [], []
    for market in markets.itertuples(index=False):
        fills = tape.iloc[groups.get(market.condition_id, [])].sort_values(["trade_utc", "source_order"])
        if not fills.token_id.isin([market.yes_id, market.no_id]).all():
            raise ValueError(f"Unknown token in the tape for {market.condition_id}")
        bad_times = np.sort(np.asarray(quarantined.get(market.condition_id, []), dtype="int64"))
        contract_coverage, contract_detail = contract_hours(market, fills, bad_times, grid, forecast_hours)
        coverage.extend(contract_coverage)
        details.extend(contract_detail)

    detail = pd.DataFrame(details, columns=DETAIL_COLUMNS).astype({"present": "uint8"})
    eligible = markets.loc[markets.feature_eligible, "condition_id"]
    candidates = detail.loc[detail.present.eq(1) & detail.condition_id.isin(eligible)].sort_values(
        ["cut_utc", "topic", "deadline_utc", "condition_id"]
    )
    selected = candidates.drop_duplicates(["cut_utc", "topic"], keep="first")
    if selected.empty:
        raise ValueError("No eligible Polymarket signals on the CuML observation grid")
    first_signal = selected.cut_utc.min()
    cuts = cuts[cuts >= first_signal]
    active = cuts_utc.ge(first_signal)
    detail = detail.loc[detail.cut_utc.ge(first_signal)]
    if not detail.latest_input_utc.le(detail.cut_utc).all():
        raise ValueError("Polymarket input arrived after its forecast cut")
    coverage = pd.DataFrame(coverage, columns=["condition_id", "cut_utc", "complete_24h"])
    coverage = coverage.loc[coverage.cut_utc.ge(first_signal)].astype({"complete_24h": "uint8"})
    write_table(output, "pm_coverage", coverage)
    write_table(output, "pm_contract_hour", detail)

    keys = ["cut_utc", "topic"]
    hours_topics = pd.MultiIndex.from_product([cuts, TOPICS], names=keys)
    selection = selected.set_index(keys)[["condition_id"]].reindex(hours_topics)
    selection["n_valid"] = candidates.groupby(keys).size().reindex(hours_topics, fill_value=0).astype("int32")
    write_table(output, "pm_selection", selection.reset_index()[["cut_utc", "topic", "n_valid", "condition_id"]])

    columns = {}
    for topic in TOPICS:
        series = selected.loc[selected.topic.eq(topic)].set_index("cut_utc").reindex(cuts)
        for field in BASIC:
            columns[f"pm_{topic}_{field}"] = (
                series[field].fillna(0).astype("uint8") if field == "present"
                else series[field].astype("float32")
            )
    shared = pd.DataFrame(columns, index=cuts.rename("cut_utc"))
    write_table(output, "pm_features_hour", shared.reset_index())

    sidecar = base.loc[active, KEYS].copy()
    values = shared.loc[cuts_utc[active]].set_axis(sidecar.index)
    sidecar = sidecar.join(values)
    stocks = ~sidecar.ticker.isin(INDEX_TICKERS)
    for topic in TOPICS:
        signal = sidecar[f"pm_{topic}_qd24h"]
        for suffix, driver in (("gap", "opening_gap"), ("peerlag", "peer_relative_lag_1h")):
            sidecar[f"pm_{topic}_qd24h_x_{suffix}"] = (signal * base.loc[active, driver]).where(stocks).astype("float32")
    sidecar = sidecar[KEYS + FEATURES]
    write_table(output, "pm_bank_features", sidecar)
    return sidecar, first_signal


def expanded_for_export(base: pd.DataFrame, first_observation: pd.Timestamp,
                        export_keys: pd.MultiIndex) -> tuple[pd.DataFrame, list[str]]:
    """Keep the historical prefix for generation and align the output by candle key."""
    from src.features import prepare_features

    stocks = base.loc[~base.ticker.isin(INDEX_TICKERS)]
    print(f"Calculating expanded features on {len(stocks):,} bank candles", flush=True)
    expanded, names = prepare_features(stocks, groups="expanded", output_start=first_observation)
    keys = pd.MultiIndex.from_frame(expanded[KEYS])
    if not keys.is_unique:
        raise ValueError("Expanded features contain duplicate candle keys")
    features = expanded[names]
    features.index = keys
    return features.reindex(export_keys), names


def write_final_dataset(base: pd.DataFrame, sidecar: pd.DataFrame, output: Path,
                        first_signal: pd.Timestamp, *, pm_only: bool = False) -> dict:
    labeled = build_labels(base)
    joined = labeled.merge(sidecar, on=KEYS, how="inner", validate="one_to_one", sort=False)
    if len(joined) != len(sidecar):
        raise ValueError("Polymarket keys failed to match the CuML dataset")
    before = pd.Timestamp("2025-01-01")
    test_start = pd.Timestamp("2026-01-01")
    time = joined.observation_time
    end = time.max()
    stocks = ~joined.ticker.isin(INDEX_TICKERS)
    summary = {}
    coverage = []
    for horizon in ("1d", "1w"):
        mature_at_val = trainable_mask(joined, before, horizon)
        mature_at_test = trainable_mask(joined, test_start, horizon)
        masks = {
            "train": stocks & time.lt(before) & mature_at_val,
            "val": stocks & time.ge(before) & time.lt(test_start) & mature_at_test,
            "test": stocks & time.ge(test_start) & trainable_mask(joined, end, horizon),
        }
        joined[f"target_split_{horizon}"] = np.select(list(masks.values()), list(masks), default="excluded")
        masks["refit"] = stocks & time.lt(test_start) & mature_at_test
        joined[f"target_refit_{horizon}"] = masks["refit"]
        summary[horizon] = {split: int(mask.sum()) for split, mask in masks.items()}
        for split, mask in masks.items():
            for topic in TOPICS:
                price = joined.loc[mask, f"pm_{topic}_p"]
                coverage.append({
                    "horizon": horizon, "split": split, "topic": topic, "rows": len(price),
                    "p_rows": int(price.count()), "d24h_rows": int(joined.loc[mask, f"pm_{topic}_d24h"].count()),
                    "p_pct": round(100 * price.notna().mean(), 3) if len(price) else 0,
                })
    expanded_names = []
    if not pm_only:
        export_keys = pd.MultiIndex.from_frame(joined[KEYS])
        expanded, expanded_names = expanded_for_export(base, time.min(), export_keys)
        if set(expanded_names).intersection(joined.columns):
            raise ValueError("An expanded feature collides with a MOEX or Polymarket column")
        joined = pd.concat([joined, expanded.set_axis(joined.index)], axis=1, copy=False)
    base_names = feature_columns(base)
    predictors = base_names + expanded_names + FEATURES
    if len(predictors) != len(set(predictors)) or set(feature_columns(joined)) != set(predictors):
        raise ValueError("CuML feature_columns did not recognize the expected schema")
    if not time.ge(first_signal.tz_convert("Europe/Moscow").tz_localize(None)).all():
        raise ValueError("Output includes candles from before the first Polymarket signal")

    write_table(output, "moex_pm_labeled", joined, row_group_size=60000)
    pd.DataFrame(coverage).to_csv(output / "split_coverage.csv", index=False)
    write_json(output, "features.json", {"base": base_names, "expanded": expanded_names, "pm": FEATURES})
    return {
        "snapshot_sha256": SNAPSHOT_SHA, "moex_sha256": MOEX_SHA,
        "first_signal_utc": first_signal.isoformat(), "first_observation_msk": time.min().isoformat(),
        "last_observation_msk": end.isoformat(), "rows": len(joined),
        "base_features": len(base_names), "expanded_features": len(expanded_names),
        "pm_features": len(FEATURES), "total_features": len(predictors),
        "splits": summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moex", type=Path, help="Local copy of the pinned CuML MOEX Parquet")
    parser.add_argument("--snapshot", type=Path, help="Local copy of the v1.1 Polymarket release ZIP")
    parser.add_argument("--output", type=Path, default=LOCAL / "Polymarket",
                        help="New output directory (default: Data/DatasetLocal/Polymarket)")
    parser.add_argument("--pm-only", action="store_true", help="Build only base and Polymarket features")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}. Choose a new --output directory.")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".polymarket-build-", dir=args.output.parent) as directory:
        temp = Path(directory)
        snapshot = get_input(args.snapshot, SNAPSHOT, SNAPSHOT_URL, SNAPSHOT_SHA, temp)
        moex = get_input(args.moex, MOEX, MOEX_URL, MOEX_SHA, temp)
        output = temp / "dataset"
        output.mkdir()
        extract_inputs(snapshot, output)
        # Repair once on the complete historical source, before PM
        # interactions or expanded output_start narrows the emitted rows.
        base = load_source(moex)
        sidecar, first_signal = build_features(base, output)
        report = write_final_dataset(base, sidecar, output, first_signal, pm_only=args.pm_only)
        write_json(output, "build_summary.json", report)
        output.rename(args.output)
    print(json.dumps({"output": str(args.output), **report}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
