"""Ищет аномалии в акциях: робастный z-score по тикеру + IsolationForest, раскладывает их по типам.

    python scripts/find_anomalies.py --data dataset.parquet --allow-training
    python scripts/find_anomalies.py --data dataset.parquet --allow-training --out anomalies.parquet
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.anomalies import anomaly_features, anomaly_type, errors, ml_anomalies, stat_anomalies  # noqa: E402
from src.data import load_dataset  # noqa: E402

INDICES = ["IMOEX", "MOEXFN"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="master Parquet; this diagnostic fits only rows before 2023")
    ap.add_argument("--allow-training", action="store_true", help="Run only on the remote training laptop")
    ap.add_argument("--thr", type=float, default=3.5, help="порог робастного z-score")
    ap.add_argument("--out", help="parquet с флагами stat, ml, type")
    args = ap.parse_args()
    if not args.allow_training:
        ap.error("IsolationForest fitting requires --allow-training on the remote laptop")
    df = load_dataset("full", data_path=args.data)
    df = df.loc[(df["observation_time"] < pd.Timestamp("2023-01-01")) & ~df["ticker"].isin(INDICES)]
    df = anomaly_features(df)
    print("Ошибок данных:", int(errors(df).sum()))

    df["stat"] = stat_anomalies(df, args.thr)
    df["ml"] = ml_anomalies(df, df["stat"].mean())
    df["type"] = anomaly_type(df, df["stat"] | df["ml"])

    print(df.groupby("ticker")[["stat", "ml"]].mean().mul(100).round(2))
    print(pd.crosstab(df["stat"], df["ml"], rownames=["stat"], colnames=["IF"]))
    print(df.loc[df["type"] != "normal", "type"].value_counts())
    if args.out:
        df[["ticker", "begin", "stat", "ml", "type"]].to_parquet(args.out)


if __name__ == "__main__":
    main()
