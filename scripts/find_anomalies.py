"""Ищет аномалии в акциях: робастный z-score по тикеру + IsolationForest, раскладывает их по типам.

    python scripts/find_anomalies.py                            # train: доли аномалий и типы
    python scripts/find_anomalies.py --out anomalies.parquet    # + флаги stat, ml, type по свечам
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
    ap.add_argument("--split", default="train", choices=["train", "val", "test", "full"])
    ap.add_argument("--thr", type=float, default=3.5, help="порог робастного z-score")
    ap.add_argument("--out", help="parquet с флагами stat, ml, type")
    args = ap.parse_args()

    df = load_dataset(args.split)
    df = anomaly_features(df[~df["ticker"].isin(INDICES)])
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
