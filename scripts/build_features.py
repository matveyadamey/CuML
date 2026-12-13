"""Build a training-only feature store, without labels or supervised training."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import feature_columns, prepare
from src.features import prepare_features
from src.feature_descriptions import LABELS
from src.labels import sha256


def build(path, output, groups="expanded"):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    df = pd.read_parquet(path, filters=[("year","<",2023)])
    df = prepare(df.loc[~df.ticker.isin(["IMOEX","MOEXFN"])])
    df = df.loc[df.observation_time < pd.Timestamp("2023-01-01")].reset_index(drop=True)
    df = df.drop(columns=[c for c in df if c.startswith("target_")])
    base = feature_columns(df)
    if not len(df):
        raise ValueError("No train rows")
    catalog = {name: {"group":"base", "description":LABELS.get(name, name)} for name in base}
    print(f"Generating {groups} on {len(df)} candles", flush=True)
    full, names = prepare_features(df, groups=groups, catalog=catalog)
    assert list(catalog) == base + names
    rows = []
    for col, meta in catalog.items():
        x = full[col]
        if np.isinf(x.to_numpy(dtype=float,na_value=np.nan)).any():
            raise ValueError(f"Infinite feature: {col}")
        rows.append({"feature":col, **meta, "non_null":int(x.count()),
                     "coverage_pct":round(100*x.notna().mean(),3), "distinct":int(x.nunique()),
                     "min":float(x.min()), "max":float(x.max())})
    result = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=False)
    if "sarima_aic_gain" in full:
        # Keep one record per fit window, including failed selections.
        pos = full.groupby("ticker").cumcount()
        order_cols = ["arma_p", "arma_q", "arima_order_p", "arima_order_q",
                      "sarima_order_p", "sarima_order_q", "sarima_aic_gain"]
        full.loc[(pos >= 1000) & pos.mod(1000).eq(0), ["ticker","begin",*order_cols]].to_csv(
            output/"forecast_windows.csv", index=False)
    result.to_csv(output/"catalog.csv",index=False,encoding="utf-8-sig")
    dest = output/"features.parquet"
    full[["ticker","begin","observation_time",*catalog]].to_parquet(
        dest, compression="zstd", index=False, row_group_size=32768)
    manifest = {"input_sha256":sha256(path), "output_sha256":sha256(dest),
                "rows":len(full), "from":str(full.observation_time.min()),
                "to":str(full.observation_time.max()), "tickers":sorted(full.ticker.unique()),
                "features":len(catalog), "groups":result.groupby("group").size().to_dict(),
                "empty":result.loc[result.distinct==0,"feature"].tolist(),
                "constant":result.loc[result.distinct==1,"feature"].tolist()}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2), encoding="utf-8")
    print(json.dumps(manifest,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", default="expanded", help="expanded or e.g. eda+rl+ofz")
    args = parser.parse_args()
    build(args.data, args.output, args.groups)
