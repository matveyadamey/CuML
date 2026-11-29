import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .data import Horizon, MODELS_DIR, SERVICE_COLS, feature_columns, target_column

FORMAT_VERSION = 1
MODEL_TYPE = "CatBoostClassifier"
DEFAULT_PARAMS = {
    "iterations": 300,
    "depth": 6,
    "learning_rate": 0.05,
    "loss_function": "Logloss",
    "random_seed": 42,
    "thread_count": 4,
    "allow_writing_files": False,
    "verbose": False,
    "task_type": "CPU",
}


def model_features(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """Select the persisted numeric schema and normalize infinities without mutation."""
    missing = [name for name in features if name not in df.columns]
    if missing:
        raise ValueError(f"Missing selected features: {missing}")
    nonnumeric = [name for name in features if not pd.api.types.is_numeric_dtype(df[name])]
    if nonnumeric:
        raise ValueError(f"Selected features must be numeric: {nonnumeric}")
    return df.loc[:, list(features)].astype(float).replace([np.inf, -np.inf], np.nan)


def pretrain(
    train_df: pd.DataFrame,
    horizon: Horizon,
    params: dict | None = None,
    model_dir: str | Path | None = None,
    *,
    features: Sequence[str] | None = None,
) -> Path:
    """Fit the fixed CatBoost baseline on received mature labels, never validation data.

    Save native .cbm weights and a versioned JSON feature schema. GPU full fits
    are opt-in through params; callers remain responsible for label maturity.
    """
    target = target_column(horizon)
    if train_df.empty:
        raise ValueError("Cannot pretrain on empty data")
    selected = list(feature_columns(train_df) if features is None else features)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Features must be a nonempty list of unique names")
    forbidden = [name for name in selected if name in SERVICE_COLS or name.startswith("target_")]
    if forbidden:
        raise ValueError(f"Target/service fields cannot be features: {forbidden}")
    df = train_df.sort_values("begin", kind="stable").reset_index(drop=True)
    X = model_features(df, selected)
    if not np.isfinite(X.to_numpy()).any():
        raise ValueError("Cannot pretrain without finite feature values")
    y = df[target]
    if y.isna().any() or not y.isin([0, 1]).all() or y.nunique() < 2:
        raise ValueError("Pretraining requires mature binary labels and both classes")
    if df["begin"].isna().any():
        raise ValueError("Pretraining requires valid begin timestamps")
    fit_params = {**DEFAULT_PARAMS, **(params or {})}
    model = CatBoostClassifier(**fit_params)
    model.fit(X, y.astype(int))

    model_dir = Path(model_dir or MODELS_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"catboost_{horizon}.cbm"
    model.save_model(str(path), format="cbm")
    meta = {
        "format_version": FORMAT_VERSION,
        "model_type": MODEL_TYPE,
        "horizon": horizon,
        "features": selected,
        "params": fit_params,
        "train_start": pd.Timestamp(df["begin"].min()).isoformat(),
        "train_end": pd.Timestamp(df["begin"].max()).isoformat(),
        "n_rows": len(df),
    }
    path.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path
