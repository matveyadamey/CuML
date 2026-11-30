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
    """
    Вход: df, features - список признаков модели
    Выход: признаки в этом порядке как float, inf - NaN; признака нет или он не числовой - ValueError
    """
    bad = [f for f in features if f not in df or not pd.api.types.is_numeric_dtype(df[f])]
    if bad:
        raise ValueError(f"нет числовых признаков: {bad}")
    return df[list(features)].astype(float).replace([np.inf, -np.inf], np.nan)


def pretrain(train_df: pd.DataFrame, horizon: Horizon, params: dict | None = None, model_dir: str | Path | None = None, *, features: Sequence[str] | None = None) -> Path:
    """
    Вход: train_df - строки с наступившим таргетом, horizon, params - параметры CatBoost поверх DEFAULT_PARAMS,
          model_dir (иначе MODELS_DIR), features (иначе feature_columns)
    Выход: путь к catboost_{horizon}.cbm; рядом .json с format_version, model_type, horizon, features, params, train_start, train_end, n_rows -
           его читает OnlineModel; пустые или служебные признаки, нет конечных значений или одного из классов - ValueError
    """
    feats = list(feature_columns(train_df) if features is None else features)
    df = train_df.sort_values("begin", kind="stable").reset_index(drop=True)
    X, y = model_features(df, feats), df[target_column(horizon)]
    if not feats or any(f in SERVICE_COLS or f.startswith("target_") for f in feats) or not np.isfinite(X.to_numpy()).any() or not y.isin([0, 1]).all() or y.nunique() < 2:
        raise ValueError("нельзя обучить: пустые или служебные признаки, нет конечных значений или одного из классов")

    p = {**DEFAULT_PARAMS, **(params or {})}
    model = CatBoostClassifier(**p).fit(X, y.astype(int))

    path = Path(model_dir or MODELS_DIR) / f"catboost_{horizon}.cbm"
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path), format="cbm")
    meta = {
        "format_version": FORMAT_VERSION,
        "model_type": MODEL_TYPE,
        "horizon": horizon,
        "features": feats,
        "params": p,
        "train_start": df["begin"].min().isoformat(),
        "train_end": df["begin"].max().isoformat(),
        "n_rows": len(df),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return path
