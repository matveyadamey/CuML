import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from .data import Horizon, MODELS_DIR, SERVICE_COLS, feature_columns, target_column

FORMAT_VERSION = 1
MODEL_TYPE = "CatBoostClassifier"
DEFAULT_PARAMS = {
    "iterations": 2000,
    "depth": 3,
    "learning_rate": 0.03,
    "l2_leaf_reg": 10,
    "bootstrap_type": "Bernoulli",
    "subsample": 0.8,
    "random_strength": 2,
    "loss_function": "Logloss",
    "random_seed": 42,
    "thread_count": 4,
    "allow_writing_files": False,
    "verbose": False,
    "task_type": "CPU",
}
EARLY_STOPPING_ROUNDS = 100


def model_features(df: pd.DataFrame, features: Sequence[str]) -> pd.DataFrame:
    """
    Вход: df, features - список признаков модели
    Выход: признаки в этом порядке как float, inf - NaN; признака нет или он не числовой - ValueError
    """
    bad = [f for f in features if f not in df or not pd.api.types.is_numeric_dtype(df[f])]
    if bad:
        raise ValueError(f"нет числовых признаков: {bad}")
    return df[list(features)].astype(float).replace([np.inf, -np.inf], np.nan)


def label_weights(df: pd.DataFrame, horizon: Horizon) -> np.ndarray:
    """
    Вход: df с ticker, begin, horizon
    Выход: веса 1 / число строк тикера с общим таргетом (за день для 1d, за неделю для 1w), нормированные к среднему 1
    """
    period = df["begin"].dt.to_period("D" if horizon == "1d" else "W")
    w = 1 / df.groupby([df["ticker"], period])["begin"].transform("size").to_numpy()
    return w / w.mean()


def fold_iterations(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series, w: np.ndarray, horizon: Horizon, params: dict, folds: int, share: float) -> list[int]:
    """
    Вход: df с observation_time и target_known_at_{horizon}, X, y, w - признаки, таргет и веса, horizon, params - параметры CatBoost,
          folds - число фолдов, share - доля последних по времени строк, которую они покрывают
    Выход: число деревьев по ранней остановке на каждом фолде; фолд - подряд идущий блок по observation_time,
           обучение - на строках, чей таргет известен до начала блока
    """
    edges = df["observation_time"].quantile(np.linspace(1 - share, 1, folds + 1)).to_numpy()
    best = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        fit = (df[f"target_known_at_{horizon}"] <= lo).to_numpy()
        ev = ((df["observation_time"] >= lo) & (df["observation_time"] <= hi)).to_numpy()
        es = CatBoostClassifier(**params, early_stopping_rounds=EARLY_STOPPING_ROUNDS, use_best_model=True)
        es.fit(Pool(X[fit], y[fit], weight=w[fit]), eval_set=Pool(X[ev], y[ev], weight=w[ev]))
        best.append(es.get_best_iteration() + 1)
    return best


def pretrain(
    train_df: pd.DataFrame,
    horizon: Horizon,
    params: dict | None = None,
    model_dir: str | Path | None = None,
    *,
    features: Sequence[str] | None = None,
    cv_folds: int | None = None,
    cv_share: float = 0.4,
) -> Path:
    """
    Вход: train_df - строки с наступившим таргетом, horizon, params - параметры CatBoost поверх DEFAULT_PARAMS,
          model_dir (иначе MODELS_DIR), features (иначе feature_columns),
          cv_folds, cv_share - число фолдов и доля последних строк для выбора числа деревьев (None - params["iterations"], нужен target_known_at_{horizon})
    Выход: путь к catboost_{horizon}.cbm; рядом .json с format_version, model_type, horizon, features, params, train_start, train_end, n_rows, cv -
           его читает OnlineModel; строки взвешены label_weights(); при cv_folds число деревьев - медиана fold_iterations(),
           итоговая модель обучается на всех строках;
           пустые или служебные признаки, нет конечных значений или одного из классов - ValueError
    """
    feats = list(feature_columns(train_df) if features is None else features)
    df = train_df.sort_values("begin", kind="stable").reset_index(drop=True)
    X, y = model_features(df, feats), df[target_column(horizon)]
    if not feats or any(f in SERVICE_COLS or f.startswith("target_") for f in feats) or not np.isfinite(X.to_numpy()).any() or not y.isin([0, 1]).all() or y.nunique() < 2:
        raise ValueError("нельзя обучить: пустые или служебные признаки, нет конечных значений или одного из классов")

    y, w = y.astype(int), label_weights(df, horizon)
    p = {**DEFAULT_PARAMS, **(params or {})}
    best = fold_iterations(df, X, y, w, horizon, p, cv_folds, cv_share) if cv_folds else None
    if best:
        p = {**p, "iterations": int(np.median(best))}
    model = CatBoostClassifier(**p).fit(Pool(X, y, weight=w))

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
        "cv": None if best is None else {"folds": cv_folds, "share": cv_share, "fold_iterations": best},
    }
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return path
