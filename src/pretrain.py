"""Претрейн: полное обучение модели с нуля и сохранение в файл. Ответственный — Руслан."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import Horizon, MODELS_DIR, feature_columns, target_column

optuna.logging.set_verbosity(optuna.logging.WARNING)


def pretrain(
    train_df: pd.DataFrame,
    horizon: Horizon,
    params: dict | None = None,
    model_dir: str | Path | None = None,
) -> Path:
    """Полное обучение модели с нуля. Возвращает путь к файлу модели.

    Вход: train_df уже отфильтрован вызывающим кодом через data.trainable_mask — здесь не фильтруем.
    Признаки: feature_columns(train_df), таргет: target_column(horizon).

    Выход — два файла в model_dir (по умолчанию MODELS_DIR):
        <name>.txt   — модель LightGBM: booster.save_model(path)
        <name>.json  — метаданные: horizon, features (список в порядке обучения), params,
                       train_start / train_end (min/max begin), n_rows
    OnlineModel читает оба файла, поэтому формат менять только по договорённости.
    """
    features = feature_columns(train_df)
    target = target_column(horizon)

    df_sorted = train_df.sort_values("begin").reset_index(drop=True)
    split_idx = int(len(df_sorted) * 0.75)
    
    X_train = df_sorted.iloc[:split_idx][features]
    y_train = df_sorted.iloc[:split_idx][target]
    X_val = df_sorted.iloc[split_idx:][features]
    y_val = df_sorted.iloc[split_idx:][target]

    fixed_params = {
        "objective": "binary",
        "metric": "auc",
        "verbosity": -1,
        "random_state": 42,
        "n_jobs": -1,
        **(params or {}),
    }

    def objective(trial: optuna.Trial) -> float:
        # тк у нас мало данных на претрейне, то можно перебирать много гиперпараметров, потом добавим больше
        param = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 127),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
        }
        model = lgb.LGBMClassifier(**fixed_params, **param)
        model.fit(X_train, y_train)
        preds = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, preds)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, timeout=900)

    best_params = {**fixed_params, **study.best_params}

    final_model = lgb.LGBMClassifier(**best_params)
    final_model.fit(df_sorted[features], df_sorted[target])

    model_dir = Path(model_dir) if model_dir else MODELS_DIR
    model_dir.mkdir(parents=True, exist_ok=True)

    name = f"lgbm_{horizon}"
    model_path = model_dir / f"{name}.txt"
    meta_path = model_dir / f"{name}.json"

    final_model.booster_.save_model(str(model_path))

    metadata = {
        "horizon": horizon,
        "features": features,
        "params": best_params,
        "train_start": df_sorted["begin"].min().isoformat(),
        "train_end": df_sorted["begin"].max().isoformat(),
        "n_rows": int(len(df_sorted)),
    }
    meta_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return model_path