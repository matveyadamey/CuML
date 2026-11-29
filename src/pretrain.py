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
    n_trials: int = 30,
) -> Path:
    """
    Вход: train_df - уже отфильтрован через trainable_mask, horizon, params - фиксированные гиперпараметры (Optuna их не перебирает),
          model_dir (иначе MODELS_DIR), n_trials - число попыток Optuna
    Выход: путь к lgbm_{horizon}.txt; рядом .json с horizon, features, params, train_start, train_end, n_rows - формат читает OnlineModel
    """
    df = train_df.sort_values("begin").reset_index(drop=True)
    features = feature_columns(df)
    X, y = df[features], df[target_column(horizon)]
    split = int(len(df) * 0.75)
    fixed = {"objective": "binary", "metric": "auc", "verbosity": -1, "random_state": 42, "n_jobs": -1, **(params or {})}

    def objective(trial: optuna.Trial) -> float:
        space = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 127),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
        }
        model = lgb.LGBMClassifier(**fixed, **{k: v for k, v in space.items() if k not in fixed})
        model.fit(X.iloc[:split], y.iloc[:split])
        return roc_auc_score(y.iloc[split:], model.predict_proba(X.iloc[split:])[:, 1])

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, timeout=900)
    best = {**study.best_params, **fixed}
    model = lgb.LGBMClassifier(**best).fit(X, y)

    model_dir = Path(model_dir or MODELS_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    path = model_dir / f"lgbm_{horizon}.txt"
    model.booster_.save_model(str(path))
    meta = {
        "horizon": horizon,
        "features": features,
        "params": best,
        "train_start": df["begin"].min().isoformat(),
        "train_end": df["begin"].max().isoformat(),
        "n_rows": len(df),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return path
