import pickle
from pathlib import Path

import pandas as pd

from .data import CANDLE, Horizon, evaluable_mask, prepare, target_column, trainable_mask
from .metrics import compute_metrics
from .online import OnlineModel
from .pretrain import pretrain
from .scheduler import Scheduler


def validate(
    df: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    horizon: Horizon,
    scheduler: Scheduler | None = None,
    pretrain_fn=pretrain,
    model_cls=OnlineModel,
    params: dict | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Вход: df - полный датасет с историей до start, [start, end), horizon, scheduler, pretrain_fn, model_cls, params
    Шаг pretrain: model = model_cls(pretrain_fn(df[trainable_mask(t) & begin >= train_start], horizon, params))
    Шаг update: model.update(df[trainable_mask(t) & ~trainable_mask(t_prev)])
    После шага: predict_proba для свечей, закрывающихся в (t, t_next]
    Выход: прогнозы (ticker, begin, p_up, target, step_time), compute_metrics по evaluable_mask
    """
    df = prepare(df)
    close = df["begin"] + CANDLE
    target = target_column(horizon)
    steps = list((scheduler or Scheduler()).steps(start, end))
    preds = []

    for step, t_next in zip(steps, [s.time for s in steps[1:]] + [pd.Timestamp(end)]):
        known = trainable_mask(df, step.time, horizon)
        if step.action == "pretrain":
            train = known if step.train_start is None else known & (df["begin"] >= step.train_start)
            model = model_cls(pretrain_fn(df[train], horizon, params))
        else:
            model.update(df[known & ~known_prev])
        known_prev = known

        chunk = df[(close > step.time) & (close <= t_next)]
        preds.append(pd.DataFrame({
            "ticker": chunk["ticker"],
            "begin": chunk["begin"],
            "p_up": model.predict_proba(chunk),
            "target": chunk[target],
            "step_time": step.time,
            "ok": evaluable_mask(chunk, horizon),
        }))

    preds = pd.concat(preds, ignore_index=True)
    ok = preds.pop("ok").astype(bool) & preds["target"].notna()
    metrics = compute_metrics(preds.loc[ok, "target"].to_numpy(float), preds.loc[ok, "p_up"].to_numpy(float))

    return preds.sort_values(["begin", "ticker"], kind="stable").reset_index(drop=True), metrics


def inference(model, df: pd.DataFrame, last: pd.Timestamp, now: pd.Timestamp, horizon: Horizon) -> pd.DataFrame:
    """
    Вход: model - OnlineModel или DyadicEnsemble, df - полный датасет со свежими свечами, last - время прошлого вызова, now - текущее время, horizon
    Выход: прогнозы (ticker, begin, p_up) для свечей, закрывшихся в (last, now]; перед прогнозом модель дообучается на таргетах, ставших известными в (last, now]
    """
    df = prepare(df)
    model.update(df[trainable_mask(df, now, horizon) & ~trainable_mask(df, last, horizon)])

    close = df["begin"] + CANDLE
    new = df[(close > last) & (close <= now)]
    return pd.DataFrame({"ticker": new["ticker"], "begin": new["begin"], "p_up": model.predict_proba(new)}).reset_index(drop=True)


def save_model(model, path: str | Path) -> Path:
    """
    Вход: model - OnlineModel или DyadicEnsemble вместе с буфером, path
    Выход: path; модель целиком в pickle
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(model))
    return path


def load_model(path: str | Path):
    """
    Вход: path из save_model() - только свой файл, pickle исполняет код при загрузке
    Выход: модель
    """
    return pickle.loads(Path(path).read_bytes())
