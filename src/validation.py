from __future__ import annotations

import numpy as np
import pandas as pd

from .data import (
    CANDLE,
    Horizon,
    check_horizon,
    evaluable_mask,
    prepare,
    target_column,
    trainable_mask,
)
from .metrics import compute_metrics
from .online import OnlineModel
from .pretrain import pretrain
from .scheduler import Scheduler


PREDICTION_COLUMNS = ["ticker", "begin", "p_up", "target", "step_time"]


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
    Вход: df — полный датасет с историей до start, [start, end), horizon, scheduler, pretrain_fn, model_cls, params
    Шаг pretrain: model = model_cls(pretrain_fn(df[trainable_mask(t) & begin >= train_start], horizon, params))
    Шаг update: model.update(df[trainable_mask(t) & ~trainable_mask(t_prev)])
    После шага: predict_proba для свечей, закрывающихся в (t, t_next]
    Выход: прогнозы (ticker, begin, p_up, target, step_time), compute_metrics по evaluable_mask
    """
    check_horizon(horizon)
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if pd.isna(start_ts) or pd.isna(end_ts) or start_ts >= end_ts:
        raise ValueError("Ожидается корректный полуинтервал [start, end) с start < end")

    target_col = target_column(horizon)
    status_col = f"target_status_{horizon}"
    date_col = f"target_date_{horizon}"
    required = {"ticker", "begin", target_col, status_col, date_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"В датафрейме отсутствуют колонки: {sorted(missing)}")

    work_df = prepare(df)
    candle_close = work_df["begin"] + CANDLE

    sched = scheduler if scheduler is not None else Scheduler()
    steps = list(sched.steps(start_ts, end_ts))
    if not steps:
        empty = pd.DataFrame(columns=PREDICTION_COLUMNS)
        return empty, compute_metrics(np.empty(0), np.empty(0))

    model = None
    known_prev: pd.Series | None = None
    pred_chunks: list[pd.DataFrame] = []
    eval_chunks: list[np.ndarray] = []

    for step, next_step in zip(steps, steps[1:] + [None]):
        t = step.time
        t_next = next_step.time if next_step is not None else end_ts
        known_now = trainable_mask(work_df, t, horizon)

        if step.action == "pretrain":
            train_mask = known_now
            if step.train_start is not None:
                train_mask = train_mask & (work_df["begin"] >= step.train_start)
            train_df = work_df.loc[train_mask]
            if train_df.empty:
                raise ValueError(
                    f"Нет обучающих строк для pretrain в момент {t} (train_start={step.train_start})"
                )
            model = model_cls(pretrain_fn(train_df, horizon, params))
        elif step.action == "update":
            if model is None:
                raise RuntimeError("Шаг update вызван до первого pretrain")
            new_mask = known_now if known_prev is None else (known_now & ~known_prev)
            model.update(work_df.loc[new_mask])
        else:
            raise ValueError(f"Неизвестный тип шага: {step.action!r}")

        known_prev = known_now

        to_predict = (candle_close > t) & (candle_close <= t_next)
        if to_predict.any():
            pred_df = work_df.loc[to_predict]
            p_up = np.asarray(model.predict_proba(pred_df), dtype=float)
            if p_up.ndim != 1 or p_up.shape[0] != len(pred_df):
                raise ValueError(
                    f"predict_proba вернул форму {p_up.shape}, ожидалось ({len(pred_df)},)"
                )
            if not np.all(np.isfinite(p_up)) or np.any((p_up < 0.0) | (p_up > 1.0)):
                raise ValueError("predict_proba должен возвращать конечные вероятности в [0, 1]")

            chunk = pd.DataFrame(
                {
                    "ticker": pred_df["ticker"].to_numpy(),
                    "begin": pred_df["begin"].to_numpy(),
                    "p_up": p_up,
                    "target": pred_df[target_col].to_numpy(),
                    "step_time": t,
                }
            )
            pred_chunks.append(chunk)
            eval_chunks.append(evaluable_mask(pred_df, horizon).to_numpy(dtype=bool))

    if not pred_chunks:
        empty = pd.DataFrame(columns=PREDICTION_COLUMNS)
        return empty, compute_metrics(np.empty(0), np.empty(0))

    preds = pd.concat(pred_chunks, ignore_index=True)
    eval_mask = np.concatenate(eval_chunks)
    valid_mask = eval_mask & preds["target"].notna().to_numpy()

    metrics = compute_metrics(
        preds.loc[valid_mask, "target"].to_numpy(dtype=float),
        preds.loc[valid_mask, "p_up"].to_numpy(dtype=float),
    )

    preds = preds.sort_values(["begin", "ticker"], kind="stable").reset_index(drop=True)
    return preds, metrics
