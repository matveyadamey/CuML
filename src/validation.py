"""Валидация: прогон пайплайна по истории без заглядывания в будущее. Ответственный — Миша."""
from __future__ import annotations

import pandas as pd

from .data import CANDLE, Horizon, evaluable_mask, trainable_mask  # noqa: F401
from .metrics import compute_metrics  # noqa: F401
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
    """Прогон пайплайна по истории на [start, end). Возвращает (прогнозы, метрики).

    df — полный датасет (нужна история до start для первого претрейна).

    Схема цикла (без заглядывания в будущее):
        model = None
        steps = list(scheduler.steps(start, end))
        for step, next_step in zip(steps, steps[1:] + [None]):
            t = step.time
            t_next = next_step.time if next_step else end
            if step.action == "pretrain":
                window = trainable_mask(df, t, horizon) & (df["begin"] >= step.train_start)
                model = model_cls(pretrain_fn(df[window], horizon, params))
            else:
                new = trainable_mask(df, t, horizon) & ~trainable_mask(df, t_prev, horizon)
                model.update(df[new])
            # прогноз для свечей, которые закроются до следующего шага
            to_predict = (df["begin"] + CANDLE > t) & (df["begin"] + CANDLE <= t_next)
            предсказать model.predict_proba(df[to_predict])
            t_prev = t
        metrics = compute_metrics(y, p) по строкам evaluable_mask

    Прогнозы: DataFrame с колонками ticker, begin, p_up, target (и step_time — каким шагом сделан прогноз).
    """
    raise NotImplementedError("Миша: прогон пайплайна по истории")
