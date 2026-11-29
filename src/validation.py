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
    """
    Вход: df — полный датасет с историей до start, [start, end), horizon, scheduler, pretrain_fn, model_cls, params
    Шаг pretrain: model = model_cls(pretrain_fn(df[trainable_mask(t) & begin >= train_start], horizon, params))
    Шаг update: model.update(df[trainable_mask(t) & ~trainable_mask(t_prev)])
    После шага: predict_proba для свечей, закрывающихся в (t, t_next]
    Выход: прогнозы (ticker, begin, p_up, target, step_time), compute_metrics по evaluable_mask
    """
    raise NotImplementedError("Миша: прогон пайплайна по истории")
