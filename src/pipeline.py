import pandas as pd

from .data import Horizon, load_dataset  # noqa: F401
from .scheduler import Scheduler  # noqa: F401
from .tracking import log_run  # noqa: F401
from .validation import validate  # noqa: F401


def run(
    horizon: Horizon,
    start: pd.Timestamp,
    end: pd.Timestamp,
    params: dict | None = None,
    data_version: str | None = None,
    notes: str = "",
) -> dict[str, float]:
    """
    Вход: horizon, [start, end), params, data_version, notes
    Выход: метрики validate(); запуски features="base" и "base+eda" логируются через log_run
    """
    raise NotImplementedError("Степа: склейка частей и обучение бейзлайна")
