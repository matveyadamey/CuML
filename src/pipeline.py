"""Сборка всех частей в один пайплайн и обучение бейзлайна. Ответственный — Степа.

Части лежат в отдельных файлах:
    data.py        — общие функции: загрузка, признаки, таргет, правила «что известно в момент now»
    pretrain.py    — Руслан: полное обучение + сохранение модели в файл
    online.py      — Матвей: OnlineModel — дообучение и прогноз
    scheduler.py   — Миша: когда переобучать, когда дообучать
    metrics.py     — Миша: общие метрики
    validation.py  — Миша: прогон пайплайна по истории
    tracking.py    — логирование результатов (log_run)
"""
from __future__ import annotations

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
    """Полный прогон: загрузить данные → validate() на [start, end) → log_run(). Возвращает метрики.

    Бейзлайн обучаем дважды — без признаков из EDA и с ними — и логируем оба запуска
    (features="base" / "base+eda"), чтобы прирост был виден в сводной таблице.
    """
    raise NotImplementedError("Степа: склейка частей и обучение бейзлайна")
