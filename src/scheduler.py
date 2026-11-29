from dataclasses import dataclass, field
from typing import Iterator, Literal

import pandas as pd


@dataclass(frozen=True)
class Step:
    """
    time — момент шага, action — pretrain | update, train_start — начало окна для pretrain
    """
    time: pd.Timestamp
    action: Literal["pretrain", "update"]
    train_start: pd.Timestamp | None = None


@dataclass
class Scheduler:
    """
    Вход: retrain_every, pretrain_window, update_every
    Выход: шаги переобучения и дообучения по времени истории
    """
    retrain_every: pd.DateOffset = field(default_factory=lambda: pd.DateOffset(months=2))
    pretrain_window: pd.DateOffset = field(default_factory=lambda: pd.DateOffset(months=2))
    update_every: pd.Timedelta = field(default_factory=lambda: pd.Timedelta(days=1))

    def steps(self, start: pd.Timestamp, end: pd.Timestamp) -> Iterator[Step]:
        """
        Вход: [start, end)
        Выход: шаги по возрастанию времени, первый — pretrain
        """
        raise NotImplementedError("Миша: генерация шагов переобучения и дообучения")
