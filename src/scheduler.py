from dataclasses import dataclass, field
from typing import Iterator, Literal

import pandas as pd

Offset = pd.DateOffset | pd.Timedelta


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
    Вход: retrain_every, pretrain_window, update_every; None — без переобучений / окно без ограничения / без дообучений
    Выход: шаги переобучения и дообучения по времени истории
    """

    retrain_every: Offset | None = field(default_factory=lambda: pd.DateOffset(months=2))
    pretrain_window: Offset | None = field(default_factory=lambda: pd.DateOffset(months=2))
    update_every: Offset | None = field(default_factory=lambda: pd.Timedelta(days=1))

    def steps(self, start: pd.Timestamp, end: pd.Timestamp) -> Iterator[Step]:
        """
        Вход: [start, end)
        Выход: шаги по возрастанию времени, первый — pretrain
        """
        t, end = pd.Timestamp(start), pd.Timestamp(end)
        if pd.isna(t) or pd.isna(end) or t >= end:
            raise ValueError("Expected a nonempty [start, end) interval")
        for name in ("retrain_every", "pretrain_window", "update_every"):
            offset = getattr(self, name)
            if offset is not None and t + offset <= t:
                raise ValueError(f"{name} must advance time")

        while t < end:
            yield Step(t, "pretrain", None if self.pretrain_window is None else t - self.pretrain_window)
            t_next = end if self.retrain_every is None else min(t + self.retrain_every, end)

            u = t_next if self.update_every is None else t + self.update_every
            while u < t_next:
                yield Step(u, "update")
                u += self.update_every

            t = t_next
