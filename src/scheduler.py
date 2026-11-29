from __future__ import annotations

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

    retrain_every: pd.DateOffset | pd.Timedelta | None = field(
        default_factory=lambda: pd.DateOffset(months=2)
    )
    pretrain_window: pd.DateOffset | pd.Timedelta | None = field(
        default_factory=lambda: pd.DateOffset(months=2)
    )
    update_every: pd.Timedelta | pd.DateOffset | None = field(
        default_factory=lambda: pd.Timedelta(days=1)
    )

    def __post_init__(self) -> None:
        if self.update_every is not None:
            probe = pd.Timestamp("2020-01-01")
            if probe + self.update_every <= probe:
                raise ValueError("update_every должен быть положительным интервалом")
        if self.retrain_every is not None:
            probe = pd.Timestamp("2020-01-01")
            if probe + self.retrain_every <= probe:
                raise ValueError("retrain_every должен быть положительным интервалом")
        if self.pretrain_window is not None:
            probe = pd.Timestamp("2020-01-01")
            if probe - self.pretrain_window >= probe:
                raise ValueError("pretrain_window должен быть положительным интервалом")

    def _train_start(self, now: pd.Timestamp) -> pd.Timestamp | None:
        if self.pretrain_window is None:
            return None
        return now - self.pretrain_window

    def steps(self, start: pd.Timestamp, end: pd.Timestamp) -> Iterator[Step]:
        """
        Вход: [start, end)
        Выход: шаги по возрастанию времени, первый — pretrain
        """
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        if pd.isna(start_ts) or pd.isna(end_ts):
            raise ValueError("start и end должны быть валидными timestamp")
        if start_ts >= end_ts:
            return

        yield Step(
            time=start_ts,
            action="pretrain",
            train_start=self._train_start(start_ts),
        )

        last_retrain = start_ts
        next_retrain = (
            last_retrain + self.retrain_every
            if self.retrain_every is not None
            else None
        )
        next_update = (
            last_retrain + self.update_every
            if self.update_every is not None
            else None
        )

        while True:
            take_retrain = next_retrain is not None and (
                next_update is None or next_retrain <= next_update
            )
            if take_retrain:
                if next_retrain >= end_ts:
                    break
                yield Step(
                    time=next_retrain,
                    action="pretrain",
                    train_start=self._train_start(next_retrain),
                )
                last_retrain = next_retrain
                next_retrain = last_retrain + self.retrain_every
                next_update = (
                    last_retrain + self.update_every
                    if self.update_every is not None
                    else None
                )
            elif next_update is not None:
                if next_update >= end_ts:
                    break
                yield Step(time=next_update, action="update", train_start=None)
                next_update = next_update + self.update_every
            else:
                break
