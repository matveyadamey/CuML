"""Шедулер: когда переобучать модель с нуля и когда дообучать. Ответственный — Миша."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Literal

import pandas as pd


@dataclass(frozen=True)
class Step:
    """Один шаг пайплайна.

    time         — момент, в который выполняется шаг (данные после него модели не видны);
    action       — "pretrain": обучить с нуля; "update": дообучить на новых данных;
    train_start  — для "pretrain": начало окна обучения (окно = [train_start, time]).
    """
    time: pd.Timestamp
    action: Literal["pretrain", "update"]
    train_start: pd.Timestamp | None = None


@dataclass
class Scheduler:
    """Решает, когда переобучать модель с нуля и когда дообучать.

    По схеме: переобучение раз в два месяца на данных за последние два месяца,
    между ними — дообучение раз в update_every. Время — историческое (идём по датам
    периода), а не реальные часы: при валидации шедулер «проматывает» историю.
    """
    retrain_every: pd.DateOffset = field(default_factory=lambda: pd.DateOffset(months=2))
    pretrain_window: pd.DateOffset = field(default_factory=lambda: pd.DateOffset(months=2))
    update_every: pd.Timedelta = field(default_factory=lambda: pd.Timedelta(days=1))

    def steps(self, start: pd.Timestamp, end: pd.Timestamp) -> Iterator[Step]:
        """Шаги на [start, end) по возрастанию времени; первый шаг — всегда "pretrain"."""
        raise NotImplementedError("Миша: генерация шагов переобучения и дообучения")
