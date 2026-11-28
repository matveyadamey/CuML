"""Онлайн-обучение: дообучение модели на новых данных между переобучениями. Ответственный — Матвей."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class OnlineModel:
    """Модель, которая дообучается на новых данных между переобучениями.

    Создаётся из файла, который вернул pretrain.pretrain(). Признаки берутся из метаданных
    модели, а не пересчитываются заново, чтобы порядок колонок всегда совпадал с обучением.
    """

    def __init__(self, model_path: str | Path):
        raise NotImplementedError("Матвей: загрузить модель (.txt) и метаданные (.json)")

    def update(self, new_df: pd.DataFrame) -> None:
        """Дообучение на новых строках (уже отфильтрованных через data.trainable_mask).

        Для LightGBM: lgb.train(params, lgb.Dataset(X, y), num_boost_round=k, init_model=booster).
        Пустой new_df — ничего не делать.
        """
        raise NotImplementedError("Матвей: добавить деревья на новых данных")

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Вероятность роста p_up для каждой строки df, shape (len(df),)."""
        raise NotImplementedError("Матвей: прогноз вероятности роста")

    def save(self, model_path: str | Path) -> Path:
        """Сохранить текущее состояние в том же формате, что и pretrain()."""
        raise NotImplementedError("Матвей: сохранение модели + метаданных")
