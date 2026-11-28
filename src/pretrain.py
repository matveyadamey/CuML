"""Претрейн: полное обучение модели с нуля и сохранение в файл. Ответственный — Руслан."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import Horizon, MODELS_DIR, feature_columns, target_column  # noqa: F401


def pretrain(
    train_df: pd.DataFrame,
    horizon: Horizon,
    params: dict | None = None,
    model_dir: str | Path | None = None,
) -> Path:
    """Полное обучение модели с нуля. Возвращает путь к файлу модели.

    Вход: train_df уже отфильтрован вызывающим кодом через data.trainable_mask — здесь не фильтруем.
    Признаки: feature_columns(train_df), таргет: target_column(horizon).

    Выход — два файла в model_dir (по умолчанию MODELS_DIR):
        <name>.txt   — модель LightGBM: booster.save_model(path)
        <name>.json  — метаданные: horizon, features (список в порядке обучения), params,
                       train_start / train_end (min/max begin), n_rows
    OnlineModel читает оба файла, поэтому формат менять только по договорённости.
    """
    raise NotImplementedError("Руслан: обучение LightGBM и сохранение модели + метаданных")
