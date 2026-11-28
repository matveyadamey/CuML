"""Общие метрики для вероятности роста. Ответственный — Миша."""
from __future__ import annotations

import numpy as np


def compute_metrics(y_true: np.ndarray, p_up: np.ndarray) -> dict[str, float]:
    """Метрики для вероятности роста.

    Имена ключей — как в experiments/README.md: roc_auc, accuracy, brier, log_loss, ece
    (+ при желании accuracy_conf для прогнозов, где |p_up − 0.5| велико).
    Эти же ключи передаём в tracking.log_run(metrics=...).
    """
    raise NotImplementedError("Миша: общий модуль метрик")
