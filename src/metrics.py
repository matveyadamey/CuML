import numpy as np


def compute_metrics(y_true: np.ndarray, p_up: np.ndarray) -> dict[str, float]:
    """
    Вход: y_true, p_up
    Выход: {roc_auc, accuracy, brier, log_loss, ece} — те же ключи идут в log_run
    """
    raise NotImplementedError("Миша: общий модуль метрик")
