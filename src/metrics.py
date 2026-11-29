from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_metrics(
    y_true: np.ndarray,
    p_up: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    """
    Вход: y_true, p_up
    Выход: {roc_auc, accuracy, brier, log_loss, ece} — те же ключи идут в log_run
    """
    if n_bins < 1:
        raise ValueError("n_bins должен быть >= 1")

    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_up, dtype=float)

    if y.ndim != 1 or p.ndim != 1 or y.shape != p.shape:
        raise ValueError("y_true и p_up должны быть одномерными массивами одинаковой длины")

    if y.size == 0:
        nan = float("nan")
        return {
            "roc_auc": nan,
            "accuracy": nan,
            "brier": nan,
            "log_loss": nan,
            "ece": nan,
        }

    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(p))):
        raise ValueError("y_true и p_up не должны содержать NaN или inf")
    if np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("p_up должен лежать в [0, 1]")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("y_true должен содержать только 0 и 1")

    y_int = y.astype(int)
    roc_auc = float(roc_auc_score(y_int, p)) if np.unique(y_int).size >= 2 else float("nan")
    accuracy = float(np.mean((p >= 0.5).astype(int) == y_int))
    brier = float(np.mean((p - y) ** 2))

    p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
    log_loss = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y.size)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))

    return {
        "roc_auc": roc_auc,
        "accuracy": accuracy,
        "brier": brier,
        "log_loss": log_loss,
        "ece": float(ece),
    }
