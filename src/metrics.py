import numpy as np
from sklearn.metrics import roc_auc_score


def compute_metrics(y_true: np.ndarray, p_up: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """
    Вход: y_true, p_up, n_bins - число бинов для ece
    Выход: {roc_auc, accuracy, brier, log_loss, ece} - те же ключи идут в log_run
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_up, dtype=float)
    p_c = np.clip(p, 1e-15, 1 - 1e-15)

    bins = np.minimum(np.digitize(p, np.linspace(0, 1, n_bins + 1)) - 1, n_bins - 1)
    ece = sum(np.mean(bins == b) * abs(y[bins == b].mean() - p[bins == b].mean()) for b in np.unique(bins))

    return {
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "accuracy": float(np.mean((p >= 0.5) == y)),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p_c) + (1 - y) * np.log(1 - p_c))),
        "ece": float(ece),
    }
