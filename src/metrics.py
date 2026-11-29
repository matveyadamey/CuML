import numpy as np
from sklearn.metrics import roc_auc_score


def compute_metrics(y_true: np.ndarray, p_up: np.ndarray, n_bins: int = 10) -> dict[str, float | None]:
    """
    Вход: y_true, p_up, n_bins - число бинов для ece
    Выход: {roc_auc, accuracy, brier, log_loss, ece} - те же ключи идут в log_run
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_up, dtype=float)
    if y.ndim != 1 or p.shape != y.shape:
        raise ValueError("Labels and probabilities must be matching one-dimensional arrays")
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    if len(y) == 0:
        return dict.fromkeys(("roc_auc", "accuracy", "brier", "log_loss", "ece"))
    p_c = np.clip(p, 1e-15, 1 - 1e-15)

    bins = np.minimum(np.digitize(p, np.linspace(0, 1, n_bins + 1)) - 1, n_bins - 1)
    ece = sum(np.mean(bins == b) * abs(y[bins == b].mean() - p[bins == b].mean()) for b in np.unique(bins))

    return {
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "accuracy": float(np.mean((p >= 0.5) == y)),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p_c) + (1 - y) * np.log(1 - p_c))),
        "ece": float(ece),
    }
