import numpy as np
import pytest

from src.metrics import compute_metrics


def test_empty_outcomes_are_undefined_not_zero():
    assert all(value is None for value in compute_metrics([], []).values())


def test_one_class_auc_is_undefined_but_probability_loss_is_measured():
    result = compute_metrics([1, 1], [0.75, 0.25])
    assert result['roc_auc'] is None
    assert result['brier'] == pytest.approx(0.3125)
    assert result['accuracy'] == 0.5


@pytest.mark.parametrize('y,p', [([0, 1], [0.5]), ([2], [0.4]), ([0], [np.nan]), ([1], [1.1])])
def test_invalid_probabilities_or_labels_are_rejected(y, p):
    with pytest.raises(ValueError):
        compute_metrics(y, p)
