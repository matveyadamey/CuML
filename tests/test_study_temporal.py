"""Pure chronology/state tests; optimizer fits are never invoked here."""
import importlib.util
import numpy as np
import pandas as pd
import pytest


def temporal():
    assert importlib.util.find_spec('src.study_temporal') is not None, 'temporal and calibration protocol missing'
    from src import study_temporal
    return study_temporal


def test_calibration_and_meta_have_earlier_mature_records_only():
    m = temporal()
    f = pd.DataFrame({'observation_time': pd.to_datetime(['2020-01-01', '2020-01-02', '2021-01-01']),
                      'target_known_at': pd.to_datetime(['2020-01-03', '2021-01-02', '2021-01-03']),
                      'base_fit_cutoff': pd.to_datetime(['2019-01-01', '2020-01-03', '2020-01-01']),
                      'target': [0, 1, 0], 'p_up': [.2, .8, .3]})
    with pytest.raises(ValueError, match='out.of.training'):
        m.mature_oof(f, '2021-01-01')
    valid = f.iloc[[0, 2]]
    got = m.mature_oof(valid, '2021-01-01')
    assert got.index.tolist() == [0]


def test_saved_platt_and_isotonic_states_predict_without_refit(tmp_path):
    m = temporal()
    state = m.ProbabilityMap('platt', {'coef': [2.], 'intercept': -1.}, {'cutoff': '2023-01-01'})
    values = state.predict([.2, .8])
    assert values[0] < .5 < values[1]
    path = tmp_path / 'calibrator.json'
    state.save(path)
    np.testing.assert_array_equal(values, m.load_map(path).predict([.2, .8]))
    iso = m.ProbabilityMap('isotonic', {'x': [.2, .8], 'y': [.1, .9]}, {})
    np.testing.assert_allclose(iso.predict([0., .5, 1.]), [.1, .5, .9])


def test_failed_append_never_relabelled_refit():
    m = temporal()
    with pytest.raises(ValueError, match='append'):
        m.validate_temporal({'family': 'logistic', 'temporal': {'mode': 'append'}})


def test_reset_discards_corrections_not_early_booster_trees():
    m = temporal()
    state = m.CorrectionState(base='original', max_members=2)
    state.add({'coef': [2.], 'intercept': 0.})
    state.add({'coef': [1.], 'intercept': 0.})
    assert hasattr(state, 'predict'), 'negative gradient must consume current corrected probabilities'
    assert state.predict(np.array([.5]), np.array([[1.]]), rate=1.)[0] == pytest.approx(1 / (1 + np.exp(-3.)))
    with pytest.raises(RuntimeError, match='refit'):
        state.add({'coef': [100.], 'intercept': 0.})
    assert len(state.corrections) == 2
    state.reset()
    assert state.base == 'original'
    np.testing.assert_array_equal(state.predict(np.array([.5]), np.array([[1.]]), rate=1.), [.5])
