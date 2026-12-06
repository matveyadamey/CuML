"""Pure transforms only: these tests never fit a learned estimator."""
import importlib.util
import numpy as np
import pandas as pd
import pytest


def module():
    assert importlib.util.find_spec('src.study_features') is not None, 'causal feature seam is not implemented'
    from src import study_features
    return study_features


def candles():
    times = pd.date_range('2022-01-01', periods=40, freq='h')
    return pd.DataFrame({'ticker': 'A', 'begin': times, 'observation_time': times + pd.Timedelta(hours=1),
                         'close': np.arange(40.) + 100, 'signal': np.r_[np.arange(20.), np.repeat(10000., 20)],
                         'target_dir_1d': np.arange(40) % 2, 'target_status_1d': 'OK',
                         'target_known_at_1d': times + pd.Timedelta(days=1)})


def test_future_prefix_perturbation_preserves_earlier_features():
    m = module()
    f = candles()
    got = m.generate(f, {'windows': [5, 7], 'lags': [1, 2, 3]})
    changed = f.copy()
    changed.loc[20:, ['close', 'signal']] = 1e9
    perturbed = m.generate(changed, {'windows': [5, 7], 'lags': [1, 2, 3]})
    pd.testing.assert_frame_equal(got.iloc[:20], perturbed.iloc[:20])
    assert got.loc[5, 's3_close_lag1'] == 104.
    assert got.loc[5, 's3_close_return1'] == pytest.approx(105 / 104 - 1)


def test_imputer_cleaner_selector_fit_only_mature_train(tmp_path):
    m = module()
    f = candles()
    spec = {'columns': ['signal'], 'engineer': False, 'cutoff': '2022-01-02T10:00:00', 'selection': 'all'}
    state = m.fit_transformer(f, spec, '1d')
    # Only observations0..10 have labels known by cutoff: median signal=5, no future10000.
    assert state.medians['signal'] == 5.
    probe = f.iloc[[1, 21]].copy()
    probe['signal'] = [np.nan, 9.]
    transformed = state.transform(probe)
    assert transformed.signal.iloc[0] == pytest.approx(0.)
    state.save(tmp_path / 'state.json')
    loaded = m.load_features(tmp_path / 'state.json')
    pd.testing.assert_frame_equal(transformed, loaded.transform(probe))
    assert loaded.features == state.features


def test_continue_transform_stays_initial():
    m = module()
    f = candles()
    spec = {'columns': ['signal'], 'engineer': False, 'cutoff': '2022-01-02T10:00:00'}
    state = m.fit_transformer(f, spec, '1d')
    first = state.transform(f.iloc[:15])
    state.transform(f)
    pd.testing.assert_frame_equal(first, state.transform(f.iloc[:15]))
    assert state.medians['signal'] == 5.


def test_mi_null_permutation_keeps_ticker_day_blocks():
    m = module()
    f = pd.DataFrame({'ticker': ['A'] * 6 + ['B'] * 6,
                      'begin': list(pd.to_datetime(['2022-01-01', '2022-01-01T01:00', '2022-01-02',
                                                   '2022-01-02T01:00', '2022-01-03', '2022-01-03T01:00'], format='mixed')) * 2,
                      'target_dir_1d': [0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0]})
    labels = m.permute_day_blocks(f, '1d', seed=42)
    assert labels[:6].sum() == 2
    assert labels[6:].sum() == 4
    assert all(labels[i] == labels[i + 1] for i in [0, 2, 4, 6, 8, 10])


def test_feature_selection_rejects_label_and_service_predictors():
    m = module()
    with pytest.raises(ValueError, match='predictor'):
        m.fit_transformer(candles(), {'columns': ['target_dir_1d'], 'engineer': False,
                                      'cutoff': '2022-02-01'}, '1d')


def test_mrmr_avoids_duplicate_feature_with_genuine_binned_mi():
    m = module()
    assert hasattr(m, 'binned_mrmr'), 'bounded genuine MI redundancy missing'
    codes = np.array([[0, 0, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1]] * 10, dtype=np.int16)
    chosen, relevance = m.binned_mrmr(codes, np.array([0, 0, 1, 1] * 10), 2)
    assert chosen == [0, 2]
    np.testing.assert_allclose(relevance, [np.log(2), np.log(2), 0.])
