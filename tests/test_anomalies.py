import numpy as np
import pandas as pd
import pytest

from src.anomalies import AnomalyCleaner, AnomalyDetectors, CLEAN_FEATURES, anomaly_features, anomaly_type

pytestmark = pytest.mark.training


def samples():
    rng = np.random.default_rng(42)
    n = 500
    frame = pd.DataFrame({'ticker': ['SBER'] * n, 'begin': pd.date_range('2022-01-01', periods=n, freq='h'),
                          'close': 100., 'high': 101., 'low': 99., 'volume': 100.})
    for col in CLEAN_FEATURES:
        frame[col] = rng.normal(0, .01, n)
    frame['tod_volume_ratio'] = rng.lognormal(0, .3, n)
    frame.loc[::40, 'return_1h'] = .9
    return frame


def test_scoring_extreme_outcomes_does_not_refit_train_statistics():
    train = samples()
    detectors = AnomalyDetectors(n_jobs=1).fit(train)
    before = detectors.flags(train)
    extreme = train.iloc[-2:].copy()
    extreme['return_1h'] = [0., 10.]
    extreme['tod_volume_ratio'] = 1e9
    flagged = detectors.flags(extreme)
    assert flagged.statistical.iloc[-1]
    assert flagged.isolation_forest.iloc[-1]
    pd.testing.assert_frame_equal(before, detectors.flags(train))
    assert detectors.contamination == pytest.approx(float(before.statistical.mean()))


def test_winsorizer_preserves_prices_targets_rows_and_saved_transform():
    train = samples()
    cleaner = AnomalyCleaner(CLEAN_FEATURES).fit(train)
    evaluation = train.iloc[:3].assign(return_1h=100., target_dir_1d=[0., 1., 0.])
    transformed = cleaner.transform(evaluation)
    assert len(transformed) == len(evaluation)
    assert transformed.return_1h.max() == pytest.approx(train.return_1h.quantile(.995))
    pd.testing.assert_frame_equal(transformed[['close','target_dir_1d']], evaluation[['close','target_dir_1d']])
    restored = AnomalyCleaner.from_dict(cleaner.to_dict())
    np.testing.assert_allclose(restored.transform(evaluation)[CLEAN_FEATURES], transformed[CLEAN_FEATURES], atol=1e-9)


def test_latest_anomaly_type_separates_market_shock_and_illiquid_gap():
    frame = pd.DataFrame({'ticker': ['A', 'B', 'C', 'D', 'E'],
                          'begin': pd.to_datetime(['2023-01-03'] * 4 + ['2023-01-04']),
                          'gap_hours': [1., 1., 1., 48., 48.]})
    flags = pd.Series([True, True, True, False, True])
    assert anomaly_type(frame, flags).tolist() == ['market_shock', 'market_shock', 'market_shock', 'normal', 'illiquid_gap']


def test_latest_anomaly_features_use_opening_gap_not_overnight_hour_return():
    frame = pd.DataFrame({'ticker': ['A'] * 3,
                          'begin': pd.to_datetime(['2023-01-03 10:00', '2023-01-03 12:00', '2023-01-04 10:00']),
                          'return_1h': [.1, .2, .3], 'opening_gap': [.01, 0., .04],
                          'tod_volume_ratio': [1., np.e, 0.]})
    actual = anomaly_features(frame)
    assert actual.ret_n.isna().tolist() == [True, False, True]
    assert actual.ret_n.iloc[1] == pytest.approx(.2 / np.sqrt(2))
    assert actual.gap_first.iloc[2] == .04
    assert actual.log_vol.iloc[1] == pytest.approx(1.)
    assert pd.isna(actual.log_vol.iloc[2])
