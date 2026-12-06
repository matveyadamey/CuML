"""Pure native-state inference tests; actual learned fits are remote-only."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def models():
    assert importlib.util.find_spec('src.study_models') is not None, 'model adapters not implemented'
    from src import study_models
    return study_models


def test_linear_native_state_reload_reorders_columns_and_rejects_tamper(tmp_path):
    m = models()
    model = m.FittedModel('logistic', ['b', 'a'], '1d', {},
                          {'coef': [2., -1.], 'intercept': .5})
    frame = pd.DataFrame({'a': [1., 2.], 'b': [0., 1.]})
    expected = [1 / (1 + np.exp(.5)), 1 / (1 + np.exp(-.5))]
    np.testing.assert_allclose(model.predict_proba(frame), expected)
    model.save(tmp_path / 'model')
    np.testing.assert_array_equal(m.load_model(tmp_path / 'model').predict_proba(frame), model.predict_proba(frame))
    path = tmp_path / 'model' / 'model.json'
    value = json.loads(path.read_text())
    value['state']['coef'][0] = 100.
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='hash'):
        m.load_model(tmp_path / 'model')


def test_stat_horizon_uses_train_calendar_not_future_prices():
    m = models()
    calendar = {'weekdays': [0, 1, 2, 3, 4], 'season': 5}
    assert m.forecast_steps(pd.Timestamp('2024-01-03T11:00'), '1d', calendar) == 1
    assert m.forecast_steps(pd.Timestamp('2024-01-03T11:00'), '1w', calendar) == 7
    assert m.forecast_steps(pd.Timestamp('2024-01-05T11:00'), '1w', calendar) == 5


def test_adapter_guard_rejects_before_any_fit_or_directory(tmp_path):
    m = models()
    with pytest.raises(RuntimeError, match='remote'):
        m.fit_model('logistic', pd.DataFrame(), ['a'], '1d', {}, tmp_path / 'model')
    assert not (tmp_path / 'model').exists()


def test_recency_weights_combine_duplicate_target_weights():
    m = models()
    frame = pd.DataFrame({'ticker': ['A', 'A', 'B'], 'begin': pd.to_datetime(['2022-01-01', '2022-01-01T01:00', '2022-01-09'], format='mixed')})
    got = m.training_weights(frame, '1d', {'recency_multiplier': 3., 'cutoff': '2022-01-10'})
    # Base duplicate weights .75,.75,1.5 then lastweek multiplier1,1,3; normalize mean1.
    np.testing.assert_allclose(got, [.375, .375, 2.25])


def test_smooth_pairs_never_connect_ticker_or_time_reversal():
    m = models()
    f = pd.DataFrame({'ticker': ['B', 'A', 'A', 'B'], 'begin': pd.to_datetime(['2022-01-02', '2022-01-02', '2022-01-01', '2022-01-01'])})
    assert m.smooth_pairs(f).tolist() == [[2, 1], [3, 0]]


def test_coldstart_planner_uses_strict_prefix_not_later_prices():
    m = models()
    assert hasattr(m, 'coldstart_plan'), 'causal statistical cold initialization planner missing'
    times = pd.date_range('2020-01-01', periods=70, freq='D')
    frame = pd.DataFrame({'ticker': 'NEW', 'begin': times, 'observation_time': times + pd.Timedelta(hours=1),
                          '_s3_raw_close': np.arange(70.) + 100})
    required = frame.iloc[[65]]
    plan = m.coldstart_plan({'tickers': {}}, frame, required, min_days=64, min_bars=64)
    assert plan[0]['ticker'] == 'NEW'
    assert plan[0]['rows'] == 65
    assert plan[0]['history_index'] == list(range(65))
    changed = frame.copy()
    changed.loc[65:, '_s3_raw_close'] = 1e9
    assert m.coldstart_plan({'tickers': {}}, changed, required, min_days=64, min_bars=64) == plan


def test_stat_stream_with_fixed_params_is_prefix_invariant():
    m = models()
    # Explicit AR(1) parameters, no optimizer or learned estimator fit.
    history = [{'day': str(t.date()), '_s3_raw_close': float(100 + i)}
               for i, t in enumerate(pd.date_range('2020-01-01', periods=70))]
    state = {'tickers': {'A': {'params': [.8, .01], 'settings': {'exog': [], 'order': [1, 0, 0], 'seasonal_order': [0, 0, 0, 0]},
                                'history': history, 'calendar': {'weekdays': [0, 1, 2, 3, 4], 'season': 5},
                                'last_observation_time': '2020-03-10T01:00'}}}
    times = pd.to_datetime(['2020-03-11T10:00', '2020-03-11T11:00', '2020-03-12T10:00'])
    frame = pd.DataFrame({'ticker': 'A', 'begin': times, 'observation_time': times + pd.Timedelta(hours=1),
                          '_s3_raw_close': [171., 172., 173.]})
    p = m.stat_signal(state, 'arima', '1d', frame)
    changed = frame.copy()
    changed.loc[2, '_s3_raw_close'] = 1e6
    np.testing.assert_array_equal(p[:2], m.stat_signal(state, 'arima', '1d', changed)[:2])
