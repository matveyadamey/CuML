"""Synthetic-only acceptance: no production Parquet is opened by these tests."""
import numpy as np
import pandas as pd
import pytest

from src.stage4.data_features import (Preprocessor, add_price_ratios, adjacent_pairs,
                                      load_inputs, mature_rows)


def test_calendar_ratio_excludes_exact_left_boundary_and_other_tickers():
    frame = pd.DataFrame({'ticker': ['A', 'A', 'A', 'B'],
        'observation_time': pd.to_datetime(['2024-01-01', '2024-01-08', '2024-01-09', '2024-01-09']),
        'close': [10., 20., 40., 1000.]})
    out = add_price_ratios(frame, min_observations=1, require_full_window=False)
    assert out.price_ratio_1w.tolist() == pytest.approx([1., 1., 4/3, 1.])
    earlier = add_price_ratios(frame.iloc[:2], min_observations=1, require_full_window=False)
    np.testing.assert_array_equal(out.price_ratio_1w.iloc[:2], earlier.price_ratio_1w)


def test_full_eight_month_window_remains_missing_without_prehistory():
    frame = pd.DataFrame({'ticker': ['A'] * 3,
        'observation_time': pd.to_datetime(['2023-01-01', '2023-08-31', '2023-09-01']), 'close': [10., 20., 30.]})
    out = add_price_ratios(frame, min_observations=1)
    assert np.isnan(out.price_ratio_8m.iloc[1])
    assert out.price_ratio_8m.iloc[2] == pytest.approx(1.2)


def teacher_frame():
    return pd.DataFrame({'ticker': ['A', 'A', 'B', 'B'],
        'begin': pd.to_datetime(['2023-01-01', '2023-02-01', '2023-03-01', '2024-01-01']),
        'observation_time': pd.to_datetime(['2023-01-01 01:00', '2023-02-01 01:00', '2023-03-01 01:00', '2024-01-01 01:00']),
        'target_known_at_1d': pd.to_datetime(['2023-01-03', '2023-02-03', '2023-03-03', '2024-01-03']),
        'target_dir_1d': [0., 1., 0., 1.], 'target_status_1d': ['OK'] * 4,
        'x': [1., 3., np.nan, 9999.], 'category': ['a', 'b', 'a', 'new'],
        'pm_cbr_present': [0, 0, 0, 1], 'pm_cbr_p': [np.nan, np.nan, np.nan, .8]})


def test_transform_never_learns_future_statistics_or_fabricates_absent_quote(tmp_path):
    frame = teacher_frame()
    transform = Preprocessor.fit(frame, ['x', 'category', 'pm_cbr_present', 'pm_cbr_p'],
                                 cutoff='2024-01-01', horizon='1d')
    x = transform.transform(frame)
    assert transform.metadata['rows'] == 3
    assert transform.metadata['max_known_at'] == '2023-03-03T00:00:00'
    p = transform.feature_names.index('pm_cbr_p')
    np.testing.assert_array_equal(x[:3, p], [0., 0., 0.])
    assert x[3, p] == pytest.approx(.6)  # fixed (p-.5)/.5, not a future-fitted mean
    assert frame.pm_cbr_p.iloc[:3].isna().all()
    transform.save(tmp_path / 'transform.json')
    np.testing.assert_array_equal(Preprocessor.load(tmp_path / 'transform.json').transform(frame), x)
    assert x[3, transform.feature_names.index('category__unknown')] == 1
    bad = frame.assign(unavailable=np.nan)
    with pytest.raises(ValueError, match='unavailable'):
        Preprocessor.fit(bad, ['unavailable'], cutoff='2024-01-01', horizon='1d')


def test_sanctions_lift_uses_its_own_presence_not_sanctions():
    frame = teacher_frame().assign(pm_sanctions_present=[1, 1, 1, 0],
                                   pm_sanctions_p=[.7, .7, .7, np.nan],
                                   pm_sanctions_lift_present=[0, 0, 0, 1],
                                   pm_sanctions_lift_p=[np.nan, np.nan, np.nan, .8])
    state = Preprocessor.fit(frame, ['pm_sanctions_p', 'pm_sanctions_lift_p'],
                             cutoff='2024-01-01', horizon='1d')
    transformed = state.transform(frame)
    np.testing.assert_allclose(transformed, [[.4, 0.], [.4, 0.], [.4, 0.], [0., .6]])
    assert state.feature_names == ['pm_sanctions_p', 'pm_sanctions_lift_p']


def test_complete_numeric_shap_columns_do_not_get_redundant_missing_indicators():
    frame = teacher_frame().assign(shap_cb__x=[.1, .2, .3, .4])
    state = Preprocessor.fit(frame, ['shap_cb__x'], cutoff='2024-01-01', horizon='1d')
    assert state.transform(frame).shape == (4, 1)


def test_missing_pm_row_after_first_signal_is_not_a_valid_absent_contract(tmp_path):
    from src.labels import sha256
    from src.stage4.data_features import PM_FEATURES
    raw = pd.DataFrame({'ticker': ['A', 'A'], 'close': [10., 11.],
                        'begin': pd.to_datetime(['2024-01-01 10:00', '2024-01-02 10:00'])})
    raw['observation_time'] = raw.begin + pd.Timedelta(hours=1)
    raw_path = tmp_path / 'raw.parquet'; raw.to_parquet(raw_path, index=False)
    pm = raw[['ticker', 'begin', 'observation_time']].iloc[:1].copy()
    block = {c: (np.zeros(1, dtype='uint8') if c.endswith('_present') else np.full(1, np.nan))
             for c in PM_FEATURES}
    pm = pd.concat([pm, pd.DataFrame(block)], axis=1)
    pm_path = tmp_path / 'pm.parquet'; pm.to_parquet(pm_path, index=False)
    with pytest.raises(ValueError, match='missing required MOEX rows'):
        load_inputs(raw_path, expected_sha256=sha256(raw_path), pm_path=pm_path, pm_sha256=sha256(pm_path))
    pm = pm.drop(columns='pm_fed_p')
    pm.to_parquet(pm_path, index=False)
    with pytest.raises(ValueError, match='153'):
        load_inputs(raw_path, expected_sha256=sha256(raw_path), pm_path=pm_path, pm_sha256=sha256(pm_path))
    pm['pm_fed_p'] = np.nan
    pm['target_dir_1d'] = 1.
    pm.to_parquet(pm_path, index=False)
    with pytest.raises(ValueError, match='must not contain targets'):
        load_inputs(raw_path, expected_sha256=sha256(raw_path), pm_path=pm_path, pm_sha256=sha256(pm_path))


def test_maturity_and_ts_pairs_preserve_ticker_and_strict_observation_cutoff():
    frame = teacher_frame()
    assert mature_rows(frame, '1d', '2024-01-01').index.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(adjacent_pairs(frame), [[0, 1], [2, 3]])


def test_selection_reader_corrects_rate_before_derived_generation_and_keeps_source_bytes(tmp_path):
    from src.labels import sha256
    times = pd.to_datetime(['2023-08-14 23:00', '2023-08-15 00:00',
                            '2023-08-15 10:00', '2023-08-15 11:00',
                            '2025-01-02 11:00'])
    days = pd.to_datetime(['2023-08-14'] + ['2023-08-15'] * 3 + ['2025-01-02'])
    raw = pd.DataFrame({'ticker': ['SBER'] * 5, 'begin': times - pd.Timedelta(hours=1),
        'observation_time': times, 'close': [100., 101., 102., 103., 999.],
        'key_rate_pct': [8.5, 12., 12., 12., 999.],
        'key_rate_source_date': days, 'key_rate_available_from': days,
        'key_rate_age_hours': (times-days).total_seconds()/3600,
        'key_rate_is_missing': [False] * 5})
    path = tmp_path / 'fixture-keyrate.parquet'; raw.to_parquet(path, index=False)
    digest = sha256(path)
    loaded = load_inputs(path, expected_sha256=digest, until='2025-01-01')
    assert loaded.key_rate_pct.tolist() == [8.5, 8.5, 8.5, 12.]
    assert loaded.key_rate_available_from.iloc[-1] == pd.Timestamp('2023-08-15 10:30')
    assert loaded.attrs['test_rows_materialized'] == 0
    assert loaded.attrs['key_rate_correction']['changed_by_column']['key_rate_pct'] == 2
    assert loaded.attrs['key_rate_correction']['registry_canonical_sha256']
    assert loaded.attrs['key_rate_correction']['registry_file_sha256']
    assert sha256(path) == digest
    assert loaded.row_id.is_unique


def test_v2_strict_maturity_excludes_labels_exactly_at_cutoff():
    frame = teacher_frame().iloc[:3].copy()
    frame.loc[2, 'target_known_at_1d'] = pd.Timestamp('2024-01-01')
    assert mature_rows(frame, '1d', '2024-01-01').index.tolist() == [0, 1]
    state = Preprocessor.fit(frame, ['x'], cutoff='2024-01-01', horizon='1d')
    assert state.metadata['rows'] == 2
    assert state.metadata['max_known_at'] < '2024-01-01T00:00:00'


def test_v2_structural_no_history_retains_columns_and_later_true_signals(tmp_path):
    frame = teacher_frame().assign(close=[10., 20., 30., 40.],
        bspb_pref_spread=[np.nan, np.nan, np.nan, .15],
        quote_close_lag_12h=[np.nan, np.nan, np.nan, 20.],
        quote_volume_lag_12h=[np.nan, np.nan, np.nan, 9.],
        ts_beta_gold_return_1h_100=[np.nan, np.nan, np.nan, 2.],
        ts_corr_gold_return_1h_200=[np.nan, np.nan, np.nan, -.5])
    columns = ['bspb_pref_spread', 'quote_close_lag_12h', 'quote_volume_lag_12h',
               'ts_beta_gold_return_1h_100', 'ts_corr_gold_return_1h_200']
    state = Preprocessor.fit(frame, columns, cutoff='2024-01-01', horizon='1d')
    X = state.transform(frame)
    for name in columns:
        j = state.feature_names.index(name)
        np.testing.assert_array_equal(X[:3, j], [0., 0., 0.])
        np.testing.assert_array_equal(X[:3, state.feature_names.index(name + '__missing')], [1., 1., 1.])
        assert X[3, state.feature_names.index(name + '__missing')] == 0.
        assert frame[name].iloc[:3].isna().all()
        assert state.metadata['structural_no_history'][name]['statistics_estimated'] is False
    assert X[3, state.feature_names.index('bspb_pref_spread')] == pytest.approx(.15)
    assert X[3, state.feature_names.index('quote_close_lag_12h')] == pytest.approx(-.5)
    assert X[3, state.feature_names.index('quote_volume_lag_12h')] == pytest.approx(np.log(10))
    assert X[3, state.feature_names.index('ts_beta_gold_return_1h_100')] == pytest.approx(np.log(3))
    assert X[3, state.feature_names.index('ts_corr_gold_return_1h_200')] == pytest.approx(-.5)
    state.save(tmp_path / 'no-history.json')
    np.testing.assert_array_equal(Preprocessor.load(tmp_path / 'no-history.json').transform(frame), X)
    with pytest.raises(ValueError, match='non-PM'):
        Preprocessor.fit(frame.assign(unrecognized_feature=np.nan), ['unrecognized_feature'],
                         cutoff='2024-01-01', horizon='1d')


def test_v2_hard_pretest_boundary_is_exact_intraday_B(tmp_path):
    from src.stage4.data_features import HOLDOUT
    from src.labels import sha256
    assert HOLDOUT == pd.Timestamp('2025-11-28 15:00:00')
    times = pd.to_datetime(['2025-11-28 13:00', '2025-11-28 14:00', '2025-11-28 15:00'])
    frame = pd.DataFrame({'ticker': ['A'] * 3, 'begin': times - pd.Timedelta(hours=1),
                          'observation_time': times, 'close': [10., 11., 999999.]})
    path = tmp_path / 'v2-boundary.parquet'; frame.to_parquet(path, index=False)
    loaded = load_inputs(path, expected_sha256=sha256(path))
    assert loaded.close.tolist() == [10., 11.]
    assert loaded.attrs['test_rows_materialized'] == 0
    with pytest.raises(ValueError, match='holdout'):
        load_inputs(path, expected_sha256=sha256(path), until='2025-11-28 15:00:00.000000001')


def test_filtered_parquet_reader_does_not_materialize_synthetic_holdout(tmp_path):
    raw = pd.DataFrame({'ticker': ['A', 'A', 'A'],
        'begin': pd.to_datetime(['2024-12-29 10:00', '2024-12-30 10:00', '2025-01-01 10:00']),
        'observation_time': pd.to_datetime(['2024-12-29 11:00', '2024-12-30 11:00', '2025-01-01 11:00']),
        'close': [10., 11., 999999.]})
    path = tmp_path / 'synthetic.parquet'; raw.to_parquet(path, index=False)
    from src.labels import sha256
    loaded = load_inputs(path, expected_sha256=sha256(path), until='2025-01-01')
    assert loaded.close.tolist() == [10., 11.]
    assert loaded.attrs['test_rows_materialized'] == 0
    assert loaded.row_id.is_unique
    with pytest.raises(ValueError, match='holdout'):
        load_inputs(path, expected_sha256=sha256(path), until='2025-11-28 15:00:01')
