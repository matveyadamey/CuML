"""Pure key-rate event-clock regressions. Nothing reads production data or fits."""
import numpy as np
import pandas as pd
import pytest

from Data.Parser.key_rate_availability import KeyRateAvailabilityBlocked, correct_key_rate_prefix


def registry():
    return [
        {'effective_date': '2023-07-24', 'published_at_msk': '2023-07-21T23:59:59',
         'url': 'https://www.cbr.ru/fixture/old', 'basis': 'conservative date-only publication upper bound'},
        {'effective_date': '2023-08-15', 'published_at_msk': '2023-08-15T10:30:00',
         'url': 'https://www.cbr.ru/fixture/new', 'basis': 'confirmed 10:30 availability'},
    ]


def raw_frame():
    tickers = ['SBER'] + ['CBOM', 'SBER', 'SBERP', 'T', 'VTBR'] + ['SBER', 'SBER', 'SBER', 'SBER']
    times = pd.to_datetime(['2023-08-14 23:00'] + ['2023-08-15 00:00'] * 5 +
                           ['2023-08-15 10:00', '2023-08-15 10:30', '2023-08-15 11:00', '2023-08-16 11:00'])
    dates = pd.to_datetime(['2023-08-14'] + ['2023-08-15'] * 8 + ['2023-08-16'])
    return pd.DataFrame({'ticker': tickers, 'begin': times - pd.Timedelta(hours=1),
        'observation_time': times, 'key_rate_pct': np.array([8.5] + [12.] * 9, dtype='float64'),
        'key_rate_source_date': dates, 'key_rate_available_from': dates,
        'key_rate_age_hours': (times - dates).total_seconds() / 3600,
        'key_rate_is_missing': np.zeros(10, dtype=bool), 'untouched': np.arange(10, dtype='int32')})


def test_august_15_all_midnight_rows_and_sber10_use_previous_known_state():
    frame = raw_frame()
    out, audit = correct_key_rate_prefix(frame, registry())
    assert out.loc[out.observation_time.eq(pd.Timestamp('2023-08-15')), 'key_rate_pct'].tolist() == [8.5] * 5
    assert out.loc[6, 'key_rate_pct'] == 8.5
    assert out.loc[7, 'key_rate_pct'] == 12.  # equality with availability is legal
    assert out.loc[8, 'key_rate_pct'] == 12.
    assert out.loc[6, 'key_rate_source_date'] == pd.Timestamp('2023-08-14')
    assert out.loc[6, 'key_rate_available_from'] == pd.Timestamp('2023-08-14')
    assert out.loc[6, 'key_rate_age_hours'] == 34.
    assert out.loc[7, 'key_rate_available_from'] == pd.Timestamp('2023-08-15 10:30')
    assert not out.key_rate_is_missing.any()
    assert audit['changed_by_column']['key_rate_pct'] == 6
    pd.testing.assert_series_equal(frame.untouched, out.untouched)
    pd.testing.assert_index_equal(frame.index, out.index)
    assert out.dtypes.to_dict() == frame.dtypes.to_dict()
    assert list(out) == list(frame)
    pd.testing.assert_frame_equal(frame, raw_frame())


def test_march_3_explicit_effective_time_is_not_preempted_by_earlier_publication():
    frame = raw_frame().iloc[:4].copy()
    frame['observation_time'] = pd.to_datetime(['2014-02-28 19:00', '2014-03-03 10:00', '2014-03-03 10:59', '2014-03-03 11:00'])
    frame['key_rate_source_date'] = pd.to_datetime(['2014-02-28'] + ['2014-03-03'] * 3)
    frame['key_rate_available_from'] = frame.key_rate_source_date
    frame['key_rate_pct'] = [5.5, 7., 7., 7.]
    frame['key_rate_age_hours'] = (frame.observation_time - frame.key_rate_source_date).dt.total_seconds()/3600
    releases = [
        {'effective_date': '2013-09-13', 'published_at_msk': '2013-09-13T23:59:59', 'url': 'u1', 'basis': 'bound'},
        {'effective_date': '2014-03-03', 'effective_at_msk': '2014-03-03T11:00:00',
         'published_at_msk': '2014-03-03T10:26:59', 'url': 'u2', 'basis': 'minute-end bound; effective11:00'},
    ]
    out, _ = correct_key_rate_prefix(frame, releases)
    assert out.key_rate_pct.tolist() == [5.5, 5.5, 5.5, 7.]


def test_date_only_release_and_weekend_gap_do_not_fabricate_midnight_publication():
    frame = raw_frame().iloc[:3].copy()
    frame['observation_time'] = pd.to_datetime(['2023-08-18 17:00:00', '2023-08-18 23:59:58', '2023-08-21 11:00:00'])
    frame['key_rate_source_date'] = pd.to_datetime(['2023-08-18'] * 2 + ['2023-08-21'])
    frame['key_rate_available_from'] = frame.key_rate_source_date
    frame['key_rate_pct'] = 12.
    releases = [{'effective_date': '2023-08-18', 'published_at_msk': '2023-08-18T23:59:59',
                 'url': 'u', 'basis': 'date-only conservative upper bound, not actual hour'}]
    out, _ = correct_key_rate_prefix(frame, releases)
    assert out.key_rate_pct.iloc[:2].isna().all()
    assert out.key_rate_source_date.iloc[:2].isna().all()
    assert out.key_rate_available_from.iloc[:2].isna().all()
    assert out.key_rate_age_hours.iloc[:2].isna().all()
    assert out.key_rate_is_missing.iloc[:2].all()
    assert out.key_rate_pct.iloc[2] == 12.


def test_effective_event_survives_no_trading_gap_without_delaying_first_march_row():
    frame = raw_frame().iloc[:2].copy()
    frame['observation_time'] = pd.to_datetime(['2022-02-25 11:00', '2022-03-24 10:00'])
    frame['key_rate_source_date'] = pd.to_datetime(['2022-02-25', '2022-03-24'])
    frame['key_rate_available_from'] = frame.key_rate_source_date
    frame['key_rate_pct'] = [9.5, 20.]
    frame['key_rate_age_hours'] = [11., 10.]
    releases = [
        {'effective_date': '2022-02-14', 'published_at_msk': '2022-02-11T23:59:59', 'url': 'u1', 'basis': 'bound'},
        {'effective_date': '2022-02-28', 'published_at_msk': '2022-02-28T09:45:59', 'url': 'u2', 'basis': 'minute-end bound'},
    ]
    out, _ = correct_key_rate_prefix(frame, releases)
    pd.testing.assert_frame_equal(out, frame)


def test_late_real_availability_is_not_shifted_earlier():
    frame = raw_frame().iloc[[0, 6, 8, 9]].reset_index(drop=True)
    frame.loc[1:2, 'key_rate_available_from'] = pd.Timestamp('2023-08-15 18:00')
    out, _ = correct_key_rate_prefix(frame, registry())
    assert out.key_rate_pct.tolist() == [8.5, 8.5, 8.5, 12.]
    assert out.key_rate_available_from.iloc[1] == pd.Timestamp('2023-08-14')


def test_explicit_late_revision_requires_real_recorded_revision_clock():
    frame = raw_frame()
    frame.loc[9, 'key_rate_pct'] = 13.
    frame.loc[9, 'key_rate_available_from'] = pd.Timestamp('2023-08-16 10:30')
    frame['key_rate_revision_observed_at'] = pd.NaT
    frame.loc[9, 'key_rate_revision_observed_at'] = pd.Timestamp('2023-08-16 10:30')
    out, _ = correct_key_rate_prefix(frame, registry())
    assert out.loc[9, 'key_rate_pct'] == 13.
    assert out.loc[9, 'key_rate_available_from'] == pd.Timestamp('2023-08-16 10:30')


def test_uncovered_rate_change_blocks_even_after_registry_end():
    frame = raw_frame()
    frame.loc[9, 'key_rate_pct'] = 13.
    with pytest.raises(KeyRateAvailabilityBlocked, match='unregistered'):
        correct_key_rate_prefix(frame, registry())


def test_prefix_and_future_value_perturbation_preserve_all_earlier_metadata():
    frame = raw_frame()
    full, _ = correct_key_rate_prefix(frame, registry())
    early = frame.loc[frame.observation_time.lt(pd.Timestamp('2023-08-15 10:30'))]
    prefix, _ = correct_key_rate_prefix(early, registry())
    pd.testing.assert_frame_equal(full.loc[early.index], prefix)
    altered = frame.copy()
    altered.loc[altered.key_rate_source_date.ge(pd.Timestamp('2023-08-15')), 'key_rate_pct'] = 15.
    alternative, _ = correct_key_rate_prefix(altered, registry())
    pd.testing.assert_frame_equal(full.loc[early.index], alternative.loc[early.index])


def test_repeated_application_is_idempotent_and_daily_unchanged_dates_stay_unchanged():
    frame = raw_frame()
    out, _ = correct_key_rate_prefix(frame, registry())
    again, audit = correct_key_rate_prefix(out, registry())
    pd.testing.assert_frame_equal(out, again, check_dtype=True)
    assert audit['changed_rows'] == 0
    assert out.loc[9, 'key_rate_source_date'] == frame.loc[9, 'key_rate_source_date']
    assert out.loc[9, 'key_rate_available_from'] == frame.loc[9, 'key_rate_available_from']


def test_original_source_nan_and_its_metadata_are_not_forward_filled():
    frame = raw_frame()
    frame.loc[9, 'key_rate_pct'] = np.nan
    frame.loc[9, 'key_rate_source_date'] = pd.NaT
    frame.loc[9, 'key_rate_available_from'] = pd.NaT
    frame.loc[9, 'key_rate_age_hours'] = np.nan
    frame.loc[9, 'key_rate_is_missing'] = True
    out, _ = correct_key_rate_prefix(frame, registry())
    pd.testing.assert_series_equal(out.loc[9], frame.loc[9])


def test_conflicting_values_on_same_source_clock_are_not_last_row_wins():
    frame = raw_frame()
    frame.loc[2, 'key_rate_pct'] = 13.
    with pytest.raises(KeyRateAvailabilityBlocked, match='conflicting'):
        correct_key_rate_prefix(frame, registry())


def test_nonmidnight_unknown_change_is_not_trusted_as_a_revision():
    frame = raw_frame()
    frame.loc[9, 'key_rate_pct'] = 13.
    frame.loc[9, 'key_rate_available_from'] = pd.Timestamp('2023-08-16 10:30')
    with pytest.raises(KeyRateAvailabilityBlocked, match='unregistered'):
        correct_key_rate_prefix(frame, registry())


def test_delayed_new_ticker_uses_global_previous_state_not_its_own_previous_tick():
    frame = raw_frame()
    frame.loc[6, 'ticker'] = 'FIRST_OBSERVATION_TICKER'
    out, _ = correct_key_rate_prefix(frame, registry())
    assert out.loc[6, 'key_rate_pct'] == 8.5
    assert out.loc[6, 'key_rate_available_from'] == pd.Timestamp('2023-08-14')


def test_fragment_without_required_previous_event_context_blocks():
    frame = raw_frame().iloc[1:].copy()
    with pytest.raises(KeyRateAvailabilityBlocked, match='antecedent'):
        correct_key_rate_prefix(frame, registry())


def test_previous_state_cannot_come_from_a_later_observation_row():
    frame = raw_frame().iloc[[6, 9]].copy()
    # The only old-rate evidence is in a future row. Its old source date must
    # not let it serve as the antecedent of the earlier delayed observation.
    frame.loc[9, 'key_rate_pct'] = 8.5
    frame.loc[9, 'key_rate_source_date'] = pd.Timestamp('2023-08-14')
    frame.loc[9, 'key_rate_available_from'] = pd.Timestamp('2023-08-14')
    with pytest.raises(KeyRateAvailabilityBlocked, match='antecedent'):
        correct_key_rate_prefix(frame, registry())


def test_source_date_is_a_lower_availability_bound_even_if_raw_clock_is_early():
    frame = raw_frame().iloc[:1].copy()
    frame['observation_time'] = pd.to_datetime(['2023-07-24 10:00:00'])
    frame['key_rate_source_date'] = pd.to_datetime(['2023-07-25'])
    frame['key_rate_available_from'] = pd.to_datetime(['2023-07-24'])
    frame['key_rate_pct'] = 8.5
    out, _ = correct_key_rate_prefix(frame, registry())
    assert out.key_rate_pct.isna().all()
    assert out.key_rate_source_date.isna().all()
    assert out.key_rate_available_from.isna().all()


def test_correction_refuses_stale_expanded_derivatives_and_never_slices_input():
    frame = raw_frame().assign(mx_key_rate_z_5=1.)
    with pytest.raises(KeyRateAvailabilityBlocked, match='derivatives'):
        correct_key_rate_prefix(frame, registry())
    with pytest.raises(KeyRateAvailabilityBlocked, match='cutoff'):
        correct_key_rate_prefix(raw_frame(), registry(), cutoff='2023-08-15')
