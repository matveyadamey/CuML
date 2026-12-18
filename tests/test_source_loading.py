"""Published-input repair belongs to a complete read, never prepare() slices."""
import hashlib

import pandas as pd
from pandas.testing import assert_frame_equal

from src.data import load_dataset, load_source, prepare
from src.features import prepare_features
from src.pipeline import load


def published_prefix(tmp_path):
    observed = pd.to_datetime(['2023-08-14 18:00', '2023-08-15 09:00',
                               '2023-08-15 10:00', '2023-08-15 11:00',
                               '2023-08-16 18:00', '2025-01-02 12:00'])
    frame = pd.DataFrame({'ticker': 'SBER', 'begin': observed - pd.Timedelta(hours=1),
                          'observation_time': observed, 'close': 100., 'open': 100.,
                          'high': 101., 'low': 99., 'volume': 10., 'value': 1000.,
                          'return_1h': 0., 'key_rate_pct': [8.5, 12., 12., 12., 12., 21.],
                          'key_rate_available_from': observed.normalize(),
                          'key_rate_source_date': observed.normalize(),
                          'key_rate_age_hours': (observed - observed.normalize()).total_seconds() / 3600,
                          'key_rate_is_missing': False,
                          'unrelated_source_column': ['a', 'b', 'c', 'd', 'e', 'held-out']})
    path = tmp_path / 'published.parquet'
    frame.to_parquet(path, index=False)
    return path, frame


def test_read_repairs_august_announcement_without_mutating_source(tmp_path):
    path, original = published_prefix(tmp_path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    result = load_source(path, until='2025-01-01')
    assert len(result) == len(original) - 1
    assert set(original.columns).issubset(result.columns)
    assert result.unrelated_source_column.tolist() == ['a', 'b', 'c', 'd', 'e']
    before = result.observation_time.lt(pd.Timestamp('2023-08-15 10:30'))
    assert result.loc[before, 'key_rate_pct'].eq(8.5).all()
    assert result.loc[~before, 'key_rate_pct'].eq(12.).all()
    early = result.observation_time.eq(pd.Timestamp('2023-08-15 10:00'))
    assert result.loc[early, 'key_rate_source_date'].item() == pd.Timestamp('2023-08-14')
    assert result.loc[early, 'key_rate_available_from'].item() == pd.Timestamp('2023-08-14')
    assert result.loc[early, 'key_rate_age_hours'].item() == 34.
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert_frame_equal(pd.read_parquet(path), original)


def test_pipeline_and_dataset_loader_use_the_same_complete_prefix(tmp_path):
    path, _ = published_prefix(tmp_path)
    direct = load_dataset('full', path, until='2025-01-01')
    result, _ = load(path, ['1d'], pd.Timestamp('2025-01-01'))
    assert result.observation_time.lt(pd.Timestamp('2025-01-01')).all()
    assert result.key_rate_pct.tolist() == direct.key_rate_pct.tolist()
    assert result.loc[result.observation_time.eq(pd.Timestamp('2023-08-15 10:00')), 'key_rate_pct'].item() == 8.5


def test_prepare_does_not_repair_or_reinterpret_sliced_data(tmp_path):
    _, original = published_prefix(tmp_path)
    subset = original.iloc[1:3].copy()
    result = prepare(subset)
    assert result.key_rate_pct.tolist() == [12., 12.]


def test_stale_precomputed_features_require_raw_prefix_rebuild(tmp_path):
    import pytest
    path, frame = published_prefix(tmp_path)
    frame['mx_key_rate_diff_1'] = 999.
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError):
        load_dataset('full', path, until='2025-01-01')


def test_fragment_without_previous_rate_context_is_rejected(tmp_path):
    import pytest
    path, frame = published_prefix(tmp_path)
    frame.iloc[1:].to_parquet(path, index=False)
    with pytest.raises(ValueError):
        load_source(path, until='2025-01-01')


def test_full_loader_default_preserves_rows_on_both_sides_of_2025(tmp_path):
    original = pd.DataFrame({'ticker': ['IMOEX', 'SBER', 'SBER'],
        'begin': pd.to_datetime(['2024-12-30 12:00', '2024-12-30 12:00', '2025-01-03 12:00']),
        'close': [100., 101., 102.]})
    path = tmp_path / 'full.parquet'
    original.to_parquet(path, index=False)
    full = load_dataset('full', path)
    assert len(full) == len(original)
    assert set(zip(full.ticker, full.begin)) == set(zip(original.ticker, original.begin))
    assert full.observation_time.ge(pd.Timestamp('2025-01-01')).sum() == 1
    prefix = load_dataset('full', path, until='2025-01-01')
    assert len(prefix) == 2


def test_partial_generic_macro_schema_is_not_reinterpreted_as_raw(tmp_path):
    original = pd.DataFrame({'ticker': ['SBER'], 'begin': [pd.Timestamp('2023-08-15 09:00')],
                             'key_rate_pct': [12.], 'key_rate_available_from': [pd.Timestamp('2023-08-15')]})
    path = tmp_path / 'technical.parquet'
    original.to_parquet(path, index=False)
    result = load_dataset('full', path)
    assert result.key_rate_pct.tolist() == [12.]


def test_prefix_export_preserves_original_order_schema_and_market_indices(tmp_path):
    from scripts.correct_source_prefix import export_prefix
    path, original = published_prefix(tmp_path)
    original.loc[0, 'ticker'] = 'IMOEX'
    original = original.iloc[[2, 0, 1, 4, 3, 5]].reset_index(drop=True)
    original.to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    reference = tmp_path / 'reference.parquet'
    original.loc[original.observation_time.lt(pd.Timestamp('2025-01-01'))].to_parquet(reference, index=False)
    report = export_prefix(path, tmp_path / 'corrected', reference_prefix=reference, expected_sha256=digest)
    result = pd.read_parquet(tmp_path / 'corrected' / 'corrected.parquet')
    assert list(result.columns) == list(original.columns)
    assert result.ticker.tolist() == original.ticker.iloc[:-1].tolist()
    assert result.begin.tolist() == original.begin.iloc[:-1].tolist()
    assert report['reference_comparison'] == 'PASS'
    assert report['index_rows'] == 1
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_precomputed_partial_publication_schema_requires_raw_rebuild(tmp_path):
    import pytest
    path = tmp_path / 'partial.parquet'
    pd.DataFrame({'ticker': ['SBER'], 'begin': [pd.Timestamp('2023-08-15 09:00')],
                  'key_rate_pct': [12.], 'mx_key_rate_diff_1': [3.5]}).to_parquet(path, index=False)
    with pytest.raises(ValueError, match='publication context'):
        load_dataset('full', path)


def test_explicit_inclusive_read_keeps_exact_boundary_without_nanosecond_rounding(tmp_path):
    boundary = pd.Timestamp('2023-01-11')
    frame = pd.DataFrame({'ticker': ['SBER', 'SBER'],
                          'begin': [boundary - pd.Timedelta(hours=1), boundary],
                          'close': [110., 90.]})
    for with_observation in (False, True):
        source = frame.copy()
        if with_observation:
            source['observation_time'] = source.begin + pd.Timedelta(hours=1)
        path = tmp_path / f'boundary-{with_observation}.parquet'
        source.to_parquet(path, index=False)
        strict = load_source(path, until=boundary)
        inclusive = load_source(path, until=boundary, inclusive_until=True)
        assert strict.empty
        assert inclusive.close.tolist() == [110.]
        assert inclusive.observation_time.tolist() == [boundary]


def test_prepare_features_default_remains_eda_compatible(tmp_path):
    path, _ = published_prefix(tmp_path)
    result = load_source(path, until='2025-01-01')
    implicit, implicit_names = prepare_features(result)
    explicit, explicit_names = prepare_features(result, groups=('eda',))
    assert implicit_names == explicit_names
    assert_frame_equal(implicit, explicit)
