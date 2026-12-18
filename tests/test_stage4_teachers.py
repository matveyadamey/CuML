"""Frozen teachers and SHAP additivity checks."""
import numpy as np
import pandas as pd
import pytest

from src.stage4.teachers import TeacherPair, cached_augment, fit_teachers, _stored_precision
from src.stage4.runtime import require_remote


def test_frozen_cross_family_shap_has_raw_logit_additivity_and_native_reload(tmp_path):
    runtime = {'authorized': True}
    try:
        require_remote(runtime)
    except RuntimeError:
        pytest.skip('teacher fitting requires authorization')
    dates = pd.date_range('2015-01-01', periods=80, freq='7D')
    frame = pd.DataFrame({'ticker': ['A'] * 80, 'begin': dates,
                         'observation_time': dates + pd.Timedelta(hours=1),
                         'x': np.sin(np.arange(80)), 'v': np.cos(np.arange(80)),
                         'target_dir_1d': np.arange(80) % 2, 'target_status_1d': ['OK'] * 80,
                         'target_known_at_1d': dates + pd.Timedelta(days=2)})
    pair = fit_teachers(frame, ['x', 'v'], horizon='1d', teacher_start='2015-01-01',
                        pretrain_start='2016-01-01', params={'min_rows': 10, 'min_days': 30,
                        'cb': {'iterations': 5, 'depth': 2, 'thread_count': 1},
                        'lr': {'pretrain_steps': 50}}, runtime=runtime)
    later = frame.loc[frame.observation_time >= pd.Timestamp('2016-01-01')]
    for family in ['lr', 'cb']:
        phi, base = pair.explain(later, family, chunk_size=7)
        np.testing.assert_allclose(phi.sum(axis=1) + base, pair.raw_predict(later, family), atol=1e-8)
    for consumer, teacher in [('cb', 'lr'), ('lr', 'cb')]:
        augmented, manifest = cached_augment(pair, later, consumer, tmp_path / 'cache',
            dataset_hash='fixture-data', fold_id='fixture', chunk_size=7)
        columns = manifest['feature_columns']
        stored = augmented[columns].to_numpy()
        assert stored.dtype == np.float32
        assert all(name.startswith(f'shap_{teacher}__') for name in columns)
        phi, base = pair.explain(later, teacher, chunk_size=7)
        raw = pair.raw_predict(later, teacher)
        errors = manifest['teacher_transform']['precision']
        actual_margin_error = np.max(np.abs(stored.sum(axis=1, dtype=np.float64) + base - raw))
        assert actual_margin_error == pytest.approx(errors['max_abs_margin_error'], abs=1e-12)
        actual_phi_error = np.max(np.abs(stored.astype(np.float64) - phi))
        assert actual_phi_error == pytest.approx(errors['max_abs_phi_error'], abs=1e-12)
        assert errors['policy']['prediction_replay_atol'] == 1e-8
        assert errors['chunks'] == (len(later) + 6) // 7
        assert np.isfinite(stored).all()
        pair.save(tmp_path / f'teacher-{consumer}')
        reloaded = TeacherPair.load(tmp_path / f'teacher-{consumer}')
        hit, hit_manifest = cached_augment(reloaded, later, consumer, tmp_path / 'cache',
            dataset_hash='fixture-data', fold_id='fixture', chunk_size=7)
        np.testing.assert_array_equal(hit[columns], augmented[columns])
        assert hit.attrs['teacher_transform'] == manifest['teacher_transform']
        assert hit_manifest == manifest
        fresh = reloaded.augment(later, consumer, chunk_size=7)
        np.testing.assert_array_equal(fresh[columns], hit[columns])
        with pytest.raises(ValueError, match='cyclic'):
            pair.augment(augmented, consumer)
        with pytest.raises(ValueError, match='cyclic'):
            cached_augment(pair, augmented, consumer, tmp_path / 'cache',
                           dataset_hash='fixture-data', fold_id='fixture', chunk_size=7)
    with pytest.raises(ValueError, match='teacher cutoff'):
        pair.augment(frame, 'lr')
    pair.save(tmp_path / 'teacher')
    restored = TeacherPair.load(tmp_path / 'teacher')
    for family in ['lr', 'cb']:
        np.testing.assert_allclose(restored.raw_predict(later, family), pair.raw_predict(later, family), atol=1e-12)
    assert restored.metadata['max_known_at'] <= '2016-01-01T00:00:00'


def test_stored_precision_measures_rounding_and_rejects_nonfinite_or_corrupted_contributions():
    phi = np.array([[.1, -.2, .3], [100., -99., .123456789]], dtype=np.float64)
    base = np.array([.25, -.5])
    raw = phi.sum(axis=1) + base
    stored = phi.astype(np.float32)
    result = _stored_precision(phi, base, raw, stored)
    assert result['max_abs_phi_error'] > 0.
    assert result['max_abs_margin_error'] > 0.
    assert result['max_margin_bound_ratio'] <= 1.
    corrupted = stored.copy()
    corrupted[0, 0] += .01
    with pytest.raises(ValueError, match='float32'):
        _stored_precision(phi, base, raw, corrupted)
    nonfinite = stored.copy()
    nonfinite[0, 0] = np.inf
    with pytest.raises(ValueError, match='finite'):
        _stored_precision(phi, base, raw, nonfinite)


def test_teacher_transform_records_strict_boundary_and_no_history_without_later_statistics():
    from src.stage4.data_features import Preprocessor
    dates = pd.to_datetime(['2014-12-01', '2014-12-20', '2014-12-28', '2015-01-01'])
    frame = pd.DataFrame({'ticker': ['A'] * 4, 'begin': dates,
        'observation_time': dates + pd.Timedelta(hours=1),
        'target_known_at_1d': pd.to_datetime(['2014-12-03', '2014-12-22', '2015-01-01', '2015-01-03']),
        'target_dir_1d': [0., 1., 0., 1.], 'target_status_1d': ['OK'] * 4,
        'bspb_pref_spread': [np.nan, np.nan, 1000., 2000.]})
    frozen = Preprocessor.fit(frame, ['bspb_pref_spread'], cutoff='2015-01-01', horizon='1d')
    assert frozen.metadata['rows'] == 2
    assert frozen.metadata['max_known_at'] == '2014-12-22T00:00:00'
    assert frozen.states['bspb_pref_spread']['kind'] == 'no_history'
    assert frozen.transform(frame)[3, 0] == 2000.
    assert frame.bspb_pref_spread.iloc[:2].isna().all()


def test_teacher_guard_precedes_any_fit_or_source_side_effect(tmp_path):
    with pytest.raises(RuntimeError, match='remote'):
        fit_teachers(pd.DataFrame(), [], horizon='1d', teacher_start='2015-01-01',
                     pretrain_start='2016-01-01', params={}, runtime={}, output=tmp_path / 'never')
    assert not (tmp_path / 'never').exists()
