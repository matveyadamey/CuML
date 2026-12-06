"""Pure fixed-parameter forecasting only, no statistical optimizer/estimator fit."""
import importlib.util
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src.study import object_hash
from src.study_features import FittedFeatures, load_features
from src.study_models import FittedModel, load_model


def test_stat_feature_bundle_reloads_from_raw_without_producer_or_optimizer(tmp_path):
    from src import study_stat_features as stats
    assert hasattr(stats, 'StatFeatureState'), 'statistical feature inference state is not persisted'
    original = tmp_path / 'producer'
    original.mkdir()
    history = [{'day': str(t.date()), '_s3_raw_close': float(100 + i)}
               for i, t in enumerate(pd.date_range('2020-01-01', periods=70))]
    fixed = {'tickers': {'A': {'params': [.8, .01], 'settings': {'exog': [], 'order': [1, 0, 0], 'seasonal_order': [0, 0, 0, 0]},
                               'history': history, 'calendar': {'weekdays': [0, 1, 2, 3, 4], 'season': 5},
                               'last_observation_time': '2020-03-10T01:00'}}}
    block = {'state': fixed, 'sha256': object_hash(fixed), 'start': '2020-03-11', 'end': '2020-03-13'}
    (original / 'block.json').write_text(json.dumps(block))
    manifest = {'cutoff': '2020-03-11', 'horizon': '1d', 'families': {'arima': {
        'column': 's3_stat_arima_1d', 'exog': [], 'blocks': [{'start': '2020-03-11', 'end': '2020-03-13',
        'state': 'block.json', 'eligible_from': {'A': '2020-03-11T11:00'}, 'sha256': object_hash(block)}]}}}
    (original / 'manifest.json').write_text(json.dumps(manifest))
    state = FittedFeatures({'engineer': False}, ['s3_stat_arima_1d'], ['s3_stat_arima_1d'],
                           {'s3_stat_arima_1d': 0.}, {'s3_stat_arima_1d': 0.}, {'s3_stat_arima_1d': 1.}, None, {}, {},
                           stat_state=stats.StatFeatureState.load(original))
    times = pd.to_datetime(['2020-03-11T10:00', '2020-03-11T11:00', '2020-03-12T10:00'])
    raw = pd.DataFrame({'ticker': 'A', 'begin': times, 'observation_time': times + pd.Timedelta(hours=1),
                        'close': [171., 172., 173.]})
    transformed = state.transform(raw)
    np.testing.assert_allclose(transformed.s3_stat_arima_1d, -.2 * np.log([171., 172., 173.]), rtol=0, atol=1e-12)
    model = FittedModel('logistic', state.features, '1d', {}, {'coef': [2.], 'intercept': .5})
    expected = model.predict_proba(transformed)
    bundle = tmp_path / 'bundle'
    bundle.mkdir()
    state.save(bundle / 'features.json')
    model.save(bundle / 'model')
    shutil.rmtree(original)
    reloaded = load_features(bundle / 'features.json')
    got = load_model(bundle / 'model').predict_proba(reloaded.transform(raw))
    np.testing.assert_array_equal(got, expected)
    # Frozen final block extends to future known quotes without refitting.
    future = raw.iloc[[-1]].copy()
    future['begin'] = pd.Timestamp('2020-03-14T10:00')
    future['observation_time'] = future.begin + pd.Timedelta(hours=1)
    future['close'] = 175.
    assert np.isfinite(reloaded.transform(future).to_numpy()).all()
    changed = raw.copy()
    changed.loc[2, 'close'] = 1e6
    np.testing.assert_array_equal(reloaded.transform(raw).iloc[:2], reloaded.transform(changed).iloc[:2])
    # Inline fake cached statistical columns cannot bypass the raw transformer.
    np.testing.assert_array_equal(reloaded.transform(raw.assign(s3_stat_arima_1d=999.)).to_numpy(), transformed.to_numpy())
    statefile = bundle / 'features.stat' / 'block.json'
    statefile.write_text('{}')
    with pytest.raises(ValueError, match='hash'):
        load_features(bundle / 'features.json').transform(raw)
