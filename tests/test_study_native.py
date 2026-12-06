"""Remote-only mechanical fit/reload acceptance, NEVER model-quality evidence.

Set CUML_STAGE3_NATIVE_CONFIG to a director-verified JSON config only on the
physical remote. Collection without it skips all learned fits. No automatic
installation, SSH, fallback model, or local synthetic fit is permitted.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.study import attach_features, load_config, load_selection, lock_cohort, mature_train, preprocessing_cutoff, require_remote
from src.study_features import fit_transformer
from src.study_models import fit_model, initialize_stat_coldstarts, load_model

CONFIG_PATH = os.environ.get('CUML_STAGE3_NATIVE_CONFIG')
pytestmark = pytest.mark.skipif(not CONFIG_PATH, reason='native learned fits require explicit verified remote config')


@pytest.mark.parametrize('family', ['logistic', 'logistic_smooth', 'linear_return', 'catboost', 'lightgbm', 'xgboost',
                                    'arima', 'sarima', 'sarimax', 'exponential_smoothing', 'rp_gcn', 'graph_hybrid'])
def test_real_family_native_reload_on_identical_locked_rows(family, tmp_path):
    config = load_config(Path(CONFIG_PATH))
    require_remote(config['runtime'])  # Before canonical read or ANY fit.
    source = Path(config['native_test_data'])
    frame = load_selection(source)
    # Genuine canonical single-ticker mechanics, not a research score or quality run.
    frame = frame.loc[frame.ticker.eq('SBER')].copy()
    train = mature_train(frame, '1d', '2023-01-01')
    cohort, _ = lock_cohort(frame, '1d', '2023-01-01', '2025-01-01')
    cohort = cohort.iloc[:128]
    stop = cohort.observation_time.max()
    score = frame.loc[frame.observation_time.ge(pd.Timestamp('2023-01-01')) & frame.observation_time.le(stop)]
    context = frame.loc[frame.observation_time.le(stop)]
    params = {'runtime': config['runtime'], 'cutoff': '2023-01-01', 'threads': 2, 'seed': 1729,
              'events_path': str(tmp_path / 'fit-events.jsonl')}
    if family in ('catboost',):
        params.update(iterations=50, depth=3)
    if family in ('lightgbm', 'xgboost'):
        params.update(n_estimators=50, max_depth=3)
    if family in ('rp_gcn', 'graph_hybrid'):
        params.update(window=64, delay=1, quantile=.2, adjacency='weighted', embedding_dim=16, epochs=2,
                      batch_size=32, device=config.get('native_graph_device', 'cuda'), encoder_cutoff='2019-01-01',
                      boost_params={'iterations': 50, 'depth': 3})
    arm = {'family': family, 'params': params}
    feature_cutoff = preprocessing_cutoff(arm, train, '1d', '2023-01-01')
    state = fit_transformer(train, {'columns': ['return_1h', 'close'], 'engineer': False,
                            'selection': 'all', 'cutoff': str(feature_cutoff)}, '1d', context=frame)
    transformed = state.transform(context)
    train_x = attach_features(train, transformed.loc[train.index], state.features)
    score_x = attach_features(score, transformed.loc[score.index], state.features)
    params['preprocessing_cutoff'] = str(feature_cutoff)
    model = fit_model(family, train_x, state.features, '1d', params, None)
    if family in ('arima', 'sarima', 'sarimax', 'exponential_smoothing'):
        initialize_stat_coldstarts(model, attach_features(context, transformed, state.features), cohort, params)
    path = tmp_path / 'model'
    model.save(path)
    probabilities = pd.Series(model.predict_proba(score_x), index=score.index).loc[cohort.index].to_numpy()
    reloaded = pd.Series(load_model(path).predict_proba(score_x), index=score.index).loc[cohort.index].to_numpy()
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert np.unique(probabilities).size > 1, 'nontrivial real adapter probabilities required'
    np.testing.assert_allclose(probabilities, reloaded, atol=1e-6 if family in ('rp_gcn', 'graph_hybrid') else 1e-12, rtol=0)
    if family == 'catboost':
        assert model.state['effective_params']['random_seed'] == 1729
        assert load_model(path).estimator.get_all_params()['random_seed'] == 1729
    if family == 'linear_return':
        assert '_s3_raw_close' not in state.features
        assert model.state['mapping_proof']['base_fit_before'] <= str(feature_cutoff)
    if family == 'graph_hybrid':
        assert model.estimator.provenance['encoder_cutoff'] == str(pd.Timestamp('2019-01-01'))
        assert model.estimator.provenance['boost_first_observation'] > model.estimator.provenance['encoder_cutoff']
        np.testing.assert_allclose(model.estimator.embed(score_x), load_model(path).estimator.embed(score_x), atol=1e-6, rtol=0, equal_nan=True)


@pytest.mark.parametrize('stat_family', ['arima', 'sarima', 'sarimax', 'exponential_smoothing'])
def test_real_stat_forecast_boost_bundle_rebuilds_raw_context_after_producer_removed(stat_family, tmp_path):
    import shutil
    from src.study import statistical_history_mask
    from src.study_stat_features import causal_stat_features, StatFeatureState
    from src.study_features import load_features
    config = load_config(Path(CONFIG_PATH))
    require_remote(config['runtime'])
    frame = load_selection(Path(config['native_test_data']))
    frame = frame.loc[frame.ticker.eq('SBER') & frame.observation_time.ge(pd.Timestamp('2021-01-01'))].copy()
    cohort, _ = lock_cohort(frame, '1d', '2023-01-01', '2025-01-01')
    cohort = cohort.iloc[:64]
    context = frame.loc[frame.observation_time.le(cohort.observation_time.max())]
    params = {'runtime': config['runtime'], 'cutoff': '2023-01-01', 'threads': 2, 'seed': 42,
              'events_path': str(tmp_path / 'fit-events.jsonl'), 'iterations': 50, 'depth': 3}
    augmented, _ = causal_stat_features(context, '1d', '2023-01-01', [stat_family], params, tmp_path / 'producer')
    train = mature_train(augmented, '1d', '2023-01-01')
    train = train.loc[statistical_history_mask(context).reindex(train.index)]
    column = f's3_stat_{stat_family}_1d'
    state = fit_transformer(train, {'columns': ['return_1h', column], 'engineer': False,
                                  'cutoff': '2023-01-01', 'selection': 'all'}, '1d', context=augmented,
                            stat_state=StatFeatureState.load(tmp_path / 'producer'))
    transformed = state.transform(context)
    model = fit_model('catboost', attach_features(train, transformed.loc[train.index], state.features),
                      state.features, '1d', params, None)
    scored = attach_features(context.loc[cohort.index], transformed.loc[cohort.index], state.features)
    expected = model.predict_proba(scored)
    state.save(tmp_path / 'features.json')
    model.save(tmp_path / 'model')
    shutil.rmtree(tmp_path / 'producer')
    loaded_features = load_features(tmp_path / 'features.json')
    raw_rebuilt = loaded_features.transform(context)
    actual = load_model(tmp_path / 'model').predict_proba(
        attach_features(context.loc[cohort.index], raw_rebuilt.loc[cohort.index], loaded_features.features))
    assert column in loaded_features.features
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
