"""Stage3 fixed-cohort protocol. Preflight/replay never import fitting adapters."""
import hashlib
import json
import os
import platform
import sys
import time
import shutil
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from .data import check_horizon, prepare, target_column, trainable_mask
from .labels import build_labels, sha256
from .tracking import jsonable, log_run

PROTOCOL_VERSION = 'stage3-partition-local-cold64-v2'
DATA_SHA256 = '72cab430f29f84957faeec038c6138891a07eb30b11443437608cc7c74269534'
FOLDS = [('2017-01-01', '2019-01-01'), ('2019-01-01', '2021-01-01'), ('2021-01-01', '2023-01-01')]


def load_config(path: Path) -> dict:
    from itertools import combinations
    path = Path(path)
    config = json.loads(path.read_text(encoding='utf-8'))
    for name in config.pop('arm_presets', []):
        preset = json.loads((path.parent / name).read_text(encoding='utf-8'))
        config['arms'].extend(preset.get('extra_arms', []))
        if preset.get('three_of_five'):
            template = preset['three_of_five']
            for days in combinations(range(5), 3):
                config['arms'].append({'name': 'cb-three-days-' + ''.join(map(str, days)), 'family': template['family'],
                    'params': template['params'], 'temporal': {'mode': 'refit', 'frequency': template['frequency'],
                                                             'diversity': 'three_of_five', 'weekdays': list(days)}})
        registry = {arm['name']: arm for arm in config['arms']}
        if preset.get('search_arm_names'):
            config['search_arms'] = [registry[n] for n in preset['search_arm_names']]
        if preset.get('temporal_search_arm_names'):
            config['temporal_search_arms'] = [registry[n] for n in preset['temporal_search_arm_names']]
    names = [a['name'] for a in config['arms']]
    if len(set(names)) != len(names) or any(Path(n).name != n or n in ('.', '..') for n in names):
        raise ValueError('duplicate or unsafe arm names')
    return config


def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def object_hash(obj) -> str:
    return hashlib.sha256(json.dumps(jsonable(obj), sort_keys=True, allow_nan=False).encode()).hexdigest()


def require_remote(runtime: dict) -> None:
    """Only allow training in the configured remote environment."""
    host, executable = runtime.get('hostname'), runtime.get('executable')
    if not runtime.get('authorized') or not host or not executable:
        raise RuntimeError('remote training requires director-authorized hostname and absolute venv executable')
    expected = Path(executable)
    current = Path(sys.executable)
    resolved = current.resolve()
    local_baseline = 'worktrees/CuML-baseline/.venv/Scripts/python.exe'
    if (not expected.is_absolute() or platform.node().casefold() != host.casefold()
            or resolved != expected.resolve() or sys.prefix == sys.base_prefix
            or platform.node().casefold() == runtime.get('forbidden_local_hostname', '').casefold()
            or current.match(local_baseline) or resolved.match(local_baseline)):
        raise RuntimeError('remote hostname/isolated interpreter guard mismatch')


def mature_train(frame: pd.DataFrame, horizon: str, cutoff) -> pd.DataFrame:
    check_horizon(horizon)
    cutoff = pd.Timestamp(cutoff)
    return frame.loc[trainable_mask(frame, cutoff, horizon) & frame.observation_time.lt(cutoff)].copy()


def row_ids(frame: pd.DataFrame) -> list[str]:
    return [hashlib.sha256(f'{ticker}|{pd.Timestamp(begin).isoformat()}'.encode()).hexdigest()
            for ticker, begin in zip(frame.ticker, frame.begin)]


def statistical_history_mask(frame, *, min_bars=1000, min_days=64):
    ordered = frame.sort_values(['ticker', 'begin'], kind='stable')
    bars = ordered.groupby('ticker', sort=False).cumcount()
    days = pd.Series(0, index=ordered.index, dtype=int)
    for _, group in ordered.groupby('ticker', sort=False):
        # Dense day rank counts completed observed dates STRICTLY BEFORE this day.
        days.loc[group.index] = group.begin.dt.normalize().rank(method='dense').astype(int) - 1
    return (bars.ge(min_bars) & days.ge(min_days)).reindex(frame.index)


def lock_cohort(frame: pd.DataFrame, horizon: str, start, end, *, graph_warmup=256, stat_warmup=1000):
    """Graph warm-up counts only rows inside this scored partition, before maturity filtering."""
    check_horizon(horizon)
    if graph_warmup < 0 or stat_warmup < 0:
        raise ValueError('warm-up must be nonnegative')
    ordered = frame.sort_values(['ticker', 'begin'], kind='stable')
    within = ordered.observation_time.ge(pd.Timestamp(start)) & ordered.observation_time.lt(pd.Timestamp(end))
    part = ordered.loc[within].copy()
    graph_ok = part.groupby('ticker', sort=False).cumcount().ge(graph_warmup)
    # Other causal statistical context may legitimately include past training rows.
    stat_ok = statistical_history_mask(ordered, min_bars=stat_warmup,
                                       min_days=64 if stat_warmup else 0).reindex(part.index)
    valid = trainable_mask(part, pd.Timestamp(end), horizon)
    mask = valid & graph_ok & stat_ok
    out = part.loc[mask].copy()
    out['row_id'] = row_ids(out)
    out['target'] = out[target_column(horizon)].astype(int)
    out['target_known_at'] = out[f'target_known_at_{horizon}']
    out['entry_price'] = out['close']
    out['exit_price'] = out[f'target_price_{horizon}']
    out['eligible'] = True
    if out.row_id.duplicated().any():
        raise ValueError('duplicate cohort IDs')
    return out, {'partition_rows': len(part), 'invalid_or_unmatured': int((~valid).sum()),
                 'graph_warmup': int((valid & ~graph_ok).sum()),
                 'stat_warmup': int((valid & graph_ok & ~stat_ok).sum()), 'common_rows': len(out)}


def prediction_table(cohort: pd.DataFrame, probabilities, case: str) -> pd.DataFrame:
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (len(cohort),):
        raise ValueError('prediction length differs from locked cohort; model-specific drop is forbidden')
    if not np.isfinite(p).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError('nonfinite or invalid probabilities on locked cohort')
    cols = ['row_id', 'ticker', 'begin', 'observation_time', 'target_known_at', 'target', 'entry_price', 'exit_price', 'eligible']
    return cohort[cols].assign(p_up=p, case=case, step_time=cohort['observation_time'])


def load_selection(data_path: Path, expected_sha=DATA_SHA256, *, selection_end='2025-01-01') -> pd.DataFrame:
    """Hash frozen bytes, but never materialize test rows or use their labels/calendar."""
    if sha256(data_path) != expected_sha:
        raise ValueError('frozen data SHA256 mismatch')
    import pyarrow.parquet as pq
    end = pd.Timestamp(selection_end)
    if end > pd.Timestamp('2025-01-01'):
        raise ValueError('selection cannot materialize test rows')
    raw = pq.read_table(data_path, filters=[('observation_time', '<', end)]).to_pandas()
    frame = prepare(raw)
    frame = frame.loc[frame.observation_time.lt(end)]
    labeled = build_labels(frame, as_of=end)
    return labeled.loc[~labeled.ticker.isin(['IMOEX', 'MOEXFN'])].reset_index(drop=True)

def scored_splits(config):
    inner = [(f'fold{i}', *edges) for i, edges in enumerate(FOLDS)]
    role = config.get('selection_role', 'comparison')
    if role == 'inner_search':
        return inner
    if role != 'comparison':
        raise ValueError('unknown study selection role')
    return inner + [('val', '2023-01-01', '2025-01-01')]


def protocol(config: dict, frame: pd.DataFrame) -> dict:
    horizons = config.get('horizons', ['1d', '1w'])
    result = {}
    for h in horizons:
        check_horizon(h)
        result[h] = {}
        for name, lo, hi in scored_splits(config):
            cohort, counts = lock_cohort(frame, h, lo, hi)
            if cohort.empty or cohort.target.nunique() < 2:
                raise ValueError(f'{h}/{name}: empty or single-class locked cohort')
            result[h][name] = {**counts, 'start': lo, 'end': hi,
                               'cohort_sha256': object_hash(cohort.row_id.tolist()),
                               'train_rows': len(mature_train(frame, h, lo)),
                               'full_baseline_rows': int((trainable_mask(frame, pd.Timestamp(hi), h)
                                                         & frame.observation_time.ge(pd.Timestamp(lo))
                                                         & frame.observation_time.lt(pd.Timestamp(hi))).sum())}
    return result


def preflight(config: dict, data_path: Path) -> dict:
    frame = load_selection(Path(data_path))
    return {'protocol_version': PROTOCOL_VERSION, 'data_sha256': DATA_SHA256,
            'config_sha256': object_hash(config), 'training_performed': False,
            'selection_rows': len(frame), 'cohorts': protocol(config, frame),
            'max_loaded_observation_time': str(frame.observation_time.max()),
            'test_rows_materialized': int(frame.observation_time.ge(pd.Timestamp('2025-01-01')).sum()),
            'filter_contract': 'Arrow observation_time < 2025-01-01; application rows, not compressed byte I/O',
            'family_arms': [a['name'] for a in config['arms']]}


def attach_features(raw: pd.DataFrame, transformed: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Keep immutable raw prices separate from potentially standardized close."""
    out = raw.drop(columns=features, errors='ignore').join(transformed[features])
    out['_s3_raw_close'] = raw['close']
    return out


def preprocessing_cutoff(arm: dict, train: pd.DataFrame, horizon: str, cutoff):
    family = arm['family']
    if family == 'graph_hybrid':
        return min(pd.Timestamp(cutoff), pd.Timestamp(arm['params']['encoder_cutoff']))
    if family in ('linear_return', 'arima', 'sarima', 'sarimax', 'exponential_smoothing'):
        # Freeze preprocessing/selector before the internal held-out mapper too.
        times = np.sort(train.observation_time.unique())
        return pd.Timestamp(times[int(.7 * len(times))])
    return pd.Timestamp(cutoff)


def fit_journal_summary(root: Path) -> dict:
    counts = {'training_attempted': False, 'training_performed': False,
              'fit_started': 0, 'fit_completed': 0, 'fit_failed': 0}
    for path in Path(root).rglob('fit-events.jsonl'):
        for line in path.read_text(encoding='utf-8').splitlines():
            event = json.loads(line)
            status = event['status']
            if status in ('started', 'completed', 'failed'):
                counts['fit_' + status] += 1
    counts['training_attempted'] = counts['fit_started'] > 0
    counts['training_performed'] = counts['fit_completed'] > 0
    return counts


def raise_for_failed_run(state: dict) -> None:
    if state['status'] != 'completed':
        raise RuntimeError(f"study {state['status']}; completed artifacts retained; inspect failures.json")


def run(config: dict, data_path: Path, output_dir: Path, *, runs_dir: Path, _reserved=False) -> Path:
    """Fixed configured arms with honest failure status and actual subfit events."""
    root = Path(output_dir)
    if not _reserved:
        root.mkdir(parents=True, exist_ok=True)  # rerun of the same unique root resumes interrupted work
    state = {'status': 'running', 'phase': 'guard', 'training_attempted': False,
             'training_performed': False, 'fit_started': 0, 'fit_completed': 0}
    save_json(root / 'lifecycle.json', state)
    try:
        require_remote(config.get('runtime', {}))
        threads = int(config.get('threads', 4))
        if threads < 1:
            raise ValueError('threads must be positive')
        # Sequential fits; no concurrent GPU fits or nested unbounded BLAS workers.
        for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
            os.environ[key] = str(threads)
        from threadpoolctl import threadpool_limits
        from .study_features import fit_transformer
        from .study_models import fit_model, load_model
        from .study_report import evaluate_predictions
        frame = load_selection(Path(data_path), selection_end='2023-01-01' if config.get('selection_role') == 'inner_search' else '2025-01-01')
        locked = protocol(config, frame)  # All scored IDs are fixed BEFORE the first fit.
        save_json(root / 'protocol.json', {'version': PROTOCOL_VERSION, 'data_sha256': DATA_SHA256,
                                          'config_sha256': object_hash(config), 'cohorts': locked})
        save_json(root / 'config.json', config)
        source = {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}
        save_json(root / 'source.json', {'files': source, 'sha256': object_hash(source)})
        failures, results = [], []
        for h in config.get('horizons', ['1d', '1w']):
            for split, lo, hi in scored_splits(config):
                cohort, _ = lock_cohort(frame, h, lo, hi)
                split_root = root / h / split
                split_root.mkdir(parents=True, exist_ok=True)
                cohort.to_csv(split_root / 'cohort.csv', index=False)
                train = mature_train(frame, h, lo)
                past = frame.loc[frame.observation_time.lt(pd.Timestamp(lo))]
                score = frame.loc[frame.observation_time.ge(pd.Timestamp(lo)) & frame.observation_time.lt(pd.Timestamp(hi))]
                # Transformer context is causal full selection prefix; graph scoring receives partition ONLY.
                context = frame.loc[frame.observation_time.lt(pd.Timestamp(hi))]
                feature_cache = {}
                for arm in config['arms']:
                    case = split_root / arm['name']
                    if (case / 'metrics.json').exists():
                        metrics = json.loads((case / 'metrics.json').read_text(encoding='utf-8'))
                        results.append({'horizon': h, 'split': split, 'case': arm['name'], **metrics['metrics']})
                        continue
                    if (case / 'failure.json').exists():
                        failure = json.loads((case / 'failure.json').read_text(encoding='utf-8'))
                        failure.setdefault('horizon', h)
                        failure.setdefault('split', split)
                        failure.setdefault('case', arm['name'])
                        failures.append(failure)
                        continue
                    if case.exists():
                        shutil.rmtree(case)  # interrupted partial case is not evidence; regenerate it
                    case.mkdir()
                    started = time.monotonic()
                    state.update(phase=f'{h}/{split}/{arm["name"]}')
                    save_json(root / 'lifecycle.json', state)
                    try:
                        arm_train, arm_context, arm_past = train, context, past
                        stat_state = None
                        feature_cutoff = preprocessing_cutoff(arm, arm_train, h, lo)
                        spec = {**config.get('features', {}), **arm.get('features', {}),
                                'cutoff': str(feature_cutoff), 'runtime': config['runtime'],
                                'events_path': str(case / 'fit-events.jsonl')}
                        if spec.get('matched_stat_rows') or spec.get('stat_forecasts'):
                            arm_train = arm_train.loc[statistical_history_mask(context).reindex(arm_train.index)]
                        if spec.get('stat_forecasts'):
                            from .study_stat_features import causal_stat_features, StatFeatureState
                            arm_context, _ = causal_stat_features(context, h, lo, spec['stat_forecasts'],
                                {'runtime': config['runtime'], 'events_path': str(case / 'fit-events.jsonl'),
                                 'cutoff': lo, 'threads': threads}, case / 'stat-features')
                            arm_past = arm_context.loc[past.index]
                            stat_state = StatFeatureState.load(case / 'stat-features')
                        save_json(case / 'training-population.json', {'rows': len(arm_train),
                            'row_ids_sha256': object_hash(row_ids(arm_train)),
                            'matched_stat_rows': bool(spec.get('matched_stat_rows') or spec.get('stat_forecasts'))})
                        cache_key = object_hash({k: v for k, v in spec.items() if k != 'events_path'})
                        if cache_key not in feature_cache:
                            from .study_features import cached_features
                            transformer, transformed = cached_features(arm_train, arm_context, spec, h,
                                config.get('features_cache_dir', root / 'feature-cache'), stat_state=stat_state)
                            feature_cache.clear()  # bounded one in-memory feature matrix; disk cache reused across trials
                            feature_cache[cache_key] = (transformer, transformed)
                        transformer, transformed = feature_cache[cache_key]
                        transformer.save(case / 'features.json')
                        train_x = transformed.loc[arm_train.index]
                        # Metadata/labels are retained without becoming predictor columns.
                        train_x = attach_features(arm_train, train_x, transformer.features)
                        score_x = attach_features(score, transformed.loc[score.index], transformer.features)
                        params = {**arm.get('params', {}), 'runtime': config['runtime'], 'cutoff': lo,
                                  'threads': threads, 'events_path': str(case / 'fit-events.jsonl'),
                                  'preprocessing_cutoff': str(feature_cutoff)}
                        if arm['family'] == 'graph_hybrid':
                            params['encoder_cutoff'] = str(feature_cutoff)
                        tolerance = 1e-6 if arm['family'].startswith(('rp_gcn', 'graph_hybrid')) else 1e-12
                        with threadpool_limits(limits=threads):
                            if arm.get('temporal', {}).get('mode', 'frozen') != 'frozen':
                                from .study_temporal import run_trajectory
                                p = run_trajectory(frame, cohort, arm, h, lo, hi, config, case / 'model')
                            else:
                                model = fit_model(arm['family'], train_x, transformer.features, h, params, None)
                                if arm['family'] in ('arima', 'sarima', 'sarimax', 'exponential_smoothing'):
                                    from .study_models import initialize_stat_coldstarts
                                    cold_context = attach_features(context, transformed, transformer.features)
                                    initialize_stat_coldstarts(model, cold_context, cohort, params)
                                model.save(case / 'model')
                                full_p = pd.Series(model.predict_proba(score_x), index=score_x.index)
                                p = full_p.loc[cohort.index].to_numpy()
                                reloaded = load_model(case / 'model')
                                from .study_features import load_features
                                reloaded_features = load_features(case / 'features.json')
                                raw_transformed = reloaded_features.transform(context)
                                replay_x = attach_features(score, raw_transformed.loc[score.index], reloaded_features.features)
                                replay_p = pd.Series(reloaded.predict_proba(replay_x), index=score.index).loc[cohort.index].to_numpy()
                                if not np.allclose(p, replay_p, rtol=0, atol=tolerance):
                                    raise ValueError('native reload prediction mismatch')
                        prediction_table(cohort, p, arm['name']).assign(base_fit_cutoff=lo,
                            preprocessing_cutoff=str(feature_cutoff)).to_csv(case / 'predictions.csv', index=False)
                        metrics = evaluate_predictions(case / 'predictions.csv', config.get('policies', [{}]))
                        save_json(case / 'metrics.json', metrics)
                        log_run(arm['family'], h, 'val' if split == 'val' else 'cv', metrics['metrics'],
                                params=arm, data_version=DATA_SHA256, features=transformer.features,
                                duration_sec=time.monotonic() - started, runs_dir=runs_dir,
                                extra={'protocol': PROTOCOL_VERSION, 'split': split, 'artifact': str(case),
                                       'cohort_sha256': locked[h][split]['cohort_sha256'], 'reload_tolerance': tolerance})
                        results.append({'horizon': h, 'split': split, 'case': arm['name'], **metrics['metrics']})
                    except Exception as error:
                        failure = {'horizon': h, 'split': split, 'case': arm['name'], 'error': repr(error),
                                   'traceback': traceback.format_exc()[-4000:],
                                   'duration_sec': time.monotonic() - started}
                        failures.append(failure)
                        save_json(case / 'failure.json', failure)
                        save_json(root / 'failures.json', {'failures': failures})
                    finally:
                        state.update(fit_journal_summary(root))
                        save_json(root / 'lifecycle.json', state)
        save_json(root / 'results.json', {'results': results, 'failures': failures,
                                         'selection': 'fixed-arm results; HPO/overall champion not yet executed'})
        state.update(status='failed' if failures else 'completed', phase='fixed-arm-comparison')
        save_json(root / 'lifecycle.json', state)
        raise_for_failed_run(state)
        return root
    except Exception as error:
        state.update(fit_journal_summary(root))
        state.update(status='failed', error=repr(error))
        save_json(root / 'lifecycle.json', state)
        raise
