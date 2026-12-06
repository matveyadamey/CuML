"""Finite staged train-only TPE search and durable fold/trial failure ledger.

Each trial is a normal immutable stage3 inner-only run. Validation is not loaded
into trial DataFrames and never participates in the objective.
"""
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import sha256
from .metrics import compute_metrics
from .study import DATA_SHA256, PROTOCOL_VERSION, fit_journal_summary, object_hash, require_remote, run, save_json


def finite_auc(metrics):
    value = metrics.get('roc_auc')
    if value is None or not np.isfinite(value):
        raise ValueError('undefined ROC-AUC cannot enter model selection')
    return float(value)


def choose_winner(candidates):
    eligible = [r for r in candidates if r.get('seed', 42) == 42 and r.get('roc_auc') is not None and np.isfinite(r['roc_auc'])]
    if not eligible:
        raise ValueError('no finite primaryseed42 candidate')
    best = max(r['roc_auc'] for r in eligible)
    ties = [r for r in eligible if best - r['roc_auc'] <= 1e-6]
    return min(ties, key=lambda r: (r['complexity'], r['registry_order']))


class TrialLedger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS trials (study TEXT, trial INTEGER, payload TEXT NOT NULL, PRIMARY KEY(study,trial))')

    def _put(self, study, trial, payload):
        with sqlite3.connect(self.path) as db:
            db.execute('INSERT OR REPLACE INTO trials VALUES (?,?,?)', (study, trial, json.dumps(payload, allow_nan=False)))

    def start(self, study, trial, params):
        self._put(study, trial, {'study': study, 'trial': trial, 'params': params, 'status': 'running', 'folds': [], 'started_ns': time.time_ns()})

    def read(self, study, trial):
        with sqlite3.connect(self.path) as db:
            row = db.execute('SELECT payload FROM trials WHERE study=? AND trial=?', (study, trial)).fetchone()
        if row is None:
            raise KeyError((study, trial))
        return json.loads(row[0])

    def fold(self, study, trial, fold, *, rows, duration, metrics, error=None):
        payload = self.read(study, trial)
        payload['folds'].append({'fold': fold, 'rows': rows, 'duration_sec': duration, 'metrics': metrics, 'error': error})
        self._put(study, trial, payload)

    def finish(self, study, trial, status, **extra):
        payload = self.read(study, trial)
        payload.update(status=status, finished_ns=time.time_ns(), **extra)
        self._put(study, trial, payload)


def suggest_params(trial, family):
    if family in ('logistic', 'logistic_smooth'):
        result = {'C': trial.suggest_float('C', .001, 1000, log=True),
                  'l1_ratio': trial.suggest_categorical('l1_ratio', [0., .5, 1.])}
        if family == 'logistic_smooth':
            result.update(l2=trial.suggest_float('l2', .001, 100, log=True), smooth=trial.suggest_float('smooth', .001, 100, log=True))
        return result
    if family == 'linear_return':
        return {'alpha': trial.suggest_float('alpha', .001, 1000, log=True)}
    if family in ('catboost', 'lightgbm', 'xgboost'):
        trees = trial.suggest_int('trees', 25, 2000)
        depth = trial.suggest_int('depth', 2, 8)
        return {('iterations' if family == 'catboost' else 'n_estimators'): trees,
                ('depth' if family == 'catboost' else 'max_depth'): depth,
                'learning_rate': trial.suggest_float('learning_rate', .01, .2, log=True)}
    if family in ('arima', 'sarima', 'sarimax'):
        result = {'order': [trial.suggest_int('p', 0, 3), trial.suggest_int('d', 0, 1), trial.suggest_int('q', 0, 3)]}
        if family != 'arima':
            result['seasonal_order'] = [trial.suggest_int('P', 0, 1), 0, trial.suggest_int('Q', 0, 1)]
        return result
    if family == 'exponential_smoothing':
        return {'trend': trial.suggest_categorical('trend', [True, False])}
    if family in ('rp_gcn', 'graph_hybrid'):
        return {'window': trial.suggest_categorical('window', [64, 128, 256]),
                'delay': trial.suggest_categorical('delay', [1, 2, 4]),
                'quantile': trial.suggest_categorical('quantile', [.1, .2, .3]),
                'adjacency': trial.suggest_categorical('adjacency', ['binary', 'weighted']),
                'embedding_dim': trial.suggest_categorical('embedding_dim', [16, 32, 64]),
                'learning_rate': trial.suggest_float('learning_rate', .0001, .01, log=True)}
    raise ValueError(f'no declared search space for {family}')


def parameter_complexity(family, params):
    if family in ('catboost', 'lightgbm', 'xgboost'):
        return int(params.get('iterations', params.get('n_estimators', 1000))) * 2 ** int(params.get('depth', params.get('max_depth', 6)))
    if family.startswith(('rp_gcn', 'graph_hybrid')):
        return int(params.get('embedding_dim', 32)) ** 2 * int(params.get('window', 128))
    if 'order' in params:
        return sum(params['order']) + sum(params.get('seasonal_order', []))
    return 1 / max(float(params.get('alpha', 1 / float(params.get('C', 1)))), 1e-12)


def pooled_trial(root, horizon, arm_name, ledger, study_name, trial_number):
    frames, errors = [], []
    for i in range(3):
        case = Path(root) / horizon / f'fold{i}' / arm_name
        prediction = case / 'predictions.csv'
        elapsed = 0.
        events = case / 'fit-events.jsonl'
        if events.exists():
            elapsed = sum(json.loads(line).get('duration_sec', 0.) for line in events.read_text().splitlines())
        if prediction.exists():
            frame = pd.read_csv(prediction)
            metrics = compute_metrics(frame.target.to_numpy(), frame.p_up.to_numpy())
            finite_auc(metrics)
            frames.append(frame)
            ledger.fold(study_name, trial_number, i, rows=len(frame), duration=elapsed, metrics=metrics)
        else:
            failure = json.loads((case / 'failure.json').read_text()) if (case / 'failure.json').exists() else {'error': 'fold not reached'}
            errors.append(failure['error'])
            cohort = Path(root) / horizon / f'fold{i}' / 'cohort.csv'
            rows = len(pd.read_csv(cohort)) if cohort.exists() else 0
            ledger.fold(study_name, trial_number, i, rows=rows, duration=elapsed, metrics=None, error=failure['error'])
    if errors:
        raise RuntimeError('; '.join(errors))
    merged = pd.concat(frames, ignore_index=True)
    if merged.row_id.duplicated().any():
        raise ValueError('inner fold rows overlap')
    return finite_auc(compute_metrics(merged.target.to_numpy(), merged.p_up.to_numpy()))


def search_identity(config):
    return {'config_sha256': object_hash(config), 'data_sha256': DATA_SHA256,
            'protocol': PROTOCOL_VERSION,
            'source_sha256': object_hash({p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')})}


def validate_search_identity(root, config, data_path=None):
    expected = search_identity(config)
    if json.loads((Path(root) / 'identity.json').read_text(encoding='utf-8')) != expected:
        raise ValueError('search identity/source/data/config/protocol mismatch')
    if data_path is not None and sha256(Path(data_path)) != expected['data_sha256']:
        raise ValueError('search input data identity mismatch')
    return expected


def final_candidates(root, config, horizon):
    """Recompute every eligible candidate from the SAME saved locked predictions."""
    from .study_report import evaluate_predictions
    root = Path(root)
    registry = {arm['name']: arm for arm in config['arms']}
    candidates = []
    reference = None
    canonical = ['row_id', 'ticker', 'begin', 'observation_time', 'target_known_at',
                 'target', 'entry_price', 'exit_price', 'eligible']

    def candidate(case, prediction, seed, complexity, order, checkpoint):
        nonlocal reference
        path = (root / prediction).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('candidate artifact escapes study root')
        frame = pd.read_csv(path)
        if reference is None:
            reference = frame[canonical].copy()
        else:
            try:
                pd.testing.assert_frame_equal(reference, frame[canonical], check_dtype=False)
            except AssertionError as error:
                raise ValueError('candidate differs from locked prediction cohort') from error
        measured = evaluate_predictions(path, config.get('policies', [{}]))
        checkpoint = {**checkpoint, 'prediction_sha256': measured['prediction_sha256'],
                      'cohort_sha256': object_hash(frame.row_id.tolist())}
        candidates.append({'case': case, 'horizon': horizon, 'split': 'val', 'seed': seed,
                           'complexity': complexity, 'registry_order': order,
                           'prediction_artifact': prediction, 'checkpoint': checkpoint, **measured['metrics']})

    def member(name):
        return {'arm': name, 'model': f'{horizon}/val/{name}/model',
                'features': f'{horizon}/val/{name}/features.json'}

    primary = {}
    for order, arm in enumerate(config['arms']):
        selection = arm.get('inner_selection', {})
        complexity = selection.get('complexity', parameter_complexity(arm['family'], arm.get('params', {})))
        position = selection.get('registry_order', order)
        seed = arm.get('params', {}).get('seed', 42)
        candidate(arm['name'], f'{horizon}/val/{arm["name"]}/predictions.csv', seed, complexity, position,
                  {'kind': 'raw', 'members': [member(arm['name'])]})
        if seed == 42:
            primary[arm['name']] = (complexity, position)
    manifest_path = root / 'calibration' / 'manifest.json'
    if manifest_path.exists():
        variants = json.loads(manifest_path.read_text(encoding='utf-8'))['variants']
        for variant in variants:
            if variant['horizon'] != horizon:
                continue
            arm, method = variant['arm'], variant['method']
            artifact = Path(variant['artifact']).as_posix()
            if arm == 'heterogeneous':
                names = variant.get('members', [])
                if not names or not set(names).issubset(primary):
                    raise ValueError('heterogeneous candidate lacks actual primaryseed42 member provenance')
                complexity = sum(primary[n][0] for n in names)
                order = len(registry) + ('mean', 'stack', 'reliability_gate').index(method)
                checkpoint = {'kind': 'heterogeneous', 'method': method,
                              'members': [member(n) for n in names], 'meta': artifact + '/meta.json'}
            else:
                if arm not in primary or method == 'raw' or not variant.get('chosen_on_audit', False):
                    continue
                complexity, order = primary[arm]
                checkpoint = {'kind': 'calibrated', 'method': method, 'members': [member(arm)],
                              'calibrator': artifact + '/calibrator.json', 'chosen_on_audit': True,
                              'audit': variant.get('audit', [])}
            candidate(arm + '/' + method, artifact + '/predictions.csv', 42, complexity, order, checkpoint)
    return candidates


def run_search(config, data_path, output, *, runs_dir, resume=False, stage2=False, _reserved=False):
    require_remote(config.get('runtime', {}))
    import optuna
    root = Path(output)
    identity = search_identity(config)
    if resume:
        validate_search_identity(root, config, data_path)
    else:
        if not _reserved:
            root.mkdir(parents=True, exist_ok=False)
        save_json(root / 'identity.json', identity)
        save_json(root / 'config.json', config)
    # Separate database transaction is a process-scoped exclusive scheduler lease;
    # OS closes/relinquishes it after crash. No concurrent GPU fits/SQLite writers.
    with sqlite3.connect(root / 'scheduler-lock.sqlite', timeout=1) as lease:
        lease.execute('CREATE TABLE IF NOT EXISTS lease (id INTEGER)')
        lease.execute('BEGIN EXCLUSIVE')
        ledger = TrialLedger(root / 'ledger.sqlite')
        save_json(root / 'lifecycle.json', {'status': 'running', 'phase': 'inner-search', **fit_journal_summary(root)})
        selected = []
        stage2_eligible = set()
        if stage2:
            prior = json.loads((root / 'selected.json').read_text())['selection']
            grouped = {}
            for entry in prior:
                grouped.setdefault((entry['horizon'], entry['family']), []).append(entry)
            for entries in grouped.values():
                for entry in sorted(entries, key=lambda x: -x['inner_roc_auc'])[:2]:
                    stage2_eligible.add((entry['horizon'], entry['arm']))
        try:
            for horizon in config.get('horizons', ['1d', '1w']):
                # Explicit search-arm registry avoids repeated same-family spaces
                # unless different declared ablation/representation arms require it.
                for order, arm in enumerate(config.get('search_arms', config['arms'])):
                    name = f'{horizon}/{arm["name"]}'
                    study = optuna.create_study(study_name=name, storage='sqlite:///' + (root / 'optuna.sqlite').resolve().as_posix(),
                        direction='maximize', sampler=optuna.samplers.TPESampler(seed=42), load_if_exists=resume)
                    # No other worker can own RUNNING trials while exclusive lease held.
                    for trial in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
                        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
                        try:
                            ledger.finish(name, trial.number, 'interrupted', error='previous process ended before trial completion')
                        except KeyError:
                            pass
                    def objective(trial):
                        params = {**arm.get('params', {}), **suggest_params(trial, arm['family']), 'seed': 42}
                        trial_arm = {**arm, 'params': params}
                        child = root / 'trials' / horizon / arm['name'] / f'trial-{trial.number:05d}'
                        ledger.start(name, trial.number, params)
                        trial.set_user_attr('artifact', str(child))
                        started = time.monotonic()
                        error = None
                        try:
                            trial_config = {**config, 'horizons': [horizon], 'arms': [trial_arm], 'selection_role': 'inner_search',
                                            'features_cache_dir': str(root / 'feature-cache')}
                            try:
                                run(trial_config, data_path, child, runs_dir=runs_dir)
                            except Exception as failed:
                                error = failed
                            score = pooled_trial(child, horizon, arm['name'], ledger, name, trial.number)
                            if error is not None:
                                raise error
                            trial.set_user_attr('effective_params', params)
                            trial.set_user_attr('complexity', parameter_complexity(arm['family'], params))
                            ledger.finish(name, trial.number, 'completed', objective=score, duration_sec=time.monotonic() - started,
                                          lifecycle=fit_journal_summary(child))
                            return score
                        except Exception as failed:
                            ledger.finish(name, trial.number, 'failed', error=repr(failed), duration_sec=time.monotonic() - started,
                                          lifecycle=fit_journal_summary(child))
                            raise RuntimeError(repr(failed)) from failed
                    initial = int(config.get('hpo', {}).get('stage1_trials', 20))
                    additional = int(config.get('hpo', {}).get('stage2_trials', 20))
                    if initial < 1 or additional < 0:
                        raise ValueError('finite positive stage1/nonnegative stage2 budgets required')
                    target = initial
                    if stage2 and (horizon, arm['name']) in stage2_eligible:
                        measured = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None and np.isfinite(t.value)]
                        if measured and max(t.value for t in measured) > measured[0].value + 1e-6:
                            target += additional
                    study.optimize(objective, n_trials=max(0, target - len(study.trials)), n_jobs=1, catch=(RuntimeError,))
                    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None and np.isfinite(t.value)]
                    if not complete:
                        raise RuntimeError(f'{name}: all real family trials failed; not a measured negative result')
                    best = max(complete, key=lambda t: t.value)
                    selected.append({'horizon': horizon, 'arm': arm['name'], 'family': arm['family'],
                                     'params': best.user_attrs['effective_params'], 'trial': best.number,
                                     'inner_roc_auc': best.value, 'complexity': best.user_attrs['complexity'], 'registry_order': order})
            save_json(root / 'selected.json', {'selection': selected, 'criterion': 'pooled inner ROC-AUC only',
                'test_loaded': False, 'val_loaded_for_hpo': False, 'stage2_executed': stage2,
                'stage2_rule': 'top2 arm configurations per family/horizon with measured inner improvement over first completed trial receive declared additional budget'})
            save_json(root / 'lifecycle.json', {'status': 'completed', 'phase': 'inner-search', **fit_journal_summary(root)})
            return root
        except Exception as error:
            save_json(root / 'lifecycle.json', {'status': 'failed', 'phase': 'inner-search', 'error': repr(error), **fit_journal_summary(root)})
            raise


def run_finalists(config, data_path, output, *, search_dir, runs_dir, _reserved=False):
    """Full mature-train representative per class plus top3 multi-seed finalists."""
    require_remote(config.get('runtime', {}))
    search_root = Path(search_dir)
    validate_search_identity(search_root, config, data_path)
    if json.loads((search_root / 'lifecycle.json').read_text())['status'] != 'completed':
        raise ValueError('finalists require completed inner search')
    selections = json.loads((search_root / 'selected.json').read_text())['selection']
    registry = {a['name']: a for a in config.get('search_arms', config['arms'])}
    root = Path(output)
    if not _reserved:
        root.mkdir(parents=True, exist_ok=False)
    save_json(root / 'lifecycle.json', {'status': 'running', 'phase': 'finalists', **fit_journal_summary(root)})
    runs = []
    try:
        for horizon in config.get('horizons', ['1d', '1w']):
            family_best = {}
            for record in [r for r in selections if r['horizon'] == horizon]:
                old = family_best.get(record['family'])
                if old is None or (-record['inner_roc_auc'], record['complexity'], record['registry_order']) < (-old['inner_roc_auc'], old['complexity'], old['registry_order']):
                    family_best[record['family']] = record
            representatives = list(family_best.values())
            top = {r['family'] for r in sorted(representatives, key=lambda x: -x['inner_roc_auc'])[:3]}
            arms = []
            for record in representatives:
                for seed in ([42, 1729, 2026] if record['family'] in top else [42]):
                    template = registry[record['arm']]
                    arms.append({**template, 'name': f"{record['family']}-selected-seed{seed}",
                                 'params': {**record['params'], 'seed': seed}, 'inner_selection': record})
            references = [a for a in config['arms'] if a['name'].startswith('baseline-reference')]
            final_config = {**config, 'horizons': [horizon], 'selection_role': 'comparison', 'arms': references + arms}
            child = root / horizon
            run(final_config, data_path, child, runs_dir=runs_dir)
            calibrate_artifacts(child, final_config)
            candidates = final_candidates(child, final_config, horizon)
            save_json(child / 'primary-selection.json', {'winner': choose_winner(candidates), 'candidates': candidates,
                'rule': 'finite val ROC-AUC primaryseed42; tolerance1e-6 then inner-selected complexity then registry order',
                'calibration_selection': 'see calibration/manifest.json; calibrators selected on inner audit, never fitted on validation'})
            runs.append({'horizon': horizon, 'run': str(child.relative_to(root))})
        save_json(root / 'manifest.json', {'runs': runs, 'research_role': 'selected family final fits, actual artifacts only'})
        save_json(root / 'lifecycle.json', {'status': 'completed', 'phase': 'finalists', **fit_journal_summary(root)})
        return root
    except Exception as error:
        save_json(root / 'lifecycle.json', {'status': 'failed', 'phase': 'finalists', 'error': repr(error), **fit_journal_summary(root)})
        raise


def calibrate_artifacts(root, config):
    """Fit on2019-2021 OOF, choose on2021-2023 audit, finalize on train OOF."""
    from .study_report import evaluate_predictions
    from .study_temporal import fit_probability_map, load_map, fit_meta, meta_predict
    root = Path(root)
    destination = root / 'calibration'
    destination.mkdir(exist_ok=False)
    manifest = []
    for horizon in config.get('horizons', ['1d', '1w']):
        primary_arms = [a for a in config['arms'] if a.get('params', {}).get('seed', 42) == 42]
        for arm in primary_arms:
            frames = {split: pd.read_csv(root / horizon / split / arm['name'] / 'predictions.csv') for split in ('fold0', 'fold1', 'fold2', 'val')}
            params = {**arm.get('params', {}), 'runtime': config['runtime'], 'horizon': horizon,
                      'events_path': str(destination / horizon / arm['name'] / 'fit-events.jsonl')}
            audits = []
            for method in ('raw', 'platt', 'isotonic'):
                state = fit_probability_map(frames['fold1'], method, '2021-01-01', params)
                audit = frames['fold2'].copy()
                audit['p_up'] = state.predict(audit.p_up)
                metrics = compute_metrics(audit.target.to_numpy(), audit.p_up.to_numpy())
                audits.append({'method': method, **metrics})
            finite = [a for a in audits if a['roc_auc'] is not None and np.isfinite(a['roc_auc'])]
            best_auc = max(a['roc_auc'] for a in finite)
            chosen = min([a for a in finite if best_auc - a['roc_auc'] <= 1e-6], key=lambda a: (a['brier'], a['log_loss'], ('raw', 'platt', 'isotonic').index(a['method'])))
            for method in ('raw', 'platt', 'isotonic'):
                path = destination / horizon / arm['name'] / method
                path.mkdir(parents=True, exist_ok=False)
                state = fit_probability_map(pd.concat([frames[s] for s in ('fold0', 'fold1', 'fold2')]), method, '2023-01-01', params)
                state.save(path / 'calibrator.json')
                validation = frames['val'].copy()
                validation['p_up'] = state.predict(validation.p_up)
                validation.to_csv(path / 'predictions.csv', index=False)
                reloaded = load_map(path / 'calibrator.json').predict(frames['val'].p_up)
                if not np.allclose(validation.p_up, reloaded, atol=1e-12, rtol=0):
                    raise ValueError('calibrator native JSON reload mismatch')
                metrics = evaluate_predictions(path / 'predictions.csv', config.get('policies', [{}]))
                save_json(path / 'metrics.json', metrics)
                manifest.append({'horizon': horizon, 'arm': arm['name'], 'method': method, 'chosen_on_audit': method == chosen['method'],
                                 'audit': audits, 'artifact': str(path.relative_to(root)), 'metrics': metrics['metrics'],
                                 'base_model': str((root / horizon / 'val' / arm['name'] / 'model').relative_to(root))})
        # Genuine heterogeneous OOF average/stack and reliability gate on same IDs.
        if len(primary_arms) >= 2:
            merged = {}
            names = [a['name'] for a in primary_arms]
            columns = [f'member_{i}' for i in range(len(names))]
            for split in ('fold1', 'fold2', 'val'):
                base = pd.read_csv(root / horizon / split / names[0] / 'predictions.csv')
                for name, column in zip(names, columns):
                    other = pd.read_csv(root / horizon / split / name / 'predictions.csv')
                    if base.row_id.tolist() != other.row_id.tolist() or base.target.tolist() != other.target.tolist():
                        raise ValueError('heterogeneous OOF cohort/labels differ')
                    base[column] = other.p_up.to_numpy()
                merged[split] = base
            params = {'runtime': config['runtime'], 'horizon': horizon,
                      'events_path': str(destination / horizon / 'heterogeneous' / 'fit-events.jsonl')}
            meta = fit_meta(pd.concat([merged['fold1'], merged['fold2']]), columns, '2023-01-01', params)
            gate = fit_meta(pd.concat([merged['fold1'], merged['fold2']]), columns, '2023-01-01', params, gate=True)
            for name in ('mean', 'stack', 'reliability_gate'):
                path = destination / horizon / 'heterogeneous' / name
                path.mkdir(parents=True, exist_ok=False)
                frame = merged['val'].copy()
                if name == 'mean':
                    frame['p_up'] = frame[columns].mean(axis=1)
                elif name == 'stack':
                    frame['p_up'] = meta_predict(meta, frame)
                else:
                    reliability = meta_predict(gate, frame)
                    frame['p_up'] = np.where(frame.p_up.ge(.5), reliability, 1 - reliability)
                frame.to_csv(path / 'predictions.csv', index=False)
                save_json(path / 'meta.json', {'stack': meta, 'reliability_gate': gate, 'members': names})
                metrics = evaluate_predictions(path / 'predictions.csv', config.get('policies', [{}]))
                save_json(path / 'metrics.json', metrics)
                manifest.append({'horizon': horizon, 'arm': 'heterogeneous', 'method': name, 'members': names,
                                 'artifact': str(path.relative_to(root)), 'metrics': metrics['metrics']})
    save_json(destination / 'manifest.json', {'variants': manifest, 'selection_fit_on_validation': False})


def run_temporal_search(config, data_path, output, *, runs_dir, search_dir=None, _reserved=False):
    """Exactly the declared finite temporal grid, scored only on shared inner folds."""
    require_remote(config.get('runtime', {}))
    arms = config['temporal_search_arms']
    if len(arms) != int(config.get('hpo', {}).get('temporal_configs', 12)):
        raise ValueError('temporal grid size differs from declared finite budget')
    if search_dir is not None:
        selected = json.loads((Path(search_dir) / 'selected.json').read_text())['selection']
        resolved = []
        for arm in arms:
            candidates = [s for s in selected if s['family'] == arm['family']]
            if not candidates:
                raise ValueError('temporal representative lacks completed family HPO')
            # Horizon-specific winning settings are resolved separately below.
            resolved.append(arm)
        arms = resolved
    root = Path(output)
    if not _reserved:
        root.mkdir(parents=True, exist_ok=False)
    save_json(root / 'lifecycle.json', {'status': 'running', 'phase': 'temporal-inner-search', **fit_journal_summary(root)})
    chosen, children = [], []
    try:
        for horizon in config.get('horizons', ['1d', '1w']):
            actual = []
            for arm in arms:
                params = arm.get('params', {})
                if search_dir is not None:
                    same = [s for s in selected if s['family'] == arm['family'] and s['horizon'] == horizon]
                    best = max(same, key=lambda x: x['inner_roc_auc'])
                    params = {**best['params'], **{k: v for k, v in params.items() if k == 'recency_multiplier'}}
                actual.append({**arm, 'params': params})
            child = root / horizon
            inner = {**config, 'horizons': [horizon], 'selection_role': 'inner_search', 'arms': actual}
            run(inner, data_path, child, runs_dir=runs_dir)
            scores = []
            for order, arm in enumerate(actual):
                frames = [pd.read_csv(child / horizon / f'fold{i}' / arm['name'] / 'predictions.csv') for i in range(3)]
                pooled = pd.concat(frames)
                score = finite_auc(compute_metrics(pooled.target.to_numpy(), pooled.p_up.to_numpy()))
                scores.append({'case': arm['name'], 'roc_auc': score, 'seed': 42,
                               'complexity': parameter_complexity(arm['family'], arm['params']), 'registry_order': order})
            chosen.append({'horizon': horizon, 'winner': choose_winner(scores), 'inner_candidates': scores})
            save_json(child / 'final-config.json', {**config, 'horizons': [horizon], 'selection_role': 'comparison', 'arms': actual})
            children.append({'horizon': horizon, 'run': str(child.relative_to(root)), 'final_config': str((child / 'final-config.json').relative_to(root))})
        save_json(root / 'selected.json', {'selection': chosen, 'runs': children, 'objective': 'pooled inner ROC-AUC only'})
        save_json(root / 'lifecycle.json', {'status': 'completed', 'phase': 'temporal-inner-search', **fit_journal_summary(root)})
        return root
    except Exception as error:
        save_json(root / 'lifecycle.json', {'status': 'failed', 'phase': 'temporal-inner-search', 'error': repr(error), **fit_journal_summary(root)})
        raise
