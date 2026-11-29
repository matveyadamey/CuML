"""One reproducible CatBoost experiment. Import/preflight never fits an estimator."""
from dataclasses import asdict
from functools import partial
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .anomalies import AnomalyCleaner, AnomalyDetectors, CLEAN_FEATURES, anomaly_features, anomaly_type
from .data import feature_columns, load_dataset, trainable_mask
from .eda import prepare_eda_features
from .labels import build_labels
from .metrics import compute_metrics
from .online import OnlineModel
from .pretrain import pretrain
from .profit import TradingPolicy, evaluate_profit
from .scheduler import Scheduler
from .tracking import log_run
from .validation import validate

INDEX_TICKERS = {'IMOEX', 'MOEXFN'}


def _json(value):
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    return value


def _save_json(path, value):
    Path(path).write_text(json.dumps(_json(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def _sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _check_config(config, allow_test):
    start, end = pd.Timestamp(config['start']), pd.Timestamp(config['end'])
    if start.tzinfo is not None:
        start = start.tz_convert('Europe/Moscow').tz_localize(None)
    if end.tzinfo is not None:
        end = end.tz_convert('Europe/Moscow').tz_localize(None)
    if pd.isna(start) or pd.isna(end) or start >= end:
        raise ValueError('Expected start < end')
    split = config.get('split', 'val')
    if split == 'val' and not (pd.Timestamp('2023-01-01') <= start < end <= pd.Timestamp('2025-01-01')):
        raise ValueError('val must stay inside 2023-2024; use explicit test mode for later dates')
    if split == 'cv' and end > pd.Timestamp('2023-01-01'):
        raise ValueError('cv must remain inside train, before 2023')
    if split == 'test' and (not allow_test or start < pd.Timestamp('2025-01-01')):
        raise ValueError('test requires --allow-test and starts in 2025 or later')
    if split not in ('cv', 'val', 'test'):
        raise ValueError('Unknown split')
    for name, allowed in [('horizons', {'1d', '1w'}), ('feature_sets', {'base', 'base+eda'}),
                          ('anomaly_methods', {'keep', 'winsorized'})]:
        values = config[name]
        if not isinstance(values, list) or not values or len(set(values)) != len(values) or not set(values) <= allowed:
            raise ValueError(f'Invalid {name}')
    mode = config.get('mode', 'frozen')
    if mode not in ('frozen', 'retrain', 'adaptive'):
        raise ValueError('mode must be frozen, retrain or adaptive')
    if mode != 'frozen' and config['anomaly_methods'] != ['keep']:
        raise ValueError('Winsorization comparison uses frozen models; use anomaly_methods=[keep] for adaptive/retrain')
    window = config.get('train_window_months')
    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window <= 0):
        raise ValueError('train_window_months must be positive or null')
    if config.get('online_mode', 'recalibrate') not in ('recalibrate', 'append'):
        raise ValueError('CatBoost online_mode must be recalibrate or append')
    TradingPolicy(**config.get('trading_policy', {}))
    return start, end


def _prepare(config, data_path, *, with_eda, allow_test):
    start, end = _check_config(config, allow_test)
    path = Path(data_path).resolve()
    if not path.is_file() or path.suffix.lower() != '.parquet':
        raise ValueError('Pass the master Parquet file, not a ZIP or directory')
    data = load_dataset('full', data_path=path)
    stored_targets = [c for c in data if c.startswith('target_')]
    if stored_targets:
        # Exported targets are for team consumers. Rebuild them under this run's
        # exact cutoff so no target from a later reporting period is reused.
        data = data.drop(columns=stored_targets)
    source_cutoff = data['observation_time'].max()
    # The closing candle observed exactly at end can settle an earlier target.
    # It is context only: evaluation predictions still use observation_time < end.
    data = data.loc[data['observation_time'] <= end].copy()
    if data.empty:
        raise ValueError('No history before the requested evaluation end')
    required = {'ticker', 'begin', 'observation_time', 'open', 'high', 'low', 'close', 'volume', 'return_1h'}
    missing = required - set(data)
    if missing:
        raise ValueError(f'Dataset is missing {sorted(missing)}')
    cutoff = min(end, source_cutoff)
    data = build_labels(data, horizons=tuple(config['horizons']), as_of=cutoff)
    data = data.loc[~data['ticker'].isin(INDEX_TICKERS)].reset_index(drop=True)
    base_features = feature_columns(data)
    eda_features = []
    if with_eda and 'base+eda' in config['feature_sets']:
        data, eda_features = prepare_eda_features(data)
    if not base_features:
        raise ValueError('No numeric model features')
    scheduler = Scheduler(
        retrain_every=None if config.get('mode', 'frozen') == 'frozen' else pd.DateOffset(months=2),
        pretrain_window=None if config.get('train_window_months') is None else pd.DateOffset(months=config['train_window_months']),
        update_every=pd.Timedelta(days=1) if config.get('mode') == 'adaptive' else None,
    )
    fit_cutoff = _initial_fit_cutoff(config, start)
    counts = {}
    for horizon in config['horizons']:
        train = _training_frame(data, fit_cutoff, horizon, scheduler)
        evaluation = data.loc[(data['observation_time'] >= start) & (data['observation_time'] < end)]
        if len(train) == 0 or train[f'target_dir_{horizon}'].nunique() < 2:
            raise ValueError(f'{horizon}: initial training window needs both mature classes')
        if evaluation.empty:
            raise ValueError(f'{horizon}: no evaluation observations')
        counts[horizon] = {'initial_train_rows': len(train), 'evaluation_rows': len(evaluation),
                           'mature_evaluation_rows': int(((evaluation[f'target_status_{horizon}'] == 'OK') & (evaluation[f'target_known_at_{horizon}'] <= end)).sum())}
    manifest = {'input': str(path), 'data_sha256': _sha256(path),
                'period': {'start': str(start), 'end': str(end), 'split': config.get('split', 'val')},
                'base_features': base_features, 'eda_features': eda_features, 'counts': counts,
                'regenerated_stored_targets': bool(stored_targets),
                'initial_train_cutoff': str(fit_cutoff),
                'versions': {p: importlib.metadata.version(p) for p in ('numpy', 'pandas', 'pyarrow', 'catboost', 'scikit-learn')},
                'config': config, 'training_performed': False}
    return data, scheduler, manifest


def _initial_fit_cutoff(config, start):
    if config.get('mode', 'frozen') == 'frozen' and config.get('split', 'val') in ('val', 'test'):
        return pd.Timestamp('2023-01-01')
    return start


def _training_frame(data, start, horizon, scheduler):
    mask = trainable_mask(data, start, horizon)
    if scheduler.pretrain_window is not None:
        mask &= data['observation_time'] >= start - scheduler.pretrain_window
    return data.loc[mask]


def preflight(config: dict, data_path: str | Path, *, allow_test=False) -> dict:
    """Check contracts, labels and dependencies, without feature fitting or training."""
    _, _, manifest = _prepare(config, data_path, with_eda=False, allow_test=allow_test)
    manifest['status'] = 'preflight_only_no_training'
    manifest['eda_status'] = 'safe feature API imported; full feature generation occurs in run'
    return manifest


def _evaluate(predictions, policy):
    ok = predictions['eligible'].astype(bool)
    result = compute_metrics(predictions.loc[ok, 'target'].to_numpy(float), predictions.loc[ok, 'p_up'].to_numpy(float))
    trades, profit = evaluate_profit(predictions, policy)
    result.update(profit)
    return trades, result


def _save_result(directory, predictions, policy, descriptor, manifest, started):
    directory.mkdir(parents=True, exist_ok=True)
    events = predictions.attrs.get('training_events', [])
    trades, metrics = _evaluate(predictions, policy)
    predictions.attrs = {}
    predictions.to_parquet(directory / 'predictions.parquet', index=False)
    trades.to_parquet(directory / 'trades.parquet', index=False)
    _save_json(directory / 'metrics.json', metrics)
    _save_json(directory / 'training_events.json', events)
    slices = []
    for field, grouping in [('ticker', predictions['ticker']), ('year', predictions['observation_time'].dt.year)]:
        for group, positions in predictions.groupby(grouping).groups.items():
            _, measured = _evaluate(predictions.loc[positions], policy)
            slices.append({'dimension': field, 'group': group, **measured})
    if 'statistical' in predictions:
        for method in ('statistical', 'isolation_forest'):
            for flag, frame in predictions.groupby(method):
                _, measured = _evaluate(frame, policy)
                slices.append({'dimension': method, 'group': bool(flag), **measured})
    _save_json(directory / 'slices.json', slices)
    record = {**descriptor, **metrics, 'artifact_dir': directory.name}
    log_run(model=descriptor['model'], horizon=descriptor['horizon'], split=manifest['period']['split'],
            metrics=metrics, params=manifest['config'].get('model_params', {}),
            data_version=manifest['data_sha256'], features=descriptor['features'],
            notes=manifest['config'].get('notes', ''), tags=['catboost-baseline'],
            extra={'anomaly_method': descriptor['anomaly_method'], 'policy': asdict(policy),
                   'mode': manifest['config'].get('mode', 'frozen'), 'artifact_dir': str(directory)},
            duration_sec=time.perf_counter() - started, runs_dir=directory.parent / 'runs')
    return record


def run(config: dict, data_path: str | Path, output_dir: str | Path, *, allow_test=False) -> Path:
    """Train/evaluate all configured cases. Invoke only on the remote training laptop."""
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    data, scheduler, manifest = _prepare(config, data_path, with_eda=True, allow_test=allow_test)
    _save_json(output / 'manifest.json', manifest)
    policy = TradingPolicy(**config.get('trading_policy', {}))
    start, end = pd.Timestamp(manifest['period']['start']), pd.Timestamp(manifest['period']['end'])
    results = []
    for horizon in config['horizons']:
        initial_train = _training_frame(data, pd.Timestamp(manifest['initial_train_cutoff']), horizon, scheduler)
        detector = None
        flags = None
        if config['anomaly_methods'] != ['keep']:
            detector = AnomalyDetectors(threshold=config.get('anomaly_threshold', 3.5), seed=0)
            detector.fit(initial_train)
            flags = detector.flags(data)
            audit = data[['ticker', 'begin', 'observation_time']].join(flags)
            audit['initial_train'] = audit.index.isin(initial_train.index)
            audit['type'] = anomaly_type(anomaly_features(data), flags['statistical'] | flags['isolation_forest'])
            audit.to_parquet(output / f'anomalies_{horizon}.parquet', index=False)
        reference = None
        for feature_set in config['feature_sets']:
            features = manifest['base_features'] + (manifest['eda_features'] if feature_set == 'base+eda' else [])
            for anomaly_method in config['anomaly_methods']:
                started = time.perf_counter()
                case = output / f'catboost_{horizon}_{feature_set.replace("+", "_")}_{anomaly_method}'
                case.mkdir()
                cleaner = AnomalyCleaner(CLEAN_FEATURES).fit(initial_train) if anomaly_method == 'winsorized' else None
                def fit(frame, h, parameters, *, destination=case):
                    step_dir = destination / 'models' / f'pretrain_{frame["observation_time"].max():%Y%m%dT%H%M%S}'
                    training = cleaner.transform(frame) if cleaner is not None else frame
                    path = pretrain(training, h, parameters, model_dir=step_dir, features=features)
                    if cleaner is not None:
                        metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
                        metadata['preprocessing'] = cleaner.to_dict()
                        _save_json(path.with_suffix('.json'), metadata)
                    return path
                predictions, _ = validate(
                    data, start, end, horizon, scheduler=scheduler, pretrain_fn=fit,
                    model_cls=partial(OnlineModel, mode=config.get('online_mode', 'recalibrate')),
                    params=config.get('model_params'),
                    final_model_path=case / 'final.cbm',
                    initial_train_cutoff=pd.Timestamp(manifest['initial_train_cutoff']))
                if detector is not None:
                    events = predictions.attrs.get('training_events', [])
                    observed_flags = data[['ticker', 'begin']].join(flags)
                    predictions = predictions.merge(observed_flags, on=['ticker', 'begin'], how='left', validate='one_to_one')
                    predictions.attrs['training_events'] = events
                if reference is None:
                    reference = predictions.copy()
                descriptor = {'model': 'catboost', 'horizon': horizon, 'features': feature_set, 'anomaly_method': anomaly_method}
                results.append(_save_result(case, predictions, policy, descriptor, manifest, started))
        # Both constants are genuinely out-of-sample; prior is estimated only before start.
        for name, probability in [('baseline_up', 1.0), ('baseline_prior', float(initial_train[f'target_dir_{horizon}'].mean()))]:
            predictions = reference.copy()
            predictions.attrs = {}
            predictions['p_up'] = probability
            descriptor = {'model': name, 'horizon': horizon, 'features': 'constant', 'anomaly_method': 'keep'}
            results.append(_save_result(output / f'{name}_{horizon}', predictions, policy, descriptor, manifest, time.perf_counter()))
    _save_json(output / 'comparison.json', results)
    manifest['training_performed'] = True
    manifest['status'] = 'completed'
    _save_json(output / 'manifest.json', manifest)
    _write_report(output, results, manifest)
    return output


def _write_report(output, results, manifest):
    lines = ['# CatBoost baseline: фактический прогон', '',
             f'Датасет SHA256: `{manifest["data_sha256"]}`.',
             f'Период: {manifest["period"]["start"]} - {manifest["period"]["end"]}, правая граница исключена.', '',
             'CEM - средняя прибыль независимой виртуальной сделки, не доходность портфеля. ',
             'Позиции могут перекрываться; бюджет, лоты, дивиденды и корпоративные действия не моделируются.',
             'Нулевые комиссии/проскальзывание означают только gross-сценарий. Не использовать как подтверждение торговой доходности.', '',
             '| Модель | Горизонт | Признаки | Аномалии train | CEM | Сделок | Brier | ROC-AUC |',
             '|---|---|---|---|---:|---:|---:|---:|']
    for row in results:
        values = [row.get(k) for k in ('model', 'horizon', 'features', 'anomaly_method', 'cem', 'n_trades', 'brier', 'roc_auc')]
        lines.append('| ' + ' | '.join('не определено' if v is None else f'{v:.6g}' if isinstance(v, float) else str(v) for v in values) + ' |')
    lines += ['', '## Интерпретация',
              '- Робастный z-score/MAD и IsolationForest по методике Матвея описывают train/val. Winsorization меняет выбранные признаки с порогами train; наблюдения val и цены сохраняются.',
              '- base+eda использует циклические и технические признаки Руслана. RL/ARMA/статистические блоки не использованы из-за неподтверждённой причинности.',
              '- Качество по тикерам, годам и группам аномалий: `*/slices.json`. Совпадение двух методов: `anomalies_*.parquet`.',
              '- Сравнивать CEM только в пределах одного горизонта и политики; учитывать n_trades и profit_per_entry_notional.',
              '- Выбор модели делается на val. Test запускается отдельно после фиксации решений.', '']
    (output / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
