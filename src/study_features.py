"""Causal feature generation plus immutable train-only selection/preprocessing state."""
import json
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .anomalies import AnomalyCleaner, CLEAN_FEATURES
from .data import feature_columns, target_column
from .study import mature_train, object_hash, require_remote, save_json


def grouped_columns(frame, spec):
    columns = feature_columns(frame)
    group = spec.get('group', 'all')
    if group == 'all':
        return columns
    price = {'open', 'high', 'low', 'close', 'volume', 'value', 'numtrades', 'return_1h', 'return_4h',
             'return_1d', 'opening_gap', 'return_from_day_open', 'tod_volume_ratio'}
    peer = [c for c in columns if c.startswith(('peer_', 'spread_')) or 'preferred' in c or c.endswith('_spread')]
    macro = [c for c in columns if c.startswith(('ofz_', 'key_rate', 'ruonia', 'rgbi', 'cny', 'gold', 'liquidity', 'imoex', 'moexfn'))]
    allowed = price | (set(peer) if group in ('price_peer', 'price_peer_macro') else set()) | (set(macro) if group == 'price_peer_macro' else set())
    if group not in ('price', 'price_peer', 'price_peer_macro'):
        raise ValueError('unknown feature group')
    return [c for c in columns if c in allowed]


def generate(frame: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Observed-bar, ticker-local prefixes. Caller supplies past context, never bfill."""
    if not frame.index.is_unique:
        raise ValueError('feature context index must be unique')
    if not spec.get('engineer', True):
        return frame.copy()
    parts = []
    windows = spec.get('windows', [5, 7, 14, 30, 60, 100, 200])
    lags = spec.get('lags', [1, 2, 3, 5, 7, 14, 30, 60])
    for _, group in frame.groupby('ticker', sort=False):
        g = group.sort_values('begin', kind='stable')
        candidates = {}
        # Only declared numeric predictors, never labels/service/provenance columns.
        sources = spec.get('sources', [c for c in ['close', 'volume', 'return_1h', 'peer_banks_return_1h',
                                                      'imoex_return_1h', 'key_rate_pct'] if c in g])
        if not set(sources).issubset(feature_columns(g)):
            raise ValueError('invalid generated predictor source')
        for name in sources:
            x = g[name].astype(float).replace([np.inf, -np.inf], np.nan)
            delta = x.diff()
            if spec.get('decomposition', True):
                trend = x.ewm(span=int(spec.get('decomposition_span', 30)), adjust=False).mean()
                residual = x - trend
                slot = g.begin.dt.dayofweek * 24 + g.begin.dt.hour
                previous_sum = residual.groupby(slot).cumsum() - residual
                previous_count = residual.groupby(slot).cumcount()
                seasonal = (previous_sum / previous_count.replace(0, np.nan)).fillna(0.)
                candidates[f's3_{name}_causal_trend'] = trend
                candidates[f's3_{name}_past_slot_season'] = seasonal
                candidates[f's3_{name}_causal_residual'] = residual - seasonal
            for lag in lags:
                candidates[f's3_{name}_lag{lag}'] = x.shift(lag)
                candidates[f's3_{name}_change{lag}'] = x.diff(lag)
                candidates[f's3_{name}_return{lag}'] = x / x.shift(lag).replace(0, np.nan) - 1
            for window in windows:
                ema = x.ewm(span=window, adjust=False).mean()
                roll = x.rolling(window)
                prefix = f's3_{name}_{window}'
                candidates[prefix + '_ema'] = ema
                candidates[prefix + '_ema_delta'] = ema.diff()
                candidates[prefix + '_acceleration'] = ema.diff().diff()
                candidates[prefix + '_trend_distance'] = x - ema
                candidates[prefix + '_mean'] = roll.mean()
                candidates[prefix + '_std'] = roll.std()
                candidates[prefix + '_min'] = roll.min()
                candidates[prefix + '_max'] = roll.max()
                candidates[prefix + '_z'] = (x - roll.mean()) / roll.std().replace(0, np.nan)
                candidates[prefix + '_delta_mean'] = delta.rolling(window).mean()
                candidates[prefix + '_delta_std'] = delta.rolling(window).std()
        # Calendar convention matches existing add_time_features without importing optional arch/stats fits.
        hour = g.begin.dt.hour + g.begin.dt.minute / 60
        for name, value, period in [('hour', hour, 24), ('dow', g.begin.dt.dayofweek, 7)]:
            candidates[f's3_{name}_sin'] = np.sin(2 * np.pi * value / period)
            candidates[f's3_{name}_cos'] = np.cos(2 * np.pi * value / period)
        if 'return_1h' in g:
            for peer in ['peer_banks_return_1h', 'imoex_return_1h']:
                if peer in g:
                    candidates[f's3_relative_{peer}'] = g.return_1h - g[peer]
                    candidates[f's3_interaction_{peer}'] = g.return_1h * g[peer]
        block = pd.DataFrame(candidates, index=g.index, dtype='float32')
        parts.append(pd.concat([g, block], axis=1))
    return pd.concat(parts).reindex(frame.index).replace([np.inf, -np.inf], np.nan)


def permute_day_blocks(frame: pd.DataFrame, horizon: str, seed: int) -> np.ndarray:
    """Permute whole daily outcome blocks within ticker and equal-size strata.

    Equal-size strata retain each whole block (including intraday outcomes), not
    individual hourly labels. Week labels consequently keep within-day grouping.
    """
    rng = np.random.default_rng(seed)
    output = frame[target_column(horizon)].to_numpy().copy()
    indexed = frame.reset_index(drop=True)
    for _, group in indexed.groupby('ticker', sort=False):
        blocks = [g.index.to_numpy() for _, g in group.groupby(group.begin.dt.normalize(), sort=True)]
        for size in sorted({len(b) for b in blocks}):
            same = [b for b in blocks if len(b) == size]
            source = rng.permutation(len(same))
            original = frame[target_column(horizon)].to_numpy()
            for dst, src in enumerate(source):
                output[same[dst]] = original[same[src]]
    return output


def diagnostic_sample(train, spec):
    """Whole calendar days jointly across tickers; full model fit rows unaffected."""
    days = train.begin.dt.normalize()
    rng = np.random.default_rng(int(spec.get('seed', 42)))
    choices = rng.permutation(days.unique())
    selected, rows = [], 0
    sizes = days.value_counts()
    for day in choices[:int(spec.get('diagnostic_days', 128))]:
        count = int(sizes.loc[day])
        if rows + count <= int(spec.get('diagnostic_max_rows', 20000)):
            selected.append(day)
            rows += count
    result = train.loc[days.isin(selected)]
    if result.empty:
        raise ValueError('diagnostic whole-day sample budget contains no rows')
    return result


def binned_mi(codes, target):
    """Plug-in mutual information in nats, with explicit train-only quantile bins."""
    target = np.asarray(target, dtype=np.int64)
    codes = np.asarray(codes, dtype=np.int64)
    ny = int(target.max()) + 1
    scores = np.zeros(codes.shape[1])
    for i in range(codes.shape[1]):
        nx = int(codes[:, i].max()) + 1
        joint = np.bincount(codes[:, i] * ny + target, minlength=nx * ny).reshape(nx, ny).astype(float)
        joint /= len(target)
        independent = joint.sum(axis=1)[:, None] * joint.sum(axis=0)[None, :]
        nonzero = joint > 0
        scores[i] = np.sum(joint[nonzero] * np.log(joint[nonzero] / independent[nonzero]))
    return scores


def binned_mrmr(codes, target, k, *, redundancy=True):
    relevance = binned_mi(codes, target)
    cumulative = np.zeros(codes.shape[1])
    chosen = []
    for _ in range(min(k, codes.shape[1])):
        penalty = cumulative / max(len(chosen), 1)
        score = relevance - penalty - 1e-12 * penalty  # stable tie favors less redundant candidate
        score[chosen] = -np.inf
        best = int(np.argmax(score))
        chosen.append(best)
        if redundancy and len(chosen) < k:
            cumulative += binned_mi(codes, codes[:, best])
    return chosen, relevance


def select_features(x: pd.DataFrame, train: pd.DataFrame, horizon: str, spec: dict):
    method = spec.get('selection', 'all')
    if method == 'all':
        return list(x), {'method': 'all'}
    if method not in ['mi', 'mrmr', 'shap']:
        raise ValueError(f'unknown selector: {method}')
    require_remote(spec.get('runtime', {}))
    seed, k = int(spec.get('seed', 42)), min(int(spec.get('top_k', 64)), x.shape[1])
    if k < 1:
        raise ValueError('top_k must be positive')
    sampled_train = diagnostic_sample(train, spec)
    sampled_x = x.loc[sampled_train.index]
    y = sampled_train[target_column(horizon)].to_numpy(int)
    if np.unique(y).size != 2:
        raise ValueError('diagnostic sample has one target class')
    if method in ['mi', 'mrmr']:
        bins = int(spec.get('mi_bins', 8))
        if not 2 <= bins <= 32:
            raise ValueError('declared MI bins must be2..32')
        codes, thresholds = [], {}
        for column in sampled_x:
            edges = np.unique(np.quantile(sampled_x[column], np.linspace(0, 1, bins + 1)[1:-1]))
            thresholds[column] = edges.tolist()
            codes.append(np.searchsorted(edges, sampled_x[column], side='right'))
        codes = np.asarray(codes, dtype=np.int16).T
        chosen, relevance = binned_mrmr(codes, y, k, redundancy=method == 'mrmr')
        nulls = [binned_mi(codes, permute_day_blocks(sampled_train, horizon, seed + i + 1)).tolist()
                 for i in range(int(spec.get('null_permutations', 100)))]
        info = {'method': method, 'estimator': 'train-quantile-binned plug-in MI; genuine MI redundancy in nats',
                'train_bin_edges': thresholds, 'relevance': dict(zip(x, relevance.tolist())), 'null_scores': nulls,
                'diagnostic_rows': len(sampled_train), 'diagnostic_days': sampled_train.begin.dt.normalize().nunique(),
                'sample_index_sha256': object_hash(sampled_train.index.tolist()),
                'null_design': 'ticker/day whole blocks stratified by observed block length', 'seed': seed}
    else:
        from catboost import CatBoostClassifier, Pool
        import shap
        from .pretrain import label_weights
        estimator = CatBoostClassifier(iterations=300, depth=6, learning_rate=.05, random_seed=seed,
                                       thread_count=int(spec.get('threads', 4)), verbose=False, allow_writing_files=False)
        from .study_models import fit_event
        estimator = fit_event(spec, 'shap-selector-catboost', lambda: estimator.fit(
            Pool(sampled_x, y, weight=label_weights(sampled_train, horizon))))
        sampled = sampled_x.sample(n=min(len(sampled_x), int(spec.get('shap_samples', 2048))), random_state=seed)
        values = np.asarray(shap.TreeExplainer(estimator).shap_values(sampled))
        if values.shape != sampled.shape:
            raise ValueError(f'unexpected binary SHAP shape {values.shape}')
        importance = np.abs(values).mean(axis=0)
        chosen = np.argsort(-importance, kind='stable')[:k].tolist()
        info = {'method': 'shap', 'importance': dict(zip(x, importance.tolist())),
                'seed': seed, 'sample_rows': sampled.index.tolist(), 'fit_cutoff': spec['cutoff']}
    return [x.columns[i] for i in chosen], info


@dataclass
class FittedFeatures:
    spec: dict
    columns: list[str]
    features: list[str]
    medians: dict
    centers: dict
    scales: dict
    cleaner: dict | None
    selection: dict
    training: dict
    stat_state: object = None

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        raw = self.stat_state.transform(frame) if self.stat_state is not None else frame
        generated = generate(raw, self.spec)
        if self.cleaner is not None:
            generated = AnomalyCleaner.from_dict(self.cleaner).transform(generated)
        missing = set(self.columns) - set(generated)
        if missing:
            raise ValueError(f'missing predictor columns: {sorted(missing)}')
        x = generated[self.columns].astype(float).replace([np.inf, -np.inf], np.nan)
        flags = x.isna().astype(float).add_suffix('__missing')
        x = (x.fillna(self.medians) - pd.Series(self.centers)) / pd.Series(self.scales)
        return pd.concat([x, flags], axis=1)[self.features]

    def save(self, path: Path) -> None:
        payload = {'format_version': 1, **{k: v for k, v in self.__dict__.items() if k != 'stat_state'}}
        if self.stat_state is not None:
            path = Path(path)
            directory = path.with_suffix('.stat')
            manifest_hash = self.stat_state.save(directory)
            payload['stat_features'] = {'directory': directory.name, 'manifest_sha256': manifest_hash}
        save_json(Path(path), {**payload, 'state_sha256': object_hash(payload)})


def load_features(path: Path) -> FittedFeatures:
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    digest = payload.pop('state_sha256')
    if object_hash(payload) != digest or payload.pop('format_version') != 1:
        raise ValueError('feature state hash/version mismatch')
    statistical = payload.pop('stat_features', None)
    if statistical is not None:
        from .study_stat_features import StatFeatureState
        directory = (Path(path).parent / statistical['directory']).resolve()
        if not directory.is_relative_to(Path(path).parent.resolve()):
            raise ValueError('statistical feature directory escapes bundle')
        payload['stat_state'] = StatFeatureState.load(directory, statistical['manifest_sha256'])
    return FittedFeatures(**payload)


def fit_transformer(train: pd.DataFrame, spec: dict, horizon: str, *, context: pd.DataFrame | None = None, stat_state=None) -> FittedFeatures:
    if 'cutoff' not in spec:
        raise ValueError('explicit mature training cutoff required')
    mature = mature_train(train, horizon, spec['cutoff'])
    if mature.empty:
        raise ValueError('no mature feature training rows')
    history = train if context is None else context
    # Even if caller accidentally supplies future context, it is not used to fit state.
    history = history.loc[history.observation_time.lt(pd.Timestamp(spec['cutoff']))]
    generated = generate(history, spec)
    fit = generated.loc[mature.index]
    columns = spec.get('columns', grouped_columns(fit, spec))
    if not columns or not set(columns).issubset(feature_columns(fit)):
        raise ValueError('invalid/empty predictor columns')
    columns = [c for c in columns if c not in spec.get('exclude', [])]
    cleaner = None
    if spec.get('anomalies', 'keep') == 'winsorized':
        clean = AnomalyCleaner([c for c in CLEAN_FEATURES if c in columns]).fit(mature)
        cleaner = clean.to_dict()
        fit = clean.transform(fit)
    elif spec.get('anomalies', 'keep') != 'keep':
        raise ValueError('unknown anomaly arm')
    x = fit[columns].astype(float).replace([np.inf, -np.inf], np.nan)
    # Reject constants/all-missing, deduplicate identical columns on TRAIN only.
    columns = [c for c in columns if x[c].nunique(dropna=True) > 1]
    seen, distinct = set(), []
    for c in columns:
        numeric = np.ascontiguousarray(x[c].fillna(0).to_numpy(dtype='<f8'))
        missing_mask = np.ascontiguousarray(x[c].isna().to_numpy(dtype=np.uint8))
        digest = hashlib.sha256(numeric.tobytes() + missing_mask.tobytes()).hexdigest()
        if digest not in seen:
            distinct.append(c)
            seen.add(digest)
    columns, x = distinct, x[distinct]
    if not columns:
        raise ValueError('no distinct nonconstant train predictors')
    medians = x.median().fillna(0).to_dict()
    flags = x.isna().astype(float).add_suffix('__missing')
    filled = x.fillna(medians)
    centers = filled.median().to_dict()
    scales = filled.std().replace(0, 1).fillna(1).to_dict()
    prepared = (filled - pd.Series(centers)) / pd.Series(scales)
    prepared = pd.concat([prepared, flags], axis=1)
    usable = [c for c in prepared if prepared[c].nunique() > 1]
    prepared = prepared[usable]
    if spec.get('selection', 'all') == 'all':
        selected, selection = select_features(prepared, mature, horizon, spec)
    else:
        from .study_models import fit_event
        selected, selection = fit_event(spec, 'feature-selector-' + spec['selection'],
                                          lambda: select_features(prepared, mature, horizon, spec))
    persisted_spec = {k: v for k, v in spec.items() if k not in ('runtime', 'events_path')}
    return FittedFeatures(persisted_spec, columns, selected, medians, centers, scales, cleaner, selection,
                          {'cutoff': spec['cutoff'], 'rows': len(mature), 'generated_count': len(feature_columns(generated)),
                           'distinct_count': len(prepared.columns), 'selected_count': len(selected),
                           'max_observation_time': str(mature.observation_time.max()),
                           'max_label_known_at': str(mature[f'target_known_at_{horizon}'].max())}, stat_state=stat_state)


def cached_features(train, context, spec, horizon, cache_root, *, stat_state=None):
    """Immutable source/data/fold/spec cache, one selector ranking shared acrossK."""
    from dataclasses import replace
    from .labels import sha256
    from .study import DATA_SHA256
    requested = int(spec.get('top_k', 64))
    cached_spec = {**spec}
    if spec.get('selection', 'all') != 'all':
        cached_spec['top_k'] = 256
    key_spec = {k: v for k, v in cached_spec.items() if k not in ('runtime', 'events_path')}
    def frame_hash(frame):
        digest = hashlib.sha256()
        for ticker, group in frame.groupby('ticker', sort=True):
            digest.update(str(ticker).encode())
            digest.update(np.ascontiguousarray(group.begin.astype('int64').to_numpy()).tobytes())
        return digest.hexdigest()
    identity = {'data': DATA_SHA256, 'horizon': horizon, 'train': frame_hash(train), 'context': frame_hash(context),
                'spec': key_spec, 'source': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}}
    path = Path(cache_root) / object_hash(identity)
    if path.exists():
        manifest = json.loads((path / 'cache.json').read_text())
        if manifest['identity'] != identity or sha256(path / 'transformed.parquet') != manifest['transformed_sha256']:
            raise ValueError('immutable feature cache identity/hash mismatch')
        state = load_features(path / 'features.json')
        transformed = pd.read_parquet(path / 'transformed.parquet')
    else:
        state = fit_transformer(train, cached_spec, horizon, context=context.loc[context.observation_time.lt(pd.Timestamp(spec['cutoff']))], stat_state=stat_state)
        transformed = state.transform(context)
        path.mkdir(parents=True, exist_ok=False)
        state.save(path / 'features.json')
        transformed.to_parquet(path / 'transformed.parquet', index=True)
        save_json(path / 'cache.json', {'identity': identity, 'transformed_sha256': sha256(path / 'transformed.parquet')})
    if not transformed.index.equals(context.index):
        raise ValueError('cached feature context row order mismatch')
    if spec.get('selection', 'all') != 'all':
        features = state.features[:requested]
        state = replace(state, features=features, spec={**state.spec, 'top_k': requested},
                        training={**state.training, 'selected_count': len(features)})
        transformed = transformed[features]
    return state, transformed
