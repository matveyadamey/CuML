"""Past-parameter-only statistical forecast features for matched boosting arms.

Training features use monthly expanding parameter fits STRICTLY before each
block. At outer/inner scoring cutoff parameters freeze; observed Kalman state
updates and declared same-family cold initialization remain causal. No fitted-
value rewriting, no target label input to parameter estimation.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .study import object_hash, require_remote, save_json, statistical_history_mask
from .study_models import FittedModel, fit_stat_state, initialize_stat_coldstarts, stat_signal


class StatFeatureState:
    """Self-contained, hash-checked chronological parameter blocks; never fits."""

    def __init__(self, root, manifest):
        self.root, self.manifest = Path(root), manifest

    @classmethod
    def load(cls, root, expected_hash=None):
        root = Path(root)
        manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
        if expected_hash is not None and object_hash(manifest) != expected_hash:
            raise ValueError('statistical feature manifest hash mismatch')
        return cls(root, manifest)

    def _block(self, metadata):
        path = (self.root / metadata['state']).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError('statistical feature state path escapes bundle')
        value = json.loads(path.read_text(encoding='utf-8'))
        if object_hash(value) != metadata['sha256'] or object_hash(value['state']) != value['sha256']:
            raise ValueError('statistical feature block hash mismatch')
        return value

    def save(self, root):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=False)
        for family in self.manifest['families'].values():
            for block in family['blocks']:
                value = self._block(block)
                destination = root / block['state']
                destination.parent.mkdir(parents=True, exist_ok=True)
                save_json(destination, value)
        save_json(root / 'manifest.json', self.manifest)
        return object_hash(self.manifest)

    def transform(self, frame):
        out = frame.copy()
        out['_s3_raw_close'] = out['close']
        cutoff = pd.Timestamp(self.manifest['cutoff'])
        for family, spec in self.manifest['families'].items():
            column = spec['column']
            out[column] = np.nan  # Recompute from raw quotes, never trust supplied cached columns.
            exog = spec.get('exog', [])
            for name in exog:
                if name not in out:
                    raise ValueError(f'missing saved statistical exogenous column {name}')
                ordered = out.sort_values(['ticker', 'begin'], kind='stable')
                out[name] = ordered[name].groupby(ordered.ticker, sort=False).ffill().fillna(0.).reindex(out.index)
            for metadata in spec['blocks']:
                saved = self._block(metadata)
                lo, hi = pd.Timestamp(metadata['start']), pd.Timestamp(metadata['end'])
                # Final scoring-cutoff parameters remain frozen for later quotes.
                extend_final = lo >= cutoff and metadata is spec['blocks'][-1]
                mask = out.observation_time.ge(lo)
                if not extend_final:
                    mask &= out.observation_time.lt(hi)
                block = out.loc[mask]
                if block.empty:
                    continue
                signals = pd.Series(stat_signal(saved['state'], family, self.manifest['horizon'], block), index=block.index)
                for ticker, first in metadata['eligible_from'].items():
                    required = block.index[block.ticker.eq(ticker) & block.observation_time.ge(pd.Timestamp(first))]
                    if not np.isfinite(signals.loc[required]).all():
                        raise ValueError('saved statistical state cannot reconstruct eligible raw context')
                    out.loc[required, column] = signals.loc[required]
            # Unknown future ticker cannot be imputed into a fictitious forecast.
            future = out.observation_time.ge(cutoff)
            initialized = {ticker for block in spec['blocks'] for ticker in block['eligible_from']}
            if (future & ~out.ticker.isin(initialized)).any():
                raise ValueError('new statistical ticker requires an explicitly fitted causal checkpoint')
        return out.drop(columns='_s3_raw_close')


def parameter_blocks(frame, cutoff):
    start = frame.observation_time.min().normalize() + pd.DateOffset(months=3)
    cutoff = pd.Timestamp(cutoff)
    edges = list(pd.date_range(start=start, end=cutoff, freq='MS'))
    edges = sorted(set([*edges, cutoff]))
    stop = frame.observation_time.max() + pd.Timedelta(nanoseconds=1)
    return [(left, min(right, stop)) for left, right in zip(edges, edges[1:] + [stop]) if left < min(right, stop)]


def causal_stat_features(frame, horizon, cutoff, families, params, output):
    require_remote(params.get('runtime', {}))
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    context = frame.copy()
    context['_s3_raw_close'] = context.close
    eligibility = statistical_history_mask(context)
    blocks = parameter_blocks(context, cutoff)
    manifest = {'cutoff': str(cutoff), 'horizon': horizon,
                'contract': 'monthly earlier-known-price parameters; frozen scoring-cutoff plus causal cold initialization',
                'rows': len(frame), 'eligible_rows': int(eligibility.sum()), 'families': {},
                'model_train_population': 'only predeclared1000bar/64day forecast-available training rows; matched no-stat comparator uses same row policy'}
    for family in families:
        column = f's3_stat_{family}_{horizon}'
        context[column] = np.nan
        states = []
        exog = params.get('exog', ['imoex_return_1h']) if family == 'sarimax' else []
        stat_params = {**params, 'exog': exog}
        # Exogenous availability scenario is past-only forward fill then zero
        # before any observed value; no future backfill.
        for name in exog:
            if name not in context:
                raise ValueError(f'missing declared statistical exogenous column {name}')
            context[name] = context[name].groupby(context.ticker, sort=False).ffill().fillna(0.)
        for number, (lo, hi) in enumerate(blocks):
            required = context.loc[context.observation_time.ge(lo) & context.observation_time.lt(hi) & eligibility]
            if required.empty:
                continue
            past = context.loc[context.observation_time.lt(lo)]
            state = fit_stat_state(family, past, stat_params)
            holder = FittedModel(family, [], horizon, stat_params, state)
            initialize_stat_coldstarts(holder, context.loc[context.observation_time.lt(hi)], required, stat_params)
            block = context.loc[context.observation_time.ge(lo) & context.observation_time.lt(hi)]
            signals = pd.Series(stat_signal(holder.state, family, horizon, block), index=block.index)
            if not np.isfinite(signals.loc[required.index]).all():
                raise ValueError('predeclared statistical feature rows lack forecasts')
            context.loc[required.index, column] = signals.loc[required.index]
            state_path = root / family / f'block-{number:04d}.json'
            state_path.parent.mkdir(parents=True, exist_ok=True)
            value = {'state': holder.state, 'sha256': object_hash(holder.state), 'start': str(lo), 'end': str(hi)}
            save_json(state_path, value)
            states.append({'start': str(lo), 'end': str(hi), 'rows': len(required), 'state': str(state_path.relative_to(root)),
                           'sha256': object_hash(value),
                           'eligible_from': {str(t): str(g.observation_time.min()) for t, g in required.groupby('ticker')}})
        manifest['families'][family] = {'column': column, 'exog': exog, 'blocks': states}
    save_json(root / 'manifest.json', manifest)
    # Raw close is internal service state, never an automatically selected predictor.
    return context.drop(columns='_s3_raw_close'), manifest
