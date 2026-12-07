"""Real family adapters with train-only fitting and safe native/JSON persistence.

No dependency fallback: unavailable libraries, nonconvergence and missing ticker
state fail the arm. Fit entry points require the verified remote guard.
"""
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from .data import check_horizon, target_column
from .labels import sha256
from .pretrain import DEFAULT_PARAMS, label_weights, model_features
from .study import mature_train, object_hash, require_remote, save_json, statistical_history_mask

STAT_FAMILIES = ('arima', 'sarima', 'sarimax', 'exponential_smoothing')
FAMILIES = ('logistic', 'logistic_smooth', 'linear_return', 'catboost', 'lightgbm', 'xgboost', *STAT_FAMILIES, 'rp_gcn', 'graph_hybrid')
CONTROL_PARAMS = {'runtime', 'cutoff', 'threads', 'events_path', 'recency_multiplier', 'seed', 'preprocessing_cutoff'}


def catboost_settings(params):
    settings = {**DEFAULT_PARAMS, **{k: v for k, v in params.items() if k not in CONTROL_PARAMS},
                'thread_count': params.get('threads', 4)}
    settings['random_seed'] = params.get('seed', settings['random_seed'])
    return settings


def training_weights(frame, horizon, params):
    weights = label_weights(frame, horizon)
    multiplier = float(params.get('recency_multiplier', 1))
    if multiplier < 1:
        raise ValueError('recency multiplier must be >=1')
    if multiplier != 1:
        cutoff = pd.Timestamp(params['cutoff'])
        recent = frame.observation_time if 'observation_time' in frame else frame.begin
        weights *= np.where(recent.ge(cutoff - pd.Timedelta(weeks=1)), multiplier, 1.)
    return weights / weights.mean()


def smooth_pairs(frame):
    indexed = frame.reset_index(drop=True).reset_index(names='_position')
    pairs = []
    for _, group in indexed.groupby('ticker', sort=True):
        order = group.sort_values('begin', kind='stable')._position.to_numpy()
        pairs.extend(zip(order[:-1], order[1:]))
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def fit_event(params, name, operation):
    """Append-only subfit events survive a later model/serialization failure."""
    path = Path(params['events_path']) if params.get('events_path') else None
    started = time.monotonic()
    def record(status, **extra):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps({'operation': name, 'status': status, 'time_ns': time.time_ns(), **extra}) + '\n')
    record('started')
    try:
        result = operation()
        record('completed', duration_sec=time.monotonic() - started)
        return result
    except Exception as error:
        record('failed', duration_sec=time.monotonic() - started, error=repr(error))
        raise


def _sgd_logistic(x, y, weights, params):
    """Dense high-dimensional L1/ElasticNet logistic via SGD: seconds instead of hours."""
    from sklearn.linear_model import SGDClassifier
    ratio = float(params.get('l1_ratio', 0))
    penalty = 'l2' if ratio == 0 else 'l1' if ratio == 1 else 'elasticnet'
    n = max(len(y), 1)
    settings = {'loss': 'log_loss', 'penalty': penalty, 'alpha': float(params.get('alpha', 1 / (float(params.get('C', 1)) * n))),
                'l1_ratio': ratio if penalty == 'elasticnet' else None,
                'max_iter': int(params.get('max_iter', 2000)), 'tol': float(params.get('tol', 1e-4)),
                'random_state': int(params.get('seed', 42))}
    if settings['l1_ratio'] is None:
        settings.pop('l1_ratio')
    model = fit_event(params, 'logistic-sgd', lambda: SGDClassifier(**settings).fit(x, y, sample_weight=weights))
    return {'coef': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0]),
            'iterations': int(np.max(model.n_iter_)), 'effective_params': settings}


def logistic_fit(x, y, weights, params):
    import sklearn
    from sklearn.linear_model import LogisticRegression
    if params.get('solver') == 'sgd':
        return _sgd_logistic(x, y, weights, params)
    ratio = float(params.get('l1_ratio', 0))
    # Dense tabular logistic: liblinear wins for both L2 and L1; ElasticNet keeps saga.
    solver = params.get('solver') or ('saga' if 0 < ratio < 1 else 'liblinear')
    if solver == 'saga' and 'tol' not in params:
        params = {**params, 'tol': 1e-3}
    # liblinear counts full coordinate sweeps; sklearn's own default is 100, so 5000 is not sane there.
    default_iter = 1000 if solver == 'liblinear' else 5000
    settings = {'solver': solver, 'C': float(params.get('C', 1)),
                'max_iter': int(params.get('max_iter', default_iter)), 'tol': float(params.get('tol', 1e-4)),
                'random_state': int(params.get('seed', 42))}
    if ratio > 0:
        settings['l1_ratio'] = ratio
    # >=1.8 deprecates penalty; older supported installs still require it.
    if tuple(int(x) for x in sklearn.__version__.split('.')[:2]) < (1, 8):
        settings['penalty'] = 'l2' if ratio == 0 else 'l1' if ratio == 1 else 'elasticnet'
    model = fit_event(params, 'logistic', lambda: LogisticRegression(**settings).fit(x, y, sample_weight=weights))
    if int(np.max(model.n_iter_)) >= settings['max_iter']:
        raise RuntimeError('logistic optimizer reached max_iter without accepted convergence')
    return {'coef': model.coef_[0].tolist(), 'intercept': float(model.intercept_[0]),
            'iterations': int(np.max(model.n_iter_)), 'effective_params': settings}


def fit_smooth(frame, features, horizon, params):
    from scipy.optimize import minimize
    x = model_features(frame, features).to_numpy(float)
    y = frame[target_column(horizon)].to_numpy(float)
    w = training_weights(frame, horizon, params)
    pairs = smooth_pairs(frame)
    lam, smooth = float(params.get('l2', 1)), float(params.get('smooth', 1))
    if lam < 0 or smooth < 0:
        raise ValueError('penalties must be nonnegative')
    # Smooth LOGITS, adjacent in ticker-time order, never concatenation boundaries.
    def objective(theta):
        z = x @ theta[:-1] + theta[-1]
        err = w * (expit(z) - y) / w.sum()
        loss = np.sum(w * (np.logaddexp(0, z) - y * z)) / w.sum() + .5 * lam * np.dot(theta[:-1], theta[:-1])
        grad = x.T @ err + lam * theta[:-1]
        if len(pairs):
            difference = z[pairs[:, 1]] - z[pairs[:, 0]]
            loss += .5 * smooth * np.mean(difference ** 2)
            # Accumulate row gradients without allocating an n_pairs x n_features delta matrix.
            row_grad = np.zeros(len(x))
            np.add.at(row_grad, pairs[:, 1], smooth * difference / len(pairs))
            np.add.at(row_grad, pairs[:, 0], -smooth * difference / len(pairs))
            grad += x.T @ row_grad
        return float(loss), np.r_[grad, err.sum()]
    result = fit_event(params, 'logistic-temporal-smooth', lambda: minimize(objective, np.zeros(x.shape[1] + 1),
                       method='L-BFGS-B', jac=True, options={'maxiter': int(params.get('max_iter', 5000)), 'gtol': 1e-7, 'ftol': 1e-12}))
    if not result.success:
        raise RuntimeError(f'smooth optimizer did not converge: {result.message}')
    return {'coef': result.x[:-1].tolist(), 'intercept': float(result.x[-1]), 'iterations': int(result.nit),
            'smooth_space': 'adjacent ticker-time logits', 'l2': lam, 'smooth': smooth}


def forecast_steps(observation_time, horizon, calendar):
    if horizon == '1d':
        return 1
    check_horizon(horizon)
    weekdays = calendar['weekdays']
    current = pd.Timestamp(observation_time).dayofweek
    return sum(day > current for day in weekdays) + len(weekdays)


def daily_history(frame, exog):
    cols = ['begin', '_s3_raw_close', *exog]
    if not set(cols).issubset(frame):
        raise ValueError(f'statistical adapter missing raw price/exogenous state {cols}')
    ordered = frame.sort_values('begin', kind='stable')
    out = ordered[cols].copy()
    out['day'] = out.begin.dt.normalize()
    return out.drop_duplicates('day', keep='last').set_index('day').drop(columns='begin')


def stat_constructor(family, history, settings):
    values = np.log(history['_s3_raw_close'].to_numpy(float))
    if not np.isfinite(values).all():
        raise ValueError('statistical log prices must be finite/positive')
    if family == 'exponential_smoothing':
        from statsmodels.tsa.statespace.exponential_smoothing import ExponentialSmoothing
        return ExponentialSmoothing(values, trend=bool(settings.get('trend', True)), initialization_method='estimated')
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    exog = settings.get('exog', [])
    x = history[exog].to_numpy(float) if exog else None
    if x is not None and not np.isfinite(x).all():
        raise ValueError('SARIMAX exogenous inputs require causal preprocessing')
    return SARIMAX(values, exog=x, order=tuple(settings.get('order', [1, 0, 1])),
                   seasonal_order=tuple(settings.get('seasonal_order', [0, 0, 0, 0])),
                   trend='n', enforce_stationarity=True, enforce_invertibility=True)


def fit_stat_state(family, frame, params):
    by_ticker = {}
    for ticker, group in frame.groupby('ticker', sort=True):
        exog = params.get('exog', []) if family == 'sarimax' else []
        history = daily_history(group, exog)
        if len(history) < int(params.get('min_days', 64)):
            continue  # Unqualified ticker is explicitly initialized on its later causal prefix.
        weekdays = sorted(history.index.dayofweek.unique().tolist())
        settings = {'exog': exog, 'order': params.get('order', [1, 0, 1]), 'trend': params.get('trend', True)}
        season = list(params.get('seasonal_order', [1, 0, 1])) if family in ('sarima', 'sarimax') else [0, 0, 0, 0]
        settings['seasonal_order'] = season + [len(weekdays)] if len(season) == 3 else season
        constructor = stat_constructor(family, history, settings)
        result = fit_event(params, f'{family}/{ticker}', lambda: constructor.fit(disp=False, maxiter=int(params.get('max_iter', 1000))))
        if not result.mle_retvals.get('converged', False) or not np.isfinite(result.params).all():
            # One bounded second attempt from the reached point with Nelder-Mead; no parameter-space change.
            result = fit_event(params, f'{family}/{ticker}-nm-retry', lambda: constructor.fit(
                disp=False, method='nm', maxiter=2 * int(params.get('max_iter', 1000)), start_params=result.params))
        if not result.mle_retvals.get('converged', False) or not np.isfinite(result.params).all():
            raise RuntimeError(f'{family}/{ticker}: optimizer did not converge')
        stored = history.reset_index()
        stored['day'] = stored.day.astype(str)
        by_ticker[str(ticker)] = {'params': result.params.tolist(), 'settings': settings,
                                 'history': stored.to_dict('records'), 'calendar': {'weekdays': weekdays, 'season': len(weekdays)},
                                 'last_observation_time': str(group.observation_time.max())}
        by_ticker[str(ticker)]['fit_rows'] = len(group)
        by_ticker[str(ticker)]['fit_days'] = len(history)
        by_ticker[str(ticker)]['parameter_cutoff'] = str(group.observation_time.max())
        by_ticker[str(ticker)]['initialization'] = 'initial-qualified-train'
    return {'tickers': by_ticker,
            'horizon_contract': 'daily-close state; next observed-day=1 step; next calendar-week close approximated by train-observed weekday count; no future halt/calendar lookup',
            'future_exog_scenario': 'last known exogenous vector held constant for every future daily step'}


def coldstart_plan(state, context, required, *, min_days=64, min_bars=1000):
    plans = []
    for ticker, targets in required.groupby('ticker', sort=True):
        if str(ticker) in state['tickers']:
            continue
        cutoff = targets.observation_time.min()
        history = context.loc[context.ticker.eq(ticker) & context.observation_time.lt(cutoff)]
        days = history.begin.dt.normalize().nunique()
        if len(history) < min_bars or days < min_days:
            raise ValueError(f'{ticker}: predeclared cold initialization history unavailable')
        plans.append({'ticker': str(ticker), 'cutoff': str(cutoff), 'rows': len(history), 'days': days,
                      'history_index': history.index.tolist()})
    return plans


def initialize_stat_coldstarts(model, context, required, params):
    require_remote(params.get('runtime', {}))
    for planned in coldstart_plan(model.state, context, required):
        history = context.loc[planned['history_index']]
        fitted = fit_stat_state(model.family, history, params)
        item = fitted['tickers'][planned['ticker']]
        item.update(initialization='causal-coldstart', first_scored_observation=planned['cutoff'],
                    coldstart_cutoff=planned['cutoff'], coldstart_rows=planned['rows'], coldstart_days=planned['days'])
        model.state['tickers'][planned['ticker']] = item
    model.state['update_contract'] = 'fixed fitted parameters plus causal same-family cold initialization; Kalman state consumes observed prefixes only'
    return model


def stat_signal(state, family, horizon, frame):
    values = np.full(len(frame), np.nan)
    positions = pd.Series(np.arange(len(frame)), index=frame.index)
    for ticker, group in frame.groupby('ticker', sort=False):
        if str(ticker) not in state['tickers']:
            continue  # Explicit NaN only outside required locked/internal-mapping rows.
        item = state['tickers'][str(ticker)]
        exog = item['settings']['exog']
        original = pd.DataFrame(item['history'])
        original['day'] = pd.to_datetime(original.day)
        original = original.set_index('day')
        ordered = group.loc[group.observation_time.gt(pd.Timestamp(item['last_observation_time']))].sort_values('observation_time', kind='stable')
        if ordered.empty:
            continue
        # Initialize fixed-parameter history ONCE. The last fitted day may be
        # partial when an internal chronological split falls intraday.
        current_day = ordered.iloc[0].begin.normalize()
        original = original.loc[original.index < current_day]
        if original.empty:
            raise ValueError('no completed daily state before inference partition')
        committed = stat_constructor(family, original, item['settings']).filter(np.asarray(item['params']))
        pending_day, pending_result = None, None
        for index, row in ordered.iterrows():
            day = row.begin.normalize()
            if pending_day is not None and day != pending_day:
                # Previous day's final OBSERVED row is now known; commit once.
                committed = pending_result
            x = np.asarray([[row[c] for c in exog]], dtype=float) if exog else None
            kwargs = {'exog': x} if exog else {}
            # Branch from completed-day state, not the previous hourly branch.
            # extend filters ONE daily observation, with no parameter fitting.
            partial = committed.extend([np.log(float(row['_s3_raw_close']))], **kwargs)
            pending_day, pending_result = day, partial
            steps = forecast_steps(row.observation_time, horizon, item['calendar'])
            future = {'exog': np.repeat(x, steps, axis=0)} if exog else {}
            forecast = partial.get_forecast(steps=steps, **future)
            signal = float(np.asarray(forecast.predicted_mean)[-1]) - np.log(float(row['_s3_raw_close']))
            values[positions.loc[index]] = signal
    return values


@dataclass
class FittedModel:
    family: str
    features: list[str]
    horizon: str
    params: dict
    state: dict
    estimator: object = None

    def predict_proba(self, frame):
        if self.family in ('rp_gcn', 'graph_hybrid'):
            return self.estimator.predict_proba(frame)
        if self.family in STAT_FAMILIES:
            signal = stat_signal(self.state, self.family, self.horizon, frame)
            mapping = self.state['mapping']
            return expit(mapping['coef'][0] * signal + mapping['intercept'])
        x = model_features(frame, self.features)
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError('adapter requires fitted causal imputer/scaler state')
        if self.family in ('logistic', 'logistic_smooth'):
            return expit(x.to_numpy() @ np.asarray(self.state['coef']) + self.state['intercept'])
        if self.family == 'linear_return':
            raw = x.to_numpy() @ np.asarray(self.state['coef']) + self.state['intercept']
            mapping = self.state['mapping']
            return expit(mapping['coef'][0] * raw + mapping['intercept'])
        if self.family == 'lightgbm':
            return np.asarray(self.estimator.predict(x))
        return np.asarray(self.estimator.predict_proba(x))[:, 1]

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        files = {}
        if self.family in ('rp_gcn', 'graph_hybrid'):
            self.estimator.save(path / 'graph')
            files = {str(p.relative_to(path)): sha256(p) for p in (path / 'graph').rglob('*') if p.is_file()}
        elif self.family in ('catboost', 'lightgbm', 'xgboost'):
            filename = {'catboost': 'weights.cbm', 'lightgbm': 'weights.txt', 'xgboost': 'weights.ubj'}[self.family]
            self.estimator.save_model(str(path / filename))
            files[filename] = sha256(path / filename)
        value = {'format_version': 1, 'family': self.family, 'features': self.features, 'horizon': self.horizon,
                 'params': {k: v for k, v in self.params.items() if k not in ('runtime', 'events_path')},
                 'state': self.state, 'files': files}
        save_json(path / 'model.json', {**value, 'manifest_sha256': object_hash(value)})
        return path


def load_model(path):
    path = Path(path)
    value = json.loads((path / 'model.json').read_text(encoding='utf-8'))
    digest = value.pop('manifest_sha256')
    if object_hash(value) != digest or value['format_version'] != 1:
        raise ValueError('model manifest hash/version mismatch')
    for name, digest in value['files'].items():
        file = (path / name).resolve()
        if not file.is_relative_to(path.resolve()) or sha256(file) != digest:
            raise ValueError('native model file path/hash mismatch')
    model = FittedModel(value['family'], value['features'], value['horizon'], value['params'], value['state'])
    if model.family == 'catboost':
        from catboost import CatBoostClassifier
        model.estimator = CatBoostClassifier()
        model.estimator.load_model(str(path / 'weights.cbm'))
    elif model.family == 'lightgbm':
        from lightgbm import Booster
        model.estimator = Booster(model_file=str(path / 'weights.txt'))
    elif model.family == 'xgboost':
        from xgboost import XGBClassifier
        model.estimator = XGBClassifier()
        model.estimator.load_model(str(path / 'weights.ubj'))
    elif model.family in ('rp_gcn', 'graph_hybrid'):
        from .rp_gcn import load_graph
        model.estimator = load_graph(path / 'graph')
    return model


def mapping_split(frame, horizon, params):
    times = np.sort(frame.observation_time.unique())
    if len(times) < 10:
        raise ValueError('insufficient chronology for honest forecast probability mapping')
    split = pd.Timestamp(times[int(.7 * len(times))])
    earlier = mature_train(frame, horizon, split)
    later = frame.loc[frame.observation_time.ge(split)]
    if earlier.empty or later[target_column(horizon)].nunique() < 2:
        raise ValueError('forecast mapper requires earlier mature fit plus later two-class labels')
    return earlier, later, split


def fit_model(family, train, features, horizon, params, output):
    require_remote(params.get('runtime', {}))
    check_horizon(horizon)
    if family not in FAMILIES:
        raise ValueError(f'unknown model family {family}')
    if family in ('rp_gcn', 'graph_hybrid'):
        from .rp_gcn import fit_graph
        graph = fit_graph(train, features, horizon, {**params, 'hybrid': family == 'graph_hybrid'}, None)
        model = FittedModel(family, features, horizon, params, graph.provenance, graph)
    else:
        mature = mature_train(train, horizon, params['cutoff'])
        if len(mature) != len(train) or mature.empty or mature[target_column(horizon)].nunique() < 2:
            raise ValueError('adapter input must contain only mature two-class training rows')
        x = model_features(train, features)
        y = train[target_column(horizon)].to_numpy(int)
        w = training_weights(train, horizon, params)
        if not features or not np.isfinite(x.to_numpy()).all():
            raise ValueError('finite causal feature state required')
        state, estimator = {}, None
        if family == 'logistic':
            state = logistic_fit(x, y, w, params)
        elif family == 'logistic_smooth':
            state = fit_smooth(train, features, horizon, params)
        elif family in ('linear_return', *STAT_FAMILIES):
            early, late, split = mapping_split(train, horizon, params)
            proof = {'base_fit_before': str(split), 'mapping_first_observation': str(late.observation_time.min()),
                     'mapping_max_known_at': str(late[f'target_known_at_{horizon}'].max()),
                     'mapping_rows': len(late), 'final_cutoff': params['cutoff']}
            if family == 'linear_return':
                from sklearn.linear_model import Ridge
                def ridge(data):
                    returns = data[f'target_price_{horizon}'].to_numpy(float) / data['_s3_raw_close'].to_numpy(float) - 1
                    if not np.isfinite(returns).all():
                        raise ValueError('invalid existing-horizon return target')
                    return fit_event(params, 'ridge-return', lambda: Ridge(alpha=float(params.get('alpha', 1))).fit(
                        model_features(data, features), returns, sample_weight=training_weights(data, horizon, params)))
                initial = ridge(early)
                signal = initial.predict(model_features(late, features))
                mapping = logistic_fit(np.asarray(signal).reshape(-1, 1), late[target_column(horizon)].to_numpy(int),
                                       training_weights(late, horizon, params), {**params, 'C': 1e6, 'l1_ratio': 0,
                                                                                  'solver': 'lbfgs', 'max_iter': 20000})
                final = ridge(train)
                state = {'coef': final.coef_.tolist(), 'intercept': float(final.intercept_), 'mapping': mapping, 'mapping_proof': proof}
            else:
                early_state = fit_stat_state(family, early, params)
                # Internal mapper eligibility is declared before statistical fit:
                # same1000bar/64day history, not a post-hoc successful-prediction mask.
                eligible = statistical_history_mask(train, min_bars=1000, min_days=64).reindex(late.index)
                mapping_rows = late.loc[eligible]
                temporary = FittedModel(family, list(features), horizon, params, early_state)
                initialize_stat_coldstarts(temporary, train, mapping_rows, params)
                signal_all = pd.Series(stat_signal(temporary.state, family, horizon, late), index=late.index)
                signal = signal_all.loc[mapping_rows.index].to_numpy()
                if not np.isfinite(signal).all():
                    raise ValueError('statistical mapper missing predeclared eligible predictions')
                proof.update(mapping_rows=len(mapping_rows), mapping_excluded_warmup=len(late) - len(mapping_rows),
                             cold_initializations={k: v.get('coldstart_cutoff') for k, v in temporary.state['tickers'].items()})
                mapping = logistic_fit(signal.reshape(-1, 1), mapping_rows[target_column(horizon)].to_numpy(int),
                                       training_weights(mapping_rows, horizon, params), {**params, 'C': 1e6, 'l1_ratio': 0,
                                                                                          'solver': 'lbfgs', 'max_iter': 20000})
                state = {**fit_stat_state(family, train, params), 'mapping': mapping, 'mapping_proof': proof}
        elif family == 'catboost':
            from catboost import CatBoostClassifier, Pool
            settings = catboost_settings(params)
            estimator = fit_event(params, 'catboost', lambda: CatBoostClassifier(**settings).fit(Pool(x, y, weight=w)))
            state = {'effective_params': settings, 'iterations': estimator.tree_count_}
        elif family == 'lightgbm':
            from lightgbm import LGBMClassifier
            control = CONTROL_PARAMS
            settings = {'n_jobs': params.get('threads', 4), 'random_state': params.get('seed', 42), 'verbosity': -1,
                        **{k: v for k, v in params.items() if k not in control}}
            fitted = fit_event(params, 'lightgbm', lambda: LGBMClassifier(**settings).fit(x, y, sample_weight=w))
            estimator, state = fitted.booster_, {'effective_params': settings}
        elif family == 'xgboost':
            from xgboost import XGBClassifier
            control = CONTROL_PARAMS
            settings = {'n_jobs': params.get('threads', 4), 'random_state': params.get('seed', 42), 'tree_method': 'hist',
                        **{k: v for k, v in params.items() if k not in control}}
            estimator = fit_event(params, 'xgboost', lambda: XGBClassifier(**settings).fit(x, y, sample_weight=w))
            state = {'effective_params': settings}
        model = FittedModel(family, list(features), horizon, params, state, estimator)
    if output is not None:
        model.save(output)
    return model
