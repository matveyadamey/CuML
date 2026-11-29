from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable
import os
import tempfile
import uuid

import numpy as np
import pandas as pd

from .metrics import ProfitMetric
from .scheduler import Action, Scheduler, positive_int, utc_time


@dataclass(frozen=True)
class DataSchema:
    timestamp: str = 'timestamp'
    ticker: str = 'ticker'
    price: str = 'price'
    naive_timezone: str = 'UTC'
    allow_missing_features: bool = False

    def prepare(self, data, features):
        """Normalize source column names and timestamps, and validate complete market rows."""
        source = [self.timestamp, self.ticker, self.price]
        if len(set(source)) != 3 or not data.columns.is_unique:
            raise ValueError('Input columns must be unique')
        mapping = dict(zip(source, ['timestamp', 'ticker', 'price']))
        for old, new in mapping.items():
            if old != new and new in data.columns:
                raise ValueError(f'Conflicting source column: {new}')
        df = data.rename(columns=mapping)
        columns = list(dict.fromkeys(['timestamp', 'ticker', 'price', *features]))
        missing = set(columns)-set(df.columns)
        if missing:
            raise ValueError(f'Missing columns: {sorted(missing)}')
        df = df.loc[:, columns].copy()
        if df.timestamp.isna().any() or df.ticker.isna().any():
            raise ValueError('Missing timestamp or ticker')
        if self.naive_timezone == 'UTC':
            df['timestamp'] = pd.to_datetime(df.timestamp, utc=True, format='mixed')
        else:
            def localize(value):
                """Localize naive timestamps and preserve explicitly aware timestamps."""
                t = pd.Timestamp(value)
                return (t.tz_localize(self.naive_timezone) if t.tzinfo is None else t).tz_convert('UTC')
            df['timestamp'] = pd.to_datetime(df.timestamp.map(localize), utc=True)
        df['ticker'] = df.ticker.astype(str)
        df['price'] = pd.to_numeric(df.price, errors='raise').astype(float)
        if df.timestamp.isna().any() or (df.ticker.str.strip() == '').any():
            raise ValueError('Invalid timestamp or ticker')
        if (~np.isfinite(df.price) | (df.price <= 0)).any() or df.duplicated(['timestamp', 'ticker']).any():
            raise ValueError('Invalid price or duplicate (timestamp, ticker)')
        for feature in features:
            if feature in ('price', 'ticker', 'timestamp'):
                continue
            if not self.allow_missing_features and df[feature].isna().any():
                raise ValueError(f'Missing values in {feature}')
            if pd.api.types.is_numeric_dtype(df[feature]) and np.isinf(df[feature].to_numpy(dtype=float, na_value=np.nan)).any():
                raise ValueError(f'Infinite values in {feature}')
        return df.sort_values(['timestamp', 'ticker'], kind='stable').reset_index(drop=True)


@dataclass(frozen=True)
class Horizon:
    bars: int | None = 1
    elapsed: str | None = None
    max_delay: str | None = None

    def __post_init__(self):
        """Require exactly one horizon type; optionally reject stale elapsed exits."""
        if (self.bars is None) == (self.elapsed is None):
            raise ValueError('Choose exactly one of bars or elapsed')
        if self.bars is not None:
            positive_int(self.bars, 'bars')
        for name in ('elapsed', 'max_delay'):
            value = getattr(self, name)
            if value is not None:
                delta = pd.Timedelta(value)
                if pd.isna(delta) or delta < pd.Timedelta(0) or (name == 'elapsed' and delta == pd.Timedelta(0)):
                    raise ValueError(f'Invalid {name}')
        if self.max_delay is not None and self.elapsed is None:
            raise ValueError('max_delay is supported for elapsed horizons only')

    def status(self, origin, current):
        """Return waiting, ready or expired for the same ticker's new market bar."""
        if self.bars is not None:
            return 'ready' if current['bar_index']-origin['bar_index'] >= self.bars else 'waiting'
        deadline = origin['timestamp'] + pd.Timedelta(self.elapsed)
        if current['timestamp'] < deadline:
            return 'waiting'
        if self.max_delay is not None and current['timestamp'] > deadline + pd.Timedelta(self.max_delay):
            return 'expired'
        return 'ready'

    def expired(self, origin, now):
        """Check expiration even when the ticker has not produced a new bar."""
        if self.max_delay is None:
            return False
        deadline = origin['timestamp']+pd.Timedelta(self.elapsed)+pd.Timedelta(self.max_delay)
        return now > deadline

    def name(self):
        """Return the horizon label used in logs and reports."""
        return f'{self.bars}bars' if self.bars is not None else str(self.elapsed)


def direction_target(entry, exit_row):
    """Return one for a strictly positive price move, otherwise zero."""
    return int(exit_row['price'] > entry['price'])


@dataclass(frozen=True)
class TrainingContext:
    frame: pd.DataFrame
    features: tuple
    weights: np.ndarray
    now: pd.Timestamp
    action: Action
    horizon: str
    new_labels: np.ndarray
    forecast_history: pd.DataFrame | None = None

    @property
    def X(self):
        """Return model input columns in their configured order."""
        return self.frame.loc[:, list(self.features)]

    @property
    def y(self):
        """Return matured targets only."""
        return self.frame.target

    def subset(self, mask):
        """Filter rows, weights and new-label flags together."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (len(self.frame),):
            raise ValueError('Invalid subset mask')
        return TrainingContext(self.frame.loc[mask].reset_index(drop=True), self.features,
                               self.weights[mask], self.now, self.action, self.horizon,
                               self.new_labels[mask], self.forecast_history)


@dataclass(frozen=True)
class PredictionContext:
    frame: pd.DataFrame
    features: tuple
    now: pd.Timestamp
    horizon: str

    @property
    def X(self):
        """Return the feature matrix for the current timestamp."""
        return self.frame.loc[:, list(self.features)]


@dataclass(frozen=True)
class ScheduleContext:
    now: pd.Timestamp
    default_action: Action
    current_rows: pd.DataFrame
    new_labels: pd.DataFrame
    settled: pd.DataFrame
    generation: int
    revision: int
    last_retrain: pd.Timestamp | None
    last_update: pd.Timestamp | None
    untrained: int


@dataclass(frozen=True)
class StepResult:
    timestamp: pd.Timestamp
    rows: pd.DataFrame
    forecasts: pd.DataFrame
    settled: pd.DataFrame
    event: dict | None
    expired: int


class UpdateStatus(str, Enum):
    NO_CHANGE = 'no_change'


NO_CHANGE = UpdateStatus.NO_CHANGE


@dataclass(frozen=True)
class ModelHooks:
    pretrain: Callable
    predict: Callable
    update: Callable | None = None
    contextual: bool = False
    clone: Callable = deepcopy

    def fit(self, context):
        """Call the legacy or context-aware pretrain function."""
        if self.contextual:
            return self.pretrain(context)
        return self.pretrain(context.X, context.y, context.weights)

    def refresh(self, model, context):
        """Update an isolated candidate so a failed update cannot mutate the active model."""
        candidate = self.clone(model)
        if self.contextual:
            return self.update(candidate, context)
        return self.update(candidate, context.X, context.y, context.weights)

    def infer(self, model, context):
        """Predict without mutating the model; allow a vector or a named prediction table."""
        return self.predict(model, context if self.contextual else context.X)


class Validation:
    def __init__(self, hooks, features, scheduler=None, metric=None, recent_weight=3.0,
                 recent_days=7, *, schema=None, horizon=None, target_fn=direction_target,
                 weight_fn=None, min_samples=2, min_classes=2, signal_every_bars=1,
                 store_forecasts=True, prediction_validator=None, model_validator=None, include_forecast_history=False, min_update_classes=None, schedule_fn=None, run_id=None):
        """Configure a chronological runner without binding it to a model library or horizon."""
        self.hooks = hooks
        self.features = tuple(features)
        reserved = {'target', 'label_time', 'future_price', 'exit_price', 'realized_return',
                    'entry_time', 'bar_index', 'forecast_id', 'generation', 'revision',
                    'p_up', 'quantity', 'cost_bps', 'horizon'}
        if not self.features or len(set(self.features)) != len(self.features) or reserved.intersection(self.features):
            raise ValueError('Specify unique causal features without reserved names')
        if not np.isfinite(recent_weight) or recent_weight <= 0:
            raise ValueError('recent_weight must be positive')
        positive_int(recent_days, 'recent_days')
        positive_int(min_samples, 'min_samples')
        positive_int(signal_every_bars, 'signal_every_bars')
        if min_classes is not None:
            positive_int(min_classes, 'min_classes')
        if min_update_classes is not None:
            positive_int(min_update_classes, 'min_update_classes')
        self.scheduler = deepcopy(scheduler) if scheduler is not None else Scheduler()
        if self.scheduler.last_retrain is not None or self.scheduler.last_update is not None:
            raise ValueError('A fresh runner requires a fresh scheduler; use load to resume')
        self.metric = metric if metric is not None else ProfitMetric()
        self.schema = schema if schema is not None else DataSchema()
        self.horizon = horizon if horizon is not None else Horizon()
        self.target_fn, self.weight_fn = target_fn, weight_fn
        self.recent_weight, self.recent_days = recent_weight, recent_days
        self.min_samples, self.min_classes = min_samples, min_classes
        self.min_update_classes = min_update_classes
        self.signal_every_bars, self.store_forecasts = signal_every_bars, store_forecasts
        self.prediction_validator = prediction_validator
        self.model_validator = model_validator
        self.include_forecast_history = include_forecast_history
        self.schedule_fn = schedule_fn
        self.run_id = str(run_id) if run_id is not None else uuid.uuid4().hex
        self.model = None
        self.generation = self.revision = 0
        self.last_time = None
        self.bar_indices = {}
        self.origins = {}
        self.pending = {}
        self.labels = deque()
        self.untrained = 0
        self.forecasts = []
        self.events = []
        self.expired_forecasts = 0

    def _prepare(self, data):
        """Enforce complete, strictly increasing timestamp batches across calls."""
        df = self.schema.prepare(data, self.features)
        if not df.empty and self.last_time is not None and df.timestamp.min() <= self.last_time:
            raise ValueError('Late or duplicate event; submit each timestamp once as a complete batch')
        return df

    def _observe(self, batch):
        """Stage matured targets and forecast outcomes without mutating persistent state."""
        origins, pending, indices = {}, {}, {}
        labels, settlements, current, expired = [], [], [], 0
        for raw in batch.to_dict('records'):
            ticker = raw['ticker']
            row = dict(raw, bar_index=self.bar_indices.get(ticker, -1)+1)
            indices[ticker] = row['bar_index']
            current.append(row)
            remaining = []
            for origin in self.origins.get(ticker, []):
                status = self.horizon.status(origin, row)
                if status == 'waiting':
                    remaining.append(origin)
                elif status == 'ready':
                    target = self.target_fn(dict(origin), dict(row))
                    if np.ndim(target) != 0 or pd.isna(target):
                        raise ValueError('target_fn must return one non-missing scalar')
                    labels.append(dict(origin, target=target, label_time=row['timestamp']))
                elif status != 'expired':
                    raise ValueError(f'Unknown horizon status: {status}')
            origins[ticker] = [*remaining, row]
            remaining = []
            for origin, forecast in self.pending.get(ticker, []):
                status = self.horizon.status(origin, row)
                if status == 'waiting':
                    remaining.append((origin, forecast))
                elif status == 'ready':
                    settlements.append(self.metric.evaluate(dict(forecast), row['price'], row['timestamp']))
                elif status == 'expired':
                    expired += 1
                else:
                    raise ValueError(f'Unknown horizon status: {status}')
            pending[ticker] = remaining
        expiry = getattr(self.horizon, 'expired', None)
        if expiry is not None and (not isinstance(self.horizon, Horizon) or self.horizon.max_delay is not None):
            now = current[0]['timestamp']
            for ticker in self.origins.keys()-origins.keys():
                previous_origins = self.origins[ticker]
                remaining = [origin for origin in previous_origins if not expiry(origin, now)]
                if len(remaining) != len(previous_origins):
                    origins[ticker] = remaining
                previous_pending = self.pending.get(ticker, [])
                remaining_pending = [(origin, forecast) for origin, forecast in previous_pending
                                     if not expiry(origin, now)]
                if len(remaining_pending) != len(previous_pending):
                    pending[ticker] = remaining_pending
                    expired += len(previous_pending)-len(remaining_pending)
        return origins, pending, indices, labels, settlements, current, expired

    def _training_context(self, now, action, new_labels, settlements):
        """Assemble the scheduled replay window and time-aware sample weights."""
        history = self.scheduler.window(pd.DataFrame([*self.labels, *new_labels]), now, action)
        if history.empty:
            return None
        new_mask = np.ones(len(history), dtype=bool) if self.scheduler.last_update is None else (
            history.label_time > self.scheduler.last_update).to_numpy()
        if self.weight_fn is not None:
            weights = np.asarray(self.weight_fn(history.copy(), now, action), dtype=float)
        elif action == Action.UPDATE:
            recent = history.timestamp >= now-pd.Timedelta(days=self.recent_days)
            weights = np.where(recent, self.recent_weight, 1.0)
        else:
            weights = np.ones(len(history))
        if weights.shape != (len(history),) or not np.isfinite(weights).all() or (weights < 0).any() or not (weights > 0).any():
            raise ValueError('Invalid sample weights')
        forecast_history = None
        if self.include_forecast_history:
            forecast_history = pd.concat([self.metric.frame(), pd.DataFrame(settlements)], ignore_index=True)
            if not forecast_history.empty:
                mask = forecast_history.exit_time.notna() & (forecast_history.exit_time <= now)
                start = self.scheduler.window_start(now, action)
                if start is not None:
                    mask &= forecast_history.entry_time >= start
                forecast_history = forecast_history.loc[mask].reset_index(drop=True)
        return TrainingContext(history, self.features, weights, now, action, self.horizon.name(), new_mask, forecast_history)

    def _refresh(self, now, new_labels, settlements, current_rows, initial=False):
        """Prepare a candidate model and event; defer insufficient training windows."""
        action = self.scheduler.due(now, self.untrained+len(new_labels) > 0)
        if self.schedule_fn is not None and not initial:
            context = ScheduleContext(now, action, pd.DataFrame(current_rows), pd.DataFrame(new_labels),
                                      pd.DataFrame(settlements), self.generation, self.revision,
                                      self.scheduler.last_retrain, self.scheduler.last_update,
                                      self.untrained+len(new_labels))
            decision = self.schedule_fn(context)
            if decision is not None:
                action = Action(decision)
        if action == Action.NONE or (action == Action.UPDATE and self.hooks.update is None):
            return self.model, Action.NONE, None
        context = self._training_context(now, action, new_labels, settlements)
        sufficient = context is not None and int((context.weights > 0).sum()) >= self.min_samples
        classes = self.min_classes if action == Action.PRETRAIN else self.min_update_classes
        if sufficient and classes is not None:
            sufficient = context.y.loc[context.weights > 0].nunique() >= classes
        if sufficient and action == Action.UPDATE:
            sufficient = bool((context.new_labels & (context.weights > 0)).any())
        if not sufficient:
            if initial:
                raise ValueError('Insufficient matured training data for pretrain')
            return self.model, Action.NONE, dict(timestamp=now, action='deferred_'+action.value,
                                                reason='insufficient eligible labels')
        candidate = self.hooks.fit(context) if action == Action.PRETRAIN else self.hooks.refresh(self.model, context)
        if candidate is NO_CHANGE:
            if action != Action.UPDATE:
                raise ValueError('NO_CHANGE is only valid for online updates')
            return self.model, action, dict(timestamp=now, action='no_change', generation=self.generation,
                                            revision=self.revision, n_train=len(context.frame),
                                            n_new=int(context.new_labels.sum()),
                                            min_feature_time=context.frame.timestamp.min(),
                                            max_label_time=context.frame.label_time.max())
        if candidate is None:
            raise ValueError('Training hook must return a fitted model')
        if self.model_validator is not None:
            self.model_validator(candidate, context)
        generation = self.generation+int(action == Action.PRETRAIN)
        revision = 0 if action == Action.PRETRAIN else self.revision+1
        event = dict(timestamp=now, action=action.value, generation=generation, revision=revision,
                     n_train=len(context.frame), n_new=int(context.new_labels.sum()),
                     min_feature_time=context.frame.timestamp.min(), max_label_time=context.frame.label_time.max())
        return candidate, action, event

    def _predictions(self, model, rows, now, generation, revision):
        """Validate model outputs, keep extra forecast fields and stage new virtual positions."""
        if not rows:
            return []
        context = PredictionContext(pd.DataFrame(rows), self.features, now, self.horizon.name())
        result = self.hooks.infer(model, context)
        if isinstance(result, (pd.DataFrame, dict)):
            predictions = pd.DataFrame(result).reset_index(drop=True)
        else:
            values = np.asarray(result)
            if values.shape != (len(rows),):
                raise ValueError('Predict must return a vector or named table with one row per input')
            predictions = pd.DataFrame({'p_up': values})
        if not predictions.columns.is_unique or len(predictions) != len(rows):
            raise ValueError('Invalid prediction shape or duplicate prediction fields')
        if self.prediction_validator is not None:
            self.prediction_validator(predictions.copy())
        elif 'p_up' not in predictions:
            raise ValueError('Missing p_up; provide a custom prediction validator and metric for other targets')
        if 'p_up' in predictions:
            p = pd.to_numeric(predictions.p_up, errors='raise').to_numpy(dtype=float)
            if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
                raise ValueError('p_up must be finite and in [0, 1]')
            predictions['p_up'] = p
        forecasts = []
        for row, prediction in zip(rows, predictions.to_dict('records')):
            metadata = dict(forecast_id=f'{self.run_id}:{self.horizon.name()}:{row["ticker"]}:{now.isoformat()}',
                            ticker=row['ticker'], entry_time=now, entry_price=row['price'],
                            generation=generation, revision=revision, horizon=self.horizon.name())
            position = self.metric.open(dict(prediction), dict(row))
            if set(prediction).intersection(metadata) or set(position).intersection({*metadata, *prediction}):
                raise ValueError('Prediction or policy overwrites reserved forecast fields')
            forecasts.append(dict(metadata, **prediction, **position))
        return forecasts

    def _commit_training(self, candidate, action, event, now):
        """Commit version counters and the schedule after candidate validation."""
        if action != Action.NONE:
            self.scheduler.commit(action, now)
            self.model = candidate
            self.generation, self.revision = event['generation'], event['revision']
            self.untrained = 0
        if event is not None:
            self.events.append(event)

    def _commit_observation(self, staged, now):
        """Commit observations and prune only labels outside every configured window."""
        origins, pending, indices, labels, settlements, _, expired = staged
        self.metric.record(settlements)
        self.origins.update(origins)
        self.pending.update(pending)
        self.bar_indices.update(indices)
        self.labels.extend(labels)
        self.untrained += len(labels)
        self.expired_forecasts += expired
        self.last_time = now
        cutoff = self.scheduler.retention_cutoff(now)
        if cutoff is not None:
            while self.labels and self.labels[0]['label_time'] < cutoff:
                self.labels.popleft()

    def _step(self, batch, now, *, predict=True, initial=False, adapt=True):
        """Settle, train and predict before committing the batch to runner state."""
        staged = self._observe(batch)
        candidate, action, event = self._refresh(now, staged[3], staged[4], staged[5], initial) if (predict and adapt) or initial else (self.model, Action.NONE, None)
        forecasts = []
        if predict:
            generation = self.generation if action == Action.NONE else event['generation']
            revision = self.revision if action == Action.NONE else event['revision']
            rows = [row for row in staged[5] if row['bar_index'] % self.signal_every_bars == 0]
            forecasts = self._predictions(candidate, rows, now, generation, revision)
            row_by_ticker = {row['ticker']: row for row in rows}
            for forecast in forecasts:
                ticker = forecast['ticker']
                staged[1][ticker].append((row_by_ticker[ticker], forecast))
        self._commit_observation(staged, now)
        self._commit_training(candidate, action, event, now)
        if self.store_forecasts:
            self.forecasts.extend(dict(forecast) for forecast in forecasts)
        if not predict:
            return None
        return StepResult(now, pd.DataFrame(staged[5]), pd.DataFrame(forecasts),
                          pd.DataFrame(staged[4]), dict(event) if event is not None else None,
                          staged[6])

    def bootstrap(self, history, *, predict_last=False):
        """Fit on historical matured labels; optionally issue the first forecast at the split boundary."""
        if self.last_time is not None:
            raise RuntimeError('Bootstrap requires a fresh runner')
        df = self._prepare(history)
        if df.empty:
            raise ValueError('Empty pretrain history')
        last = df.timestamp.iloc[-1]
        try:
            for now, batch in df.groupby('timestamp', sort=True):
                self._step(batch, now, predict=predict_last and now == last, initial=now == last)
        except Exception:
            self.last_time = None
            self.bar_indices.clear()
            self.origins.clear()
            self.pending.clear()
            self.labels.clear()
            self.untrained = 0
            raise
        return self

    def iter_run(self, data, n_steps=None, *, adapt=True):
        """Yield one committed step at a time for dashboards, logging or an external simulator."""
        if self.model is None:
            raise RuntimeError('Call bootstrap first')
        if n_steps is not None:
            positive_int(n_steps, 'n_steps')
        for i, (now, batch) in enumerate(self._prepare(data).groupby('timestamp', sort=True)):
            if n_steps is not None and i >= n_steps:
                break
            yield self._step(batch, now, adapt=adapt)

    def run(self, data, n_steps=None, *, adapt=True):
        """Replay complete timestamp batches and return their forecasts as one table."""
        results = [step.forecasts for step in self.iter_run(data, n_steps, adapt=adapt)
                   if not step.forecasts.empty]
        return pd.concat(results, ignore_index=True) if results else pd.DataFrame()

    def step(self, data, *, adapt=True):
        """Process one live timestamp and return the complete step result."""
        if self.model is None:
            raise RuntimeError('Call bootstrap first')
        df = self._prepare(data)
        if df.timestamp.nunique() != 1:
            raise ValueError('Inference requires exactly one timestamp batch')
        return self._step(df, df.timestamp.iloc[0], adapt=adapt)

    def inference(self, data, *, adapt=True):
        """Return the forecasts of one complete timestamp; use step for full diagnostics."""
        return self.step(data, adapt=adapt).forecasts

    def report(self, since=None, **filters):
        """Return overall and version-specific metrics plus outstanding forecast counts."""
        return dict(overall=self.metric.summary(since=since, **filters),
                    current_generation=self.metric.summary(generation=self.generation, since=since, **filters),
                    current_revision=self.metric.summary(generation=self.generation, revision=self.revision, since=since, **filters),
                    pending_forecasts=sum(map(len, self.pending.values())),
                    expired_forecasts=self.expired_forecasts)

    def export(self, directory):
        """Export metrics, forecasts and model update events as separate CSV tables."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        self.metric.frame().to_csv(path/'trades.csv', index=False)
        pd.DataFrame(self.forecasts).to_csv(path/'forecasts.csv', index=False)
        pd.DataFrame(self.events).to_csv(path/'scheduler_events.csv', index=False)

    def save(self, path):
        """Atomically checkpoint the runner and its model using cloudpickle."""
        import cloudpickle
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.')
        try:
            with os.fdopen(fd, 'wb') as file:
                cloudpickle.dump(self, file)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp, path)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)

    @classmethod
    def load(cls, path):
        """Restore a trusted checkpoint only; pickle can execute arbitrary code on loading."""
        import cloudpickle
        with open(path, 'rb') as file:
            runner = cloudpickle.load(file)
        if not isinstance(runner, cls):
            raise TypeError('Checkpoint is not a Validation runner')
        return runner
