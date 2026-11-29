from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .scheduler import positive_int
from .validation import ModelHooks, NO_CHANGE


@dataclass(frozen=True)
class Member:
    weeks: int
    model: object
    fitted_at: pd.Timestamp


@dataclass(frozen=True)
class DyadicEnsemble:
    fit_member: Callable
    predict_member: Callable
    max_weeks: int | None = 8
    refresh_fraction: float = 0.25
    min_samples: int = 2
    min_classes: int | None = 2
    combine: Callable | None = None
    require_full_window: bool = True
    coverage_tolerance: str = '3d'

    def __post_init__(self):
        """Validate the maximum history length and member refresh rule."""
        if self.max_weeks is not None:
            positive_int(self.max_weeks, 'max_weeks')
        positive_int(self.min_samples, 'min_samples')
        if self.min_classes is not None:
            positive_int(self.min_classes, 'min_classes')
        if not np.isfinite(self.refresh_fraction) or self.refresh_fraction <= 0:
            raise ValueError('refresh_fraction must be positive')
        tolerance = pd.Timedelta(self.coverage_tolerance)
        if pd.isna(tolerance) or tolerance < pd.Timedelta(0):
            raise ValueError('Invalid coverage tolerance')

    def windows(self, available_weeks=None):
        """Return powers of two up to the configured cap or available history length."""
        limit = self.max_weeks if self.max_weeks is not None else available_weeks
        if limit is None:
            raise ValueError('Dynamic windows require available_weeks')
        positive_int(limit, 'available_weeks')
        return tuple(2**i for i in range(limit.bit_length()))

    def _fit(self, context, members):
        """Refit only eligible members using their own causal suffix windows."""
        result = dict(members)
        duration = context.now-context.frame.timestamp.min()+pd.Timedelta(self.coverage_tolerance)
        available = max(1, int(duration // pd.Timedelta(weeks=1)))
        for weeks in self.windows(available):
            prior = members.get(weeks)
            interval = pd.Timedelta(weeks=weeks*self.refresh_fraction)
            if prior is not None and context.now < prior.fitted_at+interval:
                continue
            start = context.now-pd.Timedelta(weeks=weeks)
            if self.require_full_window and context.frame.timestamp.min() > start+pd.Timedelta(self.coverage_tolerance):
                continue
            subset = context.subset(context.frame.timestamp >= start)
            positive = subset.weights > 0
            if positive.sum() < self.min_samples or (self.min_classes is not None and subset.y.loc[positive].nunique() < self.min_classes):
                continue
            if not (subset.weights > 0).any():
                continue
            candidate = self.fit_member(subset)
            if candidate is None:
                raise ValueError('Member fit must return a model')
            result[weeks] = Member(weeks, candidate, context.now)
        if not result:
            raise ValueError('No dyadic member has enough matured history')
        return result

    def pretrain(self, context):
        """Fit a fresh collection at the full-pretrain boundary."""
        return self._fit(context, {})

    def update(self, members, context):
        """Return a new collection with stale members replaced and others retained."""
        result = self._fit(context, members)
        if len(result) == len(members) and all(result[key] is value for key, value in members.items()):
            return NO_CHANGE
        return result

    def predict(self, members, context):
        """Expose each member probability and aggregate without using future outcomes."""
        outputs = {}
        for weeks, member in sorted(members.items()):
            values = np.asarray(self.predict_member(member.model, context), dtype=float)
            if values.shape != (len(context.frame),) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                raise ValueError(f'Invalid probability from {weeks}-week member')
            outputs[f'p_up_{weeks}w'] = values
        table = pd.DataFrame(outputs)
        if self.combine is None:
            table['p_up'] = table.mean(axis=1)
        else:
            combined = np.asarray(self.combine(table.copy(), context), dtype=float)
            if combined.shape != (len(table),):
                raise ValueError('Invalid combined prediction shape')
            table['p_up'] = combined
        return table

    def hooks(self):
        """Connect the ensemble without modifying validation, scheduler or metric code."""
        return ModelHooks(self.pretrain, self.predict, self.update, contextual=True, clone=dict)


@dataclass(frozen=True)
class StackedState:
    members: dict
    meta: object | None = None
    columns: tuple = ()
    meta_fitted_at: pd.Timestamp | None = None


@dataclass(frozen=True)
class PrequentialStacker:
    ensemble: DyadicEnsemble
    fit_meta: Callable
    predict_meta: Callable
    min_meta_samples: int = 30
    meta_interval: str = '7d'

    def __post_init__(self):
        """Validate meta-model training frequency and minimum matured sample count."""
        positive_int(self.min_meta_samples, 'min_meta_samples')
        interval = pd.Timedelta(self.meta_interval)
        if pd.isna(interval) or interval <= pd.Timedelta(0):
            raise ValueError('meta_interval must be positive')

    def _fit_meta(self, state, context):
        """Fit only on actual historical member predictions with observed outcomes."""
        columns = tuple(f'p_up_{weeks}w' for weeks in sorted(state.members))
        history = context.forecast_history
        if history is None:
            raise ValueError('Set include_forecast_history=True for prequential stacking')
        if state.meta is not None and state.columns == columns:
            if context.now < state.meta_fitted_at + pd.Timedelta(self.meta_interval):
                return state
        if not set((*columns, 'target')).issubset(history.columns):
            return state if state.meta is None or state.columns == columns else StackedState(state.members)
        train = history.dropna(subset=[*columns, 'target'])
        if len(train) < self.min_meta_samples or train.target.nunique() < 2:
            return state if state.meta is None or state.columns == columns else StackedState(state.members)
        model = self.fit_meta(train.loc[:, list(columns)], train.target)
        if model is None:
            raise ValueError('Meta fit must return a model')
        return StackedState(state.members, model, columns, context.now)

    def pretrain(self, context):
        """Train a new base ensemble; use mean probabilities until meta data is sufficient."""
        return self._fit_meta(StackedState(self.ensemble.pretrain(context)), context)

    def update(self, state, context):
        """Update stale members and meta learner independently, without mutating old state."""
        members = self.ensemble.update(state.members, context)
        if members is NO_CHANGE:
            candidate = state
        else:
            candidate = StackedState(members, state.meta, state.columns, state.meta_fitted_at)
        result = self._fit_meta(candidate, context)
        if result is state:
            return NO_CHANGE
        return result

    def predict(self, state, context):
        """Preserve all member outputs and use the fitted meta-model when available."""
        table = self.ensemble.predict(state.members, context)
        if state.meta is not None:
            values = np.asarray(self.predict_meta(state.meta, table.loc[:, list(state.columns)]), dtype=float)
            if values.shape != (len(table),):
                raise ValueError('Invalid meta prediction shape')
            table['p_up'] = values
        return table

    def hooks(self):
        """Expose the composite model through the same three hooks as a single estimator."""
        def clone(state):
            """Reuse immutable state; the implementation returns new states on updates."""
            return state
        return ModelHooks(self.pretrain, self.predict, self.update, contextual=True, clone=clone)
