from dataclasses import dataclass
from enum import Enum

import pandas as pd


class Action(str, Enum):
    NONE = 'none'
    PRETRAIN = 'pretrain'
    UPDATE = 'update'


def positive_int(value, name):
    """Reject non-positive integers and booleans in configuration."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def utc_time(value):
    """Convert a timestamp to UTC; naive timestamps are interpreted as UTC."""
    result = pd.to_datetime(value, utc=True, errors='raise')
    if not isinstance(result, pd.Timestamp) or pd.isna(result):
        raise ValueError('Expected a valid scalar timestamp')
    return result


@dataclass
class Scheduler:
    retrain_months: int | None = 2
    train_window_months: int | None = 2
    update_interval: str | None = '1h'
    update_window_months: int | str | None = None
    last_retrain: pd.Timestamp | None = None
    last_update: pd.Timestamp | None = None
    retrain_interval: str | None = None
    train_window_duration: str | None = None
    update_window_duration: str | None = None

    def __post_init__(self):
        """Validate calendar windows and optional fixed-duration schedules."""
        for name in ('retrain_months', 'train_window_months', 'update_window_months'):
            value = getattr(self, name)
            if value is not None and not (name == 'update_window_months' and value == 'all'):
                positive_int(value, name)
        for name in ('update_interval', 'retrain_interval', 'train_window_duration', 'update_window_duration'):
            value = getattr(self, name)
            if value is not None:
                interval = pd.Timedelta(value)
                if pd.isna(interval) or interval <= pd.Timedelta(0):
                    raise ValueError(f'{name} must be positive')
        if self.last_retrain is not None:
            self.last_retrain = utc_time(self.last_retrain)
        if self.last_update is not None:
            self.last_update = utc_time(self.last_update)
        if self.last_update is not None and (self.last_retrain is None or self.last_update < self.last_retrain):
            raise ValueError('Invalid scheduler state')

    def due(self, now, has_new_labels=True):
        """Return one action; a full refit has priority over incremental training."""
        now = utc_time(now)
        if self.last_update is not None and now < self.last_update:
            raise ValueError('Scheduler time cannot move backwards')
        if self.last_retrain is None:
            return Action.PRETRAIN
        if self.retrain_interval is not None:
            next_refit = self.last_retrain + pd.Timedelta(self.retrain_interval)
        elif self.retrain_months is not None:
            next_refit = self.last_retrain + pd.DateOffset(months=self.retrain_months)
        else:
            next_refit = None
        if next_refit is not None and now >= next_refit:
            return Action.PRETRAIN
        if has_new_labels and self.update_interval is not None:
            if self.last_update is None or now >= self.last_update + pd.Timedelta(self.update_interval):
                return Action.UPDATE
        return Action.NONE

    def window_months(self, action):
        """Choose an independent replay window or the full pretrain window."""
        if action == Action.UPDATE and self.update_window_months is not None:
            return None if self.update_window_months == 'all' else self.update_window_months
        return self.train_window_months

    def window_start(self, now, action):
        """Resolve an optional fixed-duration or calendar-based history boundary."""
        now = utc_time(now)
        if action == Action.UPDATE and self.update_window_duration is not None:
            return now - pd.Timedelta(self.update_window_duration)
        if action == Action.UPDATE and self.update_window_months is not None:
            months = self.window_months(action)
            return None if months is None else now - pd.DateOffset(months=months)
        if self.train_window_duration is not None:
            return now - pd.Timedelta(self.train_window_duration)
        months = self.window_months(action)
        return None if months is None else now - pd.DateOffset(months=months)

    def window(self, labels, now, action=Action.PRETRAIN):
        """Select only matured targets and eligible feature timestamps."""
        now = utc_time(now)
        if labels.empty:
            return labels.copy()
        mask = (labels.label_time <= now) & (labels.timestamp <= now)
        start = self.window_start(now, action)
        if start is not None:
            mask &= labels.timestamp >= start
        return labels.loc[mask].sort_values(['timestamp', 'ticker'], kind='stable').reset_index(drop=True)

    def retention_cutoff(self, now):
        """Return the earliest label time worth keeping, or None for unlimited history."""
        starts = [self.window_start(now, Action.PRETRAIN), self.window_start(now, Action.UPDATE)]
        return None if None in starts else min(starts)

    def commit(self, action, now):
        """Advance the schedule only after a successful training action."""
        now = utc_time(now)
        if action == Action.NONE:
            return
        if action not in (Action.PRETRAIN, Action.UPDATE):
            raise ValueError('Unknown action')
        if self.last_update is not None and now < self.last_update:
            raise ValueError('Scheduler time cannot move backwards')
        if action == Action.UPDATE and self.last_retrain is None:
            raise ValueError('Pretrain must precede online updates')
        if action == Action.PRETRAIN:
            self.last_retrain = now
        self.last_update = now
