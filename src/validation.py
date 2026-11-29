import pickle
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .data import Horizon, evaluable_mask, label_known_at, prepare, target_column, trainable_mask
from .metrics import compute_metrics
from .online import OnlineModel
from .pretrain import pretrain
from .scheduler import Scheduler


def validate(
    df: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    horizon: Horizon,
    scheduler: Scheduler | None = None,
    pretrain_fn=pretrain,
    model_cls=OnlineModel,
    params: dict | None = None,
    *,
    train_filter: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    final_model_path: str | Path | None = None,
    initial_train_cutoff: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, float | None]]:
    """Replay [start,end) by candle observation time, fitting only mature labels.

    The caller binds model paths and feature lists through pretrain_fn/model_cls.
    Test-period prices and target columns never reach the prediction input.
    Outcomes maturing after end are pending, not silently scored.
    """
    df = prepare(df)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    schedule = scheduler or Scheduler()
    steps = list(schedule.steps(start, end))
    close = df['observation_time']
    target = target_column(horizon)
    future_columns = [c for c in df if c.startswith('target_')]
    label_times = label_known_at(df, horizon)
    eligible = evaluable_mask(df, horizon, now=end) & (label_times <= end)
    preds, events = [], []
    model = None
    for step, t_next in zip(steps, [s.time for s in steps[1:]] + [end]):
        fit_time = step.time
        if model is None and initial_train_cutoff is not None:
            fit_time = min(step.time, pd.Timestamp(initial_train_cutoff))
        known = trainable_mask(df, fit_time, horizon)
        if step.action == 'pretrain':
            window_start = None if schedule.pretrain_window is None else fit_time - schedule.pretrain_window
            mask = known if window_start is None else known & (close >= window_start)
            train = df.loc[mask]
            available_rows = len(train)
            if train_filter is not None:
                train = train_filter(train)
            if train.empty:
                raise ValueError(f'No mature training labels at {step.time} for {horizon}')
            print(f'pretrain {step.time.isoformat()} {horizon}: {len(train)} rows', flush=True)
            model = model_cls(pretrain_fn(train, horizon, params))
            event = {'time': step.time.isoformat(), 'action': 'pretrain',
                     'available_rows': available_rows, 'used_rows': len(train)}
        else:
            new = df.loc[known & ~known_prev]
            model.update(new)
            event = {'time': step.time.isoformat(), 'action': 'update', 'new_rows': len(new)}
        events.append(event)
        known_prev = known

        # Each timestamp is predicted once, AFTER the action at its left boundary.
        chunk = df.loc[(close >= step.time) & (close < t_next)]
        if chunk.empty:
            continue
        probabilities = np.asarray(model.predict_proba(chunk.drop(columns=future_columns)), dtype=float)
        if probabilities.shape != (len(chunk),) or not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
            raise ValueError('Model must return one finite probability in [0,1] per input row')
        preds.append(pd.DataFrame({
            'ticker': chunk['ticker'], 'begin': chunk['begin'],
            'observation_time': close.loc[chunk.index], 'p_up': probabilities,
            'target': chunk[target], 'step_time': step.time,
            'target_known_at': label_times.loc[chunk.index],
            'entry_price': chunk['close'], 'exit_price': chunk[f'target_price_{horizon}'],
            'eligible': eligible.loc[chunk.index],
        }))
    if not preds:
        raise ValueError('No observed candles in the requested evaluation period')
    predictions = pd.concat(preds, ignore_index=True).sort_values(
        ['observation_time', 'ticker'], kind='stable').reset_index(drop=True)
    ok = predictions['eligible']
    metrics = compute_metrics(predictions.loc[ok, 'target'].to_numpy(float),
                              predictions.loc[ok, 'p_up'].to_numpy(float))
    if final_model_path is not None:
        model.save(final_model_path)
    predictions.attrs['training_events'] = events
    return predictions, metrics


def inference(model, df: pd.DataFrame, last: pd.Timestamp, now: pd.Timestamp, horizon: Horizon) -> pd.DataFrame:
    """
    Вход: model - OnlineModel или DyadicEnsemble, df - полный датасет со свежими свечами, last - время прошлого вызова, now - текущее время, horizon
    Выход: прогнозы (ticker, begin, p_up) для свечей, закрывшихся в (last, now]; перед прогнозом модель дообучается на таргетах, ставших известными в (last, now]
    """
    df = prepare(df)
    model.update(df[trainable_mask(df, now, horizon) & ~trainable_mask(df, last, horizon)])

    new = df[(df["observation_time"] > last) & (df["observation_time"] <= now)]
    return pd.DataFrame({"ticker": new["ticker"], "begin": new["begin"], "p_up": model.predict_proba(new)}).reset_index(drop=True)


def save_model(model, path: str | Path) -> Path:
    """
    Вход: model - OnlineModel или DyadicEnsemble вместе с буфером, path
    Выход: path; модель целиком в pickle
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(model))
    return path


def load_model(path: str | Path):
    """
    Вход: path из save_model() - только свой файл, pickle исполняет код при загрузке
    Выход: модель
    """
    return pickle.loads(Path(path).read_bytes())
