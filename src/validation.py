import pickle
from pathlib import Path
from typing import Callable

import pandas as pd

from .data import Horizon, evaluable_mask, label_known_at, prepare, target_column, trainable_mask
from .metrics import compute_metrics
from .online import OnlineModel
from .pretrain import pretrain
from .scheduler import Scheduler


def prediction_frame(chunk: pd.DataFrame, p_up: pd.Series, horizon: Horizon, step_time: pd.Timestamp, eligible: pd.Series) -> pd.DataFrame:
    """
    Вход: chunk - свечи шага после build_labels(), p_up - прогнозы, horizon, step_time - время шага, eligible - маска оценки
    Выход: ticker, begin, observation_time, p_up, target, step_time, target_known_at, entry_price, exit_price, eligible
    """
    return pd.DataFrame({
        "ticker": chunk["ticker"],
        "begin": chunk["begin"],
        "observation_time": chunk["observation_time"],
        "p_up": p_up,
        "target": chunk[target_column(horizon)],
        "step_time": step_time,
        "target_known_at": chunk[f"target_known_at_{horizon}"],
        "entry_price": chunk["close"],
        "exit_price": chunk[f"target_price_{horizon}"],
        "eligible": eligible,
    })


def validate(
    df: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    horizon: Horizon,
    scheduler: Scheduler | None = None,
    pretrain_fn: Callable[[pd.DataFrame, Horizon, dict | None], Path] = pretrain,
    model_cls: Callable[[Path], OnlineModel] = OnlineModel,
    params: dict | None = None,
    *,
    final_model_path: str | Path | None = None,
    initial_train_cutoff: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, float | None]]:
    """
    Вход: df после build_labels(), [start, end), horizon, scheduler, pretrain_fn, model_cls, params,
          final_model_path - куда сохранить итоговую модель, initial_train_cutoff - граница первого обучения, если раньше start
    Шаг pretrain: model = model_cls(pretrain_fn(строки с таргетом, известным к t, в окне scheduler.pretrain_window, horizon, params))
    Шаг update: model.update(строк, чей таргет стал известен с прошлого шага)
    После шага: predict_proba без колонок target_* для свечей, закрывшихся в [t, t_next)
    Выход: прогнозы (ticker, begin, observation_time, p_up, target, step_time, target_known_at, entry_price, exit_price, eligible)
           с attrs["training_events"], compute_metrics по eligible - таргет известен до end
    """
    df = prepare(df)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    sched = scheduler or Scheduler()
    steps = list(sched.steps(start, end))
    close = df["observation_time"]
    future = [c for c in df if c.startswith("target_")]
    known_at = label_known_at(df, horizon)
    eligible = evaluable_mask(df, horizon, now=end) & (known_at <= end)
    preds, events, model = [], [], None

    for step, t_next in zip(steps, [s.time for s in steps[1:]] + [end]):
        t = min(step.time, pd.Timestamp(initial_train_cutoff)) if model is None and initial_train_cutoff is not None else step.time
        known = trainable_mask(df, t, horizon)
        if step.action == "pretrain":
            train = df[known if sched.pretrain_window is None else known & (close >= t - sched.pretrain_window)]
            print(f"pretrain {step.time.isoformat()} {horizon}: {len(train)} rows", flush=True)
            model = model_cls(pretrain_fn(train, horizon, params))
            events.append({"time": step.time.isoformat(), "action": "pretrain", "available_rows": len(train), "used_rows": len(train)})
        else:
            new = df[known & ~known_prev]
            model.update(new)
            events.append({"time": step.time.isoformat(), "action": "update", "new_rows": len(new)})
        known_prev = known

        chunk = df[(close >= step.time) & (close < t_next)]
        if not chunk.empty:
            preds.append(prediction_frame(chunk, model.predict_proba(chunk.drop(columns=future)), horizon, step.time, eligible[chunk.index]))

    out = pd.concat(preds, ignore_index=True).sort_values(["observation_time", "ticker"], kind="stable").reset_index(drop=True)
    ok = out["eligible"]
    metrics = compute_metrics(out.loc[ok, "target"].to_numpy(float), out.loc[ok, "p_up"].to_numpy(float))
    if final_model_path is not None:
        model.save(final_model_path)
    out.attrs["training_events"] = events

    return out, metrics


def inference(model: OnlineModel, df: pd.DataFrame, last: pd.Timestamp, now: pd.Timestamp, horizon: Horizon) -> pd.DataFrame:
    """
    Вход: model - OnlineModel или DyadicEnsemble, df - полный датасет со свежими свечами, last - время прошлого вызова, now - текущее время, horizon
    Выход: прогнозы (ticker, begin, p_up) для свечей, закрывшихся в (last, now]; перед прогнозом модель дообучается на таргетах, ставших известными в (last, now]
    """
    df = prepare(df)
    model.update(df[trainable_mask(df, now, horizon) & ~trainable_mask(df, last, horizon)])

    new = df[(df["observation_time"] > last) & (df["observation_time"] <= now)]
    return pd.DataFrame({"ticker": new["ticker"], "begin": new["begin"], "p_up": model.predict_proba(new)}).reset_index(drop=True)


def save_model(model: OnlineModel, path: str | Path) -> Path:
    """
    Вход: model - OnlineModel или DyadicEnsemble вместе с буфером, path
    Выход: path; модель целиком в pickle
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(model))
    return path


def load_model(path: str | Path) -> OnlineModel:
    """
    Вход: path из save_model() - только свой файл, pickle исполняет код при загрузке
    Выход: модель
    """
    return pickle.loads(Path(path).read_bytes())
