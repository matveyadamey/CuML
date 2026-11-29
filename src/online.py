import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import target_column

MODES = ("append", "refit", "recalibrate")
APPEND_PARAMS = {"learning_rate": 0.01, "max_depth": 3, "num_leaves": 7, "min_data_in_leaf": 100, "feature_fraction": 0.8, "lambda_l2": 10.0}


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


class OnlineModel:
    """
    Вход: model_path — модель из pretrain(), mode — append | refit | recalibrate, параметры обновления
    Выход: модель с update, predict_proba, save
    """

    def __init__(
        self,
        model_path: str | Path,
        mode: str = "recalibrate",
        n_trees: int = 3,
        decay_rate: float = 0.9,
        calib_l2: float = 1.0,
        buffer_window: pd.Timedelta = pd.Timedelta(weeks=4),
        fit_every: pd.Timedelta = pd.Timedelta(weeks=1),
        min_rows: int = 200,
        update_params: dict | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"mode={mode!r}, ожидается один из {MODES}")

        model_path = Path(model_path)
        self.booster = lgb.Booster(model_file=str(model_path))
        self.meta = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
        self.features: list[str] = self.meta["features"]
        self.target = target_column(self.meta["horizon"])

        self.mode, self.n_trees, self.decay_rate, self.calib_l2, self.min_rows = mode, n_trees, decay_rate, calib_l2, min_rows
        self.buffer_window, self.fit_every = pd.Timedelta(buffer_window), pd.Timedelta(fit_every)
        pretrain_params = {k: v for k, v in self.meta["params"].items() if k != "n_estimators"}
        self.update_params = {**pretrain_params, **APPEND_PARAMS, **(update_params or {}), "verbosity": -1}

        online = self.meta.get("online", {})
        self.a, self.b = online.get("a", 1.0), online.get("b", 0.0)

        self.buffer = pd.DataFrame()
        self.last_fit = pd.Timestamp(self.meta["train_end"])
        self.n_updates = self.n_trees_added = 0

    def update(self, new_df: pd.DataFrame) -> None:
        """
        Вход: new_df — новые строки с наступившим таргетом
        Выход: None; раз в fit_every модель обновляется на буфере за buffer_window
        """
        if new_df.empty:
            return

        self.buffer = pd.concat([self.buffer, new_df[["ticker", "begin", self.target, *self.features]]], ignore_index=True)
        latest = self.buffer["begin"].max()
        self.buffer = self.buffer[self.buffer["begin"] > latest - self.buffer_window]

        data = self.buffer.dropna(subset=[self.target])
        if latest - self.last_fit < self.fit_every or len(data) < self.min_rows:
            return

        X, y, w = data[self.features], data[self.target].astype(int).to_numpy(), self.weights(data)
        if self.mode == "append":
            n = self.booster.num_trees()
            self.booster = lgb.train(self.update_params, lgb.Dataset(X, y, weight=w), num_boost_round=self.n_trees, init_model=self.booster, keep_training_booster=True)
            self.n_trees_added += self.booster.num_trees() - n
        elif self.mode == "refit":
            self.booster = self.booster.refit(X, y, decay_rate=self.decay_rate, weight=w)
        else:
            self.a, self.b = self.calibrate(self.booster.predict(X, raw_score=True), y, w)

        self.last_fit = latest
        self.n_updates += 1

    def calibrate(self, raw: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
        """
        Вход: raw — logit бустинга, y — таргет, w — веса
        Выход: a, b для σ(a · raw + b), L2-штраф к (1, 0)
        """
        Z = np.column_stack([raw, np.ones_like(raw)])
        prior = np.array([1.0, 0.0])
        theta = np.array([self.a, self.b])

        for _ in range(50):
            p = sigmoid(Z @ theta)
            grad = Z.T @ (w * (p - y)) + self.calib_l2 * (theta - prior)
            hess = Z.T @ (Z * (w * p * (1 - p))[:, None]) + self.calib_l2 * np.eye(2)
            theta -= np.linalg.solve(hess, grad)

        return float(theta[0]), float(theta[1])

    @staticmethod
    def weights(df: pd.DataFrame) -> np.ndarray:
        """
        Вход: df с ticker, begin
        Выход: веса 1 / число свечей тикера за день, нормированные к среднему 1
        """
        w = 1 / df.groupby([df["ticker"], df["begin"].dt.normalize()])["begin"].transform("size").to_numpy()
        return w / w.mean()

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """
        Вход: df с признаками
        Выход: p_up, shape (len(df),)
        """
        if df.empty:
            return np.empty(0)
        return sigmoid(self.a * self.booster.predict(df[self.features], raw_score=True) + self.b)

    def save(self, model_path: str | Path) -> Path:
        """
        Вход: model_path — путь к .txt
        Выход: model_path; рядом .json с метаданными претрейна и блоком online
        """
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(model_path))

        online = {
            "mode": self.mode,
            "n_updates": self.n_updates,
            "n_trees_added": self.n_trees_added,
            "n_trees_per_update": self.n_trees,
            "decay_rate": self.decay_rate,
            "a": self.a,
            "b": self.b,
            "calib_l2": self.calib_l2,
            "buffer_window": str(self.buffer_window),
            "fit_every": str(self.fit_every),
            "min_rows": self.min_rows,
            "last_fit": self.last_fit.isoformat(),
            "update_params": self.update_params,
        }
        model_path.with_suffix(".json").write_text(json.dumps({**self.meta, "online": online}, ensure_ascii=False, indent=2), encoding="utf-8")
        return model_path
