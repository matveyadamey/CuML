import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.special import expit

from .anomalies import AnomalyCleaner
from .data import target_column
from .pretrain import DEFAULT_PARAMS, model_features

MODES = ("append", "recalibrate")
APPEND_PARAMS = {"learning_rate": 0.01, "depth": 3, "rsm": 0.8, "l2_leaf_reg": 10.0}
APPEND_DROP = ("devices", "gpu_ram_part", "pinned_memory_size", "data_partition", "early_stopping_rounds", "od_type", "od_wait", "od_pval")


def sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Вход: x - логиты
    Выход: σ(x) без переполнения на больших |x|
    """
    return expit(x)


class OnlineModel:
    """
    Вход: model_path - модель из pretrain() или чекпоинт save(), mode - append | recalibrate, n_trees - деревьев за обновление,
          calib_l2 - L2-штраф калибровки к (1, 0), buffer_window, fit_every, min_rows, update_params - параметры CatBoost для append
    Выход: модель с update, predict_proba, save; у чекпоинта save() настройки и буфер берутся из него,
           границы AnomalyCleaner из метаданных применяются к входу автоматически; недопустимые настройки - ValueError
    """

    def __init__(
        self,
        model_path: str | Path,
        mode: str = "recalibrate",
        n_trees: int = 3,
        calib_l2: float = 1.0,
        buffer_window: pd.Timedelta = pd.Timedelta(weeks=4),
        fit_every: pd.Timedelta = pd.Timedelta(weeks=1),
        min_rows: int = 200,
        update_params: dict | None = None,
    ):
        path = Path(model_path)
        self.meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        online = self.meta.get("online", {})
        self.mode = online.get("mode", mode)
        self.n_trees = online.get("n_trees_per_update", n_trees)
        self.calib_l2 = online.get("calib_l2", calib_l2)
        self.min_rows = online.get("min_rows", min_rows)
        self.buffer_window = pd.Timedelta(online.get("buffer_window", buffer_window))
        self.fit_every = pd.Timedelta(online.get("fit_every", fit_every))
        if self.mode not in MODES or self.n_trees <= 0 or self.min_rows <= 0 or self.calib_l2 <= 0 or self.buffer_window <= pd.Timedelta(0) or self.fit_every < pd.Timedelta(0):
            raise ValueError("недопустимые настройки онлайн-обучения")

        self.booster = CatBoostClassifier()
        self.booster.load_model(str(path), format="cbm")
        self.features: list[str] = self.meta["features"]
        self.target = target_column(self.meta["horizon"])
        pre = self.meta.get("preprocessing")
        self.cleaner = AnomalyCleaner.from_dict(pre) if pre else None

        seed = {k: self.meta["params"][k] for k in ("random_seed", "thread_count") if k in self.meta["params"]}
        up = online.get("update_params", {**DEFAULT_PARAMS, **seed, **APPEND_PARAMS, **(update_params or {})})
        self.update_params = {**{k: v for k, v in up.items() if k not in APPEND_DROP}, "task_type": "CPU", "iterations": self.n_trees, "use_best_model": False}

        self.a, self.b = online.get("a", 1.0), online.get("b", 0.0)
        self.last_fit = pd.Timestamp(online.get("last_fit", self.meta["train_end"]))
        self.n_updates, self.n_trees_added = online.get("n_updates", 0), online.get("n_trees_added", 0)
        self.buffer = pd.read_parquet(path.parent / online["buffer_file"]) if online else pd.DataFrame()

    def update(self, new_df: pd.DataFrame) -> None:
        """
        Вход: new_df - новые строки с наступившим таргетом
        Выход: None; буфер за buffer_window, раз в fit_every при min_rows и обоих классах - append деревьев или перекалибровка
        """
        if new_df.empty:
            return
        if self.cleaner is not None:
            new_df = self.cleaner.transform(new_df)

        rows = model_features(new_df, self.features)
        rows.insert(0, self.target, new_df[self.target].astype(float))
        rows.insert(0, "begin", pd.to_datetime(new_df["begin"]))
        rows.insert(0, "ticker", new_df["ticker"].astype(str))
        buf = rows if self.buffer.empty else pd.concat([self.buffer, rows], ignore_index=True)
        buf = buf.drop_duplicates(["ticker", "begin"], keep="last")
        latest = buf["begin"].max()
        self.buffer = buf[buf["begin"] > latest - self.buffer_window].sort_values(["begin", "ticker"], kind="stable").reset_index(drop=True)

        data = self.buffer.dropna(subset=[self.target])
        if latest <= self.last_fit or latest - self.last_fit < self.fit_every or len(data) < self.min_rows or data[self.target].nunique() < 2:
            return

        X, y, w = model_features(data, self.features), data[self.target].astype(int).to_numpy(), self.weights(data)
        if self.mode == "append":
            n = self.booster.tree_count_
            self.booster = CatBoostClassifier(**self.update_params).fit(Pool(X, label=y, weight=w), init_model=self.booster)
            self.n_trees_added += self.booster.tree_count_ - n
        else:
            self.a, self.b = self.calibrate(self.booster.predict(X, prediction_type="RawFormulaVal"), y, w)

        self.last_fit = latest
        self.n_updates += 1

    def calibrate(self, raw: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
        """
        Вход: raw - логит модели, y - таргет, w - веса
        Выход: a, b для σ(a · raw + b), метод Ньютона с L2-штрафом к (1, 0) и дроблением шага
        """
        Z = np.column_stack([raw, np.ones_like(raw)])
        prior = np.array([1.0, 0.0])
        theta = np.array([self.a, self.b])

        def loss(v: np.ndarray) -> float:
            """
            Вход: v - (a, b)
            Выход: взвешенный log-loss с L2-штрафом
            """
            z = Z @ v
            return float(np.sum(w * (np.logaddexp(0, z) - y * z)) + 0.5 * self.calib_l2 * np.sum((v - prior) ** 2))

        for _ in range(50):
            p = sigmoid(Z @ theta)
            grad = Z.T @ (w * (p - y)) + self.calib_l2 * (theta - prior)
            hess = Z.T @ (Z * (w * p * (1 - p))[:, None]) + self.calib_l2 * np.eye(2)
            step = np.linalg.solve(hess, grad)

            scale, prev = 1.0, loss(theta)
            while scale > 1e-9 and loss(theta - scale * step) > prev:
                scale /= 2
            if scale <= 1e-9:
                break
            theta = theta - scale * step
            if np.max(np.abs(scale * step)) < 1e-10:
                break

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
        Вход: df с признаками модели (лишние колонки игнорируются)
        Выход: p_up, shape (len(df),)
        """
        if df.empty:
            return np.empty(0)
        if self.cleaner is not None:
            df = self.cleaner.transform(df)
        return sigmoid(self.a * self.booster.predict(model_features(df, self.features), prediction_type="RawFormulaVal") + self.b)

    def save(self, model_path: str | Path) -> Path:
        """
        Вход: model_path - путь к .cbm
        Выход: model_path; рядом .buffer.parquet и .json с метаданными претрейна и блоком online
        """
        path = Path(model_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path), format="cbm")
        self.buffer.to_parquet(path.with_suffix(".buffer.parquet"), index=False)

        online = {
            "mode": self.mode,
            "n_updates": self.n_updates,
            "n_trees_added": self.n_trees_added,
            "n_trees_per_update": self.n_trees,
            "a": self.a,
            "b": self.b,
            "calib_l2": self.calib_l2,
            "buffer_window": str(self.buffer_window),
            "fit_every": str(self.fit_every),
            "min_rows": self.min_rows,
            "last_fit": self.last_fit.isoformat(),
            "update_params": self.update_params,
            "buffer_file": path.with_suffix(".buffer.parquet").name,
        }
        path.with_suffix(".json").write_text(json.dumps({**self.meta, "online": online}, ensure_ascii=False, indent=2), encoding="utf-8")

        return path
