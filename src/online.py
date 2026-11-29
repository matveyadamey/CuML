import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.special import expit

from .data import target_column
from .pretrain import DEFAULT_PARAMS, FORMAT_VERSION, MODEL_TYPE, model_features
from .anomalies import AnomalyCleaner

MODES = ("append", "recalibrate")
APPEND_PARAMS = {"learning_rate": 0.01, "depth": 3, "rsm": 0.8, "l2_leaf_reg": 10.0}


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic transform, including extreme raw scores."""
    return expit(x)


class OnlineModel:
    """CatBoost with a mature-label sliding buffer and append/recalibration updates.

    Opening an online checkpoint restores its saved configuration and replay
    state; constructor options configure a new pretrained model only.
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
        if mode not in MODES:
            raise ValueError(f"mode={mode!r}, expected one of {MODES}")
        model_path = Path(model_path)
        self.meta = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
        if self.meta.get("model_type") != MODEL_TYPE or self.meta.get("format_version") != FORMAT_VERSION:
            raise ValueError("Expected a supported versioned CatBoost checkpoint")
        online = self.meta.get("online", {})
        self.mode = online.get("mode", mode)
        self.n_trees = online.get("n_trees_per_update", n_trees)
        self.calib_l2 = online.get("calib_l2", calib_l2)
        self.min_rows = online.get("min_rows", min_rows)
        self.buffer_window = pd.Timedelta(online.get("buffer_window", buffer_window))
        self.fit_every = pd.Timedelta(online.get("fit_every", fit_every))
        if self.mode not in MODES:
            raise ValueError(f"mode={self.mode!r}, expected one of {MODES}")
        if not isinstance(self.n_trees, int) or self.n_trees <= 0:
            raise ValueError("n_trees must be a positive integer")
        if not isinstance(self.min_rows, int) or self.min_rows <= 0:
            raise ValueError("min_rows must be a positive integer")
        if not np.isfinite(self.calib_l2) or self.calib_l2 <= 0:
            raise ValueError("calib_l2 must be finite and positive")
        if pd.isna(self.buffer_window) or self.buffer_window <= pd.Timedelta(0):
            raise ValueError("buffer_window must be positive")
        if pd.isna(self.fit_every) or self.fit_every < pd.Timedelta(0):
            raise ValueError("fit_every must be nonnegative")

        self.booster = CatBoostClassifier()
        self.booster.load_model(str(model_path), format="cbm")
        self.features: list[str] = self.meta["features"]
        if self.booster.feature_names_ != self.features:
            raise ValueError("Model feature order does not match checkpoint metadata")
        self.target = target_column(self.meta["horizon"])
        preprocessing = self.meta.get("preprocessing")
        self.cleaner = AnomalyCleaner.from_dict(preprocessing) if preprocessing else None

        # Append starts from explicit CPU defaults, not GPU-specific full-fit
        # options. CatBoost supports init_model only on CPU.
        seed_params = {
            name: self.meta["params"][name]
            for name in ("random_seed", "thread_count")
            if name in self.meta["params"]
        }
        self.update_params = {
            **DEFAULT_PARAMS, **seed_params, **APPEND_PARAMS, **(update_params or {}),
        }
        self.update_params = online.get("update_params", self.update_params)
        self.update_params = {**self.update_params, "task_type": "CPU",
                              "iterations": self.n_trees, "use_best_model": False}
        for name in ("devices", "gpu_ram_part", "pinned_memory_size", "data_partition",
                     "early_stopping_rounds", "od_type", "od_wait", "od_pval"):
            self.update_params.pop(name, None)
        self.a, self.b = online.get("a", 1.0), online.get("b", 0.0)
        self.last_fit = pd.Timestamp(online.get("last_fit", self.meta["train_end"]))
        self.n_updates = online.get("n_updates", 0)
        self.n_trees_added = online.get("n_trees_added", 0)
        self.buffer = pd.DataFrame({
            "ticker": pd.Series(dtype="object"),
            "begin": pd.Series(dtype="datetime64[ns]"),
            self.target: pd.Series(dtype="float64"),
            **{name: pd.Series(dtype="float64") for name in self.features},
        })
        if online:
            buffer_path = model_path.parent / online["buffer_file"]
            self.buffer = pd.read_parquet(buffer_path)

    def update(self, new_df: pd.DataFrame) -> None:
        """Receive mature labels; fit at most once per eligible buffer interval."""
        if new_df.empty:
            return
        if self.cleaner is not None:
            new_df = self.cleaner.transform(new_df)
        incoming = model_features(new_df, self.features)
        incoming.insert(0, self.target, new_df[self.target].astype(float))
        incoming.insert(0, "begin", pd.to_datetime(new_df["begin"]))
        incoming.insert(0, "ticker", new_df["ticker"].astype(str))
        if incoming["begin"].isna().any():
            raise ValueError("Updates require valid begin timestamps")
        labels = incoming[self.target].dropna()
        if not labels.isin([0, 1]).all():
            raise ValueError("Updates require binary labels")
        combined = incoming if self.buffer.empty else pd.concat([self.buffer, incoming], ignore_index=True)
        combined = combined.drop_duplicates(["ticker", "begin"], keep="last")
        latest = combined["begin"].max()
        self.buffer = combined.loc[combined["begin"] > latest - self.buffer_window].sort_values(
            ["begin", "ticker"], kind="stable"
        ).reset_index(drop=True)

        data = self.buffer.dropna(subset=[self.target])
        if (latest <= self.last_fit or latest - self.last_fit < self.fit_every
                or len(data) < self.min_rows or data[self.target].nunique() < 2):
            return
        X = model_features(data, self.features)
        y, w = data[self.target].astype(int).to_numpy(), self.weights(data)
        if self.mode == "append":
            if not np.isfinite(X.to_numpy()).any():
                return
            n = self.booster.tree_count_
            updated = CatBoostClassifier(**self.update_params)
            updated.fit(Pool(X, label=y, weight=w), init_model=self.booster)
            self.booster = updated
            self.n_trees_added += self.booster.tree_count_ - n
        else:
            raw = self.booster.predict(X, prediction_type="RawFormulaVal")
            self.a, self.b = self.calibrate(raw, y, w)
        self.last_fit = latest
        self.n_updates += 1

    def calibrate(self, raw: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
        """Fit sigmoid(a * raw + b) with an L2 prior at (1, 0)."""
        Z = np.column_stack([raw, np.ones_like(raw)])
        prior = np.array([1.0, 0.0])
        theta = np.array([self.a, self.b])

        def objective(value: np.ndarray) -> float:
            logits = Z @ value
            return float(np.sum(w * (np.logaddexp(0, logits) - y * logits))
                         + 0.5 * self.calib_l2 * np.sum((value - prior) ** 2))

        for _ in range(50):
            p = sigmoid(Z @ theta)
            grad = Z.T @ (w * (p - y)) + self.calib_l2 * (theta - prior)
            hess = Z.T @ (Z * (w * p * (1 - p))[:, None]) + self.calib_l2 * np.eye(2)
            step = np.linalg.solve(hess, grad)
            scale, previous = 1.0, objective(theta)
            for _ in range(30):
                candidate = theta - scale * step
                if objective(candidate) <= previous:
                    theta = candidate
                    break
                scale *= 0.5
            else:
                break
            if np.max(np.abs(scale * step)) < 1e-10:
                break
        return float(theta[0]), float(theta[1])

    @staticmethod
    def weights(df: pd.DataFrame) -> np.ndarray:
        """Equal ticker/day mass, normalized to mean row weight one."""
        w = 1 / df.groupby([df["ticker"], df["begin"].dt.normalize()])["begin"].transform("size").to_numpy()
        return w / w.mean()

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return p_up in saved feature order, ignoring unselected columns."""
        if df.empty:
            return np.empty(0)
        if self.cleaner is not None:
            df = self.cleaner.transform(df)
        raw = self.booster.predict(model_features(df, self.features), prediction_type="RawFormulaVal")
        return sigmoid(self.a * raw + self.b)

    def save(self, model_path: str | Path) -> Path:
        """Save native CatBoost, JSON options/state and a safe Parquet replay buffer."""
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(model_path), format="cbm")
        buffer_path = model_path.with_suffix(".buffer.parquet")
        self.buffer.to_parquet(buffer_path, index=False)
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
            "buffer_file": buffer_path.name,
        }
        model_path.with_suffix(".json").write_text(
            json.dumps({**self.meta, "online": online}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return model_path
