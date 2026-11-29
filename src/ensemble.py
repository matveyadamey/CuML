import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .data import Horizon, feature_columns, target_column

MEMBER_PARAMS = {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 100, "verbosity": -1}


class DyadicEnsemble:
    """
    Вход: train_df - строки с наступившим таргетом, horizon, params - параметры LightGBM участников,
          max_weeks - самое длинное окно, refresh - доля окна, через которую участник переобучается,
          min_rows - минимум строк в окне, stack - метамодель вместо среднего, meta_every, min_meta_rows - частота и минимум данных метамодели
    Выход: модель с update, predict_proba, как OnlineModel; участники обучены на последних 1, 2, 4, ..., max_weeks неделях,
           метамодель - логистическая регрессия на прогнозах участников, сделанных до того, как таргет стал известен
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        horizon: Horizon,
        params: dict | None = None,
        max_weeks: int = 8,
        refresh: float = 0.25,
        min_rows: int = 200,
        stack: bool = False,
        meta_every: pd.Timedelta = pd.Timedelta(days=7),
        min_meta_rows: int = 500,
    ):
        self.features, self.target = feature_columns(train_df), target_column(horizon)
        self.params = {**MEMBER_PARAMS, **(params or {})}
        self.weeks = [2 ** i for i in range(max_weeks.bit_length()) if 2 ** i <= max_weeks]
        self.refresh, self.min_rows, self.stack, self.meta_every, self.min_meta_rows = refresh, min_rows, stack, meta_every, min_meta_rows

        self.data = pd.DataFrame()
        self.members: dict[int, tuple[lgb.LGBMClassifier, pd.Timestamp]] = {}
        self.history = pd.DataFrame()
        self.meta_rows = pd.DataFrame()
        self.meta, self.meta_fitted = None, None
        self.update(train_df)

    def update(self, new_df: pd.DataFrame) -> None:
        """
        Вход: new_df - новые строки с наступившим таргетом
        Выход: None; устаревшие участники переобучаются на своих окнах, метамодель - раз в meta_every
        """
        if new_df.empty:
            return

        self.data = pd.concat([self.data, new_df[["ticker", "begin", self.target, *self.features]]], ignore_index=True)
        now = self.data["begin"].max()
        self.data = self.data[self.data["begin"] > now - pd.Timedelta(weeks=max(self.weeks))]

        for w in self.weeks:
            if w in self.members and now < self.members[w][1] + pd.Timedelta(weeks=w * self.refresh):
                continue
            part = self.data[self.data["begin"] > now - pd.Timedelta(weeks=w)].dropna(subset=[self.target])
            if self.data["begin"].min() > now - pd.Timedelta(weeks=w) + pd.Timedelta(days=3) or len(part) < self.min_rows or part[self.target].nunique() < 2:
                continue
            self.members[w] = (lgb.LGBMClassifier(**self.params).fit(part[self.features], part[self.target].astype(int)), now)

        if self.stack and not self.history.empty:
            matured = new_df[["ticker", "begin", self.target]].merge(self.history, on=["ticker", "begin"])
            self.meta_rows = pd.concat([self.meta_rows, matured], ignore_index=True)
            if (self.meta_fitted is None or now >= self.meta_fitted + self.meta_every) and len(self.meta_rows) >= self.min_meta_rows:
                X = self.meta_rows[self.columns()].fillna(0.5)
                self.meta, self.meta_fitted = LogisticRegression().fit(X, self.meta_rows[self.target].astype(int)), now

    def columns(self) -> list[str]:
        """
        Вход: -
        Выход: имена колонок прогнозов всех окон p_up_{w}w
        """
        return [f"p_up_{w}w" for w in self.weeks]

    def member_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Вход: df с признаками
        Выход: прогнозы участников p_up_{w}w; окно без обученного участника - NaN
        """
        out = pd.DataFrame(np.nan, index=df.index, columns=self.columns())
        for w, (m, _) in self.members.items():
            out[f"p_up_{w}w"] = m.predict_proba(df[self.features])[:, 1]
        return out

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """
        Вход: df с признаками
        Выход: p_up, shape (len(df),) - метамодель, если обучена, иначе среднее участников; прогнозы участников запоминаются для метамодели
        """
        if df.empty:
            return np.empty(0)

        table = self.member_proba(df)
        if self.stack:
            self.history = pd.concat([self.history, pd.concat([df[["ticker", "begin"]], table], axis=1)], ignore_index=True)

        if self.meta is not None:
            return self.meta.predict_proba(table.fillna(0.5))[:, 1]
        return table.mean(axis=1).to_numpy()
