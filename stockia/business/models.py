# Слой: бизнес-логика
"""Взаимозаменяемые методы прогнозирования (паттерн «Стратегия»)."""
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

HORIZON = 4
LAGS = (1, 2, 3, 4, 8, 12)  # история обучения короткая (4–8 месяцев): годовой лаг не используется


class ForecastModel(ABC):
    """Общий интерфейс: сначала fit, затем predict."""
    name = "model"
    # Параметры, доступные пользователю: имя -> (подпись, минимум, максимум, по умолчанию, шаг)
    PARAMETERS: dict = {}

    @abstractmethod
    def fit(self, training: pd.DataFrame) -> None:
        ...

    @abstractmethod
    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
        """history — прошедшие недели. future — product, date, price, event (без количества).
        Возвращает: product, date, forecast."""


def _matrices(df: pd.DataFrame):
    """Таблицы «товар × неделя»."""
    q = df.pivot(index="product", columns="date", values="quantity")
    p = df.pivot(index="product", columns="date", values="price")
    e = df.pivot(index="product", columns="date", values="event")
    return q, p, e


def _fill(q: np.ndarray) -> np.ndarray:
    """Заменяет пропуски последним известным значением (0, если его нет)."""
    return pd.DataFrame(q).ffill(axis=1).fillna(0).to_numpy(float)


class MovingAverageForecast(ForecastModel):
    name = "Скользящее среднее"
    PARAMETERS = {"window": ("Окно (недели)", 1, 26, 4, 1)}

    def __init__(self, window: int = 4):
        if window < 1:
            raise ValueError("Окно должно быть не менее 1.")
        self.window = window

    def fit(self, training: pd.DataFrame) -> None:
        pass  # обучать нечего

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
        q, _, _ = _matrices(history)
        average = q.iloc[:, -self.window:].mean(axis=1).fillna(0)
        output = pd.DataFrame(future[["product", "date"]]).copy()
        output["forecast"] = [float(average.get(code, 0.0)) for code in output["product"]]
        return output.reset_index(drop=True)


class _SupervisedForecast(ForecastModel):
    """Глобальная модель (все товары), рекурсивный прогноз на горизонт."""

    def __init__(self, use_price: bool = True):
        self.use_price = use_price
        self._estimator: Any = None  # обученная модель scikit-learn

    @abstractmethod
    def _create_estimator(self) -> Any:
        """Создаёт модель scikit-learn."""

    def _features(self, q, price, reference_price, event, date):
        """q — прошлый спрос (товары × недели), строго до `date`."""
        n, t = q.shape
        columns_list = [q[:, -r] if r <= t else q.mean(axis=1) for r in LAGS]
        columns_list += [q[:, -4:].mean(axis=1), q[:, -12:].mean(axis=1), q[:, -12:].std(axis=1)]
        # Временной признак: положение недели внутри месяца (цикл повторяется и в 4–8 месяцах истории).
        d = pd.Timestamp(date)
        angle = 2 * np.pi * (d.day - 1) / d.days_in_month
        columns_list += [np.full(n, np.sin(angle)), np.full(n, np.cos(angle)), event]
        if self.use_price:
            ratio = np.where(np.isfinite(price / reference_price), price / reference_price, 1.0)
            columns_list.append(ratio)
        return np.column_stack(columns_list)

    def fit(self, training: pd.DataFrame) -> None:
        q, p, e = _matrices(training)
        raw, filled = q.to_numpy(float), _fill(q.to_numpy(float))
        price = p.to_numpy(float)
        self._reference_price = p.median(axis=1)  # считается только по обучающей выборке
        ref = self._reference_price.to_numpy(float)
        start = 12
        if q.shape[1] <= start + 4:
            raise ValueError("Недостаточно обучающей истории.")
        X, y = [], []
        for t in range(start, q.shape[1]):
            valid = ~np.isnan(raw[:, t])
            X.append(self._features(filled[:, :t], price[:, t], ref, e.iloc[:, t].to_numpy(float), q.columns[t])[valid])
            y.append(raw[valid, t])
        self._estimator = self._create_estimator()
        self._estimator.fit(np.vstack(X), np.concatenate(y))

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
        if self._estimator is None:
            raise RuntimeError("Модель нужно обучить перед прогнозом.")
        q, _, _ = _matrices(history)
        series = _fill(q.to_numpy(float))
        ref = self._reference_price.reindex(q.index).to_numpy(float)
        outputs = []
        for date in np.sort(np.asarray(future["date"].unique())):
            week = future[future["date"] == date].set_index("product").reindex(q.index)
            X = self._features(series, week["price"].to_numpy(float), ref, week["event"].fillna(0).to_numpy(float), date)
            forecast = np.clip(self._estimator.predict(X), 0, None)
            series = np.column_stack([series, forecast])
            outputs.append(pd.DataFrame({"product": q.index, "date": date, "forecast": forecast}))
        result = pd.concat(outputs, ignore_index=True)
        return future[["product", "date"]].merge(result, on=["product", "date"], how="left")


class LinearRegressionForecast(_SupervisedForecast):
    name = "Линейная регрессия"

    def _create_estimator(self) -> LinearRegression:
        return LinearRegression()


class RandomForestForecast(_SupervisedForecast):
    name = "Random Forest"
    PARAMETERS = {"n_trees": ("Число деревьев", 20, 300, 100, 20), "depth": ("Максимальная глубина", 3, 30, 14, 1)}

    def __init__(self, n_trees: int = 100, depth: int | None = 14, min_leaf: int = 5, use_price: bool = True, seed: int = 42):
        super().__init__(use_price)
        self.n_trees, self.depth = n_trees, depth
        self.min_leaf, self.seed = min_leaf, seed

    def _create_estimator(self) -> RandomForestRegressor:
        return RandomForestRegressor(n_estimators=self.n_trees, max_depth=self.depth,
                                    min_samples_leaf=self.min_leaf,
                                    random_state=self.seed, n_jobs=-1)
