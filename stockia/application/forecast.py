# Слой: приложение
"""Сервисы прогнозирования."""
import numpy as np
import pandas as pd

from stockia.data.loader import MIN_TRAINING
from stockia.business.models import (HORIZON, ForecastModel, MovingAverageForecast,
                             RandomForestForecast, LinearRegressionForecast)


class ModelManager:
    """Реестр стратегий: добавить метод = один вызов register()."""

    def __init__(self):
        self._factories = {}
        for cls in (MovingAverageForecast, LinearRegressionForecast, RandomForestForecast):
            self.register(cls.name, cls)

    def register(self, name, factory):
        self._factories[name] = factory

    def names(self):
        return list(self._factories)

    def parameters(self, name: str) -> dict:
        """Параметры метода, доступные пользователю: имя -> (подпись, мин., макс., по умолч., шаг)."""
        return dict(self._factories[name].PARAMETERS)

    def create(self, name: str, **parameters) -> ForecastModel:
        if name not in self._factories:
            raise KeyError(f"Неизвестный метод: {name}")
        return self._factories[name](**parameters)


class ForecastService:
    def __init__(self, model: ForecastModel):
        self.model = model

    def fit(self, training: pd.DataFrame):
        self.model.fit(training)
        return self

    def predict_weeks(self, data: pd.DataFrame, origin) -> pd.DataFrame:
        """Прогноз на 4 недели от `origin` только по предыдущим продажам.
        Допущение: цены и календарь прогнозируемых недель известны заранее."""
        origin = pd.Timestamp(origin)
        history = data[data["date"] < origin]
        dates = pd.date_range(origin, periods=HORIZON, freq="7D")
        index = pd.MultiIndex.from_product([sorted(history["product"].unique()), dates],
                                           names=["product", "date"])
        known = data[data["date"].isin(dates)].set_index(["product", "date"])
        future = known[["price", "event"]].reindex(index).reset_index()
        last_price = history.groupby("product")["price"].last()
        future["price"] = future["price"].fillna(future["product"].map(last_price))
        future["event"] = future["event"].fillna(0)
        return self.model.predict(history, future)

    def predict_next_weeks(self, data: pd.DataFrame, training_weeks: int = 34) -> pd.DataFrame:
        """Обучается на последних `training_weeks` неделях и прогнозирует 4 недели
        после последней недели данных (цена — последняя известная, событий нет)."""
        dates = np.sort(data["date"].unique())
        if len(dates) < MIN_TRAINING:
            raise ValueError(f"Нужно не менее {MIN_TRAINING} недель истории.")
        start = dates[-min(training_weeks, len(dates))]
        recent = data[data["date"] >= start]
        self.fit(recent)
        return self.predict_weeks(recent, pd.Timestamp(dates[-1]) + pd.Timedelta(weeks=1))

    def predict_windows(self, data: pd.DataFrame, origins) -> pd.DataFrame:
        """Прогнозы из последовательных точек отсчёта (модель не переобучается)."""
        blocks = [self.predict_weeks(data, o).assign(origin=o) for o in origins]
        result = pd.concat(blocks, ignore_index=True)
        result["horizon"] = ((result["date"] - result["origin"]).dt.days // 7) + 1
        return result


def choose_window(training: pd.DataFrame, candidates=(2, 4, 8, 12),
                    validation_weeks: int = 13) -> int:
    """Выбирает окно скользящего среднего по концу обучающей выборки."""
    dates = np.sort(training["date"].unique())
    origins = dates[-validation_weeks:]
    errors_list = {}
    for f in candidates:
        p = ForecastService(MovingAverageForecast(f)).predict_windows(training, origins)
        m = p.merge(training[["product", "date", "quantity"]], on=["product", "date"])
        errors_list[f] = (m["forecast"] - m["quantity"]).abs().mean()
    return min(errors_list, key=errors_list.get)


def choose_rf_parameters(training: pd.DataFrame, candidates_list=(3, 5, 10),
                          validation_weeks: int = 13) -> dict:
    """Подбирает минимальный размер листа по концу обучающей выборки (только обучение).
    Если истории мало для проверки, берётся значение по умолчанию."""
    dates = np.sort(training["date"].unique())
    validation_weeks = min(validation_weeks, len(dates) - MIN_TRAINING)
    if validation_weeks < 4:
        return {"min_leaf": 5}
    origins = dates[-validation_weeks:]
    base = training[training["date"] < origins[0]]
    errors_list = {}
    for m in candidates_list:
        service = ForecastService(RandomForestForecast(min_leaf=m)).fit(base)
        p = service.predict_windows(training, origins)
        r = p.merge(training[["product", "date", "quantity"]], on=["product", "date"])
        errors_list[m] = (r["forecast"] - r["quantity"]).abs().mean()
    return {"min_leaf": min(errors_list, key=errors_list.get)}
