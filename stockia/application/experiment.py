# Слой: приложение
"""Оркестрация: одни и те же данные, тестовые периоды и начальные условия для всех методов.
Здесь же — функции-фасады, через которые интерфейс обращается к данным."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from stockia.data.loader import DataLoader
from stockia.data.demo import generate
from stockia.application.evaluation import Evaluation
from stockia.business.models import MovingAverageForecast, RandomForestForecast
from stockia.application.forecast import (ModelManager, ForecastService,
                               choose_window, choose_rf_parameters)
from stockia.application.simulation import SimulationConfig, SimulationService

MM = MovingAverageForecast.name
RF = RandomForestForecast.name


@dataclass
class Dataset:
    report: dict          # контроль качества исходного файла
    products: list         # сущности Product / Sale
    frame: pd.DataFrame  # таблица для моделей (построена из Product / Sale)
    aggregated: bool           # True, если ежедневные данные были агрегированы по неделям


def load_dataset(source=None) -> Dataset:
    """Загружает файл (или демонстрационные данные, если source=None)."""
    loader = DataLoader()
    raw = generate() if source is None else loader.read_source(source)
    report = loader.check(raw)
    aggregated = loader.is_daily(raw)
    products = loader.load(raw)
    return Dataset(report, products, loader.to_frame(products), aggregated)


def sales_by_product(frame: pd.DataFrame, codes) -> pd.DataFrame:
    """Таблица «неделя × товар» с проданными количествами."""
    selection = frame[frame["product"].isin(codes)]
    return selection.pivot(index="date", columns="product", values="quantity")


def recent_history(frame: pd.DataFrame, codes, weeks_list: int) -> pd.DataFrame:
    """Последние `weeks_list` недель выбранных товаров."""
    limit = frame["date"].max() - pd.Timedelta(weeks=weeks_list)
    return frame[frame["product"].isin(codes) & (frame["date"] > limit)]


@dataclass
class Result:
    accuracy: pd.DataFrame
    by_horizon: pd.DataFrame
    stocks: pd.DataFrame
    forecasts: pd.DataFrame
    log: pd.DataFrame
    window: int
    training_start: pd.Timestamp
    test_start: pd.Timestamp


def compare(products: list, config: SimulationConfig | None = None,
             methods=None, parameters=None) -> Result:
    config = config or SimulationConfig()
    parameters = dict(parameters or {})
    loader = DataLoader()
    frame = loader.to_frame(products)
    training, test = loader.split(frame, config.test_weeks, config.training_weeks)
    start = training["date"].min()
    frame = frame[frame["date"] >= start]
    window = parameters.get(MM, {}).get("window") or choose_window(training)
    parameters[MM] = {"window": window}
    model_manager = ModelManager()
    methods = methods or model_manager.names()
    if RF in methods and RF not in parameters:
        parameters[RF] = choose_rf_parameters(training)
    origins = np.sort(test["date"].unique())
    accuracy, horizons, stocks, forecasts, logs = [], [], [], [], []
    for name in methods:
        model = model_manager.create(name, **parameters.get(name, {}))
        service = ForecastService(model).fit(training)
        p = service.predict_windows(frame, origins)
        p = p.merge(frame[["product", "date", "quantity"]], on=["product", "date"], how="left")
        # Точность считается только по тестовым неделям с известными продажами.
        observed = p[p["quantity"].notna()]
        accuracy.append({"Метод": name, **Evaluation.accuracy(observed["quantity"], observed["forecast"])})
        for h, g in observed.groupby("horizon"):
            horizons.append({"Метод": name, "Горизонт": h,
                             **Evaluation.accuracy(g["quantity"], g["forecast"])})
        log = SimulationService(config).run(products, p, since=start)
        stocks.append({"Метод": name, **Evaluation.stocks(log)})
        forecasts.append(p.assign(method=name))
        logs.append(log.assign(method=name))
    return Result(pd.DataFrame(accuracy), pd.DataFrame(horizons), pd.DataFrame(stocks),
                    pd.concat(forecasts, ignore_index=True),
                    pd.concat(logs, ignore_index=True), window,
                    pd.Timestamp(start), pd.Timestamp(test["date"].min()))
