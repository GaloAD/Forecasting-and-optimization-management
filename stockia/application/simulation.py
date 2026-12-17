# Слой: приложение
"""Недельная симуляция запасов (потерянные продажи, еженедельный пересмотр)."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from stockia.data.loader import MIN_TRAINING
from stockia.business.stock import StockManager


@dataclass
class SimulationConfig:
    """Все параметры эксперимента в одном месте."""
    lead_time: int = 2                    # недели, детерминированный срок поставки
    service_level: float = 0.95
    initial_coverage: float = 3.0  # начальный запас = n недель среднего прошлого спроса
    initial_stock: float | None = None  # если задан — одинаковый запас для всех товаров
    holding_cost: float = 0.05       # за единицу в неделю
    order_cost: float = 10.0       # за один заказ
    sigma_window: int = 52           # σ считается по не более чем последним N известным неделям
    test_weeks: int = 26           # длительность тестового периода
    training_weeks: int = 34  # обучение: идеально 4–8 месяцев (17–35 недель)

    def __post_init__(self):
        if not 1 <= self.lead_time <= 4:
            raise ValueError("Срок поставки должен быть от 1 до 4 недель.")
        if min(self.holding_cost, self.order_cost, self.initial_coverage) < 0:
            raise ValueError("Затраты и начальное покрытие не могут быть отрицательными.")
        if not 8 <= self.test_weeks <= 52:
            raise ValueError("Тестовый период должен быть от 8 до 52 недель.")
        if self.training_weeks < MIN_TRAINING:
            raise ValueError(f"Обучение — не менее {MIN_TRAINING} недель (около 4 месяцев).")


class StockSimulation:
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.manager = StockManager(config.service_level, config.lead_time, review=1)

    def simulate(self, past: pd.Series, demand: pd.Series, forecasts: dict) -> pd.DataFrame:
        """past — спрос до теста; demand — фактический спрос теста;
        forecasts[date] — прогноз, сделанный в начале недели `date`."""
        c = self.config
        history = list(past.dropna())
        recent = history[-c.sigma_window:]
        average = float(np.mean(recent)) if recent else 0.0
        available = float(c.initial_stock if c.initial_stock is not None
                           else round(average * c.initial_coverage))
        arrivals, rows = {}, []
        for t, (date, actual) in enumerate(demand.items()):
            received_qty = arrivals.pop(t, 0)
            available += received_qty
            available_at_decision = available
            on_order = sum(arrivals.values())
            recent = history[-c.sigma_window:]
            sigma = float(np.std(recent, ddof=1)) if len(recent) > 1 else 0.0
            d = self.manager.decide(forecasts[date], sigma, available, on_order)
            if d.quantity:
                arrivals[t + c.lead_time] = arrivals.get(t + c.lead_time, 0) + d.quantity
            # Фактический спрос становится известен только после принятия решения.
            needed = 0.0 if pd.isna(actual) else float(actual)
            served = min(available, needed)
            available -= served
            if not pd.isna(actual):
                history.append(needed)
            rows.append({
                "date": date, "received": received_qty, "available": available_at_decision,
                "safety_stock": d.safety_stock,
                "reorder_point": d.reorder_point, "position": d.position,
                "order": d.quantity, "demand": needed, "served": served,
                "lost": needed - served, "ending_stock": available,
                "stockout_risk": StockManager.stockout_risk(available, d.safety_stock,
                                                              needed - served),
                "holding_cost": available * c.holding_cost,
                "order_cost": c.order_cost if d.quantity else 0.0})
        return pd.DataFrame(rows)


class SimulationService:
    """Одинаковые начальные условия для каждого метода. Спрос берётся из сущностей Product."""

    def __init__(self, config: SimulationConfig):
        self.simulator = StockSimulation(config)

    def run(self, products: list, forecasts: pd.DataFrame, since=None) -> pd.DataFrame:
        """products — список Product; since — первая неделя обучения (раньше не используется)."""
        start = forecasts["origin"].min()
        tables_list = {p: g.sort_values("date") for p, g in forecasts.groupby("product")}
        blocks = []
        for product in products:
            series = product.demand_series()
            if since is not None:
                series = series[series.index >= since]
            by_origin = {o: x.sort_values("date")["forecast"].to_numpy()
                           for o, x in tables_list[product.code].groupby("origin")}
            log = self.simulator.simulate(series[series.index < start],
                                              series[series.index >= start], by_origin)
            blocks.append(log.assign(product=product.code))
        return pd.concat(blocks, ignore_index=True)
