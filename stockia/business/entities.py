# Слой: бизнес-логика
"""Бизнес-сущности: Sale (продажа за неделю) и Product (товар с его продажами)."""
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Sale:
    """Количество, проданное за неделю (None = данные отсутствуют, 0 = продаж не было)."""
    product_code: str
    date: pd.Timestamp
    quantity: float | None
    price: float | None = None
    event: int = 0

    def __post_init__(self):
        if self.quantity is not None and self.quantity < 0:
            raise ValueError("Проданное количество не может быть отрицательным.")


@dataclass(frozen=True)
class Product:
    """Товар и его недельные продажи. Это основной носитель данных в конвейере."""
    code: str
    sales: tuple = ()

    def demand_series(self) -> pd.Series:
        """Ряд спроса: индекс — неделя, значения — проданное количество (NaN = пропуск)."""
        return pd.Series({v.date: v.quantity for v in self.sales}, dtype=float).sort_index()
