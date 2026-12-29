# Слой: бизнес-логика
"""Политика пополнения: страховой запас и точка заказа."""
from dataclasses import dataclass
from math import sqrt
from statistics import NormalDist


@dataclass(frozen=True)
class Decision:
    safety_stock: float
    reorder_point: float
    target_level: float
    position: float
    quantity: int


class StockManager:
    def __init__(self, service_level: float = 0.95, lead_time: int = 2, review: int = 1):
        if not 0.5 <= service_level < 1:
            raise ValueError("Уровень сервиса должен быть от 0,5 до 1 (1 не включается).")
        if lead_time < 1 or review < 1:
            raise ValueError("Срок поставки и период пересмотра — не менее 1 недели.")
        self.z = NormalDist().inv_cdf(service_level)
        self.lead_time, self.review = lead_time, review

    def safety_stock(self, sigma: float) -> float:
        """SS = Z × сигма × √L."""
        return self.z * sigma * sqrt(self.lead_time)

    @staticmethod
    def _demand(forecasts, weeks_list: int) -> float:
        """Сумма прогнозов; за пределами горизонта продлевается последнее значение."""
        p = list(forecasts)
        p += [p[-1]] * max(0, weeks_list - len(p))
        return float(sum(p[:weeks_list]))

    @staticmethod
    def stockout_risk(ending_stock: float, safety_stock: float, lost: float) -> bool:
        """Риск дефицита: спрос потерян или запас на конец недели ниже страхового."""
        return bool(lost > 0 or ending_stock < safety_stock)

    def decide(self, forecasts, sigma: float, available: float,
                on_order: float = 0, pending: float = 0) -> Decision:
        ss = self.safety_stock(sigma)
        rop = self._demand(forecasts, self.lead_time) + ss
        target = self._demand(forecasts, self.lead_time + self.review) + ss
        position = available + on_order - pending
        quantity = 0
        if position <= rop:
            quantity = max(0, int(-(-(target - position) // 1)))  # округление вверх
        return Decision(ss, rop, target, position, quantity)
