# Слой: данные
"""СИНТЕТИЧЕСКИЕ демонстрационные данные (не использовать как результаты работы)."""
import numpy as np
import pandas as pd


def generate(n_products: int = 110, n_weeks: int = 60, seed: int = 42,
            end: str = "2026-12-05") -> pd.DataFrame:
    """`end` — последняя неделя (суббота). Данные вымышленные."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=end, periods=n_weeks, freq="7D")
    t = np.arange(n_weeks)
    event = (rng.random(n_weeks) < 0.15).astype(int)
    blocks = []
    for i in range(n_products):
        base = rng.lognormal(3.0, 0.7)
        season = 1 + rng.uniform(0, 0.35) * np.sin(2 * np.pi * (t / 52 + rng.random()))
        reference_price = rng.uniform(1, 12)
        promo = rng.random(n_weeks) < 0.08
        price = np.round(reference_price * np.where(promo, 0.8, 1.0), 2)
        average = base * season * (price / reference_price) ** -2.0 * (1 + 0.15 * event)
        quantity = rng.poisson(average * rng.gamma(20, 1 / 20, n_weeks))
        blocks.append(pd.DataFrame({"date": dates, "product": f"DEMO_{i + 1:03d}",
                                   "quantity": quantity, "price": price, "event": event}))
    return pd.concat(blocks, ignore_index=True)
