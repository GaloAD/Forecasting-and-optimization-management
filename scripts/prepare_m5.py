"""Подготовка выборки M5: один магазин, недельные продажи, 100–120 товаров.

Использование: python scripts/prepare_m5.py --source ПУТЬ_К_ПАПКЕ_M5
Ежедневные продажи M5 агрегируются по неделям классом DataLoader (aggregate_weekly).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stockia.data.loader import DataLoader  # noqa: E402


def prepare(source: Path, store="CA_1", n_products=110, test_weeks=26,
             training_weeks=34, min_rate=0.7, seed=42, margin_days=4) -> pd.DataFrame:
    if not 100 <= n_products <= 120:
        raise ValueError("Техническое задание требует от 100 до 120 товаров.")
    cal = pd.read_csv(source / "calendar.csv", parse_dates=["date"])
    sales = pd.read_csv(source / "sales_train_evaluation.csv")
    sales = sales[sales["store_id"] == store]
    if sales.empty:
        raise ValueError(f"Магазин не найден: {store}")
    # Нужны только последние дни: обучение + тест + запас на неполные недели.
    days_list = [c for c in sales.columns if c.startswith("d_")][-7 * (test_weeks + training_weeks + margin_days):]
    long = sales.melt(id_vars="item_id", value_vars=days_list, var_name="d", value_name="quantity")
    long = long.merge(cal[["d", "date", "wm_yr_wk", "event_name_1"]], on="d", how="left")
    long["event"] = long["event_name_1"].notna().astype(int)
    price = pd.read_csv(source / "sell_prices.csv")
    price = price[price["store_id"] == store][["item_id", "wm_yr_wk", "sell_price"]]
    long = long.merge(price, on=["item_id", "wm_yr_wk"], how="left")
    # Нет цены и нет продаж: товар не предлагался -> пропуск (это не нулевая продажа).
    long.loc[long["sell_price"].isna() & (long["quantity"] == 0), "quantity"] = np.nan
    daily = long.rename(columns={"item_id": "product", "sell_price": "price"})[
        ["date", "product", "quantity", "price", "event"]]
    weekly = DataLoader().aggregate_weekly(daily)
    dates = np.sort(weekly["date"].unique())[-(test_weeks + training_weeks):]
    weekly = weekly[weekly["date"].isin(dates)]

    # Отбор ТОЛЬКО по периоду обучения, со стратификацией по объёму продаж.
    train = weekly[weekly["date"] < dates[-test_weeks]]
    stats = train.assign(sold=train["quantity"] > 0).groupby("product").agg(
        rate=("sold", "mean"), volume=("quantity", "mean"))
    eligible = stats[stats["rate"] >= min_rate].sort_values("volume")
    if len(eligible) < n_products:
        raise ValueError(f"Подходящих товаров только {len(eligible)}; уменьшите --taux-min.")
    rng = np.random.default_rng(seed)
    strata = np.array_split(eligible.index.to_numpy(), 3)
    quotas = [len(x) for x in np.array_split(np.arange(n_products), 3)]
    chosen = np.concatenate([rng.choice(s, q, replace=False) for s, q in zip(strata, quotas)])
    return weekly[weekly["product"].isin(chosen)].sort_values(["product", "date"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--source", required=True, type=Path, help="папка с CSV-файлами M5")
    a.add_argument("--store", default="CA_1", help="код магазина (один)")
    a.add_argument("--products", type=int, default=110, help="число товаров (100–120)")
    a.add_argument("--min-rate", type=float, default=0.7, help="мин. доля недель обучения с продажами")
    a.add_argument("--output", type=Path, default=Path("data/m5_weekly.csv"), help="создаваемый файл")
    x = a.parse_args()
    try:
        df = prepare(x.source, x.store, x.products, min_rate=x.min_rate)
    except (FileNotFoundError, ValueError) as err:
        sys.exit(f"Ошибка: {err}")
    x.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(x.output, index=False)
    print(f"Товаров: {df['product'].nunique()}, недель: {df['date'].nunique()} -> {x.output}")
