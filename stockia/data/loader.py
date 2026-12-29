# Слой: данные
"""Загрузка, проверка и подготовка данных; агрегация ежедневных продаж по неделям."""
import numpy as np
import pandas as pd

from stockia.business.entities import Product, Sale

COLUMNS = ["date", "product", "quantity"]
MIN_TRAINING = 17  # недель (около 4 месяцев): нижняя граница «идеально 4–8 месяцев»


class DataLoader:
    """Ожидаемый формат: date, product, quantity [, price, event].
    Данные могут быть недельными или ежедневными (ежедневные агрегируются по неделям)."""

    def read_source(self, source) -> pd.DataFrame:
        """Читает CSV (путь или загруженный файл) или копирует таблицу."""
        if isinstance(source, pd.DataFrame):
            return source.copy()
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source)

    def check(self, df: pd.DataFrame) -> dict:
        missing = [c for c in COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Отсутствуют обязательные столбцы: {', '.join(missing)}")
        q = pd.Series(pd.to_numeric(df["quantity"], errors="coerce"))
        return {
            "rows": len(df),
            "products": df["product"].nunique(),
            "missing_quantities": int(q.isna().sum()),
            "negative_quantities": int((q < 0).sum()),
            "zero_sales": int((q == 0).sum()),
            "duplicates": int(df.duplicated(["product", "date"]).sum()),
        }

    def is_daily(self, df: pd.DataFrame) -> bool:
        """True, если у какого-либо товара даты идут чаще, чем раз в 7 дней."""
        d = df.assign(date=pd.to_datetime(df["date"])).sort_values(["product", "date"])
        deviations = d.groupby("product")["date"].diff().dt.days
        return bool((deviations < 7).any())

    def aggregate_weekly(self, df: pd.DataFrame, start_day: int = 5) -> pd.DataFrame:
        """Агрегирует ежедневные продажи по неделям (по умолчанию неделя начинается в субботу, как в M5).
        Количество суммируется, цена усредняется, событие = 1, если оно было в любой день недели.
        Неполные недели отбрасываются; неделя без единого известного значения даёт пропуск."""
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        d["product"] = d["product"].astype(str)
        d["quantity"] = pd.to_numeric(d["quantity"], errors="coerce")
        d.loc[d["quantity"] < 0, "quantity"] = np.nan
        if "price" not in d:
            d["price"] = np.nan
        d["price"] = pd.to_numeric(d["price"], errors="coerce")
        if "event" not in d:
            d["event"] = 0
        d["event"] = d["event"].fillna(0).astype(int)
        d["week"] = d["date"] - pd.to_timedelta((d["date"].dt.weekday - start_day) % 7, unit="D")
        days_list = d.groupby("week")["date"].nunique()
        full_weeks = [week for week, n_days in days_list.items() if n_days == 7]
        d = d[d["week"].isin(full_weeks)]
        if d.empty:
            raise ValueError("В данных нет ни одной полной недели (7 дней).")
        g = d.groupby(["product", "week"])
        weekly = pd.DataFrame({"quantity": g["quantity"].sum(min_count=1), "price": g["price"].mean(), "event": g["event"].max()}).reset_index()
        weekly = weekly.rename(columns={"week": "date"})
        return pd.DataFrame(weekly[["date", "product", "quantity", "price", "event"]])

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        report = self.check(df)
        if report["duplicates"]:
            raise ValueError(f"Обнаружены дубликаты пар товар/дата: {report['duplicates']}.")
        if self.is_daily(df):
            df = self.aggregate_weekly(df)
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df["product"] = df["product"].astype(str)
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
        df.loc[df["quantity"] < 0, "quantity"] = np.nan  # некорректное значение -> пропуск
        if "price" not in df:
            df["price"] = np.nan
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df.loc[df["price"] <= 0, "price"] = np.nan
        if "event" not in df:
            df["event"] = 0
        df["event"] = df["event"].fillna(0).astype(int)

        # Полная недельная сетка: отсутствующая неделя — это пропуск, а не ноль.
        weeks_list = pd.date_range(df["date"].min(), df["date"].max(), freq="7D")
        if not bool(df["date"].isin(weeks_list.tolist()).all()):
            raise ValueError("Даты должны отстоять друг от друга на число дней, кратное 7.")
        index = pd.MultiIndex.from_product([sorted(df["product"].unique()), weeks_list], names=["product", "date"])
        df = df.set_index(["product", "date"]).reindex(index).reset_index()
        df["event"] = df.groupby("date")["event"].transform("max").fillna(0).astype(int)
        # Заполнение цен только вперёд: никакой информации из будущего.
        df["price"] = df.groupby("product")["price"].ffill()
        return pd.DataFrame(df[["date", "product", "quantity", "price", "event"]])

    def products(self, df: pd.DataFrame) -> list[Product]:
        """Строит сущности Product и Sale из подготовленной таблицы."""
        result = []
        for code, g in df.groupby("product"):
            sales = tuple(
                Sale(str(code), date,
                    None if pd.isna(quantity) else float(quantity),
                    None if pd.isna(price) else float(price), int(event))
                for date, quantity, price, event in zip(g["date"], g["quantity"], g["price"], g["event"]))
            result.append(Product(str(code), sales))
        return result

    def load(self, source) -> list[Product]:
        """Полный путь: чтение -> проверка -> агрегация -> подготовка -> сущности Product/Sale."""
        return self.products(self.prepare(self.read_source(source)))

    def to_frame(self, products: list[Product]) -> pd.DataFrame:
        """Таблица для моделей машинного обучения, построенная из сущностей Product/Sale."""
        rows = [(v.date, v.product_code,
                np.nan if v.quantity is None else v.quantity,
                np.nan if v.price is None else v.price, v.event)
                for p in products for v in p.sales]
        df = pd.DataFrame(rows, columns=["date", "product", "quantity", "price", "event"])
        return df.sort_values(["product", "date"]).reset_index(drop=True)

    def split(self, df: pd.DataFrame, test_weeks: int, training_weeks: int = 34):
        """Хронологическое разделение. Возвращает (обучение, тест).
        Обучение — не более `training_weeks` недель перед тестом (идеально 17–35 недель)."""
        dates = np.sort(np.asarray(df["date"].unique()))
        if len(dates) < test_weeks + MIN_TRAINING:
            raise ValueError("История слишком короткая: нужно не менее "
                            f"{test_weeks + MIN_TRAINING} недель "
                            f"(тест + минимум {MIN_TRAINING} недель обучения).")
        test_start = dates[-test_weeks]
        train_start = dates[max(0, len(dates) - test_weeks - training_weeks)]
        train = df[(df["date"] >= train_start) & (df["date"] < test_start)]
        return train.copy(), df[df["date"] >= test_start].copy()
