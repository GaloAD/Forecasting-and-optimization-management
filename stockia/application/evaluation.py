# Слой: приложение
"""Показатели точности прогноза и управления запасами."""
import numpy as np
import pandas as pd


class Evaluation:
    @staticmethod
    def accuracy(actual, predicted) -> dict:
        actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
        valid = ~np.isnan(actual)
        if not valid.any():
            return {"MAE": np.nan, "RMSE": np.nan, "WAPE (%)": np.nan}
        e = predicted[valid] - actual[valid]
        total = np.abs(actual[valid]).sum()
        return {"MAE": float(np.abs(e).mean()),
                "RMSE": float(np.sqrt((e ** 2).mean())),
                "WAPE (%)": float(100 * np.abs(e).sum() / total) if total > 0 else np.nan}

    @staticmethod
    def stocks(log: pd.DataFrame) -> dict:
        demand = log["demand"].sum()
        service = log["served"].sum() / demand if demand > 0 else np.nan
        holding, order = log["holding_cost"].sum(), log["order_cost"].sum()
        return {"Уровень сервиса (%)": float(100 * service),
                "Доля дефицита (%)": float(100 * (1 - service)),
                "Средний запас (ед./товар)": float(log["ending_stock"].mean()),
                "Заказанное количество": float(log["order"].sum()),
                "Затраты на хранение": float(holding),
                "Затраты на заказы": float(order),
                "Общие затраты": float(holding + order)}

    @staticmethod
    def weekly_demand(frame: pd.DataFrame) -> pd.Series:
        """Суммарный недельный спрос по всем товарам."""
        return frame.groupby("date")["quantity"].sum()

    @staticmethod
    def last_week_state(log: pd.DataFrame) -> pd.DataFrame:
        """Запас на конец недели и потерянный спрос за последнюю неделю, по методам."""
        latest = log[log["date"] == log["date"].max()]
        return latest.groupby("method")[["ending_stock", "lost"]].sum()

    @staticmethod
    def weekly_totals(log: pd.DataFrame, method: str) -> pd.DataFrame:
        """Спрос и запас по неделям (сумма по всем товарам) для одного метода."""
        j = log[log["method"] == method]
        return j.groupby("date")[["demand", "ending_stock"]].sum()
