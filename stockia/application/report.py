# Слой: приложение
"""Экспорт таблиц и графиков."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stockia.application.labels import to_russian


class ReportGenerator:
    def __init__(self, folder="results"):
        self.folder = Path(folder)

    def export(self, result) -> list[Path]:
        self.folder.mkdir(parents=True, exist_ok=True)
        files = []
        for name, tbl in [("accuracy", result.accuracy),
                           ("accuracy_by_horizon", result.by_horizon),
                           ("stocks", result.stocks),
                           ("forecasts", result.forecasts),
                           ("simulation_log", result.log)]:
            file_path = self.folder / f"{name}.csv"
            # utf-8-sig: Excel корректно открывает кириллицу
            to_russian(tbl).to_csv(file_path, index=False, encoding="utf-8-sig")
            files.append(file_path)
        for tbl, column, name in [(result.accuracy, "WAPE (%)", "wape"),
                                    (result.stocks, "Уровень сервиса (%)", "service_level"),
                                    (result.stocks, "Общие затраты", "total_cost")]:
            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.bar(tbl["Метод"], tbl[column])
            ax.bar_label(bars, fmt="%.1f")
            ax.set_title(column)
            fig.tight_layout()
            file_path = self.folder / f"{name}.png"
            fig.savefig(file_path, dpi=150)
            plt.close(fig)
            files.append(file_path)
        return files
