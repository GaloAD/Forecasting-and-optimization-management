"""Запускает сравнение трёх методов из командной строки.

python main.py                       (демонстрационные данные)
python main.py --data data/m5_weekly.csv
"""
import argparse

from stockia.application.experiment import load_dataset, compare
from stockia.application.report import ReportGenerator
from stockia.application.simulation import SimulationConfig


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    a.add_argument("--data", help="CSV с недельными или ежедневными данными (иначе — демонстрационные)")
    a.add_argument("--lead-time", type=int, default=2, help="срок поставки, недели (1–4)")
    a.add_argument("--service", type=float, default=0.95, help="целевой уровень сервиса")
    a.add_argument("--test-weeks", type=int, default=26, help="число тестовых недель (8–52)")
    a.add_argument("--training-weeks", type=int, default=34,
                   help="число недель обучения (идеально 17–35, то есть 4–8 месяцев)")
    a.add_argument("--output", default="results", help="папка для экспорта")
    x = a.parse_args()
    if not x.data:
        print("ВНИМАНИЕ: синтетические демонстрационные данные.")
    data = load_dataset(x.data)
    if data.aggregated:
        print("Ежедневные данные агрегированы по неделям.")
    config = SimulationConfig(lead_time=x.lead_time, service_level=x.service,
                                     test_weeks=x.test_weeks,
                                     training_weeks=x.training_weeks)
    r = compare(data.products, config)
    print(f"Обучение: с {r.training_start:%d/%m/%Y}; тест: с {r.test_start:%d/%m/%Y}")
    print(f"Выбранное окно скользящего среднего: {r.window} нед.\n")
    print(r.accuracy.round(2).to_string(index=False), "\n")
    print(r.stocks.round(2).T.to_string(header=False))
    ReportGenerator(x.output).export(r)
    print(f"\nРезультаты сохранены в папке: {x.output}")


if __name__ == "__main__":
    main()
