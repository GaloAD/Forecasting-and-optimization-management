# Соответствие техническому заданию (ТЗ)

| Раздел ТЗ | Требование | Код | Тест | Статус |
| --- | --- | --- | --- | --- |
| 1. Цель | Сравнить 3 метода прогноза и политику запасов | `experiment.compare` | `test_full_experiment_and_training_window` | Выполнено |
| 2. Данные | M5, один магазин, 100–120 товаров, недели | `scripts/prepare_m5.py`, `DataLoader.aggregate_weekly` | `test_m5_preparation`, `test_weekly_aggregation_in_loader` | Код готов; выборку M5 создаёте вы |
| 2. Данные | История обучения 4–8 месяцев | `SimulationConfig.training_weeks` (17–35, по умолчанию 34) | `test_chronological_split` | Выполнено |
| 2. Данные | Пропуск ≠ 0, проверка качества | `DataLoader.check/prepare` | `test_missing_week_is_missing_and_zero_kept` | Выполнено |
| 3. Прогноз | 3 взаимозаменяемых метода (Strategy), горизонт 4 недели | `business/models.py`, `application/forecast.py` (`ModelManager`) | `test_method_parameters_adjustable` | Выполнено |
| 3. Прогноз | Без утечки будущего, хронологическое разделение | `ForecastService.predict_weeks` | `test_no_future_leak` | Выполнено |
| 4. Архитектура | ООП, 4 слоя, UI без логики | папки `stockia/presentation`, `application`, `business`, `data` | `test_layer_separation`, `test_streamlit_without_algorithms` | Выполнено (слои = модули) |
| 4. Архитектура | Классы `Product`, `Sale` в потоке данных | `business/entities.py`, `data/loader.py` (`DataLoader.load`), `SimulationService` | `test_product_and_sale_in_pipeline` | Выполнено |
| 5. Запасы | SS = Z·σ·√L, PC, заказ, потерянные продажи | `business/stock.py`, `application/simulation.py` | `test_safety_stock_and_reorder_point`, `test_lost_sales_and_lead_time` | Выполнено |
| 6. Оценка | MAE, RMSE, WAPE; сервис, дефицит, запас, затраты | `application/evaluation.py` | `test_accuracy_metrics` | Выполнено |
| 7. Результаты | Отчёт, графики, CSV | `application/report.py`, `docs/model_evaluation_report.md` | — | Шаблон готов; реальные результаты на M5 получите вы |
