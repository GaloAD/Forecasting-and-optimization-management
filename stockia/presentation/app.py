"""Интерфейс Streamlit: только отображение и управление.
Здесь нет бизнес-правил и алгоритмов: все вычисления выполняют сервисы слоя приложения."""
import sys
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

# Streamlit добавляет в путь только папку скрипта: подключаем корень проекта, чтобы найти пакет stockia.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from stockia.application.evaluation import Evaluation  # noqa: E402
from stockia.application.experiment import (load_dataset, compare, recent_history,sales_by_product)
from stockia.application.labels import to_russian
from stockia.application.forecast import ModelManager, ForecastService
from stockia.application.simulation import SimulationConfig

st.set_page_config(page_title="Управление прогнозированием и оптимизация запасов", layout="wide")
# Скрываем кнопку «Deploy» и меню с тремя точками (служебные элементы Streamlit).
st.markdown(
    "<style>[data-testid='stAppDeployButton'], [data-testid='stMainMenu'], #MainMenu "
    "{display: none;}</style>",
    unsafe_allow_html=True,
)
model_manager = ModelManager()

st.sidebar.title("Управление прогнозированием и оптимизация запасов")
section = st.sidebar.radio("Раздел", ["Панель управления", "Данные", "Прогноз", "Запасы", "Симуляция", "Оценка и отчёты"])
file = st.sidebar.file_uploader("Загрузить CSV (недельные или ежедневные данные)", type="csv")

# Данные загружаются один раз; при смене файла результаты сбрасываются.
key = (file.name, file.size) if file else "demo"
if st.session_state.get("data_key") != key:
    try:
        new_data = load_dataset(file)
    except Exception as err:
        st.error(f"Не удалось загрузить данные: {err}")
        st.stop()
    else:
        st.session_state.clear()
        st.session_state["data_key"] = key
        st.session_state["data"] = new_data
data = st.session_state["data"]
frame = data.frame
codes = sorted(frame["product"].unique())
if not file:
    st.sidebar.warning("Демонстрационные синтетические данные.")
if data.aggregated:
    st.sidebar.info("В файле были ежедневные данные: они агрегированы по неделям.")
result = st.session_state.get("result")


def require_simulation():
    """Возвращает результат симуляции или останавливает страницу, если его ещё нет."""
    current = st.session_state.get("result")
    if current is None:
        st.info("Сначала запустите симуляцию в разделе «Симуляция».")
        st.stop()
    return current


def curve(df):
    """Таблица с индексом-датой -> русские подписи для графика."""
    return to_russian(df).rename_axis("Дата")


def yes_no(series):
    return series.map({True: "Да", False: "Нет"})


def line_chart(data_frame):
    """Линейный график: даты показываются как дд/мм/гггг, без времени."""
    if isinstance(data_frame, pd.Series):
        data_frame = data_frame.to_frame()
    long = (data_frame.rename_axis("Дата").reset_index()
            .melt(id_vars="Дата", var_name="Показатель", value_name="Значение"))
    # Даты превращаем в текст дд/мм/гггг: так они без времени и на графике, и в таблице «Show data».
    long["Дата"] = pd.to_datetime(long["Дата"]).dt.strftime("%d/%m/%Y")
    chart = alt.Chart(long).mark_line().encode(
        x=alt.X("Дата:O", sort=None, title="Дата",
                axis=alt.Axis(labelAngle=0, labelOverlap="greedy")),
        y=alt.Y("Значение:Q", title=None),
        color=alt.Color("Показатель:N", title=None),
        tooltip=["Дата:O", "Показатель:N",
                 alt.Tooltip("Значение:Q", format=",.1f")],
    )
    st.altair_chart(chart, use_container_width=True)


def bar_chart(series, y_title):
    """Столбчатая диаграмма по методам с горизонтальными подписями."""
    frame_bar = series.reset_index()
    frame_bar.columns = ["Метод", y_title]
    chart = alt.Chart(frame_bar).mark_bar().encode(
        x=alt.X("Метод:N", sort=None, title=None,
                axis=alt.Axis(labelAngle=0, labelLimit=0)),
        y=alt.Y(f"{y_title}:Q", title=y_title),
    )
    st.altair_chart(chart, use_container_width=True)


st.title(section)

if section == "Панель управления":
    a, b, c = st.columns(3)
    a.metric("Товары", len(codes))
    b.metric("Недели", frame["date"].nunique())
    c.metric("Период", f"{frame['date'].min():%m/%Y} – {frame['date'].max():%m/%Y}")
    st.subheader("Общий недельный спрос")
    line_chart(Evaluation.weekly_demand(frame).rename("Спрос").rename_axis("Дата"))
    if result is not None:
        st.subheader("Точность прогнозов")
        st.dataframe(result.accuracy.round(2), hide_index=True)
        st.subheader("Состояние смоделированных запасов (последняя неделя)")
        st.dataframe(to_russian(Evaluation.last_week_state(result.log)).rename_axis("Метод"))
        st.subheader("Показатели запасов")
        st.dataframe(result.stocks.round(2), hide_index=True)

elif section == "Данные":
    st.subheader("Контроль качества файла")
    meaning = {
        "rows": ("Строки", "Число строк файла (одна строка = один товар за одну неделю или день)"),
        "products": ("Товары", "Число разных товаров"),
        "missing_quantities": ("Пропущенные количества", "Строки без известного количества (пустые ячейки): следите за ними"),
        "negative_quantities": ("Отрицательные количества", "Некорректные значения: должно быть 0"),
        "zero_sales": ("Нулевые продажи", "Строки с 0 продаж: это допустимо, это не пропуск данных"),
        "duplicates": ("Дубликаты", "Один товар и одна дата повторяются: должно быть 0"),
    }
    st.dataframe(pd.DataFrame([{"Показатель": meaning[k][0], "Значение": v, "Пояснение": meaning[k][1]}
                            for k, v in data.report.items()]), hide_index=True)
    chosen_items = st.multiselect("Товары", codes, default=codes[:3])
    if chosen_items:
        line_chart(sales_by_product(frame, chosen_items).rename_axis(index="Дата", columns="Товар"))
        recent = st.slider("Недавняя история в таблице (число недель)", 8, 17, 13)
        view = recent_history(frame, chosen_items, recent).assign(
            date=lambda d: d["date"].dt.strftime("%d/%m/%Y"))
        st.caption("Столбцы: неделя, товар, проданное количество, цена, событие (1 = да, 0 = нет).")
        st.dataframe(to_russian(view), hide_index=True)

elif section == "Прогноз":
    chosen_items = st.multiselect("Товары", codes, default=codes[:1])
    method = st.selectbox("Метод", model_manager.names())
    if method is None:
        st.stop()
    parameters = {}
    for param_name, (label, minimum, maximum, default_value, step) in model_manager.parameters(method).items():
        parameters[param_name] = st.slider(label, minimum, maximum, default_value, step)
    train_weeks_ui = st.slider("Недель обучения (идеально 4–8 месяцев)", 17, 35, 34)
    if st.button("Запустить прогноз", type="primary") and chosen_items:
        try:
            with st.spinner("Идёт расчёт..."):
                service = ForecastService(model_manager.create(method, **parameters))
                p = service.predict_next_weeks(frame, train_weeks_ui)
            st.caption("Допущение: сохраняется последняя известная цена, будущие события не предполагаются.")
            for code in chosen_items:
                history = frame[frame["product"] == code].set_index("date")["quantity"].tail(26)
                predicted = p[p["product"] == code].set_index("date")["forecast"]
                st.subheader(code)
                line_chart(pd.DataFrame({"Продажи": history, "Прогноз": predicted}).rename_axis("Дата"))
                table = pd.DataFrame({"Прогноз": predicted.round(1)})
                table.index = pd.DatetimeIndex(table.index).strftime("%d/%m/%Y")
                st.dataframe(table.rename_axis("Дата"))
        except ValueError as err:
            st.error(str(err))

elif section == "Симуляция":
    methods = st.multiselect("Методы", model_manager.names(), default=model_manager.names())
    a, b = st.columns(2)
    lead_time = a.slider("Срок поставки (недели)", 1, 4, 2)
    service = b.slider("Целевой уровень сервиса", 0.80, 0.99, 0.95, 0.01)
    mode = a.radio("Начальный запас", ["В неделях спроса", "Одинаковое количество на товар"])
    coverage, fixed = 3.0, None
    if mode == "В неделях спроса":
        coverage = b.number_input("Недель покрытия", 0.0, 12.0, 3.0)
    else:
        fixed = b.number_input("Единиц на товар", 0.0, value=100.0)
    holding = a.number_input("Затраты на хранение (ед./неделя)", 0.0, value=0.05)
    order = b.number_input("Затраты на один заказ", 0.0, value=10.0)
    test = a.slider("Недель теста", 8, 52, 26)
    train_weeks_ui = b.slider("Недель обучения (идеально 4–8 месяцев)", 17, 35, 34)
    if st.button("Запустить симуляцию", type="primary") and methods:
        try:
            config = SimulationConfig(lead_time, service, coverage, fixed, holding, order, test_weeks=test, training_weeks=train_weeks_ui)
            with st.spinner("Обучение и симуляция..."):
                st.session_state["result"] = compare(data.products, config, methods)
            st.success("Симуляция завершена.")
        except ValueError as err:
            st.error(str(err))
    result = st.session_state.get("result")
    if result is not None:
        code = st.selectbox("Товар", codes)
        method = st.selectbox("Метод для просмотра", result.stocks["Метод"])
        j = result.log
        j = j[(j["product"] == code) & (j["method"] == method)].copy()
        line_chart(curve(j.set_index("date")[["ending_stock", "reorder_point", "demand"]]))
        j["stockout_risk"] = yes_no(j["stockout_risk"])
        j["date"] = pd.to_datetime(j["date"]).dt.strftime("%d/%m/%Y")
        st.dataframe(to_russian(j.drop(columns=["product", "method"])), hide_index=True)

elif section == "Запасы":
    result = require_simulation()
    method = st.selectbox("Метод", result.stocks["Метод"])
    j = result.log[result.log["method"] == method]
    date = st.select_slider("Неделя", options=sorted(j["date"].unique()),
                            value=j["date"].max(), format_func=lambda d: f"{pd.Timestamp(d):%d/%m/%Y}")
    view = j[j["date"] == date][["product", "available", "safety_stock", "reorder_point",
                                "position", "order", "ending_stock", "stockout_risk"]].copy()
    view["stockout_risk"] = yes_no(view["stockout_risk"])
    st.caption("Доступно, позиция и заказ — на момент решения. Запас на конец недели — после спроса.")
    st.dataframe(to_russian(view.round(1)), hide_index=True)

else:
    result = require_simulation()
    st.subheader("Точность")
    st.dataframe(result.accuracy.round(3), hide_index=True)
    st.dataframe(result.by_horizon.round(3), hide_index=True)
    bar_chart(result.accuracy.set_index("Метод")["WAPE (%)"], "WAPE (%)")
    st.subheader("Управление запасами")
    st.dataframe(result.stocks.round(2), hide_index=True)
    for column in ["Уровень сервиса (%)", "Общие затраты"]:
        bar_chart(result.stocks.set_index("Метод")[column], column)
    st.subheader("Динамика спроса и запасов (сумма по всем товарам)")
    method = st.selectbox("Метод", result.stocks["Метод"])
    assert method is not None  # список методов не пуст
    line_chart(curve(Evaluation.weekly_totals(result.log, method)))
    for name, tbl in [("accuracy", result.accuracy), ("stocks", result.stocks), ("log", result.log), ("forecasts", result.forecasts)]:
        st.download_button(f"Скачать {name}.csv", to_russian(tbl).to_csv(index=False).encode("utf-8-sig"), f"{name}.csv", "text/csv")