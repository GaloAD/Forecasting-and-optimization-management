"""Модульные тесты. Имена функций и столбцов остаются французскими, как в коде."""
import ast
import pathlib

import numpy as np
import pandas as pd
import pytest

from scripts.prepare_m5 import prepare
from stockia.data.loader import DataLoader
from stockia.data.demo import generate
from stockia.business.entities import Product, Sale
from stockia.application.evaluation import Evaluation
from stockia.application.experiment import load_dataset, compare
from stockia.application.forecast import ModelManager, ForecastService
from stockia.application.simulation import SimulationConfig, StockSimulation
from stockia.business.stock import StockManager

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def products():
    return DataLoader().load(generate(n_products=8, n_weeks=60))


@pytest.fixture(scope="module")
def frame(products):
    return DataLoader().to_frame(products)


# --- Управление запасами (раздел 5 ТЗ) ---
def test_safety_stock_and_reorder_point():
    g = StockManager(0.95, lead_time=4)
    d = g.decide([10, 10, 10, 10], sigma=5, available=20, on_order=5)
    assert d.safety_stock == pytest.approx(1.6449 * 5 * 2, abs=1e-3)
    assert d.reorder_point == pytest.approx(40 + d.safety_stock)
    assert d.position == 25
    assert d.quantity == int(np.ceil(50 + d.safety_stock - 25))


def test_no_order_above_reorder_point():
    assert StockManager(0.95, 1).decide([10] * 4, 0, available=100).quantity == 0


def test_stockout_risk():
    assert StockManager.stockout_risk(ending_stock=3, safety_stock=5, lost=0)
    assert StockManager.stockout_risk(ending_stock=10, safety_stock=5, lost=2)
    assert not StockManager.stockout_risk(ending_stock=10, safety_stock=5, lost=0)


def test_lost_sales_and_lead_time():
    dates = pd.date_range("2020-01-04", periods=4, freq="7D")
    sim = StockSimulation(SimulationConfig(lead_time=2, initial_stock=5))
    j = sim.simulate(pd.Series([10.0] * 10), pd.Series([10.0] * 4, index=dates),
                    {d: [10] * 4 for d in dates})
    assert j["lost"].iloc[0] == 5
    assert j["received"].iloc[:2].sum() == 0
    assert j["received"].iloc[2] == j["order"].iloc[0]
    assert (j["ending_stock"] >= 0).all()
    assert j["stockout_risk"].iloc[0]
    assert j["available"].iloc[0] == 5


# --- Оценка (раздел 6) ---
def test_accuracy_metrics():
    r = Evaluation.accuracy([10, 20, np.nan], [12, 16, 99])
    assert r["MAE"] == 3
    assert r["RMSE"] == pytest.approx(np.sqrt(10))
    assert r["WAPE (%)"] == pytest.approx(20)
    assert np.isnan(Evaluation.accuracy([0, 0], [1, 1])["WAPE (%)"])


# --- Данные (раздел 2) ---
def test_missing_week_is_missing_and_zero_kept():
    df = pd.DataFrame({"date": ["2020-01-04", "2020-01-18"], "product": ["A", "A"],
                       "quantity": [0, 3]})
    r = DataLoader().prepare(df)
    assert r["quantity"].iloc[0] == 0
    assert np.isnan(r["quantity"].iloc[1])
    assert DataLoader().products(r)[0].demand_series().iloc[2] == 3


def _daily():
    days_list = pd.date_range("2020-01-04", periods=17, freq="D")  # 2 полные недели + 3 дня
    df = pd.DataFrame({"date": days_list, "product": "A", "quantity": 1.0, "price": 2.0, "event": 0})
    df.loc[2, "event"] = 1
    df.loc[5, "quantity"] = np.nan
    return df


def test_weekly_aggregation_in_loader():
    h = DataLoader().aggregate_weekly(_daily())
    assert len(h) == 2                                   # неполная неделя отброшена
    assert h["quantity"].tolist() == [6.0, 7.0]          # NaN не считается нулём
    assert h["event"].tolist() == [1, 0]
    assert (h["price"] == 2.0).all()
    assert h["date"].iloc[0] == pd.Timestamp("2020-01-04")


def test_automatic_daily_loading():
    products = DataLoader().load(_daily())
    assert len(products) == 1 and len(products[0].sales) == 2
    assert load_dataset(_daily()).aggregated


def test_product_and_sale_in_pipeline(products, frame):
    assert all(isinstance(p, Product) and isinstance(p.sales[0], Sale) for p in products)
    assert len(frame) == sum(len(p.sales) for p in products)
    with pytest.raises(ValueError):
        Sale("A", pd.Timestamp("2020-01-04"), -1.0)


def test_chronological_split(frame):
    train, test = DataLoader().split(frame, 12, 30)
    assert train["date"].max() < test["date"].min()
    assert train["date"].nunique() == 30 and test["date"].nunique() == 12
    with pytest.raises(ValueError):
        DataLoader().split(frame, 50, 34)


# --- Прогнозирование (раздел 3) ---
@pytest.mark.parametrize("name", ModelManager().names())
def test_no_future_leak(frame, name):
    train, test = DataLoader().split(frame, 12, 34)
    origin = test["date"].min()
    service = ForecastService(ModelManager().create(name)).fit(train)
    p1 = service.predict_weeks(frame, origin)
    modified = frame.copy()
    modified.loc[modified["date"] >= origin, "quantity"] = 99999
    p2 = service.predict_weeks(modified, origin)
    assert len(p1) == 8 * 4
    assert (p1["forecast"] >= 0).all()
    np.testing.assert_allclose(p1["forecast"], p2["forecast"])


def test_method_parameters_adjustable():
    g = ModelManager()
    assert "window" in g.parameters("Скользящее среднее")
    assert set(g.parameters("Random Forest")) == {"n_trees", "depth"}
    assert g.parameters("Линейная регрессия") == {}


def test_forecast_after_data(frame):
    service = ForecastService(ModelManager().create("Линейная регрессия"))
    p = service.predict_next_weeks(frame, 34)
    assert p["date"].min() == frame["date"].max() + pd.Timedelta(weeks=1)
    assert p["date"].nunique() == 4


# --- Эксперимент целиком ---
def test_full_experiment_and_training_window(products):
    r = compare(products, SimulationConfig(test_weeks=8, training_weeks=34))
    assert len(r.accuracy) == len(r.stocks) == 3
    np.testing.assert_allclose(r.log["served"] + r.log["lost"], r.log["demand"])
    assert (r.test_start - r.training_start).days // 7 == 34
    assert {"available", "stockout_risk"} <= set(r.log.columns)


def test_invalid_configuration():
    with pytest.raises(ValueError):
        SimulationConfig(training_weeks=10)
    with pytest.raises(ValueError):
        SimulationConfig(lead_time=9)


# --- Подготовка M5 ---
def test_m5_preparation(tmp_path):
    days_list = [f"d_{i}" for i in range(1, 7 * 240 + 1)]
    pd.DataFrame({"d": days_list, "date": pd.date_range("2011-01-29", periods=len(days_list)),
                  "wm_yr_wk": np.repeat(np.arange(240), 7), "event_name_1": None}
                 ).to_csv(tmp_path / "calendar.csv", index=False)
    items = [f"P{i}" for i in range(130)]
    sales = pd.DataFrame(1, index=range(130), columns=days_list)
    sales.insert(0, "item_id", items)
    sales.insert(1, "store_id", "CA_1")
    sales.to_csv(tmp_path / "sales_train_evaluation.csv", index=False)
    pd.DataFrame([("CA_1", i, w, 2.0) for i in items for w in range(240)],
                 columns=["store_id", "item_id", "wm_yr_wk", "sell_price"]
                 ).to_csv(tmp_path / "sell_prices.csv", index=False)
    r = prepare(tmp_path, n_products=100)
    assert r["product"].nunique() == 100
    assert r["date"].nunique() == 60           # 34 недели обучения + 26 теста
    assert (r["quantity"] == 7).all()


# --- Архитектура в слоях (раздел 4) ---
LAYERS = ["presentation", "application", "business", "data"]
ALLOWED = {"business": {"business"}, "data": {"data", "business"},
           "application": {"application", "business", "data"}, "presentation": {"application"}}


def _imports(file_path):
    tree = ast.parse(file_path.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            yield n.module
        elif isinstance(n, ast.Import):
            for a in n.names:
                yield a.name


def test_layer_separation():
    package = ROOT / "stockia"
    stray = [p.name for p in package.glob("*.py") if p.name != "__init__.py"]
    assert not stray, f"модули вне папок слоёв: {stray}"
    for layer in LAYERS:
        files = list((package / layer).glob("*.py"))
        assert files, f"папка слоя {layer} пуста"
        for file_path in files:
            for imported in _imports(file_path):
                parts = imported.split(".")
                if parts[0] == "stockia" and len(parts) > 1 and parts[1] in LAYERS:
                    assert parts[1] in ALLOWED[layer], f"{file_path.name} ({layer}) -> {imported}"


def test_streamlit_without_algorithms():
    forbidden = {"numpy", "sklearn", "matplotlib"}
    imported = {i.split(".")[0] for i in _imports(ROOT / "stockia" / "presentation" / "app.py")}
    assert not forbidden & imported
