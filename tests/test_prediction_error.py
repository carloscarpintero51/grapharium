"""Smoke tests for prediction_error_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph

RNG = np.random.default_rng(0)
Y_TRUE = RNG.normal(50, 10, 120)
Y_PRED = Y_TRUE + RNG.normal(0, 5, 120)


def _spec(y_true=Y_TRUE, y_pred=Y_PRED, **kwargs) -> dict:
    return gph.prediction_error_chart(y_true, y_pred, **kwargs).to_dict()


def _points(spec: dict) -> dict:
    """The points layer of scatter_chart (the first one with a tooltip)."""
    return next(l for l in spec["layer"] if "tooltip" in l.get("encoding", {}))


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    # Altair moves the data shared by all the layers up to the root
    name = layer.get("data", spec["data"])["name"]
    return pd.DataFrame(spec["datasets"][name])


def _reference(spec: dict) -> dict:
    return next(l for l in spec["layer"]
                if l["mark"]["type"] == "line" and "strokeDash" in l["mark"])


@pytest.mark.parametrize("kwargs", [
    {},
    {"kind": "residuals"},
    {"square": False},
    {"metrics": ()},
    {"metrics": ["r2", "mae", "rmse"]},
    {"show_reference": False},
    {"selection_name": "sel", "zoom": True, "pan": True},
    {"show_value_axis": False, "show_grid": False, "show_x_grid": False},
    {"show_legend": False, "palette": "set2", "filled": False},
    {"subsample": None},
    {"title": "Errors", "x_title": "Predicted", "y_title": "Actual", "width": 500},
])
def test_builds(kwargs):
    _spec(**kwargs)


def test_models_dict_and_dataframe():
    preds = {"A": Y_PRED, "B": Y_TRUE * 0.8}
    for y_pred in (preds, pd.DataFrame(preds)):
        spec = _spec(y_pred=y_pred, kind="residuals")
        data = _data(spec, _points(spec))
        assert list(pd.unique(data["Model"])) == ["A", "B"]
        assert len(data) == 2 * len(Y_TRUE)


def test_reference_line():
    spec = _spec()
    line = _data(spec, _reference(spec))
    assert (line["Predicted"] == line["Actual"]).all()  # y = x
    spec = _spec(kind="residuals")
    line = _data(spec, _reference(spec))
    assert (line["Residual"] == 0).all()
    assert not any("strokeDash" in l["mark"] for l in _spec(show_reference=False)["layer"])


def test_reference_line_length():
    """
    From edge to edge of the axis; with zoom/pan, a bit longer. Never very long: a huge dashed line
    makes the hover slow in some browsers.
    """
    spec = _spec()
    low, high = _points(spec)["encoding"]["x"]["scale"]["domain"]
    assert _data(spec, _reference(spec))["Predicted"].tolist() == [low, high]
    for kwargs in ({"zoom": True}, {"pan": True, "kind": "residuals"}):
        spec = _spec(**kwargs)
        low, high = _points(spec)["encoding"]["x"]["scale"]["domain"]
        ends = _data(spec, _reference(spec))["Predicted"]
        assert ends.min() < low and ends.max() > high
        assert ends.max() - ends.min() <= 10 * (high - low)


def test_square_shares_domain():
    spec = _spec()
    enc = _points(spec)["encoding"]
    assert enc["x"]["scale"]["domain"] == enc["y"]["scale"]["domain"]
    assert "rangeMin" in enc["x"]["scale"]
    assert "rangeMin" not in _points(_spec(square=False))["encoding"]["x"]["scale"]
    assert "rangeMin" not in _points(_spec(kind="residuals"))["encoding"]["x"]["scale"]


def test_residuals_include_zero():
    spec = _spec(Y_TRUE, Y_TRUE - 20 - RNG.random(len(Y_TRUE)), kind="residuals")
    low, high = _points(spec)["encoding"]["y"]["scale"]["domain"]
    assert low <= 0 <= high


def test_metrics_in_legend():
    spec = _spec(Y_TRUE, Y_TRUE)  # perfect: R² = 1, RMSE = 0
    expr = _points(spec)["encoding"]["color"]["legend"]["labelExpr"]
    assert "R² = 1.000" in expr and "RMSE = 0.00" in expr
    spec = _spec(y_pred={"Good": Y_PRED}, metrics=["mae"])
    assert "Good (MAE = " in _points(spec)["encoding"]["color"]["legend"]["labelExpr"]
    # Without metrics and with a single model: the theme's color, no legend
    color = _points(_spec(metrics=()))["encoding"]["color"]
    assert color["field"] != "Model" and color["legend"] is None


def test_metrics_match_definitions():
    from grapharium.ml.prediction_error import _metrics

    scores = _metrics(Y_TRUE, Y_PRED)
    error = Y_TRUE - Y_PRED
    assert scores["mae"] == pytest.approx(np.abs(error).mean())
    assert scores["rmse"] == pytest.approx(np.sqrt((error ** 2).mean()))
    r2 = 1 - (error ** 2).sum() / ((Y_TRUE - Y_TRUE.mean()) ** 2).sum()
    assert scores["r2"] == pytest.approx(r2)
    assert _metrics(np.ones(5), np.ones(5))["r2"] is None  # variance 0: n/a


def test_single_model_tooltip_has_no_model():
    tooltip = _points(_spec())["encoding"]["tooltip"]
    fields = [t["field"] for t in tooltip]
    assert "Model" not in fields
    assert {"Predicted", "Actual", "Residual"} <= set(fields)
    assert all(t.get("format") == ",.2f" for t in tooltip)


def test_sample_names_and_index():
    y_true = pd.Series(Y_TRUE, index=[f"car{i}" for i in range(len(Y_TRUE))])
    spec = _spec(y_true, sample_names=[f"Name {i}" for i in range(len(Y_TRUE))],
                 selection_name="sel")
    data = _data(spec, _points(spec))
    assert data["Sample"].iloc[0] == "Name 0"
    assert data["index"].iloc[0] == "car0"
    assert _points(spec)["encoding"]["tooltip"][0]["field"] == "Sample"


def test_subsample():
    y = RNG.normal(size=3000)
    spec = _spec(y, y + 1, subsample=500)
    assert len(_data(spec, _points(spec))) == 500
    # Metrics with all the samples
    assert "RMSE = 1.00" in _points(spec)["encoding"]["color"]["legend"]["labelExpr"]


def test_robust_data():
    y_true = np.array([1.0, np.nan, 3.0, 4.0, 4.0])
    y_pred = [1.5, 2.0, None, 4.0, 4.0]
    spec = _spec(y_true, y_pred)
    assert len(_data(spec, _points(spec))) == 3
    _spec([], [])
    _spec([1.0], [2.0])
    _spec([2.0, 2.0, 2.0], [2.0, 2.0, 2.0], kind="residuals")
    _spec(Y_TRUE.reshape(-1, 1), Y_PRED.reshape(-1, 1))


def test_input_not_modified():
    y_true = pd.Series(Y_TRUE.copy())
    preds = {"A": Y_PRED.copy()}
    _spec(y_true, preds)
    assert np.array_equal(y_true.to_numpy(), Y_TRUE)
    assert np.array_equal(preds["A"], Y_PRED)


@pytest.mark.parametrize("kwargs, message", [
    ({"kind": "bad"}, "kind"),
    ({"metrics": ["auc"]}, "metrics"),
    ({"metrics": "r2"}, "metrics"),
    ({"subsample": 0}, "subsample"),
    ({"y_pred": Y_PRED[:10]}, "predictions"),
    ({"y_pred": np.c_[Y_PRED, Y_PRED]}, "1-D"),
    ({"y_pred": {}}, "empty"),
    ({"sample_names": ["a"]}, "sample_names"),
])
def test_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _spec(**kwargs)
