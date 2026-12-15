"""Smoke tests for confusion_matrix_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph

Y_TRUE = ["Cat"] * 10 + ["Dog"] * 12 + ["Horse"] * 10
Y_PRED = (["Cat"] * 8 + ["Dog", "Horse"]
          + ["Cat"] * 2 + ["Dog"] * 10
          + ["Dog"] * 2 + ["Horse"] * 8)


def _spec(y_true=Y_TRUE, y_pred=Y_PRED, **kwargs) -> dict:
    return gph.confusion_matrix_chart(y_true, y_pred, **kwargs).to_dict()


def _data(spec: dict) -> pd.DataFrame:
    """Data of the cell layer (Altair moves it to spec["datasets"])."""
    layer = spec["layer"][0]
    return pd.DataFrame(spec["datasets"][layer.get("data", spec.get("data"))["name"]])


def _cell(data: pd.DataFrame, actual, predicted) -> pd.Series:
    row = data[(data["actual"] == actual) & (data["predicted"] == predicted)]
    assert len(row) == 1
    return row.iloc[0]


def _compile(spec: dict) -> None:
    """to_dict() only validates the schema; compiling catches Vega-Lite errors."""
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(spec)


@pytest.mark.parametrize("kwargs", [
    {},
    {"normalize": "true"},
    {"normalize": "pred"},
    {"normalize": "all", "value_format": ".2%", "label_format": ".1%"},
    {"labels": ["Horse", "Dog", "Cat"]},
    {"labels": ["Cat", "Dog"], "display_labels": ["Kitty", "Puppy"]},
    {"selection_name": "sel"},
    {"selection_name": "sel", "normalize": "true", "palette": "blues"},
    {"show_labels": False, "show_legend": False},
    {"square_cells": False, "x_axis_position": "bottom", "x_label_angle": -45},
    {"x_title": None, "y_title": None, "title": "Model A", "color_title": ""},
    {"palette": ["#f7fbff", "#08306b"], "reverse_palette": True, "corner_radius": 4,
     "cell_padding": 0},
    {"width": 400, "height": 300},
])
def test_builds(kwargs):
    spec = _spec(**kwargs)
    _compile(spec)


def test_counts_include_zero_cells():
    data = _data(_spec())
    assert len(data) == 9  # 3 x 3, also the cells without samples
    assert _cell(data, "Cat", "Cat")["_gph_value"] == 8
    assert _cell(data, "Dog", "Dog")["_gph_value"] == 10
    assert _cell(data, "Dog", "Horse")["_gph_value"] == 0
    assert data["_gph_value"].sum() == len(Y_TRUE)


def test_tooltip_shares():
    data = _data(_spec())
    cell = _cell(data, "Dog", "Cat")  # 2 of 12 dogs; 2 of the 10 predicted as cat
    assert cell["% of actual"] == "16.7%"
    assert cell["% of predicted"] == "20.0%"


@pytest.mark.parametrize("normalize, total_by", [
    ("true", "actual"), ("pred", "predicted"), ("all", None),
])
def test_normalize(normalize, total_by):
    data = _data(_spec(normalize=normalize))
    sums = data.groupby(total_by)["_gph_value"].sum() if total_by else data["_gph_value"].sum()
    assert np.allclose(sums, 1)
    assert data["Count"].tolist()[0] == "8"  # the count moves to the tooltip as text


def test_default_formats():
    counts = _spec()["layer"]
    text = next(l for l in counts if l["mark"]["type"] == "text")
    assert text["encoding"]["text"]["format"] == ",.0f"
    shares = _spec(normalize="true")["layer"]
    text = next(l for l in shares if l["mark"]["type"] == "text")
    assert text["encoding"]["text"]["format"] == ".0%"


def test_order_and_axes():
    spec = _spec()
    x = spec["layer"][0]["encoding"]["x"]
    y = spec["layer"][0]["encoding"]["y"]
    assert x["scale"]["domain"] == ["Cat", "Dog", "Horse"]
    assert y["scale"]["domain"] == ["Cat", "Dog", "Horse"]
    assert x["title"] == "Predicted" and y["title"] == "Actual"
    assert x["axis"]["orient"] == "top"


def test_labels_subset_drops_other_samples():
    data = _data(_spec(labels=["Cat", "Dog"]))
    assert len(data) == 4
    assert data["_gph_value"].sum() == 8 + 1 + 2 + 10


def test_label_without_samples_is_zero():
    data = _data(_spec(labels=["Cat", "Dog", "Horse", "Cow"], normalize="true"))
    assert len(data) == 16
    cow = data[data["actual"] == "Cow"]
    assert (cow["_gph_value"] == 0).all()  # row without samples: 0, like scikit-learn
    assert (cow["% of predicted"] == "n/a").sum() == 1  # Cow predicted: there are none either


def test_numeric_classes_with_display_labels():
    y_true = np.array([0, 1, 2, 2, 1, 0])
    y_pred = np.array([0, 2, 2, 2, 1, 1])
    data = _data(_spec(y_true, y_pred, display_labels=["setosa", "versicolor", "virginica"]))
    assert set(data["actual"]) == {"setosa", "versicolor", "virginica"}
    assert _cell(data, "virginica", "virginica")["_gph_value"] == 2


def test_numeric_classes_sorted():
    spec = _spec([3, 1, 2, 10], [1, 1, 2, 3])
    assert spec["layer"][0]["encoding"]["x"]["scale"]["domain"] == [1, 2, 3, 10]


def test_series_matched_by_position_not_index():
    y_true = pd.Series(["a", "b", "b"], index=[10, 11, 12])
    y_pred = pd.Series(["a", "b", "a"], index=[0, 1, 2])
    data = _data(_spec(y_true, y_pred))
    assert _cell(data, "b", "a")["_gph_value"] == 1


def test_missing_labels_dropped():
    data = _data(_spec(["a", None, "b", np.nan, "a"], ["a", "a", np.nan, "b", "b"]))
    assert data["_gph_value"].sum() == 2


def test_mixed_types_keep_appearance_order():
    spec = _spec(["b", 1, "a"], ["b", 1, 1])
    assert spec["layer"][0]["encoding"]["x"]["scale"]["domain"] == ["b", 1, "a"]


def test_does_not_modify_inputs():
    y_true = pd.Series(["a", "b"])
    y_pred = pd.Series(["b", "b"])
    _spec(y_true, y_pred, display_labels=["A", "B"])
    assert y_true.tolist() == ["a", "b"] and y_pred.tolist() == ["b", "b"]


@pytest.mark.parametrize("y_true, y_pred", [
    ([], []),
    (["a"], ["a"]),
    (["a", "a"], ["a", "a"]),
    ([None, np.nan], [None, "a"]),
    ([True, False, True], [True, True, True]),
])
def test_edge_cases(y_true, y_pred):
    for normalize in (None, "true"):
        _compile(_spec(y_true, y_pred, normalize=normalize))


def test_selection_keys():
    spec = _spec(selection_name="sel")
    params = {p["name"]: p for p in spec.get("params", []) + spec["layer"][0].get("params", [])}
    assert params["sel"]["select"]["fields"] == ["predicted", "actual"]


@pytest.mark.parametrize("kwargs, message", [
    ({"y_pred": ["Cat"]}, "same length"),
    ({"y_pred": np.zeros((len(Y_TRUE), 3))}, "1-D"),
    ({"normalize": "rows"}, "normalize"),
    ({"display_labels": ["a", "b"]}, "one name per class"),
    ({"display_labels": ["a", "a", "b"]}, "unique"),
    ({"labels": []}, "empty"),
])
def test_invalid(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _spec(**kwargs)
