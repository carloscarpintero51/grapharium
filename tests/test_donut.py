"""Smoke tests for donut_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph

DF = pd.DataFrame({
    "category": ["Housing", "Food", "Transport", "Gifts", "Finance"],
    "spent": [1500.5, 700, 400, 207, 100],  # decimals and integers mixed
    "note": ["a", "b", "c", "d", "e"],
})
KW = {"x": "category", "y": "spent"}


def _arcs(spec: dict) -> dict:
    return next(l for l in spec["layer"] if l["mark"]["type"] == "arc")


def _data(spec: dict) -> pd.DataFrame:
    """
    Data of the arc layer (the center layers use another table). Without text at the center there
    is a single table and Altair moves it up to the top level (spec["data"]).
    """
    source = _arcs(spec).get("data") or spec["data"]
    return pd.DataFrame(spec["datasets"][source["name"]])


def _param_names(spec: dict) -> list[str]:
    """Parameters of all the layers and of the top level (Altair sometimes moves them up)."""
    layers = [spec, *spec["layer"]]
    return [p["name"] for l in layers for p in l.get("params", [])]


@pytest.mark.parametrize("kwargs", [
    {},
    {"selection_name": "sel"},
    {"center_value": 2907, "center_label": "Total"},
    {"center_value": 2907.5, "center_format": "$,.0f"},
    {"center_value": "OK"},
    {"center_label": "Only label"},
    {"show_legend": False},
    {"legend_highlight": False, "x_title": "Type", "y_title": "USD"},
    {"max_slices": 3, "other_label": "Rest"},
    {"thickness": 1, "gap": 0, "rounded": False},
    {"tooltip_fields": ["note"], "percent_format": ".0%"},
    {"width": 500, "height": 250, "title": "T", "value_format": "$,.0f"},
])
def test_builds_valid_spec(kwargs):
    spec = gph.donut_chart(DF, **KW, **kwargs).to_dict()
    assert _arcs(spec)


@pytest.mark.parametrize("kwargs", [
    {"center_value": 2907, "center_label": "Total"},
    {"show_legend": False, "selection_name": "sel"},
    {"x_title": "Type", "max_slices": 2},
])
def test_compiles_in_vega_lite(kwargs):
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.donut_chart(DF, **KW, **kwargs).to_dict())


def test_angles_cover_the_circle_in_input_order():
    data = _data(gph.donut_chart(DF, **KW).to_dict())
    assert data["category"].tolist() == DF["category"].tolist()
    assert data["_gph_t0"].iloc[0] == 0
    assert data["_gph_t1"].iloc[-1] == pytest.approx(1)
    assert np.allclose(data["_gph_t0"].iloc[1:], data["_gph_t1"].iloc[:-1])
    assert data["_gph_share"].sum() == pytest.approx(1)


def test_integer_values():
    df = pd.DataFrame({"category": ["a", "b"], "spent": [1, 3]})
    data = _data(gph.donut_chart(df, **KW).to_dict())
    assert data["_gph_share"].tolist() == [0.25, 0.75]


def test_repeated_categories_are_summed():
    df = pd.DataFrame({"category": ["a", "b", "a"], "spent": [1.5, 2, 0.5]})
    data = _data(gph.donut_chart(df, **KW).to_dict())
    assert data["category"].tolist() == ["a", "b"]
    assert data["spent"].tolist() == [2.0, 2.0]


def test_nan_zero_and_negative_are_dropped():
    df = pd.DataFrame({"category": ["a", "b", "c", "d", None],
                       "spent": [1.0, np.nan, 0, -2, 5]})
    with pytest.warns(UserWarning, match="negative"):
        data = _data(gph.donut_chart(df, **KW).to_dict())
    assert data["category"].tolist() == ["a"]


def test_max_slices_groups_the_rest_last():
    data = _data(gph.donut_chart(DF, max_slices=3, **KW).to_dict())
    assert data["category"].tolist() == ["Housing", "Food", "Other"]
    assert data["spent"].iloc[-1] == pytest.approx(707)


@pytest.mark.parametrize("df", [
    DF.head(0),  # empty
    DF.head(1),  # a single slice: full ring
    pd.DataFrame({"category": ["a"], "spent": [np.nan]}),  # all NaN
])
def test_edge_cases(df):
    spec = gph.donut_chart(df, center_value=0, center_label="Total", **KW).to_dict()
    assert _arcs(spec)


def test_does_not_modify_input():
    df = DF.copy()
    gph.donut_chart(df, max_slices=2, tooltip_fields=["note"], **KW)
    pd.testing.assert_frame_equal(df, DF)


def test_center_value_is_formatted():
    spec = gph.donut_chart(DF, center_value=2907, center_format="$,.0f", **KW).to_dict()
    texts = [l for l in spec["layer"] if l["mark"]["type"] == "text"]
    assert texts[0]["encoding"]["text"]["format"] == "$,.0f"


def test_no_center_text_by_default():
    spec = gph.donut_chart(DF, **KW).to_dict()
    assert [l["mark"]["type"] for l in spec["layer"]] == ["arc"]


def test_selection_and_legend_params_on_one_layer():
    spec = gph.donut_chart(DF, selection_name="sel", **KW).to_dict()
    names = _param_names(spec)
    assert "sel" in names
    assert len(names) == 3  # hover, click and legend, without repeats
    assert len(names) == len(set(names))


def test_legend_hidden():
    spec = gph.donut_chart(DF, show_legend=False, **KW).to_dict()
    assert _arcs(spec)["encoding"]["color"]["legend"] is None
    names = _param_names(spec)
    assert len(names) == 1  # only the hover: without a legend there is no legend highlight


@pytest.mark.parametrize("rounded, corner", [(True, 999), (False, 0)])
def test_rounded_ends(rounded, corner):
    spec = gph.donut_chart(DF, rounded=rounded, **KW).to_dict()
    assert _arcs(spec)["mark"]["cornerRadius"] == corner


@pytest.mark.parametrize("kwargs", [{"thickness": 0}, {"thickness": 1.5}, {"max_slices": 0}])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        gph.donut_chart(DF, **KW, **kwargs)
