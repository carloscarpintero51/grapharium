"""Smoke tests for heatmap_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core.bins import bin_layout as _bin_layout

DF = pd.DataFrame({
    "day": ["Mon", "Tue", "Wed", "Mon", "Tue", "Wed"],
    "slot": ["AM", "AM", "AM", "PM", "PM", "PM"],
    "value": [3.0, 5.0, 8.0, 1.0, 2.0, 9.0],
    "change": [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
    "num": [1.5, 2.5, 3.0, 4.2, 5.9, 7.1],
    "num2": [10.0, 20.0, 35.0, 40.0, 55.0, 60.0],
    "note": list("abcdef"),
})
KW = {"x": "day", "y": "slot"}


def _spec(**kwargs) -> dict:
    return gph.heatmap_chart(DF, **{**KW, **kwargs}).to_dict()


def _cells(spec: dict) -> dict:
    """The cell layer (the one that carries the tooltip and the selections)."""
    return spec["layer"][0]


def _params(spec: dict) -> dict:
    """Parameters (selections) by name: Altair moves them up to the top level of the spec."""
    params = spec.get("params", []) + _cells(spec).get("params", [])
    return {p["name"]: p for p in params}


def _text(spec: dict) -> dict:
    return next(l for l in spec["layer"] if l["mark"]["type"] == "text")


def _data(spec: dict) -> pd.DataFrame:
    """Data of the chart (Altair moves it to spec["datasets"])."""
    layer = _cells(spec)
    return pd.DataFrame(spec["datasets"][layer.get("data", spec.get("data"))["name"]])


def _compile(spec: dict) -> None:
    """to_dict() only validates the schema; compiling catches Vega-Lite errors."""
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(spec)


@pytest.mark.parametrize("kwargs", [
    {},
    {"value": "change"},
    {"value": "change", "color_scheme": "sequential"},
    {"value": "change", "color_scheme": "diverging", "color_midpoint": 1},
    {"color_domain": (0, 10)},
    {"color_domain": (None, 10)},
    {"value": None},
    {"aggregate": "sum"},
    {"aggregate": "count"},
    {"x": "num", "y": "num2", "x_bins": 4, "y_bins": 3},
    {"x": "num", "x_bins": 5, "value": None, "cell_padding": 0},
    {"shape": "circle", "show_labels": True},
    {"corner_radius": 6, "cell_padding": 0.2},
    {"square_cells": True, "corner_radius": 4, "show_labels": True},
    {"square_cells": True, "shape": "circle"},
    {"x_order": ["Wed", "Tue", "Mon"], "y_order": ["PM", "AM"]},
    {"show_labels": True, "label_format": ".0f"},
    {"show_labels": True, "label": "note"},
    {"x_axis_position": "top", "x_label_angle": -45},
    {"show_x_axis": False, "show_y_axis": False, "x_title": "Day", "y_title": "Slot"},
    {"show_legend": False},
    {"color_title": "", "legend_format": ".1f"},
    {"tooltip_fields": ["note", "value", "day"]},
    {"selection_name": "sel"},
    {"selection_name": "sel", "show_labels": True, "shape": "circle"},
    {"palette": "blues", "show_labels": True},
    {"palette": "redblue", "value": "change", "reverse_palette": True, "show_labels": True},
    {"palette": ["#f7fbff", "#08306b"], "shape": "circle", "show_labels": True},
    {"palette": ["#2166ac", "#f7f7f7", "#b2182b"], "value": "change"},
    {"reverse_palette": True, "value": "change"},
    {"width": 300, "height": 200, "title": "T", "value_format": ",.0f"},
])
def test_builds_and_compiles(kwargs):
    spec = _spec(**kwargs)
    assert spec["layer"]
    _compile(spec)


def test_does_not_modify_df():
    before = DF.copy()
    gph.heatmap_chart(DF, **KW, x_order=["Mon"], show_labels=True)
    pd.testing.assert_frame_equal(DF, before)


def test_cells_keep_the_order_of_the_data_and_axes_are_bands():
    enc = _cells(_spec())["encoding"]
    assert enc["x"]["scale"]["domain"] == ["Mon", "Tue", "Wed"]
    assert enc["y"]["scale"]["domain"] == ["AM", "PM"]
    assert enc["x"]["scale"]["type"] == "band"
    assert enc["x"]["axis"]["grid"] is False


def test_category_labels_are_not_flushed():
    # Streamlit's theme turns labelFlush on, and it moved the first label off center
    enc = _cells(_spec(x_axis_position="top"))["encoding"]
    assert enc["x"]["axis"]["labelFlush"] is False
    assert enc["y"]["axis"]["labelFlush"] is False
    # Axis with bins (continuous): the theme's labelFlush is kept
    df = pd.DataFrame({"x": [0.0, 50.0, 100.0], "y": ["a", "a", "a"]})
    enc = _cells(gph.heatmap_chart(df, value=None, x_bins=20).to_dict())["encoding"]
    assert "labelFlush" not in enc["x"]["axis"]


def test_numbers_and_dates_sorted_categoricals_in_their_order():
    df = pd.DataFrame({
        "n": [3, 1, 2],
        "d": pd.to_datetime(["2024-03-01", "2024-01-01", "2024-02-01"]),
        "c": pd.Categorical(["b", "a", "b"], categories=["b", "a", "z"]),
        "value": [1.0, 2.0, 3.0],
    })
    enc = _cells(gph.heatmap_chart(df, x="n", y="d", date_format="%b").to_dict())["encoding"]
    assert enc["x"]["scale"]["domain"] == [1, 2, 3]
    assert enc["y"]["scale"]["domain"] == ["Jan", "Feb", "Mar"]
    enc = _cells(gph.heatmap_chart(df, x="c", y="n").to_dict())["encoding"]
    assert enc["x"]["scale"]["domain"] == ["b", "a", "z"]  # also the category without data


def test_order_filters_rows_and_keeps_empty_columns():
    spec = _spec(x_order=["Tue", "Sun"])
    assert _cells(spec)["encoding"]["x"]["scale"]["domain"] == ["Tue", "Sun"]
    assert set(_data(spec)["day"]) == {"Tue"}


def test_repeated_rows_are_aggregated():
    df = pd.DataFrame({"x": ["a", "a", "a", "b"], "y": ["p"] * 4,
                       "value": [1.0, 5.0, np.nan, 2.0]})
    for aggregate, expected in (("mean", 3.0), ("max", 5.0), ("sum", 6.0), ("count", 2)):
        data = _data(gph.heatmap_chart(df, aggregate=aggregate).to_dict())
        assert data.loc[data["x"] == "a", "_gph_value"].item() == expected
    counts = _data(gph.heatmap_chart(df, value=None).to_dict())
    assert counts.loc[counts["x"] == "a", "_gph_value"].item() == 3  # rows, with or without a value


def test_bins_cover_the_range_and_the_max_falls_in_the_last_one():
    assert _bin_layout(1.4, 9.2, 40) == pytest.approx((0.2, 1.4, 39))
    step, start, count = _bin_layout(0, 100, 20)
    assert (step, start, count) == (5, 0, 20)
    df = pd.DataFrame({"x": [0.0, 50.0, 100.0], "y": ["a", "a", "a"]})
    spec = gph.heatmap_chart(df, value=None, x_bins=20).to_dict()
    data = _data(spec)
    assert sorted(data["x"]) == [0.0, 50.0, 95.0]  # the 100 falls in the last interval
    enc = _cells(spec)["encoding"]
    assert enc["x"]["scale"]["domain"] == [0.0, 100.0]
    assert enc["x2"]["field"] == "_gph_x1"
    assert "0 – 5" in data["_gph_x_label"].tolist()


def test_bins_of_a_single_value():
    df = pd.DataFrame({"x": [7.0, 7.0], "y": ["a", "b"], "value": [1.0, 2.0]})
    spec = gph.heatmap_chart(df, x_bins=10).to_dict()
    assert len(_data(spec)) == 2
    _compile(spec)


@pytest.mark.parametrize(("kwargs", "scheme"), [
    ({}, "sequential"),  # 1..9 doesn't cross 0
    ({"value": "change"}, "diverging"),  # -2..3 does
    ({"value": "change", "color_midpoint": 5}, "sequential"),
    ({"color_domain": (-1, 1)}, "diverging"),
    ({"color_scheme": "diverging"}, "diverging"),
])
def test_auto_color_scheme(kwargs, scheme):
    scale = _cells(_spec(**kwargs))["encoding"]["color"].get("scale", {})
    assert (scale.get("range") == "diverging") is (scheme == "diverging")


def test_color_domain_and_midpoint():
    color = _cells(_spec(value="change", color_domain=(-5, 5), color_midpoint=0))
    scale = color["encoding"]["color"]["scale"]
    assert scale["domain"] == [-5, 5]
    assert scale["domainMid"] == 0
    assert scale["clamp"] is True


@pytest.mark.parametrize(("kwargs", "expected"), [
    ({}, {}),  # the theme's sequential one: Vega-Lite picks "heatmap" or "ramp"
    ({"value": "change"}, {"range": "diverging", "domainMid": 0}),
    ({"palette": "viridis"}, {"scheme": "viridis"}),
    ({"palette": "redblue", "value": "change", "reverse_palette": True},
     {"scheme": "redblue", "reverse": True, "domainMid": 0}),
    ({"palette": ("#000", "#fff")}, {"range": ["#000", "#fff"]}),
    ({"reverse_palette": True}, {"reverse": True}),
])
def test_palette(kwargs, expected):
    scale = _cells(_spec(**kwargs))["encoding"]["color"].get("scale", {})
    assert scale == expected


def test_legend_on_the_right_and_titles():
    color = _cells(_spec())["encoding"]["color"]
    assert color["legend"]["orient"] == "right"
    # The gradient fits in the data area (Vega's `height` signal) along with the title
    length = color["legend"]["gradientLength"]["expr"]
    assert length.startswith("clamp(height - ")
    assert color["title"] == "value"
    assert _cells(_spec(value=None))["encoding"]["color"]["title"] == "Count"
    assert _cells(_spec(show_legend=False))["encoding"]["color"]["legend"] is None


def test_circles_fill_the_band():
    cells = _cells(_spec(shape="circle"))
    assert cells["mark"]["type"] == "circle"
    assert "bandwidth('x')" in cells["mark"]["size"]["expr"]


def test_square_cells_shrink_and_center_the_band_ranges():
    enc = _cells(_spec(square_cells=True))["encoding"]
    side = "min(width / 2.95, height / 1.95)"  # 3 columns and 2 rows, minus the gap
    margin = {"x": f"width / 2 - ({side}) * 2.95 / 2",
              "y": f"height / 2 - ({side}) * 1.95 / 2"}
    for channel, size in (("x", "width"), ("y", "height")):
        scale = enc[channel]["scale"]
        assert scale["rangeMin"]["expr"] == margin[channel]
        assert scale["rangeMax"]["expr"] == f"{size} - ({margin[channel]})"
        # the axis goes with the matrix: x with the vertical margin and y with the side one
        other = "y" if channel == "x" else "x"
        assert enc[channel]["axis"]["offset"]["expr"] == f"-({margin[other]})"
    # by default the bands fill the area and the axes go at the edge
    default = _cells(_spec())["encoding"]["x"]
    assert "rangeMin" not in default["scale"] and "offset" not in default["axis"]


def test_square_cells_need_categories_on_both_axes():
    # without data there are no categories to square (the axis stays as it is)
    spec = gph.heatmap_chart(DF.iloc[:0], **KW, square_cells=True).to_dict()
    assert "rangeMin" not in _cells(spec)["encoding"]["x"]["scale"]
    _compile(spec)


def test_hover_outline_layer():
    spec = _spec()
    outline = spec["layer"][1]
    assert outline["transform"][0]["filter"]["param"] in _params(spec)
    assert outline["mark"]["fillOpacity"] == 0


def test_labels_pick_text_color_from_the_cell_color():
    spec = _spec(show_labels=True, label="note")
    text = _text(spec)
    assert text["encoding"]["text"]["field"] == "note"
    test = text["encoding"]["color"]["condition"][0]["test"]
    assert "scale('color'" in test and "luminance(" in test
    # The color scale is named "color" in the compiled spec (the test above uses it)
    vlc = pytest.importorskip("vl_convert")
    assert "color" in [s["name"] for s in vlc.vegalite_to_vega(spec)["scales"]]


def test_click_selection_returns_x_and_y():
    spec = _spec(selection_name="sel", show_labels=True)
    assert _params(spec)["sel"]["select"]["fields"] == ["day", "slot"]
    assert _text(spec)["encoding"]["opacity"]["condition"][0]["param"] == "sel"


def test_tooltip_shows_bin_ranges_and_the_value():
    spec = _spec(x="num", y="num2", x_bins=4, y_bins=3, x_title="Num",
                 tooltip_fields=["note"])
    fields = [t["field"] for t in _cells(spec)["encoding"]["tooltip"]]
    assert fields == ["_gph_x_label", "_gph_y_label", "_gph_value", "note"]


@pytest.mark.parametrize("df", [
    DF.iloc[:0],
    DF.iloc[:1],
    DF.assign(value=np.nan),
    DF.assign(value=["1", "x", None, "4", "5", "6"]),
    DF.astype({"value": "Float64"}).assign(day=pd.array(["a", None, "c", "a", "b", "c"],
                                                         dtype="string")),
])
@pytest.mark.parametrize("kwargs", [{}, {"show_labels": True}, {"value": None}])
def test_robust_data(df, kwargs):
    _compile(gph.heatmap_chart(df, **KW, **kwargs).to_dict())


def test_robust_bins():
    df = DF.assign(num=[np.nan, "x", 1.0, 2.0, 3.0, 4.0])
    _compile(gph.heatmap_chart(df, x="num", y="slot", x_bins=3).to_dict())
    _compile(gph.heatmap_chart(DF.iloc[:0], x="num", y="slot", x_bins=3).to_dict())


def test_columns_with_dots_and_brackets():
    df = DF.rename(columns={"day": "day.name", "slot": "slot[0]", "value": "v.al"})
    spec = gph.heatmap_chart(df, x="day.name", y="slot[0]", value="v.al",
                             show_labels=True, selection_name="sel").to_dict()
    _compile(spec)


@pytest.mark.parametrize("kwargs", [
    {"y": "day"},
    {"value": "day"},
    {"aggregate": "mode"},
    {"color_scheme": "categorical"},
    {"shape": "hexagon"},
    {"x_axis_position": "left"},
    {"x": "num", "x_bins": 0},
    {"x": "num", "x_bins": 3, "x_order": [1, 2]},
    {"x": "num", "x_bins": 3, "shape": "circle"},
    {"x": "num", "x_bins": 3, "square_cells": True},
    {"color_domain": (0, 1, 2)},
    {"cell_padding": 1},
    {"palette": "not-a-scheme"},
    {"palette": ["#fff"]},
    {"palette": ["#fff", 3]},
])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        gph.heatmap_chart(DF, **{**KW, **kwargs})
