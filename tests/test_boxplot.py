"""Smoke tests for boxplot_chart."""

import json

import numpy as np
import pandas as pd
import pytest

import grapharium as gph

# 1..9 in A (no outliers) and 1..9 plus a 100 in B (a clear outlier)
DF = pd.DataFrame({
    "group": ["A"] * 9 + ["B"] * 10,
    "year": ["2024"] * 9 + ["2025"] * 10,
    "value": [*range(1, 10), *range(1, 10), 100],
    "note": ["n"] * 19,
})
KW = {"x": "group", "y": "value"}


def _layers(spec: dict) -> list[dict]:
    return spec["layer"]


def _marks(spec: dict) -> list[str]:
    return [layer["mark"]["type"] for layer in _layers(spec)]


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """Data of a layer (Altair moves it to spec["datasets"])."""
    return pd.DataFrame(spec["datasets"][layer["data"]["name"]])


def _box_layer(spec: dict) -> dict:
    """The layer of the boxes: the fill, the first layer with a tooltip."""
    return next(layer for layer in _layers(spec) if "tooltip" in layer["encoding"])


def _points(spec: dict) -> list[dict]:
    return [layer for layer in _layers(spec) if layer["mark"]["type"] == "point"]


@pytest.mark.parametrize("kwargs", [
    {},
    {"series": "year"},
    {"selection_name": "sel"},
    {"series": "year", "selection_name": "sel"},
    {"zoom": True, "pan": True},
    {"show_points": True},
    {"show_points": True, "points_position": "beside", "jitter": 1.0},
    {"show_points": True, "jitter": 0.0, "point_size": 40, "point_opacity": 1.0},
    {"show_outliers": False},
    {"whisker_range": "min-max"},
    {"whisker_range": "tukey", "iqr_factor": 3},
    {"show_labels": True, "show_mean": True},
    {"box_width": 1.0, "box_opacity": 0.0},
    {"series": "year", "show_legend": False},
    {"series": "year", "legend_highlight": False},
    {"series": "year", "legend_zoom": True},
    {"series": "year", "legend_zoom": True, "show_points": True, "show_labels": True,
     "show_mean": True, "zoom": True, "selection_name": "sel"},
    {"series": "year", "legend_zoom": True, "show_legend": False},
    {"series": "year", "legend_zoom": True, "color_scheme": "sequential"},
    {"legend_zoom": True},  # without series: no effect
    {"color_scheme": "sequential"},
    {"color_scheme": "sequential", "palette": "blues", "reverse_palette": True},
    {"color_scheme": "diverging", "color_midpoint": 5, "color_title": "Center"},
    {"color_scheme": "categorical", "series": "year", "palette": ["#111111", "#222222"]},
    {"tooltip_fields": ["note"]},
    {"series": "year", "tooltip_fields": ["note"]},
    {"show_value_axis": False, "show_grid": False},
    {"width": 500, "height": 300, "title": "T", "x_title": "Group", "y_title": "Value",
     "value_format": ",.1f", "axis_format": ".2s"},
])
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_builds_valid_spec(kwargs, orientation):
    spec = gph.boxplot_chart(DF, orientation=orientation, **KW, **kwargs).to_dict()
    assert spec["layer"]


@pytest.mark.parametrize("kwargs", [
    {"whisker_range": "none"},
    {"points_position": "under"},
    {"color_scheme": "rainbow"},
    {"iqr_factor": -1},
    {"box_width": 2},
    {"jitter": -0.5},
    {"box_opacity": 1.5},
    {"point_opacity": 2},
    {"palette": ["#111111"]},  # a palette needs at least 2 colors
])
def test_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        gph.boxplot_chart(DF, **KW, **kwargs)


def test_five_number_summary():
    spec = gph.boxplot_chart(DF, **KW).to_dict()
    rows = _data(spec, _box_layer(spec)).set_index("group")
    # A = 1..9: quartiles interpolated as in numpy ("linear" method)
    assert rows.loc["A", "_gph_min"] == 1
    assert rows.loc["A", "_gph_q1"] == 3
    assert rows.loc["A", "_gph_median"] == 5
    assert rows.loc["A", "_gph_q3"] == 7
    assert rows.loc["A", "_gph_max"] == 9
    assert rows.loc["A", "_gph_count"] == 9
    assert rows.loc["A", "_gph_mean"] == 5
    # The whiskers of A reach the minimum and the maximum: nothing is outside the fences
    assert (rows.loc["A", "_gph_lo"], rows.loc["A", "_gph_hi"]) == (1, 9)


def test_tukey_whiskers_stop_before_the_outlier():
    spec = gph.boxplot_chart(DF, **KW).to_dict()
    rows = _data(spec, _box_layer(spec)).set_index("group")
    assert rows.loc["B", "_gph_max"] == 100  # the maximum is still in the summary
    assert rows.loc["B", "_gph_hi"] == 9  # but the whisker stays at the last normal one
    outliers = _data(spec, _points(spec)[-1])
    assert outliers["value"].tolist() == [100]


def test_min_max_whiskers_have_no_outliers():
    spec = gph.boxplot_chart(DF, whisker_range="min-max", **KW).to_dict()
    rows = _data(spec, _box_layer(spec)).set_index("group")
    assert rows.loc["B", "_gph_hi"] == 100
    assert not _points(spec)  # no outlier layer


def test_iqr_factor_widens_the_whiskers():
    spec = gph.boxplot_chart(DF, iqr_factor=30, **KW).to_dict()
    rows = _data(spec, _box_layer(spec)).set_index("group")
    assert rows.loc["B", "_gph_hi"] == 100  # with fences this wide, the 100 no longer falls outside
    assert _data(spec, _points(spec)[0]).empty


def test_points_do_not_repeat_the_outliers():
    spec = gph.boxplot_chart(DF, show_points=True, **KW).to_dict()
    cloud, outliers = (_data(spec, layer) for layer in _points(spec))
    assert 100 not in cloud["value"].tolist()
    assert outliers["value"].tolist() == [100]
    assert len(cloud) == len(DF) - 1

    spec = gph.boxplot_chart(DF, show_points=True, show_outliers=False, **KW).to_dict()
    cloud = _data(spec, _points(spec)[0])
    assert len(cloud) == len(DF)  # no outlier layer, the cloud carries them


def test_boxes_share_the_band_with_their_series():
    spec = gph.boxplot_chart(DF, series="year", **KW).to_dict()
    rows = _data(spec, _box_layer(spec))
    # Two series: the first takes the left half of the band and the second one the right half
    assert rows.set_index("_gph_series")["_gph_offset"].to_dict() == {"2024": -0.5,
                                                                   "2025": 0.5}


def test_points_beside_shift_the_box():
    spec = gph.boxplot_chart(
        DF, show_points=True, points_position="beside", jitter=0, **KW,
    ).to_dict()
    assert _data(spec, _box_layer(spec))["_gph_offset"].tolist() == [-0.5, -0.5]
    assert _data(spec, _points(spec)[0])["_gph_offset"].unique().tolist() == [0.5]


def test_jitter_spreads_the_points_inside_their_slot():
    spec = gph.boxplot_chart(DF, show_points=True, jitter=1, **KW).to_dict()
    offsets = _data(spec, _points(spec)[0])["_gph_offset"]
    assert offsets.between(-1, 1).all()
    assert offsets.std() > 0

    same = gph.boxplot_chart(DF, show_points=True, jitter=1, **KW).to_dict()
    assert _data(same, _points(same)[0])["_gph_offset"].tolist() == offsets.tolist()


def test_series_column_reaches_the_click_selection():
    spec = gph.boxplot_chart(DF, series="year", selection_name="sel", **KW).to_dict()
    click = next(p for p in spec["params"] if p["name"] == "sel")
    assert click["select"]["fields"] == ["group", "year"]
    assert "year" in _data(spec, _box_layer(spec)).columns  # the one the event returns


def test_each_param_belongs_to_one_layer():
    """Vega-Lite raises an error if a parameter is added to several layers."""
    spec = gph.boxplot_chart(DF, series="year", selection_name="sel", zoom=True,
                             **KW).to_dict()
    assert len(spec["params"]) == 4  # hover, click, legend and scales
    for param in spec["params"]:
        assert len(param["views"]) == 1


def test_labels_show_the_iqr_stats():
    spec = gph.boxplot_chart(DF, show_labels=True, value_format=",.0f", **KW).to_dict()
    text = next(layer for layer in _layers(spec) if layer["mark"]["type"] == "text")
    rows = _data(spec, text)
    assert rows[rows["group"] == "A"]["_gph_text"].tolist() == ["7", "5", "3"]


def test_tooltip_is_the_summary():
    spec = gph.boxplot_chart(DF, series="year", tooltip_fields=["note"], **KW).to_dict()
    tooltip = _box_layer(spec)["encoding"]["tooltip"]
    assert [t.get("title") for t in tooltip] == [
        "group", "year", "Count", "Max", "Q3", "Median", "Q1", "Min", None,
    ]
    assert tooltip[-1]["field"] == "note"  # the extra column, at the end
    assert _data(spec, _box_layer(spec))["note"].tolist() == ["n", "n"]


def test_legend_zoom_filters_every_layer():
    # All the layers (whiskers, box, edges, median, mean, points, labels) are filtered by the
    # legend: the value axis adjusts to the chosen series
    spec = gph.boxplot_chart(DF, series="year", legend_zoom=True, show_points=True,
                             show_labels=True, show_mean=True, **KW).to_dict()
    flt = {"filter": {"param": "gph_boxplot_legend"}}
    assert all(flt in layer.get("transform", []) for layer in _layers(spec))
    colors = [layer["encoding"]["color"] for layer in _layers(spec)
              if "field" in layer["encoding"].get("color", {})]
    assert colors and all(c["scale"]["domain"] == ["2024", "2025"] for c in colors)
    # It hides instead of dimming: the opacity doesn't depend on the legend
    assert "gph_boxplot_legend" not in json.dumps(
        [layer["encoding"].get("opacity") for layer in _layers(spec)])


@pytest.mark.parametrize("kwargs", [
    {"series": "year", "show_legend": False},
    {"series": "year", "color_scheme": "sequential"},
    {},
])
def test_legend_zoom_needs_a_categorical_legend(kwargs):
    spec = gph.boxplot_chart(DF, legend_zoom=True, **kwargs, **KW).to_dict()
    assert all("transform" not in layer for layer in _layers(spec))


def test_legend_only_on_the_box_layer():
    spec = gph.boxplot_chart(DF, series="year", **KW).to_dict()
    legends = [layer["encoding"]["color"].get("legend") for layer in _layers(spec)
               if "color" in layer["encoding"]]
    shown = [legend for legend in legends if legend not in (None, "null")]
    assert len(shown) == 1
    assert shown[0]["orient"] == "right"  # outside the data area, at the top
    # The other layers don't ask for a legend (without the key); otherwise Vega-Lite would drop it
    assert all("legend" not in layer["encoding"]["color"] for layer in _layers(spec)
               if "color" in layer["encoding"]
               and layer["encoding"]["color"].get("legend") is None)


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_box_is_not_a_bar(orientation):
    """
    Regression: since Vega-Lite 6.5 (Streamlit's) a bar with a continuous offset ignores its `size`
    and stretches from the center of the band, so the box came out shifted or 0 px wide. The box is
    drawn with rules and ticks.
    """
    spec = gph.boxplot_chart(DF, series="year", orientation=orientation, **KW).to_dict()
    assert "bar" not in _marks(spec)
    box = _box_layer(spec)
    assert box["mark"]["type"] == "rule"
    band = "x" if orientation == "vertical" else "y"
    # Two series: each box takes up 60% of its half of the band
    assert box["mark"]["strokeWidth"] == {"expr": f"bandwidth('{band}') * 0.300000"}


def test_box_sides_sit_half_a_box_from_the_center():
    spec = gph.boxplot_chart(DF, **KW).to_dict()  # one series: center 0, box 0.6 of the band
    sides = next(layer for layer in _layers(spec)
                 if layer["mark"]["type"] == "rule" and layer["mark"]["strokeWidth"] == 1.5
                 and "y2" in layer["encoding"] and layer is not _layers(spec)[0])
    offsets = sorted(_data(spec, sides)["_gph_offset"].unique().tolist())
    assert offsets == [-0.6, 0.6]


def test_show_legend_false_hides_it():
    spec = gph.boxplot_chart(DF, series="year", show_legend=False, **KW).to_dict()
    for layer in _layers(spec):
        if "color" in layer["encoding"]:
            assert layer["encoding"]["color"]["legend"] is None


def test_sequential_colors_by_median():
    spec = gph.boxplot_chart(DF, color_scheme="sequential", **KW).to_dict()
    color = _box_layer(spec)["encoding"]["color"]
    assert (color["field"], color["type"]) == ("_gph_median", "quantitative")
    assert color["title"] == "Median"


def test_value_axis_does_not_force_zero():
    df = pd.DataFrame({"g": ["A"] * 5, "v": [100, 102, 104, 106, 108]})
    spec = gph.boxplot_chart(df, x="g", y="v").to_dict()
    assert _box_layer(spec)["encoding"]["y"]["scale"] == {"zero": False}


def test_dates_become_labels():
    df = pd.DataFrame({
        "month": pd.to_datetime(["2026-01-05", "2026-01-20", "2026-02-02", "2026-02-11"]),
        "value": [1.0, 3.0, 2.0, 8.0],
    })
    spec = gph.boxplot_chart(df, x="month", y="value", date_format="%b %Y").to_dict()
    assert _data(spec, _box_layer(spec))["month"].tolist() == ["Jan 2026", "Feb 2026"]


@pytest.mark.parametrize("df", [
    pd.DataFrame({"group": [], "value": []}),  # empty
    pd.DataFrame({"group": ["A"], "value": [1.0]}),  # a single observation
    pd.DataFrame({"group": ["A", "A", "A"], "value": [2.0, 2.0, 2.0]}),  # all equal
    pd.DataFrame({"group": ["A", "A", "B"], "value": [np.nan, 1.0, np.nan]}),  # NaN
    pd.DataFrame({"group": ["A", "A"], "value": ["x", "y"]}),  # nothing numeric
])
def test_robust_data(df):
    spec = gph.boxplot_chart(df, show_points=True, show_labels=True, show_mean=True,
                             **{k: v for k, v in KW.items() if k == "x"},
                             y="value").to_dict()
    assert spec["layer"]


def test_nan_rows_are_dropped():
    df = pd.DataFrame({"group": ["A", "A", "A"], "value": [1.0, np.nan, 3.0]})
    spec = gph.boxplot_chart(df, **KW).to_dict()
    rows = _data(spec, _box_layer(spec))
    assert rows["_gph_count"].tolist() == [2]


def test_compiles_in_vega_lite():
    vlc = pytest.importorskip("vl_convert")
    for kwargs in ({}, {"series": "year", "show_points": True, "show_labels": True,
                        "show_mean": True, "selection_name": "sel", "zoom": True},
                   {"orientation": "horizontal", "color_scheme": "sequential",
                    "show_points": True, "points_position": "beside",
                    "show_labels": True}):
        vlc.vegalite_to_vega(gph.boxplot_chart(DF, **KW, **kwargs).to_dict())
