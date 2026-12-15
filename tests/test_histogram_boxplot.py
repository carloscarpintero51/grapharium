"""Smoke tests for histogram_boxplot_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium import RefLine

RNG = np.random.default_rng(0)
DF = pd.DataFrame({
    # A normal distribution and two far values (outliers with Tukey)
    "value": np.concatenate([RNG.normal(12, 2, 98), [27.0, 30.0]]),
    "name": [f"row {i}" for i in range(100)],
})
KW = {"x": "value"}


def _groups(spec: dict) -> tuple[list[dict], list[dict]]:
    """Layers of the histogram and of the box (the two groups of the top layer)."""
    hist, box = spec["layer"]
    return hist["layer"], box["layer"]


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """
    Data of a layer. If all the layers of a group use the same data, Altair moves it up to the
    group (or to the top level): it is looked up in the layer, in its group and at the top.
    """
    groups = [g for g in spec.get("layer", []) if layer in g.get("layer", [])]
    for owner in (layer, *groups, spec):
        if "data" in owner:
            return pd.DataFrame(spec["datasets"][owner["data"]["name"]])
    raise KeyError("layer without data")


def _box_layer(spec: dict) -> dict:
    return next(layer for layer in _groups(spec)[1] if layer["mark"]["type"] == "rect")


@pytest.mark.parametrize("kwargs", [
    {},
    {"bins": 5},
    {"bin_width": 2.5},
    {"bin_spacing": 0},
    {"corner_radius": 0},
    {"stat": "percent"},
    {"show_labels": True},
    {"show_labels": True, "max_labels": 3, "stat": "percent"},
    {"whisker_range": "min-max"},
    {"iqr_factor": 3},
    {"show_outliers": False},
    {"show_points": True},
    {"show_points": True, "show_outliers": False, "jitter": 0, "point_size": 30,
     "point_opacity": 1},
    {"show_mean": True},
    {"show_box_labels": True},
    {"box_height": 40},
    {"color": "#00A972"},
    {"tooltip_fields": ["name"]},
    {"tooltip_fields": ["name", "value"], "show_points": True},
    {"selection_name": "sel"},
    {"zoom": True, "pan": True},
    {"ref_lines": [RefLine("mean", axis="x", label="Mean", show_value=True),
                   {"value": 14, "axis": "x", "label": "Goal"},
                   RefLine(5, label="Five"), RefLine("max", label="Tallest")]},
    {"show_value_axis": False, "show_grid": False},
    {"width": 500, "height": 300, "title": "T", "x_title": "Value", "y_title": "Rows",
     "value_format": ",.1f", "x_value_format": ",.2f", "axis_format": ".2s",
     "x_axis_format": ",.0f"},
])
def test_builds_valid_spec(kwargs):
    spec = gph.histogram_boxplot_chart(DF, **KW, **kwargs).to_dict()
    hist, box = _groups(spec)
    assert hist and box


@pytest.mark.parametrize("kwargs", [
    {"stat": "density"},
    {"whisker_range": "iqr"},
    {"bins": 0},
    {"bins": 2.5},
    {"bin_width": 0},
    {"bins": 10, "bin_width": 1},
    {"bin_spacing": -1},
    {"corner_radius": -1},
    {"iqr_factor": -1},
    {"jitter": 1.5},
    {"point_opacity": -0.1},
    {"box_height": 0},
    {"max_labels": -1},
])
def test_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        gph.histogram_boxplot_chart(DF, **KW, **kwargs)


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    pd.DataFrame({"value": [3.0] * 5, "name": list("abcde")}),  # repeated
    pd.DataFrame({"value": [1.0, np.nan, "x", np.inf, 4.0],
                  "name": list("abcde")}),  # NaN, text, infinity
])
def test_robust_data(df):
    for kwargs in ({}, {"show_points": True, "show_mean": True, "show_box_labels": True,
                        "show_labels": True, "tooltip_fields": ["name"]}):
        spec = gph.histogram_boxplot_chart(
            df, ref_lines=[RefLine("mean", axis="x")], **KW, **kwargs,
        ).to_dict()
        assert _groups(spec)


def test_does_not_modify_input():
    before = DF.copy()
    gph.histogram_boxplot_chart(DF, show_points=True, show_labels=True, **KW)
    pd.testing.assert_frame_equal(DF, before)


def test_bars_match_histogram_chart():
    # Same calculation functions: the bars come out identical to those of histogram_chart
    spec = gph.histogram_boxplot_chart(DF, bin_width=2, **KW).to_dict()
    ref = gph.histogram_chart(DF, bin_width=2, **KW).to_dict()
    bars = _data(spec, _groups(spec)[0][0])
    ref_bars = _data(ref, ref["layer"][0])
    pd.testing.assert_frame_equal(bars, ref_bars)


def test_box_stats_match_numpy():
    spec = gph.histogram_boxplot_chart(DF, **KW).to_dict()
    stats = _data(spec, _box_layer(spec)).iloc[0]
    q1, median, q3 = np.percentile(DF["value"], [25, 50, 75])
    assert stats["_gph_q1"] == pytest.approx(q1)
    assert stats["_gph_median"] == pytest.approx(median)
    assert stats["_gph_q3"] == pytest.approx(q3)
    assert stats["_gph_iqr"] == pytest.approx(q3 - q1)
    assert stats["_gph_count"] == len(DF)


def test_tukey_whiskers_leave_outliers_out():
    spec = gph.histogram_boxplot_chart(DF, **KW).to_dict()
    stats = _data(spec, _box_layer(spec)).iloc[0]
    assert stats["_gph_hi"] < 27  # the whisker doesn't reach the outliers
    points = [layer for layer in _groups(spec)[1] if layer["mark"]["type"] == "point"]
    assert sorted(_data(spec, points[-1])["value"]) == [27.0, 30.0]

    minmax = gph.histogram_boxplot_chart(DF, whisker_range="min-max", **KW).to_dict()
    stats = _data(minmax, _box_layer(minmax)).iloc[0]
    assert stats["_gph_hi"] == 30.0
    assert not [layer for layer in _groups(minmax)[1] if layer["mark"]["type"] == "point"]


def test_points_do_not_repeat_outliers_and_carry_tooltip_fields():
    spec = gph.histogram_boxplot_chart(DF, show_points=True, tooltip_fields=["name"],
                                       **KW).to_dict()
    cloud, outliers = [layer for layer in _groups(spec)[1]
                       if layer["mark"]["type"] == "point"]
    assert len(_data(spec, cloud)) + len(_data(spec, outliers)) == len(DF)
    assert "name" in [t["field"] for t in cloud["encoding"]["tooltip"]]


def test_zones_have_independent_y_scales():
    spec = gph.histogram_boxplot_chart(DF, box_height=60, **KW).to_dict()
    assert spec["resolve"] == {"scale": {"y": "independent"}}
    bars = _groups(spec)[0][0]
    # The bars start below the box: from the bottom (height) to 60 px + the gap
    assert bars["encoding"]["y"]["scale"]["range"] == [{"expr": "height"}, 72]
    assert _box_layer(spec)["encoding"]["y"]["scale"]["range"] == [60, 0]


def test_vertical_ref_text_starts_below_the_box():
    spec = gph.histogram_boxplot_chart(
        DF, box_height=60, ref_lines=[RefLine("median", axis="x", label="Median")], **KW,
    ).to_dict()
    text = next(layer for layer in _groups(spec)[0] if layer["mark"]["type"] == "text")
    assert text["mark"]["y"] == 72


def test_click_returns_bin_limits():
    spec = gph.histogram_boxplot_chart(DF, selection_name="sel", **KW).to_dict()
    param = next(p for p in spec["params"] if p["name"] == "sel")  # Altair moves them up
    assert param["select"]["fields"] == ["bin_start", "bin_end"]


def test_box_labels_point_outwards():
    spec = gph.histogram_boxplot_chart(DF, show_box_labels=True, **KW).to_dict()
    texts = [layer["mark"] for layer in _groups(spec)[1] if layer["mark"]["type"] == "text"]
    assert [t["align"] for t in texts] == ["center", "right", "left"]  # median, Q1, Q3


def test_compiles_in_vega_lite():
    vlc = pytest.importorskip("vl_convert")
    spec = gph.histogram_boxplot_chart(
        DF, show_points=True, show_mean=True, show_box_labels=True, show_labels=True,
        selection_name="sel", zoom=True, pan=True,
        ref_lines=[RefLine("mean", axis="x", label="Mean"), RefLine(5, label="Five")],
        **KW,
    ).to_dict()
    vlc.vegalite_to_vega(spec)
