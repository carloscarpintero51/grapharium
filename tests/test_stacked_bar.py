"""Smoke tests for stacked_bar_chart."""

import json

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.distribution.stacked_bar import _prepare_segments

DF = pd.DataFrame({
    "month": pd.to_datetime(["2026-01-01"] * 3 + ["2026-02-01"] * 3),
    "kind": ["Needed", "Optional", "N/A"] * 2,
    "amount": [1400.0, 500.0, 20.0, 1300.0, -100.0, np.nan],
    "note": ["a", "b", "c", "d", "e", "f"],
})


@pytest.mark.parametrize("kwargs", [
    {},
    {"series": "kind"},
    {"series": "kind", "selection_name": "sel", "crosshair": True},
    {"series": "kind", "show_labels": True, "max_labels": 1, "legend_highlight": False},
    {"series": "kind", "show_segment_labels": True, "show_labels": True},
    {"show_segment_labels": True},  # without series: ignored
    {"series": "kind", "show_segment_labels": True, "min_label_share": 0.5},
    {"series": "kind", "tooltip_fields": ["note"], "show_total": False},
    {"series": "kind", "legend_zoom": True},
    {"series": "kind", "legend_zoom": True, "show_labels": True, "show_segment_labels": True,
     "crosshair": True, "selection_name": "sel"},
    {"series": "kind", "legend_zoom": True, "show_labels": True},
    {"series": "kind", "legend_zoom": True, "show_legend": False},
    {"legend_zoom": True, "show_labels": True},  # without series: no effect
    {"series": "kind", "width": 500, "title": "T", "x_title": "Month", "y_title": "USD",
     "value_format": "$,.0f", "axis_format": "$.2s", "date_format": "%Y-%m"},
])
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_builds_valid_spec(kwargs, orientation):
    spec = gph.stacked_bar_chart(
        DF, x="month", y="amount", orientation=orientation, **kwargs,
    ).to_dict()
    assert spec["layer"]


def test_params_are_not_duplicated():
    spec = gph.stacked_bar_chart(
        DF, x="month", y="amount", series="kind", selection_name="sel", crosshair=True,
    ).to_dict()
    # Altair moves the parameters up to the top level, each one bound to a single view
    params = spec["params"]
    names = [p["name"] for p in params]
    assert len(names) == len(set(names)) == 3  # hover, click, legend
    assert all(len(p["views"]) == 1 for p in params)
    assert "sel" in names


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    DF.assign(amount=np.nan),  # all NaN
    pd.concat([DF, DF]),  # repeated rows
])
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_edge_cases(df, orientation):
    gph.stacked_bar_chart(df, x="month", y="amount", series="kind", show_labels=True,
                          show_segment_labels=True, crosshair=True,
                          orientation=orientation).to_dict()


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    DF.assign(amount=np.nan),  # all NaN
    pd.concat([DF, DF]),  # repeated rows
])
def test_legend_zoom_edge_cases(df):
    gph.stacked_bar_chart(df, x="month", y="amount", series="kind", show_labels=True,
                          show_segment_labels=True, crosshair=True,
                          legend_zoom=True).to_dict()


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_legend_zoom_restacks_visible_series(orientation):
    spec = gph.stacked_bar_chart(DF, x="month", y="amount", series="kind",
                                 show_labels=True, show_segment_labels=True, crosshair=True,
                                 legend_zoom=True, orientation=orientation).to_dict()
    assert "gph_stacked_bar_legend" in {p["name"] for p in spec["params"]}
    val = "y" if orientation == "vertical" else "x"
    flt = {"filter": {"param": "gph_stacked_bar_legend"}}
    filtered = [l for l in spec["layer"] if flt in l.get("transform", [])]
    # Bars (+ and -) and segment labels: Vega-Lite stacks them after filtering
    assert sorted(l["mark"]["type"] for l in filtered) == ["bar", "bar", "text"]
    for layer in filtered:
        assert layer["encoding"][val]["field"] == "amount"
        assert layer["encoding"][val]["stack"] == "zero"
        assert layer["encoding"]["order"]["field"] == "_gph_order"
    bars = spec["layer"][0]
    assert bars["encoding"]["color"]["scale"]["domain"] == ["Needed", "Optional", "N/A"]
    assert "gph_stacked_bar_legend" not in json.dumps(bars["encoding"]["opacity"])
    # Totals and crosshair: only without chosen series
    no_legend = {"filter": "length(data('gph_stacked_bar_legend_store')) == 0"}
    full = [l for l in spec["layer"] if no_legend in l.get("transform", [])]
    assert sorted(l["mark"]["type"] for l in full) == ["rule", "text"]
    # The hover strip covers the height (or width) in px: it doesn't set the axis domain
    hover = spec["layer"][-1]["encoding"]
    assert hover[val] == {"value": 0} and "field" not in hover[f"{val}2"]


def test_legend_zoom_label_mask_per_series():
    from grapharium.distribution.stacked_bar import _zoom_label_mask

    data = pd.DataFrame({"x": list("abcab"), "_gph_series": list("AAABB"),
                         "v": [100.0, 4.0, 0.0, -10.0, 1.0]})
    # A: range 0..100 -> 5% is 5 (4 is left out, 0 is never labeled); B: range -10..1 -> 0.55
    assert _zoom_label_mask(data, "x", "v", 0.05).tolist() == [True, False, False,
                                                               True, True]


def test_does_not_modify_input():
    before = DF.copy()
    gph.stacked_bar_chart(DF, x="month", y="amount", series="kind")
    pd.testing.assert_frame_equal(DF, before)


def test_stacking_and_order():
    df = pd.DataFrame({
        "category": ["b", "b", "a", "a", "b"],
        "series": ["q", "p", "q", "p", "q"],
        "value": [2, 3, -1, 4, 1],
    })
    data, order, series_order = _prepare_segments(df, "category", "value", "series", "%b")
    assert order == ["b", "a"]  # order of appearance
    assert series_order == ["q", "p"]
    seg = data.set_index(["category", "_gph_series"])
    # b: q (2+1 added up) at the bottom, p on top
    assert seg.loc[("b", "q"), ["_gph_y0", "_gph_y1"]].tolist() == [0, 3]
    assert seg.loc[("b", "p"), ["_gph_y0", "_gph_y1"]].tolist() == [3, 6]
    assert seg.loc[("b", "p"), "_gph_corner"] == "top"
    # a: the negative one is stacked downwards from 0
    assert seg.loc[("a", "q"), ["_gph_y0", "_gph_y1"]].tolist() == [0, -1]
    assert seg.loc[("a", "q"), "_gph_corner"] == "bottom"
    assert seg.loc[("a", "p"), ["_gph_y0", "_gph_y1"]].tolist() == [0, 4]


def test_horizontal_swaps_channels():
    spec = gph.stacked_bar_chart(DF, x="month", y="amount", series="kind",
                   orientation="horizontal").to_dict()
    bars = spec["layer"][0]["encoding"]
    assert bars["y"]["field"] == "month" and bars["y"]["type"] == "nominal"
    assert bars["x"]["type"] == "quantitative"
    hover = spec["layer"][-1]
    assert hover["encoding"]["y"]["field"] == "month"
    assert "height" in hover["mark"] and "width" not in hover["mark"]


def _segment_label_layer(spec):
    layers = [l for l in spec["layer"]
              if l["mark"]["type"] == "text" and l["encoding"]["text"]["field"] == "amount"]
    assert len(layers) == 1
    return layers[0]


def test_segment_labels():
    spec = gph.stacked_bar_chart(DF, x="month", y="amount", series="kind",
                                 show_segment_labels=True, min_label_share=0.04).to_dict()
    layer = _segment_label_layer(spec)
    assert layer["encoding"]["y"]["field"] == "_gph_mid"
    assert "luminance(scale('color'" in json.dumps(layer["encoding"]["color"])
    rows = spec["datasets"][layer["data"]["name"]]
    labeled = {(r["month"], r["_gph_series"]) for r in rows if r["_gph_segment_label"]}
    # Axis range: -100..1920; 4% is ~81 -> 20 (N/A in January) is left out
    assert labeled == {("Jan 2026", "Needed"), ("Jan 2026", "Optional"),
                       ("Feb 2026", "Needed"), ("Feb 2026", "Optional")}
    mid = {(r["month"], r["_gph_series"]): r["_gph_mid"] for r in rows}
    assert mid[("Jan 2026", "Optional")] == 1650
    assert mid[("Feb 2026", "Optional")] == -50


def test_segment_labels_need_series():
    spec = gph.stacked_bar_chart(DF, x="month", y="amount",
                                 show_segment_labels=True).to_dict()
    assert not [l for l in spec["layer"] if l["mark"]["type"] == "text"]
