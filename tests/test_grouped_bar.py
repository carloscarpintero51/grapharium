"""Smoke tests for grouped_bar_chart."""

import json

import numpy as np
import pandas as pd
import pytest

import grapharium as gph

DF = pd.DataFrame({
    "month": pd.to_datetime(["2026-01-01"] * 3 + ["2026-02-01"] * 3),
    "kind": ["Needed", "Optional", "N/A"] * 2,
    "amount": [1400.0, 500.0, 20.0, 1300.0, -100.0, np.nan],
    "note": ["a", "b", "c", "d", "e", "f"],
})


@pytest.mark.parametrize("kwargs", [
    {},
    {"series": "kind"},
    {"series": "kind", "selection_name": "sel"},
    {"series": "kind", "show_labels": True, "max_labels": 2, "legend_highlight": False},
    {"series": "kind", "legend_zoom": True},
    {"series": "kind", "legend_zoom": True, "show_labels": True, "selection_name": "sel"},
    {"series": "kind", "legend_zoom": True, "show_legend": False},
    {"legend_zoom": True, "show_labels": True},  # without series: no effect
    {"show_labels": True},
    {"series": "kind", "tooltip_fields": ["note"], "show_total": True},
    {"series": "kind", "width": 500, "title": "T", "x_title": "Month", "y_title": "USD",
     "value_format": "$,.0f", "axis_format": "$.2s", "date_format": "%Y-%m"},
])
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_builds_valid_spec(kwargs, orientation):
    spec = gph.grouped_bar_chart(
        DF, x="month", y="amount", orientation=orientation, **kwargs,
    ).to_dict()
    assert spec["layer"]


def test_params_are_not_duplicated():
    spec = gph.grouped_bar_chart(
        DF, x="month", y="amount", series="kind", selection_name="sel", show_labels=True,
    ).to_dict()
    params = spec["params"]
    names = [p["name"] for p in params]
    assert len(names) == len(set(names)) == 3  # hover, click, legend
    assert all(len(p["views"]) == 1 for p in params)


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_legend_zoom_filters_bars_and_frees_the_value_axis(orientation):
    spec = gph.grouped_bar_chart(DF, x="month", y="amount", series="kind",
                                 show_labels=True, legend_zoom=True,
                                 orientation=orientation).to_dict()
    assert "gph_grouped_bar_legend" in {p["name"] for p in spec["params"]}
    flt = {"filter": {"param": "gph_grouped_bar_legend"}}
    filtered = [l for l in spec["layer"] if flt in l.get("transform", [])]
    # Bars (+ and -), labels (+ and -) and the invisible layer of the label gap
    assert sorted(l["mark"]["type"] for l in filtered) == ["bar", "bar", "text", "text"]
    bars = spec["layer"][0]
    assert bars["encoding"]["color"]["scale"]["domain"] == ["Needed", "Optional", "N/A"]
    assert "gph_grouped_bar_legend" not in json.dumps(bars["encoding"]["opacity"])
    # The hover strip covers the height (or width) in px: it doesn't set the axis domain
    val = "y" if orientation == "vertical" else "x"
    hover = spec["layer"][-1]["encoding"]
    assert hover[val] == {"value": 0} and f"{val}2" in hover
    assert "field" not in hover[val] and "field" not in hover[f"{val}2"]


def test_bars_use_x_offset_by_series():
    spec = gph.grouped_bar_chart(DF, x="month", y="amount", series="kind").to_dict()
    assert spec["layer"][0]["encoding"]["xOffset"]["field"] == "_gph_series"
    single = gph.grouped_bar_chart(DF, x="month", y="amount").to_dict()
    assert "xOffset" not in single["layer"][0]["encoding"]


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    DF.assign(amount=np.nan),  # all NaN
    pd.concat([DF, DF]),  # repeated rows
    DF.assign(amount=-DF["amount"]),  # almost all negative
])
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_edge_cases(df, orientation):
    gph.grouped_bar_chart(df, x="month", y="amount", series="kind",
                          show_labels=True, orientation=orientation).to_dict()


def test_does_not_modify_input():
    before = DF.copy()
    gph.grouped_bar_chart(DF, x="month", y="amount", series="kind", show_labels=True)
    pd.testing.assert_frame_equal(DF, before)


def test_horizontal_swaps_channels():
    spec = gph.grouped_bar_chart(DF, x="month", y="amount", series="kind",
                   orientation="horizontal").to_dict()
    bars = spec["layer"][0]["encoding"]
    assert bars["y"]["field"] == "month" and bars["y"]["type"] == "nominal"
    assert bars["x"]["type"] == "quantitative"
    hover = spec["layer"][-1]
    assert hover["encoding"]["y"]["field"] == "month"
    assert "height" in hover["mark"] and "width" not in hover["mark"]


def test_horizontal_uses_y_offset():
    spec = gph.grouped_bar_chart(DF, x="month", y="amount", series="kind",
                                 orientation="horizontal").to_dict()
    enc = spec["layer"][0]["encoding"]
    assert enc["yOffset"]["field"] == "_gph_series"
    assert "xOffset" not in enc
