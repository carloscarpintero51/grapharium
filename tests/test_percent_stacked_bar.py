"""Smoke tests for percent_stacked_bar_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph

DF = pd.DataFrame({
    "month": pd.to_datetime(["2026-01-01"] * 3 + ["2026-02-01"] * 3),
    "kind": ["Needed", "Optional", "N/A"] * 2,
    "amount": [1400.0, 500.0, 100.0, 1300.0, 700.0, np.nan],
    "note": ["a", "b", "c", "d", "e", "f"],
})


def _layer_data(spec: dict, layer: int = 0) -> pd.DataFrame:
    """Data of a layer (Altair moves it to spec["datasets"])."""
    name = spec["layer"][layer]["data"]["name"]
    return pd.DataFrame(spec["datasets"][name])


@pytest.mark.parametrize("kwargs", [
    {},
    {"series": "kind"},
    {"series": "kind", "selection_name": "sel"},
    {"series": "kind", "show_labels": True, "min_label_share": 0.3,
     "legend_highlight": False},
    {"series": "kind", "tooltip_fields": ["note"], "show_total": False},
    {"series": "kind", "width": 500, "title": "T", "x_title": "Month", "y_title": "Share",
     "value_format": "$,.0f", "percent_format": ".0%", "axis_format": ".0%",
     "date_format": "%Y-%m"},
])
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_builds_valid_spec(kwargs, orientation):
    spec = gph.percent_stacked_bar_chart(
        DF, x="month", y="amount", orientation=orientation, **kwargs,
    ).to_dict()
    assert spec["layer"]


def test_shares_sum_to_one_per_column():
    spec = gph.percent_stacked_bar_chart(DF, x="month", y="amount", series="kind").to_dict()
    data = _layer_data(spec)  # the segment layers share the dataset; Vega filters
    sums = data.groupby("month")["_gph_share"].sum()
    assert np.allclose(sums, 1.0)
    assert np.isclose(data.loc[data["_gph_series"] == "Needed", "_gph_share"].iloc[0], 0.7)
    assert np.allclose(data.groupby("month")["_gph_y1"].max(), 1.0)


def test_tooltip_has_share_per_series_and_absolute_total():
    spec = gph.percent_stacked_bar_chart(DF, x="month", y="amount", series="kind").to_dict()
    titles = [t["title"] for t in spec["layer"][-1]["encoding"]["tooltip"]]
    assert titles == ["month", "Needed", "Optional", "N/A", "Total"]


def test_params_are_not_duplicated():
    spec = gph.percent_stacked_bar_chart(
        DF, x="month", y="amount", series="kind", selection_name="sel", show_labels=True,
    ).to_dict()
    params = spec["params"]
    names = [p["name"] for p in params]
    assert len(names) == len(set(names)) == 3  # hover, click, legend
    assert all(len(p["views"]) == 1 for p in params)


def test_negative_values_warn_and_count_as_zero():
    df = DF.assign(amount=[100.0, -50.0, 100.0, 1.0, 1.0, 1.0])
    with pytest.warns(UserWarning, match="negative"):
        gph.percent_stacked_bar_chart(df, x="month", y="amount", series="kind").to_dict()


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    DF.assign(amount=np.nan),  # all NaN
    DF.assign(amount=0.0),  # totals of 0
    pd.concat([DF, DF]),  # repeated rows
])
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_edge_cases(df, orientation):
    gph.percent_stacked_bar_chart(df, x="month", y="amount", series="kind",
                                  show_labels=True, orientation=orientation).to_dict()


def test_does_not_modify_input():
    before = DF.copy()
    gph.percent_stacked_bar_chart(DF, x="month", y="amount", series="kind")
    pd.testing.assert_frame_equal(DF, before)


def test_horizontal_swaps_channels():
    spec = gph.percent_stacked_bar_chart(DF, x="month", y="amount", series="kind",
                   orientation="horizontal").to_dict()
    bars = spec["layer"][0]["encoding"]
    assert bars["y"]["field"] == "month" and bars["y"]["type"] == "nominal"
    assert bars["x"]["type"] == "quantitative"
    hover = spec["layer"][-1]
    assert hover["encoding"]["y"]["field"] == "month"
    assert "height" in hover["mark"] and "width" not in hover["mark"]


def test_label_color_follows_segment_color():
    from grapharium.core import theme

    spec = gph.percent_stacked_bar_chart(
        DF, x="month", y="amount", series="kind", show_labels=True,
    ).to_dict()
    labels = next(layer for layer in spec["layer"] if layer["mark"]["type"] == "text")
    color = labels["encoding"]["color"]
    # Vega reads the real color of the segment from the scale (it follows Streamlit's palette)
    assert color["condition"][0]["test"] == (
        f"luminance(scale('color', datum['_gph_series'])) > {theme.DARK_TEXT_LUMINANCE}"
    )
    assert color["condition"][0]["value"] == theme.TEXT_ON_LIGHT_FILL
    assert color["value"] == theme.TEXT_ON_DARK_FILL
    # The threshold reproduces the decision of text_color_on for each color of the palette
    for fill in theme.CATEGORICAL:
        dark = theme.wcag_luminance(fill) > theme.DARK_TEXT_LUMINANCE
        assert dark == (theme.text_color_on(fill) == theme.TEXT_ON_LIGHT_FILL)
