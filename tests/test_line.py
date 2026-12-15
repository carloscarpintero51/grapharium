"""Smoke tests for line_chart and the reference lines (core.RefLine)."""

import re

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph
from grapharium.core import format_value
from grapharium.evolution._lines import dash_pattern as _dash_pattern
from grapharium.evolution.line import _spread

DF = pd.DataFrame({
    "date": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01"] * 2),
    "symbol": ["A"] * 3 + ["B"] * 3,
    "price": [10.0, 12.0, 11.0, 20.0, 18.0, 21.0],
    "note": list("abcdef"),
})
KW = {"x": "date", "y": "price", "series": "symbol"}


def _layers(spec: dict, mark: str) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == mark]


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """Data of a layer (Altair moves it to spec["datasets"])."""
    return pd.DataFrame(spec["datasets"][layer["data"]["name"]])


def _selectors(spec: dict) -> dict:
    """The invisible hover / click / tooltip layer (the last one)."""
    return spec["layer"][-1]


@pytest.mark.parametrize("kwargs", [
    {},
    {"selection_name": "sel"},
    {"zoom": True, "pan": True},
    {"zoom": True, "selection_name": "sel", "show_points": True},
    {"show_points": True, "point_shape": "diamond", "point_size": 60},
    {"area": "gradient"},
    {"area": "solid", "auto_scale_y": True, "interpolate": "monotone"},
    {"end_labels": "value"},
    {"end_labels": "series", "show_legend": False},
    {"end_labels": "both", "zoom": True},
    {"show_x_grid": True, "show_grid": False},
    {"show_value_axis": False, "show_grid": False, "show_x_grid": False},
    {"legend_highlight": False, "tooltip_fields": ["note"]},
    {"legend_zoom": True},
    {"legend_zoom": True, "show_legend": False},
    {"legend_zoom": True, "area": "gradient", "end_labels": "both", "show_points": True,
     "line_dash": {"B": "dotted"}, "zoom": True, "selection_name": "sel"},
    {"interpolate": "step-after", "line_width": 3},
    {"line_dash": {"B": "dotted"}},
    {"line_dash": {"A": "dashed", "B": [4, 2]}, "area": "solid", "show_legend": False},
    {"ref_lines": [gph.RefLine("mean", label="Mean", show_value=True),
                   gph.RefLine("2026-02-15", axis="x", label="Event", dash="dotted")]},
    {"width": 500, "height": 300, "title": "T", "x_title": "Date", "y_title": "Price",
     "value_format": "$,.2f", "axis_format": "$.2s", "date_format": "%b %Y",
     "x_axis_format": "%b"},
])
def test_builds_valid_spec(kwargs):
    spec = gph.line_chart(DF, **KW, **kwargs).to_dict()
    assert spec["layer"]


def test_legend_zoom_filters_the_series_layers():
    # Lines, points (markers and those under the cursor), fill and end texts are filtered by the
    # legend (the y axis adjusts to what is left); the legend keeps all the series (fixed domain)
    spec = gph.line_chart(DF, **KW, legend_zoom=True, area="solid",
                          end_labels="value").to_dict()
    names = {p["name"] for p in spec["params"]}
    assert "gph_line_legend" in names
    filtered = [l for l in spec["layer"]
                if {"filter": {"param": "gph_line_legend"}} in l.get("transform", [])]
    assert sorted(l["mark"]["type"] for l in filtered) == ["area", "area", "line",
                                                           "point", "point", "text"]
    line = _layers(spec, "line")[0]
    assert line["encoding"]["color"]["scale"]["domain"] == ["A", "B"]
    assert "opacity" not in line["encoding"] or line["encoding"]["opacity"] == {"value": 1}


def test_legend_zoom_needs_a_legend():
    for kwargs in ({"show_legend": False}, {"series": None}):
        spec = gph.line_chart(DF, **{**KW, **kwargs}, legend_zoom=True).to_dict()
        assert "transform" not in _layers(spec, "line")[0]


def test_without_series():
    spec = gph.line_chart(DF[DF["symbol"] == "A"], x="date", y="price").to_dict()
    line = _layers(spec, "line")[0]
    assert line["encoding"]["color"]["legend"] is None
    tooltip = _selectors(spec)["encoding"]["tooltip"]
    assert [t["title"] for t in tooltip] == ["date", "price"]


def test_x_kinds():
    by_month = DF.assign(date=DF["date"].dt.strftime("%b"))
    by_year = DF.assign(date=DF["date"].dt.month)
    kinds = {
        "temporal": DF, "nominal": by_month, "quantitative": by_year,
    }
    for kind, df in kinds.items():
        x_enc = _layers(gph.line_chart(df, **KW).to_dict(), "line")[0]["encoding"]["x"]
        assert x_enc["type"] == kind
    nominal = _layers(gph.line_chart(by_month, **KW).to_dict(), "line")[0]
    assert nominal["encoding"]["x"]["sort"] == ["Jan", "Feb", "Mar"]


def test_tooltip_has_every_series():
    spec = gph.line_chart(DF, **KW).to_dict()
    tooltip = _selectors(spec)["encoding"]["tooltip"]
    assert [t["title"] for t in tooltip] == ["date", "A", "B"]
    rows = _data(spec, _selectors(spec))
    assert rows["_gph_v0"].tolist() == ["10.00", "12.00", "11.00"]  # with value_format
    assert rows["_gph_v1"].tolist() == ["20.00", "18.00", "21.00"]


def test_tooltip_missing_value_is_a_dash():
    df = DF.iloc[1:]  # series A lacks January
    spec = gph.line_chart(df, value_format="$,.0f", **KW).to_dict()
    rows = _data(spec, _selectors(spec))
    assert rows["_gph_v0"].tolist() == ["-", "$12", "$11"]


def test_hover_and_click_are_nearest_on_x():
    spec = gph.line_chart(DF, selection_name="sel", **KW).to_dict()
    view = _selectors(spec)["name"]  # Altair moves the params up to the top level
    params = {p["name"]: p for p in spec["params"] if p.get("views") == [view]}
    assert len(params) == 2  # hover and click, both on the invisible layer
    assert params["sel"]["select"]["fields"] == ["date"]
    assert all(p["select"]["nearest"] for p in params.values())


def test_original_x_is_never_encoded():
    # If any layer encoded `date` as :T, Vega would convert it to a date and the click would reach
    # Streamlit as milliseconds in the browser's local time
    spec = gph.line_chart(DF, selection_name="sel", tooltip_fields=["note"], **KW).to_dict()
    for layer in spec["layer"]:
        encoding = layer.get("encoding", {})
        fields = [e.get("field") for e in encoding.values() if isinstance(e, dict)]
        fields += [t.get("field") for t in encoding.get("tooltip", [])]
        assert "date" not in fields


def test_click_column_holds_iso_text():
    # Streamlit sends the data in Arrow: a datetime would reach the browser as a number. As text,
    # the click returns "2026-01-01T00:00:00" in Streamlit and in Jupyter.
    chart = gph.line_chart(DF, selection_name="sel", **KW)
    for layer in chart.layer:
        assert set(layer.data["date"]) <= {"2026-01-01T00:00:00", "2026-02-01T00:00:00",
                                            "2026-03-01T00:00:00"}
        assert pd.api.types.is_datetime64_any_dtype(layer.data["_gph_x"])
    assert set(DF["date"].dt.year) == {2026} and DF["date"].dtype.kind == "M"  # untouched


def test_params_are_not_duplicated():
    spec = gph.line_chart(DF, selection_name="sel", zoom=True, **KW).to_dict()
    names = [p["name"] for p in spec["params"]]
    assert len(names) == len(set(names)) == 4  # hover, click, legend, zoom
    assert all(len(p["views"]) == 1 for p in spec["params"])


def test_zoom_only_on_x_and_only_when_continuous():
    spec = gph.line_chart(DF, zoom=True, **KW).to_dict()
    interval = next(p for p in spec["params"] if p["select"]["type"] == "interval")
    assert interval["bind"] == "scales" and interval["select"]["encodings"] == ["x"]
    by_month = DF.assign(date=DF["date"].dt.strftime("%b"))
    spec = gph.line_chart(by_month, zoom=True, pan=True, **KW).to_dict()
    assert all(p["select"]["type"] != "interval" for p in spec["params"])


@pytest.mark.parametrize(("show_grid", "show_x_grid"),
                         [(True, False), (False, True), (True, True), (False, False)])
def test_grid_combinations(show_grid, show_x_grid):
    spec = gph.line_chart(DF, show_grid=show_grid, show_x_grid=show_x_grid, **KW).to_dict()
    enc = _layers(spec, "line")[0]["encoding"]
    assert enc["y"]["axis"]["grid"] is show_grid
    assert enc["x"]["axis"]["grid"] is show_x_grid


def test_nan_breaks_the_line():
    df = DF.assign(price=[10.0, np.nan, 11.0, 20.0, 18.0, 21.0])
    spec = gph.line_chart(df, **KW).to_dict()
    line = _layers(spec, "line")[0]
    assert line["mark"]["invalid"] == "break-paths-show-domains"
    assert _data(spec, line)["price"].isna().sum() == 1  # the NaN stays: it breaks the line
    points = _data(spec, _layers(spec, "point")[0])
    assert points["price"].notna().all()  # the points don't carry it
    # A ends up with two isolated points (no neighbors): they are drawn even without markers
    assert points.loc[points["_gph_series"] == "A", "_gph_isolated"].tolist() == [True, True]
    assert not points.loc[points["_gph_series"] == "B", "_gph_isolated"].any()


def test_duplicates_are_averaged_and_sorted():
    df = pd.concat([DF.iloc[::-1], DF.iloc[:1].assign(price=14.0)])  # out of order + repeated
    spec = gph.line_chart(df, **KW).to_dict()
    rows = _data(spec, _layers(spec, "line")[0])
    a = rows[rows["_gph_series"] == "A"]
    assert a["price"].tolist() == [12.0, 12.0, 11.0]  # (10 + 14) / 2, then Feb and Mar
    assert pd.to_datetime(a["date"]).is_monotonic_increasing


def test_area_one_layer_per_series_not_stacked():
    spec = gph.line_chart(DF, area="gradient", **KW).to_dict()
    areas = _layers(spec, "area")
    assert len(areas) == 2
    assert all(a["encoding"]["y"]["stack"] is None for a in areas)


# Test palette instead of the theme's, like the one Streamlit sets from config.toml
_RED_BLUE = {"range": {"category": ["#FF0000", "#0000FF"]}}


def _svg_with_palette(spec: dict) -> str:
    return vlc.vegalite_to_svg({**spec, "config": _RED_BLUE})


def test_gradient_area_follows_the_theme_palette():
    # The gradient reads the color of its series from the scale when drawing: with another palette
    # (Streamlit's) it changes with it, from transparent at the bottom to translucent at the top
    svg = _svg_with_palette(gph.line_chart(DF, area="gradient", **KW).to_dict())
    stops = re.findall(r'stop-color="([^"]+)"', svg)
    assert stops == ["rgba(255,0,0,0)", "rgba(255,0,0,0.35)",
                     "rgba(0,0,255,0)", "rgba(0,0,255,0.35)"]


def test_solid_area_follows_the_theme_palette():
    svg = _svg_with_palette(gph.line_chart(DF, area="solid", **KW).to_dict())
    areas = re.findall(r'<path[^>]*fill="([^"]+)"[^>]*fill-opacity="([^"]+)"', svg)
    assert [fill for fill, _ in areas[:2]] == ["#FF0000", "#0000FF"]


def test_invalid_options_raise():
    with pytest.raises(ValueError, match="area"):
        gph.line_chart(DF, area="striped", **KW)
    with pytest.raises(ValueError, match="end_labels"):
        gph.line_chart(DF, end_labels="first", **KW)
    with pytest.raises(ValueError, match="line_dash"):
        gph.line_chart(DF, line_dash={"A": "wavy"}, **KW)


def test_end_labels_text():
    spec = gph.line_chart(DF, end_labels="both", value_format=",.1f", **KW).to_dict()
    labels = _data(spec, _layers(spec, "text")[0])
    assert labels["_gph_end_text"].tolist() == ["A: 11.0", "B: 21.0"]


def test_without_line_dash_lines_are_solid():
    line = _layers(gph.line_chart(DF, **KW).to_dict(), "line")[0]
    assert "strokeDash" not in line["encoding"] and "strokeCap" not in line["mark"]
    assert line["encoding"]["color"]["legend"]["symbolType"] == "circle"


def test_line_dash_per_series():
    spec = gph.line_chart(DF, line_dash={"B": "dotted", "Z": "dashed"}, **KW).to_dict()
    line = _layers(spec, "line")[0]
    dash = line["encoding"]["strokeDash"]
    assert dash["scale"]["domain"] == ["A", "B"]  # "Z" isn't a series: it is ignored
    assert dash["scale"]["range"] == [[1.0, 0.0], [2.0, 3.0]]  # A solid, B dots
    assert "strokeCap" not in line["mark"]  # flat ends: the thickness doesn't change
    # Same domain in color: Vega-Lite merges the two legends into one with dashes
    assert line["encoding"]["color"]["scale"]["domain"] == ["A", "B"]
    legend = dash["legend"]
    assert legend["symbolType"] == "stroke" and legend["symbolStrokeWidth"] == 2
    assert legend["symbolSize"] > 100  # longer than the default so the pattern shows


def test_line_dash_has_a_single_legend():
    vlc = pytest.importorskip("vl_convert")
    for area in (None, "gradient"):
        vega = vlc.vegalite_to_vega(
            gph.line_chart(DF, line_dash={"B": "dashed"}, area=area, **KW).to_dict())
        assert len(vega["legends"]) == 1


def test_line_dash_without_series_uses_y_name():
    df = DF[DF["symbol"] == "A"]
    line = _layers(gph.line_chart(df, x="date", y="price",
                                  line_dash={"price": "dashed"}).to_dict(), "line")[0]
    assert line["encoding"]["strokeDash"]["scale"]["range"] == [[6.0, 4.0]]


@pytest.mark.parametrize(("dash", "width", "expected"), [
    ("solid", 2, [1.0, 0.0]),
    ("dotted", 2, [2.0, 3.0]),  # the dot isn't shorter than the thickness: square
    ("dotted", 4, [4.0, 6.0]),  # named dashes scale with the thickness
    ("dashed", 2, [6.0, 4.0]),
    ("dashed", 4, [12.0, 8.0]),
    ("dashdot", 2, [6.0, 3.0, 2.0, 3.0]),
    ([10, 5], 4, [10.0, 5.0]),  # lists don't scale
    ([5], 2, [5.0, 5.0]),  # odd: it is repeated (dash and gap of 5)
    ([3, 0], 2, [1.0, 0.0]),  # no gaps = solid
])
def test_dash_pattern(dash, width, expected):
    assert _dash_pattern(dash, width) == expected


def test_spread_separates_close_labels():
    out = _spread(pd.Series([10.0, 10.5, 50.0, 11.0]), gap=2)
    assert out.tolist() == [8.5, 10.5, 50.0, 12.5]  # same order, centered on their mean
    assert _spread(pd.Series([10.0, 30.0]), gap=2).tolist() == [10.0, 30.0]


# ---------- Reference lines ----------

def _ref_values(spec: dict) -> list:
    rules = [l for l in _layers(spec, "rule") if "_gph_ref" in str(l["encoding"])]
    return [_data(spec, r)["_gph_ref"].iloc[0] for r in rules]


@pytest.mark.parametrize(("stat", "expected"), [
    ("mean", 15.333), ("median", 15.0), ("min", 10.0), ("max", 21.0),
])
def test_ref_line_stats(stat, expected):
    spec = gph.line_chart(DF, ref_lines=[gph.RefLine(stat)], **KW).to_dict()
    assert _ref_values(spec) == [pytest.approx(expected, abs=1e-3)]


def test_ref_line_of_one_series_takes_its_color():
    spec = gph.line_chart(DF, ref_lines=[{"value": "max", "series": "B"}], **KW).to_dict()
    assert _ref_values(spec) == [21.0]
    rule = next(l for l in _layers(spec, "rule") if "_gph_ref" in str(l["encoding"]))
    assert rule["mark"]["color"] == {"expr": "scale('color', \"B\")"}
    # Drawn with another palette (Streamlit's), it is still that of its series
    assert 'stroke="#0000FF"' in _svg_with_palette(spec)


def test_ref_line_style_and_text():
    line = gph.RefLine(15, label="Target", show_value=True, color="#00A972",
                       dash="dashdot", width=2)
    spec = gph.line_chart(DF, value_format=",.0f", ref_lines=[line], **KW).to_dict()
    rule = next(l for l in _layers(spec, "rule") if "_gph_ref" in str(l["encoding"]))
    assert rule["mark"]["strokeDash"] == [6, 3, 1, 3]
    assert rule["mark"]["color"] == "#00A972" and rule["mark"]["strokeWidth"] == 2
    text = next(l for l in _layers(spec, "text") if "_gph_ref" in str(l["encoding"]))
    assert _data(spec, text)["_gph_ref_text"].iloc[0] == "Target: 15"


def test_ref_line_on_x_dates():
    line = gph.RefLine("2026-02-15", axis="x", label="Event", show_value=True)
    spec = gph.line_chart(DF, date_format="%d %b", ref_lines=[line], **KW).to_dict()
    text = next(l for l in _layers(spec, "text") if "_gph_ref" in str(l["encoding"]))
    assert text["encoding"]["x"]["type"] == "temporal"
    assert _data(spec, text)["_gph_ref_text"].iloc[0] == "Event: 15 Feb"


def test_ref_line_without_text_has_no_text_layer():
    spec = gph.line_chart(DF, ref_lines=[gph.RefLine(15)], **KW).to_dict()
    assert not _layers(spec, "text")


@pytest.mark.parametrize("line", [
    gph.RefLine("mean", axis="x"),  # statistic on x
    gph.RefLine("max", series="Z"),  # series that doesn't exist
    gph.RefLine(15, dash="wavy"),  # unknown dash
    gph.RefLine(15, axis="z"),  # unknown axis
])
def test_ref_line_errors(line):
    with pytest.raises(ValueError):
        gph.line_chart(DF, ref_lines=[line], **KW)


def test_ref_line_stat_without_data_is_skipped():
    spec = gph.line_chart(DF.iloc[:0], ref_lines=[gph.RefLine("mean")], **KW).to_dict()
    assert _ref_values(spec) == []


# ---------- Edge cases ----------

@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    DF.assign(price=np.nan),  # all NaN
    pd.concat([DF, DF]),  # repeated rows
    DF.assign(price=5.0),  # all equal
    DF.assign(price=-DF["price"]),  # negatives
    DF.assign(symbol=[None, "A", "A", "B", "B", "B"]),  # empty series
])
@pytest.mark.parametrize("area", [None, "gradient"])
def test_edge_cases(df, area):
    gph.line_chart(
        df, area=area, show_points=True, end_labels="both", tooltip_fields=["note"],
        selection_name="sel", zoom=True, line_dash={"B": "dotted"},
        ref_lines=[gph.RefLine("mean", label="Mean", show_value=True),
                   gph.RefLine("2026-02-01", axis="x", label="Event")],
        **KW,
    ).to_dict()


def test_does_not_modify_input():
    before = DF.copy()
    gph.line_chart(DF, area="gradient", end_labels="both", tooltip_fields=["note"],
                   ref_lines=[gph.RefLine("mean")], **KW)
    pd.testing.assert_frame_equal(DF, before)


@pytest.mark.parametrize("df", [DF, DF.assign(date=DF["date"].dt.strftime("%b"))])
def test_compiles_in_vega_lite(df):
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.line_chart(
        df, selection_name="sel", zoom=True, pan=True, show_points=True, area="gradient",
        end_labels="both", show_x_grid=True, line_dash={"A": "dashdot", "B": "dotted"},
        ref_lines=[gph.RefLine("mean", label="Mean", show_value=True),
                   gph.RefLine(df["date"].iloc[1], axis="x", label="Event")],
        **KW,
    ).to_dict())


# ---------- format_value (mimics d3-format) ----------

@pytest.mark.parametrize(("value", "fmt", "expected"), [
    (1234.567, ",.2f", "1,234.57"),
    (1234.567, "$,.0f", "$1,235"),
    (-1234.5, "$,.2f", "−$1,234.50"),
    (0.1234, ".1%", "12.3%"),
    (1500, "$.2s", "$1.5k"),
    (1000, ".2s", "1.0k"),
    (999.6, ".2s", "1.0k"),
    (2_500_000, ".3s", "2.50M"),
    (0.0042, ".2s", "4.2m"),
    (0, ".2s", "0.0"),
    (-0.001, ".2f", "0.00"),
    (12.5, ".0f", "13"),  # tie: d3 rounds away from 0 (Python would give "12")
    (-12.5, ",.0f", "−13"),
    (7.5, "d", "8"),
    (1.50, ",.2~f", "1.5"),
    (np.nan, ",.2f", ""),
])
def test_format_value(value, fmt, expected):
    assert format_value(value, fmt) == expected


def test_yearly_ticks_for_long_date_ranges():
    long = pd.DataFrame({"date": pd.date_range("2000-01-01", periods=36, freq="MS"),
                         "price": range(36)})
    axis = _layers(gph.line_chart(long, y="price").to_dict(), "line")[0]["encoding"]["x"]["axis"]
    assert axis["format"] == "%Y" and axis["tickCount"]["interval"] == "year"
    for kwargs in [{"zoom": True}, {"x_axis_format": "%b %y"}]:
        spec = gph.line_chart(long, y="price", **kwargs).to_dict()
        axis = _layers(spec, "line")[0]["encoding"]["x"]["axis"]
        assert "tickCount" not in axis
    short = _layers(gph.line_chart(DF, **KW).to_dict(), "line")[0]["encoding"]["x"]["axis"]
    assert "tickCount" not in short
