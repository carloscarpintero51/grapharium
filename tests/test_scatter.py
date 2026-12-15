"""Smoke tests for scatter_chart."""

import json
import re

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph
from grapharium.correlation.scatter import _nice_domain

DF = pd.DataFrame({
    "name": ["a", "b", "c", "d", "e", "f"],
    "hp": [50.0, 80.0, 120.0, 150.0, 200.0, 230.0],
    "mpg": [40.0, 32.0, 25.0, 18.0, 14.0, 12.0],
    "origin": ["EU", "JP", "US", "US", "JP", "US"],
    "weight": [1800.0, 2200.0, 3000.0, 3500.0, 4200.0, 4600.0],
    "change": [-3.0, -1.0, 0.5, 2.0, 4.0, 6.0],
    "cyl": [4, 4, 6, 8, 6, 8],
})
KW = {"x": "hp", "y": "mpg"}


def _layers(spec: dict, mark: str) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == mark]


def _scale(enc: dict) -> dict | None:
    """The scale of a channel without the domain set by core.static_domains (it is that of the
    data; tests/test_domain.py checks that the drawing doesn't change)."""
    scale = enc.get("scale")
    if scale is None:
        return None
    scale = {k: v for k, v in scale.items() if k != "domain"}
    return scale or None


def _points(spec: dict) -> dict:
    """The main points layer (the one that carries the tooltip)."""
    return next(l for l in _layers(spec, "point") if "tooltip" in l["encoding"])


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """
    Data of a layer (Altair moves it to spec["datasets"]; if all the layers share the same data,
    the reference moves up to the top level of the spec).
    """
    return pd.DataFrame(spec["datasets"][layer.get("data", spec.get("data"))["name"]])


@pytest.mark.parametrize("kwargs", [
    {},
    {"color": "origin"},
    {"color": "weight"},
    {"color": "change", "color_scheme": "diverging", "color_midpoint": 1},
    {"color": "cyl", "color_scheme": "categorical"},
    {"color": "origin", "palette": "tableau10"},
    {"color": "origin", "palette": ["#111111", "#222222"], "reverse_palette": True},
    {"color": "weight", "palette": "viridis", "reverse_palette": True},
    {"color": "change", "color_scheme": "diverging", "palette": "redblue"},
    {"color": "change", "color_scheme": "diverging",
     "palette": ["#2166ac", "#f7f7f7", "#b2182b"]},
    {"palette": "blues"},  # without color: no effect
    {"size": "weight", "size_range": (10, 300), "legend_format": ".2s"},
    {"color": "origin", "size": "weight", "show_legend": False},
    {"color": "origin", "legend_highlight": False, "color_title": "Origin"},
    {"color": "origin", "legend_zoom": True},
    {"color": "origin", "legend_zoom": True, "size": "weight", "label": "name",
     "show_labels": True, "zoom": True, "pan": True, "brush_name": "brush",
     "selection_name": "sel", "palette": "tableau10"},
    {"color": "weight", "legend_zoom": True},  # continuous color: no effect
    {"color": "origin", "legend_zoom": True, "show_legend": False},
    {"selection_name": "sel"},
    {"brush_name": "brush"},
    {"brush_name": "brush", "pan": True, "zoom": True, "selection_name": "sel"},
    {"zoom": True, "pan": True},
    {"x_domain": (0, None), "y_domain": (None, 50)},
    {"log_x": True, "log_y": True},
    {"log_x": True, "x_domain": (10, None)},
    {"point_shape": "diamond", "filled": False, "point_size": 80, "opacity": 1},
    {"label": "name", "show_labels": True},
    {"label": "name", "show_labels": True, "max_labels": 2, "log_x": True},
    {"show_grid": False, "show_x_grid": False, "show_value_axis": False},
    {"tooltip_fields": ["name", "cyl"], "label": "name"},
    {"ref_lines": [gph.RefLine("mean", label="Mean", show_value=True),
                   gph.RefLine("median", axis="x", label="Median", show_value=True),
                   gph.RefLine(100, axis="x", dash="dotted")]},
    {"width": 500, "height": 300, "title": "T", "x_title": "Horsepower",
     "y_title": "MPG", "value_format": ",.1f", "x_value_format": ",.0f",
     "axis_format": ".2s", "x_axis_format": "d"},
])
def test_builds_valid_spec(kwargs):
    spec = gph.scatter_chart(DF, **KW, **kwargs).to_dict()
    assert spec["layer"]


def test_without_color_has_one_color_and_no_legend():
    spec = gph.scatter_chart(DF, **KW).to_dict()
    enc = _points(spec)["encoding"]
    # The first one of the theme's palette, through a scale (in Streamlit, the one in config.toml)
    assert enc["color"]["field"] == gph.core.theme.THEME_COLOR
    assert enc["color"]["legend"] is None
    assert enc["size"] == {"value": 60}


@pytest.mark.parametrize(("kwargs", "kind", "scale"), [
    ({"color": "origin"}, "nominal", None),
    ({"color": "weight"}, "quantitative", None),
    ({"color": "cyl", "color_scheme": "categorical"}, "nominal", None),
    ({"color": "change", "color_scheme": "diverging"}, "quantitative",
     {"range": "diverging", "domainMid": 0}),
])
def test_color_schemes(kwargs, kind, scale):
    color = _points(gph.scatter_chart(DF, **KW, **kwargs).to_dict())["encoding"]["color"]
    assert color["type"] == kind
    if scale:
        assert _scale(color) == scale
    assert color["legend"]["orient"] == "right"


def test_categorical_order():
    color = _points(gph.scatter_chart(DF, color="origin", **KW).to_dict())["encoding"]["color"]
    assert color["sort"] == ["EU", "JP", "US"]  # order of appearance
    color = _points(gph.scatter_chart(DF, color="cyl", color_scheme="categorical",
                                      **KW).to_dict())["encoding"]["color"]
    assert color["sort"] == [4, 6, 8]  # numbers: from lowest to highest


def test_legend_title_defaults_to_column():
    spec = gph.scatter_chart(DF, color="origin", size="weight", **KW).to_dict()
    enc = _points(spec)["encoding"]
    assert enc["color"]["title"] == "origin" and enc["size"]["title"] == "weight"
    spec = gph.scatter_chart(DF, color="origin", color_title="", **KW).to_dict()
    assert _points(spec)["encoding"]["color"]["title"] == ""


def test_hide_legend():
    spec = gph.scatter_chart(DF, color="origin", size="weight", show_legend=False,
                             **KW).to_dict()
    enc = _points(spec)["encoding"]
    assert enc["color"]["legend"] is None and enc["size"]["legend"] is None
    assert all(p.get("bind") != "legend" for p in spec.get("params", []))


def test_legend_zoom_filters_points_and_keeps_domains():
    # Points, point under the cursor and labels are filtered by the legend (the axes adjust to what
    # is left); the legend keeps all the categories and the size of the bubbles doesn't change
    # (fixed domains)
    spec = gph.scatter_chart(DF, **KW, color="origin", size="weight", label="name",
                             show_labels=True, legend_zoom=True).to_dict()
    assert "gph_scatter_legend" in {p["name"] for p in spec["params"]}
    flt = {"filter": {"param": "gph_scatter_legend"}}
    filtered = [l for l in spec["layer"] if flt in l.get("transform", [])]
    assert sorted(l["mark"]["type"] for l in filtered) == ["point", "point", "text", "text"]
    points = _points(spec)
    assert points["encoding"]["color"]["scale"]["domain"] == ["EU", "JP", "US"]
    assert points["encoding"]["size"]["scale"]["domain"] == [1800.0, 4600.0]
    # It hides instead of dimming: the opacity doesn't depend on the legend
    assert "gph_scatter_legend" not in json.dumps(points["encoding"]["opacity"])


@pytest.mark.parametrize("kwargs", [
    {"color": "weight"}, {"color": "origin", "show_legend": False}, {},
])
def test_legend_zoom_needs_a_categorical_legend(kwargs):
    spec = gph.scatter_chart(DF, **KW, **kwargs, legend_zoom=True).to_dict()
    assert "gph_scatter_legend" not in json.dumps(spec)


def test_size_draws_big_points_first():
    spec = gph.scatter_chart(DF, size="weight", **KW).to_dict()
    rows = _data(spec, _points(spec))
    assert rows["weight"].is_monotonic_decreasing
    size = _points(spec)["encoding"]["size"]
    assert _scale(size) == {"range": [20, 400], "zero": False}


def test_grid_and_axes():
    spec = gph.scatter_chart(DF, show_grid=False, show_x_grid=True, **KW).to_dict()
    enc = _points(spec)["encoding"]
    assert enc["y"]["axis"]["grid"] is False and enc["x"]["axis"]["grid"] is True
    assert enc["x"]["scale"]["zero"] is False and enc["y"]["scale"]["zero"] is False


def test_domain_keeps_given_ends_and_rounds_free_ones():
    spec = gph.scatter_chart(DF, x_domain=(0, None), y_domain=(3, None), **KW).to_dict()
    enc = _points(spec)["encoding"]
    assert enc["x"]["scale"]["domain"] == [0, 240]  # 230 -> 240
    assert enc["y"]["scale"]["domain"] == [3, 40]
    assert enc["x"]["scale"]["nice"] is False
    assert _nice_domain(pd.Series([1.3, 46.6]), 0, None, log=False) == [0, 50]
    assert _nice_domain(pd.Series([150.0, 2e6]), None, None, log=True) == [100, 1e7]
    assert _nice_domain(pd.Series([1.0, 5.0]), 2, 4, log=False) == [2, 4]
    assert _nice_domain(pd.Series([], dtype=float), 0, None, log=False) is None
    assert _nice_domain(pd.Series([1.0, 5.0]), 10, None, log=False) is None  # reversed


def test_log_scale_drops_non_positive_and_fades_minor_grid():
    df = DF.assign(hp=[0.0, -5.0, 120.0, 150.0, 200.0, 230.0])
    spec = gph.scatter_chart(df, log_x=True, **KW).to_dict()
    enc = _points(spec)["encoding"]
    assert enc["x"]["scale"]["type"] == "log"
    assert len(_data(spec, _points(spec))) == 4
    assert "condition" in enc["x"]["axis"]["gridOpacity"]
    no_grid = gph.scatter_chart(df, log_x=True, show_x_grid=False, **KW).to_dict()
    assert "gridOpacity" not in _points(no_grid)["encoding"]["x"]["axis"]


def test_tooltip():
    spec = gph.scatter_chart(DF, color="origin", size="weight", label="name",
                             x_title="Horsepower", value_format=",.1f",
                             x_value_format=",.0f", tooltip_fields=["cyl", "hp"],
                             **KW).to_dict()
    tooltip = _points(spec)["encoding"]["tooltip"]
    assert [t.get("title", t["field"]) for t in tooltip] == [
        "name", "Horsepower", "mpg", "origin", "weight", "cyl",  # hp isn't repeated
    ]
    assert tooltip[1]["format"] == ",.0f" and tooltip[2]["format"] == ",.1f"


def test_params_on_one_layer_and_not_duplicated():
    spec = gph.scatter_chart(DF, color="origin", selection_name="sel", brush_name="brush",
                             zoom=True, pan=True, **KW).to_dict()
    names = [p["name"] for p in spec["params"]]
    assert len(names) == len(set(names)) == 5  # hover, click, legend, zoom/pan, brush
    assert len({tuple(p["views"]) for p in spec["params"]}) == 1


def test_click_returns_the_df_index():
    df = DF.set_index(pd.Index([10, 20, 30, 40, 50, 60]))
    spec = gph.scatter_chart(df, selection_name="sel", **KW).to_dict()
    sel = next(p for p in spec["params"] if p["name"] == "sel")
    assert sel["select"]["fields"] == ["index"] and sel["select"]["nearest"]
    assert _data(spec, _points(spec))["index"].tolist() == [10, 20, 30, 40, 50, 60]
    with_col = gph.scatter_chart(DF.assign(index=1), selection_name="sel", **KW).to_dict()
    sel = next(p for p in with_col["params"] if p["name"] == "sel")
    assert sel["select"]["fields"] == ["_gph_index"]  # the user's column isn't overwritten


def test_datetime_index_goes_as_iso_text():
    df = DF.set_index(pd.date_range("2026-01-01", periods=6))
    spec = gph.scatter_chart(df, selection_name="sel", **KW).to_dict()
    assert _data(spec, _points(spec))["index"].iloc[0] == "2026-01-01T00:00:00"


def test_brush_with_pan_splits_the_drag():
    spec = gph.scatter_chart(DF, brush_name="brush", pan=True, **KW).to_dict()
    brush = next(p for p in spec["params"] if p["name"] == "brush")
    scales = next(p for p in spec["params"] if p.get("bind") == "scales")
    assert brush["select"]["encodings"] == ["x", "y"]
    assert "!event.shiftKey" in brush["select"]["on"]
    assert "[event.shiftKey]" in scales["select"]["translate"]
    alone = gph.scatter_chart(DF, pan=True, **KW).to_dict()
    scales = next(p for p in alone["params"] if p.get("bind") == "scales")
    assert scales["select"]["translate"] is True


def test_hover_redraws_the_point_on_top():
    spec = gph.scatter_chart(DF, selection_name="sel", **KW).to_dict()
    focus = [l for l in _layers(spec, "point") if "tooltip" not in l["encoding"]]
    assert len(focus) == 1
    tests = focus[0]["transform"][0]["filter"]["or"]
    assert all(t["empty"] is False for t in tests) and len(tests) == 2


def test_labels():
    spec = gph.scatter_chart(DF, label="name", show_labels=True, max_labels=2,
                             **KW).to_dict()
    texts = _layers(spec, "text")
    assert len(texts) == 2  # to the right and to the left of the point
    assert {t["mark"]["align"] for t in texts} == {"left", "right"}
    rows = _data(spec, texts[0])
    assert rows["_gph_show_label"].sum() == 2
    assert set(rows.loc[rows["_gph_show_label"], "name"]) == {"a", "f"}  # the ends
    assert rows.loc[rows["name"] == "f", "_gph_label_left"].item()  # near the edge


def test_ref_lines_on_both_axes_with_stats():
    spec = gph.scatter_chart(
        DF, x_value_format=",.0f",
        ref_lines=[gph.RefLine("mean", axis="x", label="Mean", show_value=True),
                   gph.RefLine("max", series="JP")],
        color="origin", **KW,
    ).to_dict()
    rules = [l for l in _layers(spec, "rule") if "_gph_ref" in str(l["encoding"])]
    values = [_data(spec, r)["_gph_ref"].iloc[0] for r in rules]
    assert values == [pytest.approx(DF["hp"].mean()), 32.0]
    text = next(l for l in _layers(spec, "text") if "_gph_ref" in str(l["encoding"]))
    assert _data(spec, text)["_gph_ref_text"].iloc[0] == "Mean: 138"


def test_line_chart_still_rejects_stats_on_x():
    df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=3), "value": [1, 2, 3]})
    with pytest.raises(ValueError, match="only apply to axis='y'"):
        gph.line_chart(df, ref_lines=[gph.RefLine("mean", axis="x")])


def test_column_names_with_dots_are_escaped():
    df = DF.rename(columns={"hp": "power.hp"})
    spec = gph.scatter_chart(df, x="power.hp", y="mpg").to_dict()
    assert _points(spec)["encoding"]["x"]["field"] == "power\\.hp"


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"color_scheme": "rainbow"}, "color_scheme"),
    ({"color": "origin", "color_scheme": "diverging"}, "numeric"),
    ({"show_labels": True}, "label"),
    ({"selection_name": "s", "brush_name": "s"}, "different"),
    ({"x_domain": (0,)}, "x_domain"),
    ({"size_range": (1, 2, 3)}, "size_range"),
])
def test_invalid_options_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        gph.scatter_chart(DF, **KW, **kwargs)


# ---------- Edge cases ----------

@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    DF.assign(mpg=np.nan),  # all NaN
    DF.assign(hp=["x", "50", None, 1, 2, 3]),  # text and numbers mixed
    pd.concat([DF, DF]),  # repeated rows (repeated index)
    DF.assign(mpg=5.0, hp=5.0, weight=1.0),  # all equal
    DF.assign(mpg=-DF["mpg"]),  # negatives
    DF.assign(origin=[None, "A", "A", "B", "B", "B"]),  # empty category
])
def test_edge_cases(df):
    spec = gph.scatter_chart(
        df, color="origin", size="weight", label="name", show_labels=True, max_labels=3,
        selection_name="sel", brush_name="brush", zoom=True, pan=True,
        x_domain=(0, None), tooltip_fields=["cyl"],
        ref_lines=[gph.RefLine("mean", label="Mean", show_value=True),
                   gph.RefLine("median", axis="x")],
        **KW,
    ).to_dict()
    assert spec["layer"]


def test_does_not_modify_input():
    before = DF.copy()
    gph.scatter_chart(DF, color="origin", size="weight", label="name", show_labels=True,
                      selection_name="sel", ref_lines=[gph.RefLine("mean")], **KW)
    pd.testing.assert_frame_equal(DF, before)


@pytest.mark.parametrize("kwargs", [
    {"color": "origin", "size": "weight", "selection_name": "sel", "brush_name": "b",
     "zoom": True, "pan": True, "label": "name", "show_labels": True,
     "ref_lines": [gph.RefLine("mean", axis="x", label="Mean", show_value=True)]},
    {"color": "change", "color_scheme": "diverging", "log_x": True, "x_domain": (10, None),
     "filled": False},
    {"color": "weight", "show_grid": False, "show_x_grid": False, "show_value_axis": False},
])
def test_compiles_in_vega_lite(kwargs):
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.scatter_chart(DF, **KW, **kwargs).to_dict())


@pytest.mark.parametrize(("kwargs", "expected"), [
    ({"color": "origin"}, None),  # the theme's categorical one: no scale
    ({"color": "origin", "palette": "set2"}, {"scheme": "set2"}),
    ({"color": "origin", "palette": ["#111", "#222"], "reverse_palette": True},
     {"range": ["#111", "#222"], "reverse": True}),
    ({"color": "weight", "palette": "viridis"}, {"scheme": "viridis"}),
    ({"color": "change", "color_scheme": "diverging"},
     {"range": "diverging", "domainMid": 0}),
    ({"color": "change", "color_scheme": "diverging", "palette": "redblue",
      "color_midpoint": 1}, {"scheme": "redblue", "domainMid": 1}),
])
def test_palette(kwargs, expected):
    spec = gph.scatter_chart(DF, **KW, **kwargs).to_dict()
    assert _scale(_points(spec)["encoding"]["color"]) == expected


@pytest.mark.parametrize(("palette", "reverse", "expected"), [
    # Without palette, the theme's: here a test one, like the one Streamlit sets from config.toml.
    # Japan is the 2nd category
    (None, False, "#00FF00"),
    (["#111111", "#222222", "#333333"], False, "#222222"),
    (["#111111", "#222222", "#333333"], True, "#222222"),
    (["#111111", "#222222", "#333333", "#444444"], True, "#333333"),
    ("set2", False, "#fc8d62"),  # Vega scheme: its 2nd color
])
def test_series_ref_line_takes_the_palette_color(palette, reverse, expected):
    # The line reads the color of its series from the scale when drawing (core.theme.scale_color)
    spec = gph.scatter_chart(
        DF, **KW, color="origin", palette=palette, reverse_palette=reverse,
        ref_lines=[gph.RefLine("mean", series="JP")],
    ).to_dict()
    spec["config"] = {"range": {"category": ["#FF0000", "#00FF00", "#0000FF"]}}
    svg = vlc.vegalite_to_svg(spec)
    rules = re.findall(r'<line[^>]*stroke="([^"]+)"[^>]*stroke-dasharray', svg)
    assert [c.lower() for c in rules] == [expected.lower()]


@pytest.mark.parametrize("palette", ["not-a-scheme", ["#fff"], 3])
def test_invalid_palette(palette):
    with pytest.raises(ValueError):
        gph.scatter_chart(DF, **KW, color="origin", palette=palette)
