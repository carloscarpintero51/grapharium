"""Smoke tests for dumbbell_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph

DF = pd.DataFrame({
    "variety": ["Glabron", "Glabron", "Trebi", "Trebi", "Velvet", "Velvet"],
    "year": ["1931", "1932", "1931", "1932", "1931", "1932"],
    "yield": [37.3, 29.4, 42.5, 36.3, 31.6, 34.5],
    "note": ["a", "b", "c", "d", "e", "f"],
})
KW = {"x": "variety", "y": "yield", "series": "year"}


def _points(spec: dict) -> dict:
    return next(l for l in spec["layer"] if l["mark"]["type"] == "point")


def _rule(spec: dict) -> dict:
    return next(l for l in spec["layer"] if l["mark"]["type"] == "rule")


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """Data of a layer (Altair moves it to spec["datasets"])."""
    return pd.DataFrame(spec["datasets"][layer["data"]["name"]])


@pytest.mark.parametrize("kwargs", [
    {},
    {"selection_name": "sel"},
    {"zoom": True, "pan": True},
    {"zoom": True, "selection_name": "sel", "show_labels": True},
    {"sort": "difference"},
    {"sort": "first", "zero": True},
    {"sort": "last", "show_labels": True, "point_size": 60, "point_shape": "diamond"},
    {"legend_highlight": False, "tooltip_fields": ["note"]},
    {"show_value_axis": False, "show_grid": False, "show_labels": True},
    {"width": 500, "height": 300, "title": "T", "x_title": "Variety", "y_title": "Yield",
     "value_format": ",.1f", "axis_format": ".2s"},
])
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_builds_valid_spec(kwargs, orientation):
    spec = gph.dumbbell_chart(DF, orientation=orientation, **KW, **kwargs).to_dict()
    assert spec["layer"]


def test_line_joins_low_and_high():
    spec = gph.dumbbell_chart(DF, **KW).to_dict()
    rows = _data(spec, _rule(spec))
    assert rows["variety"].tolist() == ["Glabron", "Trebi", "Velvet"]
    assert rows["_gph_lo"].tolist() == [29.4, 36.3, 31.6]
    assert rows["_gph_hi"].tolist() == [37.3, 42.5, 34.5]
    # Difference = last series (1932) - first (1931)
    assert rows["_gph_diff"].round(1).tolist() == [-7.9, -6.2, 2.9]


@pytest.mark.parametrize(("sort", "expected"), [
    ("input", ["Glabron", "Trebi", "Velvet"]),
    ("difference", ["Velvet", "Trebi", "Glabron"]),
    ("first", ["Trebi", "Glabron", "Velvet"]),
    ("last", ["Trebi", "Velvet", "Glabron"]),
])
def test_sort(sort, expected):
    spec = gph.dumbbell_chart(DF, sort=sort, **KW).to_dict()
    assert _points(spec)["encoding"]["y"]["sort"] == expected


def test_invalid_sort_raises():
    with pytest.raises(ValueError, match="sort"):
        gph.dumbbell_chart(DF, sort="alphabetical", **KW)


def test_label_sides():
    spec = gph.dumbbell_chart(DF, show_labels=True, **KW).to_dict()
    points = _data(spec, _points(spec))
    sides = dict(zip(zip(points["variety"], points["_gph_series"]), points["_gph_side"]))
    assert sides[("Glabron", "1931")] == "high" and sides[("Glabron", "1932")] == "low"
    assert sides[("Velvet", "1931")] == "low" and sides[("Velvet", "1932")] == "high"


def test_middle_points_have_no_label_side():
    df = pd.concat([DF, DF.iloc[:1].assign(year="1933", **{"yield": 33.0})])
    spec = gph.dumbbell_chart(df, show_labels=True, **KW).to_dict()
    points = _data(spec, _points(spec))
    glabron = points[points["variety"] == "Glabron"].set_index("_gph_series")["_gph_side"]
    assert glabron.to_dict() == {"1931": "high", "1932": "low", "1933": ""}


def test_domain_ignores_hover_strip():
    spec = gph.dumbbell_chart(DF, **KW).to_dict()
    low, high = _points(spec)["encoding"]["x"]["scale"]["domain"]
    assert 28 < low < 29.4 and 42.5 < high < 44  # data + a small margin
    strip = _data(spec, spec["layer"][-1])
    assert strip["_gph_ymin"].iloc[0] < -100 and strip["_gph_ymax"].iloc[0] > 100
    assert spec["layer"][-1]["mark"]["clip"] is True


def test_zero_includes_zero():
    spec = gph.dumbbell_chart(DF, zero=True, **KW).to_dict()
    low, _ = _points(spec)["encoding"]["x"]["scale"]["domain"]
    assert low == 0


def test_labels_widen_domain():
    plain = _points(gph.dumbbell_chart(DF, **KW).to_dict())["encoding"]["x"]["scale"]
    labeled = _points(gph.dumbbell_chart(DF, show_labels=True, **KW).to_dict())
    domain = labeled["encoding"]["x"]["scale"]["domain"]
    assert domain[0] < plain["domain"][0] and domain[1] > plain["domain"][1]


def test_zoom_only_on_value_axis():
    for orientation, channel in [("horizontal", "x"), ("vertical", "y")]:
        spec = gph.dumbbell_chart(DF, zoom=True, orientation=orientation, **KW).to_dict()
        interval = next(p for p in spec["params"] if p["select"]["type"] == "interval")
        assert interval["bind"] == "scales"
        assert interval["select"]["encodings"] == [channel]


def test_params_are_not_duplicated():
    spec = gph.dumbbell_chart(DF, selection_name="sel", zoom=True, **KW).to_dict()
    names = [p["name"] for p in spec["params"]]
    assert len(names) == len(set(names)) == 4  # hover, click, legend, zoom
    assert all(len(p["views"]) == 1 for p in spec["params"])


def test_difference_only_with_two_series():
    tooltip = gph.dumbbell_chart(DF, **KW).to_dict()["layer"][-1]["encoding"]["tooltip"]
    assert [t["title"] for t in tooltip] == ["variety", "1931", "1932", "Difference"]
    df = pd.concat([DF, DF.assign(year="1933")])
    tooltip = gph.dumbbell_chart(df, **KW).to_dict()["layer"][-1]["encoding"]["tooltip"]
    assert "Difference" not in [t["title"] for t in tooltip]


def test_missing_series_value_is_not_zero():
    df = DF.iloc[:5]  # Velvet lacks 1932
    spec = gph.dumbbell_chart(df, **KW).to_dict()
    rows = _data(spec, _rule(spec)).set_index("variety")
    assert pd.isna(rows.loc["Velvet", "_gph_v1"]) and pd.isna(rows.loc["Velvet", "_gph_diff"])


def test_horizontal_swaps_channels():
    spec = gph.dumbbell_chart(DF, **KW).to_dict()
    enc = _points(spec)["encoding"]
    assert enc["y"]["field"] == "variety" and enc["x"]["type"] == "quantitative"
    spec = gph.dumbbell_chart(DF, orientation="vertical", **KW).to_dict()
    enc = _points(spec)["encoding"]
    assert enc["x"]["field"] == "variety" and enc["y"]["type"] == "quantitative"


def test_dates_are_formatted():
    df = pd.DataFrame({
        "month": pd.to_datetime(["2026-01-01", "2026-01-01", "2026-02-01"]),
        "year": ["a", "b", "a"], "yield": [1.0, 2.0, 3.0],
    })
    spec = gph.dumbbell_chart(df, x="month", y="yield", series="year",
                              date_format="%b").to_dict()
    assert _data(spec, _rule(spec))["month"].tolist() == ["Jan", "Feb"]


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    DF.assign(**{"yield": np.nan}),  # all NaN
    pd.concat([DF, DF]),  # repeated rows
    DF.assign(**{"yield": 5.0}),  # all equal
    DF.assign(**{"yield": -DF["yield"]}),  # negatives
])
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_edge_cases(df, orientation):
    gph.dumbbell_chart(df, orientation=orientation, show_labels=True, sort="difference",
                       zero=True, tooltip_fields=["note"], **KW).to_dict()


def test_does_not_modify_input():
    before = DF.copy()
    gph.dumbbell_chart(DF, show_labels=True, sort="difference", tooltip_fields=["note"], **KW)
    pd.testing.assert_frame_equal(DF, before)


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_compiles_in_vega_lite(orientation):
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.dumbbell_chart(
        DF, orientation=orientation, selection_name="sel", zoom=True, pan=True,
        show_labels=True, **KW,
    ).to_dict())


# ---------- Shapes, line, colors, icons and references ----------

_FIRST = DF[DF["year"] == "1931"]
DF3 = pd.concat([DF, _FIRST.assign(year="total", **{"yield": _FIRST["yield"] + 1})])
FLAG = "https://i.allsvgicons.com/flag/de-4x3.svg"
SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 480">'
       '<path fill="#000" d="M0 0h640v160H0z"/></svg>')


def _layers(spec: dict, mark: str) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == mark]


@pytest.mark.parametrize("kwargs", [
    {"line_color": "direction", "line_width": 6},
    {"line_color": "gradient", "line_width": 6, "zoom": True},
    {"diverging": True},
    {"diverging": True, "line_color": "gradient", "palette": "redblue"},
    {"diverging": True, "line_color": "direction", "palette": ["#123456", "#abcdef"]},
    {"legend_position": "inline", "show_labels": True},
    {"show_labels": True, "label_mode": "difference"},
    {"point_shape": {"1931": "tick", "1932": "man"}, "point_size": {"1931": 250}},
    {"point_shape": "tick", "point_size": 250},
    {"point_shape": ":material/flight:"},
    {"point_shape": "M-1,0L1,0"},
    {"icons": {"Glabron": FLAG, "Trebi": "home", "Velvet": SVG}, "icon_size": 20},
    {"ref_lines": [gph.RefLine("mean", label="Mean"), {"value": 30, "label": "Target"}]},
    {"ref_lines": [gph.RefLine("median", series="1932")], "diverging": True},
])
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_builds_with_new_options(kwargs, orientation):
    spec = gph.dumbbell_chart(DF, orientation=orientation, selection_name="sel",
                              **KW, **kwargs).to_dict()
    assert spec["layer"]


@pytest.mark.parametrize("kwargs", [
    {"line_between": ("1931", "1932"), "line_color": "gradient", "diverging": True,
     "show_labels": True, "label_mode": "difference", "legend_position": "inline"},
    {"line_color": "direction", "point_shape": {"total": "tick"}},
])
def test_builds_with_three_series(kwargs):
    spec = gph.dumbbell_chart(DF3, **KW, **kwargs).to_dict()
    assert spec["layer"]


def test_line_between_joins_only_the_pair():
    spec = gph.dumbbell_chart(DF3, line_between=("1932", "1931"), **KW).to_dict()
    rows = _data(spec, _rule(spec)).set_index("variety")
    # The line goes between 1931 and 1932 (the total, +1 over 1931, is left out)
    assert rows.loc["Glabron", "_gph_hi"] == 37.3 and rows.loc["Glabron", "_gph_lo"] == 29.4
    # Difference = 1931 - 1932 (b - a)
    assert round(rows.loc["Glabron", "_gph_diff"], 1) == 7.9
    tooltip = spec["layer"][-1]["encoding"]["tooltip"]
    assert "Difference" in [t["title"] for t in tooltip]


def test_without_line_between_line_spans_all_series():
    spec = gph.dumbbell_chart(DF3, **KW).to_dict()
    rows = _data(spec, _rule(spec)).set_index("variety")
    assert rows.loc["Glabron", "_gph_hi"] == pytest.approx(38.3)  # the total


def test_line_between_validates_series():
    with pytest.raises(ValueError, match="line_between"):
        gph.dumbbell_chart(DF, line_between=("1931", "2000"), **KW)
    with pytest.raises(ValueError, match="line_between"):
        gph.dumbbell_chart(DF, line_between=("1931", "1931"), **KW)
    with pytest.raises(ValueError, match="line_between"):
        gph.dumbbell_chart(DF, line_between="1931", **KW)


def test_direction_colors_line_by_its_high_end():
    spec = gph.dumbbell_chart(DF, line_color="direction", **KW).to_dict()
    rule = _rule(spec)
    assert rule["encoding"]["color"]["field"] == "_gph_hi_key"
    rows = _data(spec, rule).set_index("variety")
    # Glabron decreases (37.3 -> 29.4): color of 1931; Velvet increases: color of 1932
    assert rows.loc["Glabron", "_gph_hi_key"] == "1931"
    assert rows.loc["Velvet", "_gph_hi_key"] == "1932"


def test_gradient_reads_the_color_scale():
    spec = gph.dumbbell_chart(DF, line_color="gradient", line_width=6, **KW).to_dict()
    bar = next(l for l in _layers(spec, "bar") if "fill" in l["mark"])
    expr = bar["mark"]["fill"]["expr"]
    assert "scale('color', datum._gph_lo_key)" in expr
    assert "scale('color', datum._gph_hi_key)" in expr
    assert bar["mark"]["height"] == 6
    spec = gph.dumbbell_chart(DF, line_color="gradient", orientation="vertical",
                              **KW).to_dict()
    bar = next(l for l in _layers(spec, "bar") if "fill" in l["mark"])
    assert "y1: 1, y2: 0" in bar["mark"]["fill"]["expr"] and "width" in bar["mark"]


def test_diverging_uses_series_position_and_inline_legend():
    spec = gph.dumbbell_chart(DF3, diverging=True, line_color="gradient", **KW).to_dict()
    color = _points(spec)["encoding"]["color"]
    # The middle series (1 of 0..2) goes in gray; the rest, from the diverging scale
    assert color["condition"]["value"] == gph.core.theme.NEUTRAL
    assert color["field"] == "_gph_index" and color["type"] == "quantitative"
    assert color["scale"]["range"] == "diverging"
    assert color["scale"]["domain"] == [0, 2] and color["scale"]["domainMid"] == 1
    assert color["legend"] is None
    names = [l for l in _layers(spec, "text")
             if l["encoding"]["text"]["field"] == "_gph_series"]
    assert len(names) == 1  # "inline" legend
    assert not any(p.get("bind") == "legend" for p in spec["params"])
    bar = next(l for l in _layers(spec, "bar") if "fill" in l["mark"])
    assert f"'{gph.core.theme.NEUTRAL}'" in bar["mark"]["fill"]["expr"]


def test_diverging_rejects_palette_dict():
    with pytest.raises(ValueError, match="diverging"):
        gph.dumbbell_chart(DF, diverging=True, palette={"1931": "#000000"}, **KW)


def test_inline_legend_sits_on_first_row():
    spec = gph.dumbbell_chart(DF, legend_position="inline", sort="last", **KW).to_dict()
    names = next(l for l in _layers(spec, "text")
                 if l["encoding"]["text"]["field"] == "_gph_series")
    rows = _data(spec, names)
    assert rows["variety"].tolist() == ["Trebi", "Trebi"]  # the first row (sort="last")
    assert _points(spec)["encoding"]["color"]["legend"] is None


def test_difference_labels_are_signed_next_to_second_series():
    spec = gph.dumbbell_chart(DF, show_labels=True, label_mode="difference",
                              value_format=",.1f", **KW).to_dict()
    texts = _layers(spec, "text")
    assert len(texts) == 2 and all(t["encoding"]["text"]["field"] == "_gph_diff"
                                   for t in texts)
    assert texts[0]["encoding"]["text"]["format"] == "+,.1f"
    assert texts[0]["encoding"]["x"]["field"] == "_gph_end"
    rows = _data(spec, texts[0]).set_index("variety")
    assert rows.loc["Glabron", "_gph_diff_side"] == "low"  # it decreases: on the left
    assert rows.loc["Velvet", "_gph_diff_side"] == "high"


@pytest.mark.parametrize(("fmt", "signed"), [
    (",.2f", "+,.2f"), ("$,.0f", "+$,.0f"), (".1%", "+.1%"), ("+.1f", "+.1f"),
    ("(.2f", "(.2f"), ("*>8.1f", "*>+8.1f"),
])
def test_signed_format(fmt, signed):
    from grapharium.ranking.dumbbell import _signed
    assert _signed(fmt) == signed


def test_shapes_and_sizes_per_series():
    spec = gph.dumbbell_chart(DF, point_shape={"1931": "tick", "1932": "woman"},
                              point_size={"1932": 300}, **KW).to_dict()
    enc = _points(spec)["encoding"]
    shapes = enc["shape"]["scale"]["range"]
    assert shapes[0] == "M-0.1,-1H0.1V1H-0.1Z"  # vertical tick when horizontal
    assert shapes[1].startswith("M")  # Material silhouette
    assert enc["size"]["scale"] == {"type": "ordinal", "domain": ["1931", "1932"],
                                    "range": [100, 300]}
    assert enc["color"]["scale"]["domain"] == enc["shape"]["scale"]["domain"]


def test_shapes_merge_into_one_legend():
    vlc = pytest.importorskip("vl_convert")
    chart = gph.dumbbell_chart(DF, point_shape={"1931": "tick"}, **KW)
    assert len(vlc.vegalite_to_vega(chart.to_dict())["legends"]) == 1


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"point_shape": "hexagon"}, "point_shape"),
    ({"point_shape": {"1931": ""}}, "point_shape"),
    ({"point_size": {"1931": 0}}, "point_size"),
    ({"line_color": "red"}, "line_color"),
    ({"legend_position": "bottom"}, "legend_position"),
    ({"label_mode": "both"}, "label_mode"),
    ({"icons": {"Glabron": "not-an-icon"}}, "icon"),
])
def test_invalid_options_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        gph.dumbbell_chart(DF, **KW, **kwargs)


def test_icons_sit_between_labels_and_plot():
    spec = gph.dumbbell_chart(DF, icons={"Glabron": FLAG, "Trebi": "home"},
                              icon_size=20, **KW).to_dict()
    assert _points(spec)["encoding"]["y"]["axis"]["labelPadding"] == 30
    image = _layers(spec, "image")[0]
    assert _data(spec, image)["_gph_icon_url"].tolist() == [FLAG]
    assert image["encoding"]["x"] == {"value": -14}
    silhouette = [l for l in _layers(spec, "point") if "shape" in l["mark"]
                  and l["mark"]["shape"].startswith("M")]
    assert len(silhouette) == 1
    assert _data(spec, silhouette[0])["variety"].tolist() == ["Trebi"]
    spec = gph.dumbbell_chart(DF, icons={"Glabron": FLAG}, orientation="vertical",
                              **KW).to_dict()
    assert _layers(spec, "image")[0]["encoding"]["y"] == {"value": {"expr": "height + 13"}}


def test_ref_lines_go_on_the_value_axis():
    spec = gph.dumbbell_chart(DF, ref_lines=[gph.RefLine(50, label="Target")], **KW).to_dict()
    rule = [l for l in _rule_layers(spec) if "_gph_ref" in str(l["encoding"])][0]
    assert rule["encoding"]["x"]["field"] == "_gph_ref"
    low, high = _points(spec)["encoding"]["x"]["scale"]["domain"]
    assert high > 50  # the domain includes a fixed value outside the data
    spec = gph.dumbbell_chart(DF, ref_lines=[{"value": "mean"}], orientation="vertical",
                              **KW).to_dict()
    rule = [l for l in _rule_layers(spec) if "_gph_ref" in str(l["encoding"])][0]
    assert rule["encoding"]["y"]["field"] == "_gph_ref"


def _rule_layers(spec: dict) -> list[dict]:
    return _layers(spec, "rule")


@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_new_options_compile_in_vega_lite(orientation):
    vlc = pytest.importorskip("vl_convert")
    for kwargs in [
        {"line_color": "gradient", "diverging": True, "legend_position": "inline",
         "show_labels": True, "label_mode": "difference",
         "ref_lines": [gph.RefLine("mean", series="1932", label="Mean")]},
        {"line_color": "direction", "point_shape": {"1931": "tick", "1932": "man"},
         "point_size": {"1931": 250}, "icons": {"Glabron": SVG, "Trebi": "home"}},
    ]:
        vlc.vegalite_to_vega(gph.dumbbell_chart(
            DF3, orientation=orientation, selection_name="sel", zoom=True, **KW, **kwargs,
        ).to_dict())


@pytest.mark.parametrize("df", [DF.iloc[:0], DF.iloc[:1], DF.assign(**{"yield": np.nan})])
def test_edge_cases_with_new_options(df):
    gph.dumbbell_chart(
        df, line_color="gradient", diverging=True, show_labels=True,
        label_mode="difference", legend_position="inline", icons={"Glabron": "home"},
        point_shape={"1931": "tick"}, point_size={"1931": 200},
        ref_lines=[gph.RefLine("mean")], **KW,
    ).to_dict()
