"""Smoke tests for linear_gauge_chart."""

import io
import itertools
import re

import numpy as np
import pytest

import grapharium as gph
from grapharium.core import theme


def _layers(spec: dict, kind: str) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == kind]


def _bars(spec: dict) -> list[dict]:
    """Rows of the stretches (track, progress or zones), of all the bar layers (those in the
    theme's color go in a separate layer). With a single layer (no value), Altair moves its data up
    to the top level of the spec."""
    rows = []
    for layer in _layers(spec, "bar"):
        data = layer.get("data", spec.get("data"))
        themed = layer["encoding"].get("color", {}).get("field") == theme.THEME_COLOR
        rows += [{**row, "_gph_fill": "theme"} if themed else row
                 for row in spec["datasets"][data["name"]]]
    return rows


def _color(layer: dict) -> str:
    """Color of a layer: the fixed one (in the encoding or the mark) or "theme" if it is the
    theme's (core.theme.theme_color)."""
    enc = layer.get("encoding", {}).get("color", {})
    if "value" in enc:
        return enc["value"]
    if enc.get("field") == theme.THEME_COLOR:
        return "theme"
    return layer["mark"].get("color", layer["mark"].get("fill"))


@pytest.mark.parametrize("kwargs", [
    {},
    {"value_format": "$,.2f", "axis_format": "$,.0f", "y_title": "Spent"},
    {"show_label": False},
    {"show_marker": False},
    {"show_value_axis": False, "show_grid": True},
    {"thresholds": (0.6, 0.85)},
    {"thresholds": (0.6, 0.85), "higher_is_better": True},
    {"thresholds": (0.5,), "zone_colors": ["#5074EF", "#9D9CFF"]},
    {"style": "zones"},
    {"style": "zones", "thresholds": (0.6, 0.85)},
    {"style": "zones", "thresholds": (-1, 0.5, 2), "zone_colors": ["#111111"] * 4},
    {"width": 300, "height": 120, "title": "Budget", "bar_size": 40, "rounded": False},
])
@pytest.mark.parametrize("value", [0.75, 1, 0, 1.15, -0.2, None, np.nan])
def test_builds_valid_spec(value, kwargs):
    gph.linear_gauge_chart(value, **kwargs).to_dict()


@pytest.mark.parametrize("value", [0.5, None])
@pytest.mark.parametrize("kwargs", [
    {}, {"style": "zones", "thresholds": (0.3, 0.7)}, {"rounded": False},
])
def test_compiles_in_vega_lite(value, kwargs):
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.linear_gauge_chart(value, **kwargs).to_dict())


def test_drawing_fits_its_box():
    # Vega enlarges the chart if something leaves its box: the dot, the needle or the label at the
    # ends of the range. Without an axis, to measure only the drawing
    vlc = pytest.importorskip("vl_convert")
    combos = itertools.product(
        [None, 0, 0.5, 1, 1.3], [None, (0.5, 0.8)], ["progress", "zones"],
        [True, False], [True, False], [6, 40],
    )
    for value, thresholds, style, label, rounded, bar_size in combos:
        spec = gph.linear_gauge_chart(
            value, thresholds=thresholds, style=style, show_label=label,
            rounded=rounded, bar_size=bar_size, width=300, value_format="$,.2f",
            show_value_axis=False,
        ).to_dict()
        # With the chart's "fit-x", Vega would shrink the view to hide an overflow; with "pad" the
        # chart grows and the test sees it
        spec["autosize"] = {"type": "pad"}
        svg = vlc.vegalite_to_svg(spec)
        width, height = (float(re.search(rf'{k}="([\d.]+)"', svg).group(1))
                         for k in ("width", "height"))
        pad = 10  # CHART_PADDING: 5 px per side
        assert (width, height) == pytest.approx((300 + pad, spec["height"] + pad), abs=0.5)


@pytest.mark.parametrize("style", ["progress", "zones"])
def test_sized_for_streamlit(style):
    # Without its own autosize, Streamlit sets "fit" and the axis sits on top of the bar. And if
    # Streamlit enlarges the view (full screen), everything stays at the top: the marks at fixed px
    # from the top and the axis moved up with a negative offset
    spec = gph.linear_gauge_chart(0.5, style=style).to_dict()
    assert spec["autosize"] == {"type": "fit-x", "contains": "padding"}
    for layer in spec["layer"]:
        mark = layer["mark"]
        if mark["type"] == "bar":
            assert mark["yOffset"]["expr"].endswith(" - height / 2")
            axis = layer["encoding"]["x"]["axis"]
            assert axis["offset"]["expr"] == f"{spec['height']} - height"
        else:
            assert 0 < mark["y"] < spec["height"]


@pytest.mark.parametrize("style", ["progress", "zones"])
def test_stays_on_top_when_stretched(style):
    # Streamlit's full screen: the view grows but the chart doesn't drop to the bottom
    vlc = pytest.importorskip("vl_convert")
    image = pytest.importorskip("PIL.Image")
    spec = gph.linear_gauge_chart(0.5, style=style, width=300).to_dict()
    spec["config"] = {"view": {"stroke": None}}
    height = spec["height"]
    tops = []
    for stretched in (height, 400):
        png = vlc.vegalite_to_png({**spec, "height": stretched}, scale=1)
        img = image.open(io.BytesIO(png)).convert("RGB")
        tops.append(np.asarray(img))
    # What the chart takes up with its height (view, axis and padding) doesn't move
    assert np.array_equal(tops[0], tops[1][: len(tops[0])])


def test_scale_is_the_range():
    spec = gph.linear_gauge_chart(9.5, 20, min_value=5).to_dict()
    scale = _layers(spec, "bar")[0]["encoding"]["x"]["scale"]
    assert scale == {"domain": [5.0, 20], "nice": False, "zero": False}


def test_progress_bar_is_clamped():
    track, bar = _bars(gph.linear_gauge_chart(1.3).to_dict())
    assert (track["_gph_start"], track["_gph_end"]) == (0.0, 1.0)
    assert bar["_gph_end"] == 1.0
    assert bar["_gph_value"] == 1.3  # the label and the tooltip, with the actual value


@pytest.mark.parametrize("value", [0, -0.5, None, np.nan])
def test_no_progress_bar_when_empty(value):
    assert len(_bars(gph.linear_gauge_chart(value).to_dict())) == 1  # only the track


def test_no_marker_nor_label_when_missing():
    spec = gph.linear_gauge_chart(None).to_dict()
    assert [l["mark"]["type"] for l in spec["layer"]] == ["bar"]


@pytest.mark.parametrize(("value", "higher_is_better", "expected"), [
    (0.3, False, theme.POSITIVE), (0.6, False, theme.WARNING),
    (0.95, False, theme.NEGATIVE),
    (0.3, True, theme.NEGATIVE), (0.95, True, theme.POSITIVE), (1.5, False, theme.NEGATIVE),
])
def test_traffic_light_colors_progress(value, higher_is_better, expected):
    spec = gph.linear_gauge_chart(value, thresholds=(0.6, 0.85),
                                  higher_is_better=higher_is_better).to_dict()
    track, bar = _bars(spec)
    assert track["_gph_fill"] == theme.NEUTRAL
    assert bar["_gph_fill"] == expected
    assert _color(_layers(spec, "point")[0]) == expected
    assert _color(_layers(spec, "text")[0]) == expected


def test_default_color_comes_from_theme():
    # Without a custom color, the progress, the dot and the value take the theme's; the track
    # doesn't
    spec = gph.linear_gauge_chart(0.5).to_dict()
    track, bar = _bars(spec)
    assert (track["_gph_fill"], bar["_gph_fill"]) == (theme.NEUTRAL, "theme")
    assert _color(_layers(spec, "point")[0]) == "theme"
    assert _color(_layers(spec, "text")[0]) == "theme"
    assert "tooltip" in _layers(spec, "text")[0]["encoding"]


def test_custom_color_is_fixed():
    spec = gph.linear_gauge_chart(0.5, color="#123456").to_dict()
    assert [row["_gph_fill"] for row in _bars(spec)] == [theme.NEUTRAL, "#123456"]
    assert len(_layers(spec, "bar")) == 1


def test_zones_paint_one_pill_with_a_gradient():
    # A single pill with one flat stretch per zone: two stops at each limit
    spec = gph.linear_gauge_chart(0.5, style="zones", thresholds=(0.6, 0.85),
                                  bar_size=20).to_dict()
    [layer] = _layers(spec, "bar")
    assert "color" not in layer["encoding"]
    stops = layer["mark"]["color"]["stops"]
    assert [s["offset"] for s in stops] == pytest.approx([0, 0.6, 0.6, 0.85, 0.85, 1])
    assert [s["color"] for s in stops] == [theme.POSITIVE] * 2 + [theme.WARNING] * 2 + [
        theme.NEGATIVE] * 2
    [row] = _bars(spec)
    assert (row["_gph_start"], row["_gph_end"]) == (0, 1)
    assert (row["_gph_radius_left"], row["_gph_radius_right"]) == (10, 10)
    assert len(_layers(spec, "rule")) == 2  # needle and its outline


def test_gradient_follows_the_range():
    spec = gph.linear_gauge_chart(10, 20, min_value=5, style="zones",
                                  thresholds=(8, 30)).to_dict()  # 30 is clipped to 20
    stops = _layers(spec, "bar")[0]["mark"]["color"]["stops"]
    assert [s["offset"] for s in stops] == pytest.approx([0, 0.2, 0.2, 1])


@pytest.mark.parametrize("thresholds", [(0.9, 0.99), (0.01, 0.5)])
def test_short_end_zone_keeps_the_pill(thresholds):
    # An end zone shorter than the radius: it used to be a separate bar whose radius Vega capped,
    # and the track lost its pill shape on that side. Without the marker, the outline of the track
    # is symmetric
    vlc = pytest.importorskip("vl_convert")
    image = pytest.importorskip("PIL.Image")
    spec = gph.linear_gauge_chart(0.5, style="zones", thresholds=thresholds, width=300,
                                  bar_size=30, show_marker=False, show_label=False,
                                  show_value_axis=False).to_dict()
    spec["config"] = {"view": {"stroke": None}}
    img = image.open(io.BytesIO(vlc.vegalite_to_png(spec, scale=1))).convert("L")
    drawn = np.asarray(img) < 200
    drawn = drawn[:, drawn.any(axis=0)]  # only the columns of the track
    assert np.array_equal(drawn[:, :20], drawn[:, ::-1][:, :20])


def test_short_progress_is_drawn_as_wide_as_its_corners():
    # Like the completed stretch of the Gantt: narrower than its two corners, Vega would cap their
    # radius and the progress wouldn't fit the track
    spec = gph.linear_gauge_chart(0.01, bar_size=20).to_dict()
    for layer in _layers(spec, "bar"):
        expr = layer["mark"]["x2Offset"]["expr"]
        assert expr.startswith("max(")
        assert "datum._gph_radius_left + datum._gph_radius_right" in expr


def test_single_zone_is_rounded_on_both_ends():
    rows = _bars(gph.linear_gauge_chart(0.5, style="zones", bar_size=20).to_dict())
    assert [(r["_gph_radius_left"], r["_gph_radius_right"]) for r in rows] == [(10, 10)]


def test_not_rounded():
    rows = _bars(gph.linear_gauge_chart(0.5, rounded=False).to_dict())
    assert all(r["_gph_radius_left"] == r["_gph_radius_right"] == 0 for r in rows)


def test_axis_title_and_tooltip_name():
    spec = gph.linear_gauge_chart(9.5, 20, min_value=5,
                                  y_title="Average of State Bottle Retail").to_dict()
    x = _layers(spec, "bar")[0]["encoding"]["x"]
    assert x["title"] == "Average of State Bottle Retail"
    assert x["axis"]["grid"] is False  # no grid by default
    tooltip = spec["layer"][0]["encoding"]["tooltip"]
    assert tooltip[0]["title"] == "Average of State Bottle Retail"


def test_height_grows_with_bar_size():
    small = gph.linear_gauge_chart(0.5, bar_size=10).to_dict()
    big = gph.linear_gauge_chart(0.5, bar_size=30).to_dict()
    assert big["height"] - small["height"] == 20


@pytest.mark.parametrize("kwargs", [
    {"bar_size": 0}, {"max_value": 0}, {"min_value": 2, "max_value": 1},
    {"style": "needle"}, {"thresholds": (0.8, 0.2)}, {"thresholds": (0.2, 0.5, 0.8)},
    {"zone_colors": ["#000000", "#ffffff"]},
])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        gph.linear_gauge_chart(0.5, **kwargs)
