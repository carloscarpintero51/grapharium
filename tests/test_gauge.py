"""Smoke tests for gauge_chart."""

import itertools
import math
import re

import numpy as np
import pytest

import grapharium as gph
from grapharium.core import theme


def _layers(spec: dict, kind: str) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == kind]


def _marks(spec: dict, kind: str) -> list[dict]:
    return [l["mark"] for l in _layers(spec, kind)]


def _color(layer: dict) -> str:
    """Color of a layer: the fixed one (in the encoding or the mark) or "theme" if it is the
    theme's (core.theme.theme_color)."""
    enc = layer.get("encoding", {}).get("color", {})
    if "value" in enc:
        return enc["value"]
    if enc.get("field") == theme.THEME_COLOR:
        return "theme"
    return layer["mark"].get("color", layer["mark"].get("fill"))


def _colors(spec: dict, kind: str) -> list[str]:
    return [_color(l) for l in _layers(spec, kind)]


def _fills(spec: dict) -> list[str]:
    return _colors(spec, "arc")


@pytest.mark.parametrize("kwargs", [
    {},
    {"value_format": "$,.2f", "y_title": "Spent"},
    {"show_label": False},
    {"show_max": False},
    {"label_type": "icon", "icon": ":material/savings:"},
    {"show_marker": False},
    {"show_marker_label": True},
    {"thresholds": (0.6, 0.85)},
    {"thresholds": (0.6, 0.85), "higher_is_better": True},
    {"thresholds": (0.5,), "zone_colors": ["#5074EF", "#9D9CFF"]},
    {"style": "zones"},
    {"style": "zones", "thresholds": (0.6, 0.85), "show_marker_label": True},
    {"style": "zones", "thresholds": (-1, 0.5, 2), "zone_colors": ["#111111"] * 4},
    {"width": 160, "height": 200, "title": "Budget", "thickness": 0.5, "rounded": False},
])
@pytest.mark.parametrize("value", [0.75, 1, 0, 1.15, -0.2, None, np.nan])
def test_builds_valid_spec(value, kwargs):
    spec = gph.gauge_chart(value, **kwargs).to_dict()
    assert spec["width"] == kwargs.get("width", 240)


@pytest.mark.parametrize("value", [0.5, None])
@pytest.mark.parametrize("kwargs", [
    {}, {"label_type": "icon", "icon": "savings"},
    {"style": "zones", "thresholds": (0.3, 0.7), "show_marker_label": True},
])
def test_compiles_in_vega_lite(value, kwargs):
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.gauge_chart(value, **kwargs).to_dict())


def test_numpy_inputs_render():
    # pandas inputs (np.float64): their repr must not end up in a Vega expression. vegalite_to_vega
    # doesn't parse the expressions; the SVG does run them
    vlc = pytest.importorskip("vl_convert")
    chart = gph.gauge_chart(np.float64(80), np.float64(100), style="zones",
                            thresholds=(np.float64(60), np.float64(85)),
                            show_marker_label=True)
    assert "np." not in str(chart.to_dict())
    vlc.vegalite_to_svg(chart.to_dict())


def test_drawing_fits_its_box():
    # Vega enlarges the chart if something leaves its box (and in Streamlit the gauge would be
    # misplaced). It is drawn as SVG and compared with the requested size
    vlc = pytest.importorskip("vl_convert")
    combos = itertools.product(
        [None, 0, 0.01, 0.5, 0.8, 1, 1.3], [None, (0.5, 0.8), (0.0, 1.0)],
        [0.05, 0.5], ["progress", "zones"], [False, True], [True, False],
    )
    for value, thresholds, thickness, style, marker_label, rounded in combos:
        spec = gph.gauge_chart(
            value, thresholds=thresholds, thickness=thickness, style=style,
            show_marker_label=marker_label, rounded=rounded, value_format=".0%",
        ).to_dict()
        svg = vlc.vegalite_to_svg(spec)
        width, height = (float(re.search(rf'{k}="([\d.]+)"', svg).group(1))
                         for k in ("width", "height"))
        assert (width, height) == pytest.approx((spec["width"], spec["height"]), abs=1)


def test_progress_arc_is_clamped():
    track, arc = _marks(gph.gauge_chart(1.3).to_dict(), "arc")
    assert arc["theta2"] - arc["theta"] == pytest.approx(math.pi)  # full, no more
    assert track["theta2"] - track["theta"] == pytest.approx(math.pi)
    track, arc = _marks(gph.gauge_chart(300, 1200, min_value=0).to_dict(), "arc")
    assert arc["theta2"] - arc["theta"] == pytest.approx(math.pi / 4)


@pytest.mark.parametrize("value", [0, -0.5, None, np.nan])
def test_no_progress_arc_when_empty(value):
    assert len(_marks(gph.gauge_chart(value, show_marker=False).to_dict(), "arc")) == 1


def test_no_marker_when_missing():
    spec = gph.gauge_chart(None, show_marker_label=True).to_dict()
    assert not _marks(spec, "point")
    assert [m.get("text") for m in _marks(spec, "text")] == [None, "–"]  # max. and "–"


def test_label_shows_real_value_and_max():
    spec = gph.gauge_chart(1300, 1200, value_format="$,.0f").to_dict()
    row = spec["datasets"][spec["data"]["name"]][0]
    assert row["_gph_value"] == 1300
    assert row["_gph_sub"] == "of $1,200"
    # Without a custom color, the theme's (the first one of the categorical palette)
    assert _colors(spec, "text")[-1] == "theme"
    assert _colors(spec, "arc")[1] == "theme"
    assert _colors(spec, "point")[0] == "theme"


def test_custom_color_is_fixed():
    spec = gph.gauge_chart(0.5, color="#123456").to_dict()
    assert _colors(spec, "arc")[1] == "#123456"
    assert _colors(spec, "text")[-1] == "#123456"


def test_theme_color_does_not_leak_into_tooltips():
    # Each layer with the theme's color has an explicit tooltip: otherwise, Streamlit would show
    # the internal column of the color
    spec = gph.gauge_chart(0.5).to_dict()
    for layer in spec["layer"]:
        if _color(layer) == "theme":
            assert "tooltip" in layer["encoding"]


def test_icon_label_moves_value_below():
    spec = gph.gauge_chart(0.5, value_format=".0%", label_type="icon",
                           icon=":material/savings:").to_dict()
    assert spec["datasets"][spec["data"]["name"]][0]["_gph_sub"] == "50% of 100%"
    icon = _marks(spec, "text")[-1]
    assert icon["text"] == "savings"
    assert icon["font"] == "Material Symbols Rounded"


@pytest.mark.parametrize(("value", "higher_is_better", "expected"), [
    (0.3, False, theme.POSITIVE), (0.6, False, theme.WARNING), (0.95, False, theme.NEGATIVE),
    (0.3, True, theme.NEGATIVE), (0.95, True, theme.POSITIVE),
    (1.5, False, theme.NEGATIVE), (-1, False, theme.POSITIVE),  # out of range
])
def test_traffic_light_colors_progress(value, higher_is_better, expected):
    spec = gph.gauge_chart(value, thresholds=(0.6, 0.85),
                           higher_is_better=higher_is_better).to_dict()
    arcs = _fills(spec)
    track, arc = arcs[:2] if value > 0 else (arcs[0], None)
    assert track == theme.NEUTRAL
    if arc:
        assert arc == expected
    assert _colors(spec, "point")[0] == expected
    assert _colors(spec, "text")[-1] == expected


def test_zones_paint_the_track():
    spec = gph.gauge_chart(0.5, style="zones", thresholds=(0.6, 0.85)).to_dict()
    zone_colors = {theme.POSITIVE, theme.WARNING, theme.NEGATIVE}
    assert set(_fills(spec)) == zone_colors | {theme.HALO, theme.TEXT_ON_LIGHT_FILL}
    assert theme.NEUTRAL not in _fills(spec)  # no gray track


def test_zones_outside_range_are_dropped():
    spec = gph.gauge_chart(0.5, style="zones", thresholds=(-1, 2), rounded=False,
                           zone_colors=["#000001", "#000002", "#000003"]).to_dict()
    assert "#000002" in _fills(spec)
    assert not {"#000001", "#000003"} & set(_fills(spec))


def test_threshold_starts_next_zone():
    spec = gph.gauge_chart(0.6, thresholds=(0.6, 0.85)).to_dict()
    assert _fills(spec)[1] == theme.WARNING


def test_rounded_zones_have_rounded_ends_only():
    spec = gph.gauge_chart(0.5, style="zones", thresholds=(0.6, 0.85),
                           show_marker=False).to_dict()
    radii = [m["cornerRadius"] for m in _marks(spec, "arc")]
    assert radii == [999, 999, 0, 0, 0]  # two caps and three straight stretches


def test_no_marker_label_by_default():
    spec = gph.gauge_chart(0.5).to_dict()
    assert len(_marks(spec, "text")) == 2  # maximum and value


def test_marker_label_reserves_room():
    plain = gph.gauge_chart(0.5).to_dict()
    labeled = gph.gauge_chart(0.5, show_marker_label=True).to_dict()
    assert labeled["height"] > plain["height"]


@pytest.mark.parametrize("kwargs", [
    {"thickness": 0}, {"thickness": 0.6}, {"label_type": "icon"},
    {"max_value": 0}, {"min_value": 2, "max_value": 1}, {"style": "needle"},
    {"thresholds": (0.8, 0.2)}, {"thresholds": (0.2, np.nan)},
    {"thresholds": (0.2, 0.5, 0.8)},  # more than 2 limits without colors
    {"thresholds": (0.5,), "zone_colors": ["#000000"]},
    {"zone_colors": ["#000000", "#ffffff"]},  # colors without limits
])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        gph.gauge_chart(0.5, **kwargs)
