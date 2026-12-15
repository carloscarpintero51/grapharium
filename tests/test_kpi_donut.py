"""Smoke tests for kpi_donut_chart."""

import math

import numpy as np
import pytest

import grapharium as gph
from grapharium.core import theme


def _marks(spec: dict, kind: str) -> list[dict]:
    return [l["mark"] for l in spec["layer"] if l["mark"]["type"] == kind]


@pytest.mark.parametrize("kwargs", [
    {},
    {"value_format": ".1%", "y_title": "Savings"},
    {"show_label": False},
    {"label_type": "icon", "icon": ":material/sports_score:"},
    {"label_type": "icon", "icon": "savings"},
    {"size": 140, "title": "Goal", "thickness": 1, "rounded": False, "color": "#a9a8a8"},
])
@pytest.mark.parametrize("value", [0.75, 1, 0, 1.15, -0.2, 3, None, np.nan])
def test_builds_valid_spec(value, kwargs):
    spec = gph.kpi_donut_chart(value, **kwargs).to_dict()
    assert spec["width"] == spec["height"]


@pytest.mark.parametrize("value", [0.5, None])
@pytest.mark.parametrize("kwargs", [{}, {"label_type": "icon", "icon": "savings"}])
def test_compiles_in_vega_lite(value, kwargs):
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.kpi_donut_chart(value, **kwargs).to_dict())


@pytest.mark.parametrize(("value", "end"), [
    (0.75, 1.5 * math.pi), (1.15, 2 * math.pi), (1, 2 * math.pi),
])
def test_progress_arc_is_clamped(value, end):
    track, arc = _marks(gph.kpi_donut_chart(value).to_dict(), "arc")
    assert arc["theta2"] == pytest.approx(end)
    assert track["theta2"] == pytest.approx(2 * math.pi)


@pytest.mark.parametrize("value", [0, -0.5, None, np.nan])
def test_no_progress_arc_when_empty(value):
    assert len(_marks(gph.kpi_donut_chart(value).to_dict(), "arc")) == 1  # only the background


def test_label_shows_real_value():
    spec = gph.kpi_donut_chart(1.15, value_format=".1%").to_dict()
    text = next(l for l in spec["layer"] if l["mark"]["type"] == "text")
    assert text["encoding"]["text"]["format"] == ".1%"
    assert spec["datasets"][spec["data"]["name"]][0]["_gph_value"] == 1.15


def test_missing_value_shows_dash():
    assert _marks(gph.kpi_donut_chart(None).to_dict(), "text")[0]["text"] == "–"


def test_icon_name_is_stripped():
    spec = gph.kpi_donut_chart(0.5, label_type="icon", icon=":material/savings:").to_dict()
    mark = _marks(spec, "text")[0]
    assert mark["text"] == "savings"
    assert mark["font"] == "Material Symbols Rounded"


def test_colors_come_from_theme():
    # The progress and the text, in the first color of the theme's palette (Vega sets it through a
    # scale, so in Streamlit it is the one in config.toml)
    spec = gph.kpi_donut_chart(0.5).to_dict()
    track, arc, text = spec["layer"]
    assert track["mark"]["color"] == theme.NEUTRAL
    for layer in (arc, text):
        assert layer["encoding"]["color"] == {"field": theme.THEME_COLOR, "type": "nominal",
                                              "legend": None}
    assert "tooltip" in text["encoding"]  # otherwise, Streamlit would show the column


def test_custom_color_is_fixed():
    _, arc, text = gph.kpi_donut_chart(0.5, color="#123456").to_dict()["layer"]
    assert arc["encoding"]["color"] == text["encoding"]["color"] == {"value": "#123456"}


def test_no_label():
    assert not _marks(gph.kpi_donut_chart(0.5, show_label=False).to_dict(), "text")


@pytest.mark.parametrize("kwargs", [
    {"thickness": 0}, {"thickness": 1.2}, {"label_type": "icon"},
])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        gph.kpi_donut_chart(0.5, **kwargs)
