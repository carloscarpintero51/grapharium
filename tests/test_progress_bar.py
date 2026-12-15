"""Smoke tests for progress_bar_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import theme

DF = pd.DataFrame({
    "category": ["Adoption", "Retention", "Activation"],
    "value": [0.74, 0.32, 1.15],
    "goal": [1.0, 0.5, 2.0],
    "icon": [":material/favorite:", None, "bolt"],
    "team": ["A", "B", "C"],
})


def _layers(spec: dict, kind: str) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == kind]


def _rows(spec: dict, layer: dict) -> list[dict]:
    return spec["datasets"][layer["data"]["name"]]


@pytest.mark.parametrize("kwargs", [
    {},
    {"style": "segments"},
    {"icon": "icon", "title": "KPIs", "selection_name": "sel"},
    {"style": "segments", "icon": "icon", "rounded": False, "segments": 10,
     "segment_width": 5, "bar_size": 12},
    {"max_value": "goal", "value_type": "value", "value_format": ",.0f",
     "tooltip_fields": ["team"]},
    {"show_label": False, "show_value": False, "color": "#5074EF", "width": 300},
    {"x_title": "KPI", "y_title": "Share", "progress_format": ".1%", "height": 300},
    {"style": "segments", "icon": "icon", "palette": "set2", "reverse_palette": True},
    {"palette": {"Retention": "#e76f51"}},
])
@pytest.mark.parametrize("df", [
    DF,
    DF.head(1),
    DF.iloc[:0],  # empty
    DF.assign(value=[np.nan, 0.5, np.nan]),
    DF.assign(category=["Same", "Same", "Same"]),  # repeated names
])
def test_builds_valid_spec(df, kwargs):
    gph.progress_bar_chart(df, **kwargs).to_dict()


@pytest.mark.parametrize("kwargs", [
    {}, {"style": "segments", "icon": "icon", "selection_name": "sel"},
    {"show_label": False, "show_value": False, "title": "Goal"},
])
@pytest.mark.parametrize("df", [DF, DF.iloc[:0]])
def test_compiles_in_vega_lite(df, kwargs):
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.progress_bar_chart(df, **kwargs).to_dict())


def test_input_not_modified():
    before = DF.copy()
    gph.progress_bar_chart(DF, icon="icon", max_value="goal")
    pd.testing.assert_frame_equal(DF, before)


def test_progress_is_clamped_but_label_is_real():
    spec = gph.progress_bar_chart(DF.assign(value=[0.74, -0.2, 1.15])).to_dict()
    _track, progress = _layers(spec, "rect")[:2]
    rows = _rows(spec, progress)
    assert [r["_gph_fill"] for r in rows] == [0.74, 1.0]  # without the negative row
    texts = [r["_gph_text"] for r in _rows(spec, _layers(spec, "text")[-1])]
    assert texts == ["74%", "−20%", "115%"]


def test_goal_column_and_value_label():
    spec = gph.progress_bar_chart(DF, max_value="goal", value_type="value",
                                  value_format=",.2f").to_dict()
    rows = _rows(spec, spec["layer"][0])
    assert [r["_gph_pct"] for r in rows] == pytest.approx([0.74, 0.64, 0.575])
    assert [r["_gph_text"] for r in rows] == ["0.74", "0.32", "1.15"]


def test_missing_values_show_dash():
    df = pd.DataFrame({"category": ["a", "b"], "value": [np.nan, 0.5], "goal": [1, 0]})
    spec = gph.progress_bar_chart(df, max_value="goal").to_dict()
    rows = _rows(spec, spec["layer"][0])
    assert [r["_gph_text"] for r in rows] == ["–", "–"]  # no value and a goal of 0
    assert [r["_gph_fill"] for r in rows] == [0, 0]


def test_segments_filled_by_center():
    spec = gph.progress_bar_chart(DF.head(1), style="segments", segments=10).to_dict()
    rest, filled = _layers(spec, "rule")
    assert len(_rows(spec, filled)) == 7  # centers 0.05 ... 0.65 <= 0.74
    assert len(_rows(spec, rest)) == 3


def test_colors_from_palette_or_fixed():
    spec = gph.progress_bar_chart(DF).to_dict()
    color = _layers(spec, "rect")[1]["encoding"]["color"]
    assert color["field"] == "category"
    assert color["scale"]["domain"] == ["Adoption", "Retention", "Activation"]
    assert "range" not in color["scale"]  # the theme's (Streamlit uses config.toml)

    spec = gph.progress_bar_chart(DF, color="#5074EF").to_dict()
    assert _layers(spec, "rect")[1]["encoding"]["color"] == {"value": "#5074EF"}
    assert _layers(spec, "rect")[0]["mark"]["color"] == theme.NEUTRAL


def test_color_wins_over_palette():
    spec = gph.progress_bar_chart(DF, color="#5074EF", palette="set2").to_dict()
    assert _layers(spec, "rect")[1]["encoding"]["color"] == {"value": "#5074EF"}


def test_palette_keeps_the_row_order_in_every_layer():
    """With "segments" and icons, all the color layers share domain and palette."""
    spec = gph.progress_bar_chart(DF.assign(icon="star"), style="segments", icon="icon",
                                  palette=["#111111", "#222222", "#333333"]).to_dict()
    scales = [l["encoding"]["color"]["scale"] for l in spec["layer"]
              if "field" in l.get("encoding", {}).get("color", {})]
    assert len(scales) == 3  # filled marks, square and glyph of the icon
    assert all(s == {"domain": ["Adoption", "Retention", "Activation"],
                     "range": ["#111111", "#222222", "#333333"]} for s in scales)


def test_text_is_mid_tone():
    spec = gph.progress_bar_chart(DF).to_dict()
    assert all(l["mark"]["color"] == theme.NEUTRAL for l in _layers(spec, "text"))


def test_icons_are_stripped_and_rows_without_icon_skipped():
    spec = gph.progress_bar_chart(DF, icon="icon").to_dict()
    glyph = next(l for l in _layers(spec, "text")
                 if l["mark"].get("font") == "Material Symbols Rounded")
    assert [r["_gph_icon"] for r in _rows(spec, glyph)] == ["favorite", "bolt"]


def test_header_parts_are_optional():
    spec = gph.progress_bar_chart(DF, show_label=False, show_value=False).to_dict()
    assert not _layers(spec, "text")
    assert spec["height"] == 3 * 10 + 2 * 24  # only bars and gaps


def test_height_grows_with_rows():
    one = gph.progress_bar_chart(DF.head(1)).to_dict()["height"]
    three = gph.progress_bar_chart(DF).to_dict()["height"]
    empty = gph.progress_bar_chart(DF.iloc[:0]).to_dict()["height"]
    assert three > one == empty


def test_selection_and_tooltip_on_top_layer():
    spec = gph.progress_bar_chart(DF, selection_name="sel", tooltip_fields=["team"]).to_dict()
    top = spec["layer"][-1]
    # Altair moves the parameters up to the root spec, with the layer that carries them in "views"
    assert "sel" in {p["name"] for p in spec["params"]}
    assert all(p["views"] == [top["name"]] for p in spec["params"])
    assert [t["field"] for t in top["encoding"]["tooltip"]][-1] == "team"


@pytest.mark.parametrize("kwargs", [
    {"style": "ticks"}, {"value_type": "both"}, {"segments": 0},
    {"segment_width": 0}, {"bar_size": 0}, {"max_value": 0}, {"max_value": np.nan},
])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        gph.progress_bar_chart(DF, **kwargs)
