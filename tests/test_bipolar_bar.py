"""Smoke tests for bipolar_bar_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import theme

DF = pd.DataFrame({
    "scale": ["Mind", "Energy", "Nature", "Tactics"],
    "left": ["Extraverted", "Intuitive", "Thinking", "Judging"],
    "right": ["Introverted", "Observant", "Feeling", "Prospecting"],
    "value": [0.67, 0.30, 0.50, 1.20],  # 1.20: outside the domain
    "note": ["a", "b", "c", "d"],
})


def _layers(spec: dict) -> list[dict]:
    """Layers of the spec, also those of nested layers."""
    out = []
    for layer in spec["layer"]:
        out += _layers(layer) if "layer" in layer else [layer]
    return out


def _data(spec: dict) -> pd.DataFrame:
    """Table of the chart (all the layers use the same one, in spec["datasets"])."""
    (rows,) = spec["datasets"].values()
    return pd.DataFrame(rows)


def _color_scale(spec: dict) -> dict:
    """Color scale: defined by the only layer that encodes the color channel."""
    (layer,) = [l for l in _layers(spec) if "color" in l.get("encoding", {})]
    return layer["encoding"]["color"]["scale"]


@pytest.mark.parametrize("kwargs", [
    {},
    {"selection_name": "sel"},
    {"color_scheme": "sequential"},
    {"color_scheme": "categorical"},
    {"palette": "redblue", "reverse_palette": True},
    {"palette": ["#1b9e77", "#eeeeee", "#d95f02"]},
    {"color_scheme": "categorical", "palette": "tableau10"},
    {"show_labels": False},
    {"label_mode": "value", "value_format": ",.1f", "percent_format": ".1%"},
    {"show_value_axis": True, "show_grid": True, "axis_format": ".0%"},
    {"tooltip_fields": ["note"], "x_title": "Trait", "y_title": "Score"},
    {"width": 500, "height": 300, "title": "T", "track_size": 6, "marker_size": 12},
])
def test_builds_and_compiles(kwargs):
    spec = gph.bipolar_bar_chart(DF, **kwargs).to_dict()
    assert spec["layer"]
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(spec)


def test_lean_pole_and_position():
    data = _data(gph.bipolar_bar_chart(DF).to_dict())
    assert data["_gph_lean"].round(2).tolist() == [0.67, 0.7, 0.5, 1.0]
    # Dominant pole; there is none at the exact center
    assert data["_gph_pole"].tolist() == ["Introverted", "Intuitive", "", "Prospecting"]
    assert data["_gph_leaning"].tolist() == [
        "67% Introverted", "70% Intuitive", "50%", "100% Prospecting",
    ]
    # Outside the domain: the marker goes to the end, the actual value is kept
    assert data["_gph_pos"].iloc[-1] == 1.0 and data["_gph_value"].iloc[-1] == 1.2
    # The label moves away from the ends
    assert data["_gph_label_at"].iloc[-1] < 1.0


def test_custom_domain():
    df = pd.DataFrame({"scale": ["Price"], "left": ["Cheap"], "right": ["Expensive"],
                       "value": [5.5]})
    spec = gph.bipolar_bar_chart(df, domain=(1, 7)).to_dict()
    data = _data(spec)
    assert data["_gph_lean"].round(2).tolist() == [0.75]
    assert data["_gph_pole"].tolist() == ["Expensive"]
    scale = _color_scale(spec)
    assert scale["domain"] == [1, 7] and scale["domainMid"] == 4


def test_repeated_rows_are_averaged_and_nan_dropped():
    df = pd.DataFrame({
        "scale": ["A", "A", "B", "B", None],
        "left": ["L", "L", "L2", "L2", "L3"],
        "right": ["R", "R", "R2", "R2", "R3"],
        "value": [0.2, 0.4, np.nan, 0.9, 0.5],
    })
    data = _data(gph.bipolar_bar_chart(df).to_dict())
    assert data["scale"].tolist() == ["A", "B"]
    assert data["_gph_value"].round(2).tolist() == [0.3, 0.9]


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    DF.assign(value=0.5),  # all at the center
])
def test_edge_cases(df):
    spec = gph.bipolar_bar_chart(df).to_dict()
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(spec)


def test_default_palette_is_theme_diverging():
    scale = _color_scale(gph.bipolar_bar_chart(DF).to_dict())
    assert scale["range"] == "diverging" and scale["domainMid"] == 0.5


@pytest.mark.parametrize(("kwargs", "expected"), [
    ({"color_scheme": "sequential"}, {"domain": [0, 1]}),
    ({"palette": "redblue"}, {"scheme": "redblue", "domainMid": 0.5}),
    ({"palette": ["#000000", "#ffffff"], "reverse_palette": True},
     {"range": ["#000000", "#ffffff"], "reverse": True}),
])
def test_palette_options(kwargs, expected):
    scale = _color_scale(gph.bipolar_bar_chart(DF, **kwargs).to_dict())
    assert expected.items() <= scale.items()


def test_categorical_colors_each_scale():
    spec = gph.bipolar_bar_chart(DF, color_scheme="categorical").to_dict()
    (layer,) = [l for l in _layers(spec) if "color" in l.get("encoding", {})]
    color = layer["encoding"]["color"]
    assert color["type"] == "nominal" and color["sort"] == DF["scale"].tolist()
    track = _layers(spec)[0]
    assert track["mark"]["fill"]["expr"].startswith("scale('color'")


def test_continuous_track_is_a_gradient_of_the_scale():
    track = _layers(gph.bipolar_bar_chart(DF).to_dict())[0]
    assert track["mark"]["fill"]["expr"].startswith("gradient('color'")


def test_poles_on_both_sides():
    spec = gph.bipolar_bar_chart(DF).to_dict()
    axes = [l["encoding"]["y"]["axis"] for l in _layers(spec)
            if "axis" in l.get("encoding", {}).get("y", {})]
    orients = {a["orient"] for a in axes}
    assert orients == {"left", "right"}
    left = next(a for a in axes if a["orient"] == "left")
    assert '"Extraverted"' in left["labelExpr"]
    assert spec["resolve"] == {"axis": {"y": "independent"}}


def test_label_texts():
    spec = gph.bipolar_bar_chart(DF, label_mode="value", value_format=",.1f").to_dict()
    texts = [l for l in _layers(spec) if l["mark"]["type"] == "text"]
    assert [t["encoding"]["text"].get("format") for t in texts] == [",.1f", None]
    no_labels = gph.bipolar_bar_chart(DF, show_labels=False).to_dict()
    assert all(l["mark"]["type"] != "text" for l in _layers(no_labels))


def test_marker_uses_theme_colors():
    spec = gph.bipolar_bar_chart(DF).to_dict()
    marker = next(l for l in _layers(spec) if l["mark"]["type"] == "point")
    assert marker["mark"]["fill"] == theme.HALO
    pole = [l for l in _layers(spec) if l["mark"]["type"] == "text"][1]
    assert pole["mark"]["color"] == theme.NEUTRAL


def test_auto_height():
    assert gph.bipolar_bar_chart(DF).to_dict()["height"] == 64 * 4
    assert gph.bipolar_bar_chart(DF.iloc[:1]).to_dict()["height"] == 80
    assert gph.bipolar_bar_chart(DF, height=500).to_dict()["height"] == 500


def test_selection_returns_scale():
    spec = gph.bipolar_bar_chart(DF, selection_name="sel").to_dict()
    # Altair moves the parameters of the layers up to the top level
    params = spec.get("params", []) + [p for l in _layers(spec) for p in l.get("params", [])]
    sel = next(p for p in params if p["name"] == "sel")
    assert sel["select"]["fields"] == ["scale"]


def test_does_not_modify_input():
    df = DF.copy()
    gph.bipolar_bar_chart(df, tooltip_fields=["note"])
    pd.testing.assert_frame_equal(df, DF)


@pytest.mark.parametrize("kwargs", [
    {"color_scheme": "rainbow"},
    {"label_mode": "both"},
    {"domain": (1, 1)},
    {"domain": (5, 1)},
    {"domain": ("a", "b")},
    {"palette": "not-a-scheme"},
])
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        gph.bipolar_bar_chart(DF, **kwargs)
