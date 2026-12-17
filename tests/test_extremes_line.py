"""Smoke tests for extremes_line_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core.theme import NEGATIVE, POSITIVE

DF = pd.DataFrame({
    "date": pd.date_range("2026-01-01", periods=6, freq="MS"),
    "balance": [100.0, 80.0, 150.0, 140.0, 60.0, 90.0],
    "note": list("abcdef"),
})
KW = {"x": "date", "y": "balance"}


def _layers(spec: dict, mark: str) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == mark]


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """Data of a layer (Altair moves it to spec["datasets"])."""
    return pd.DataFrame(spec["datasets"][layer["data"]["name"]])


def _extreme_texts(spec: dict) -> dict[str, list[float]]:
    """Value of the texts of the maximum and the minimum, by color."""
    texts = [l for l in _layers(spec, "text") if l["mark"].get("fontWeight") == "bold"]
    return {l["mark"]["color"]: _data(spec, l)["balance"].tolist() for l in texts}


def _jump_labels(spec: dict) -> list[float]:
    texts = [l for l in _layers(spec, "text") if "fontWeight" not in l["mark"]]
    return sorted(v for l in texts for v in _data(spec, l)["balance"])


@pytest.mark.parametrize("kwargs", [
    {},
    {"selection_name": "sel"},
    {"zoom": True, "pan": True},
    {"zoom": True, "selection_name": "sel", "max_labels": 2},
    {"max_labels": None},
    {"show_extremes": False, "max_labels": 3},
    {"auto_scale_y": False, "color_floor": 0},
    {"show_value_axis": False, "show_grid": False},
    {"tooltip_fields": ["note"], "line_width": 3},
    {"palette": "viridis", "reverse_palette": True, "zoom": True},
    {"width": 500, "height": 300, "title": "T", "x_title": "Date", "y_title": "Balance",
     "value_format": "$,.2f", "axis_format": "$.2s", "date_format": "%b %Y",
     "x_axis_format": "%b"},
])
def test_builds_valid_spec(kwargs):
    spec = gph.extremes_line_chart(DF, **KW, **kwargs).to_dict()
    assert spec["layer"]


@pytest.mark.parametrize("kwargs", [{}, {"zoom": True, "selection_name": "sel",
                                        "max_labels": None}])
def test_compiles_in_vega_lite(kwargs):
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.extremes_line_chart(DF, **KW, **kwargs).to_dict())


def test_marks_max_and_min():
    spec = gph.extremes_line_chart(DF, **KW).to_dict()
    assert _extreme_texts(spec) == {POSITIVE: [150.0], NEGATIVE: [60.0]}
    shapes = {l["mark"].get("shape") for l in _layers(spec, "point")}
    assert {"triangle-up", "triangle-down"} <= shapes


def test_show_extremes_false_hides_them():
    spec = gph.extremes_line_chart(DF, show_extremes=False, **KW).to_dict()
    assert _extreme_texts(spec) == {}


def test_max_labels_picks_the_biggest_jumps():
    # Changes: -20, +70, -10, -80, +30. The two largest fall on 150 (maximum) and 60 (minimum),
    # which already have their text: they aren't repeated
    spec = gph.extremes_line_chart(DF, max_labels=3, **KW).to_dict()
    assert _jump_labels(spec) == [90.0]
    assert _jump_labels(gph.extremes_line_chart(DF, **KW).to_dict()) == []  # 0 = none
    every = gph.extremes_line_chart(DF, max_labels=None, **KW).to_dict()
    assert _jump_labels(every) == [80.0, 90.0, 100.0, 140.0]


def test_line_is_one_segment_per_pair_of_points():
    spec = gph.extremes_line_chart(DF, **KW).to_dict()
    rules = _data(spec, _layers(spec, "rule")[0])
    assert len(rules) == len(DF) - 1
    assert rules["_gph_segment"].tolist()[0] == 90.0  # mean of 100 and 80


def test_nan_breaks_the_line_and_isolated_point_is_drawn():
    df = DF.assign(balance=[100.0, np.nan, 150.0, np.nan, 60.0, 90.0])
    spec = gph.extremes_line_chart(df, **KW).to_dict()
    rules = _data(spec, _layers(spec, "rule")[0])
    assert len(rules) == 1  # only 60 -> 90: the other stretches touch a NaN
    isolated = [l for l in _layers(spec, "point") if l["mark"].get("size") == 30]
    assert _data(spec, isolated[0])["balance"].tolist() == [100.0, 150.0]


def test_duplicates_are_averaged_and_sorted():
    df = pd.concat([DF, DF.assign(balance=DF["balance"] + 10)]).iloc[::-1]
    spec = gph.extremes_line_chart(df, **KW).to_dict()
    rules = _data(spec, _layers(spec, "rule")[0])
    assert rules["balance"].tolist() == [105.0, 85.0, 155.0, 145.0, 65.0]


def test_does_not_modify_df():
    df = DF.copy()
    gph.extremes_line_chart(df, selection_name="sel", tooltip_fields=["note"], **KW)
    pd.testing.assert_frame_equal(df, DF)


@pytest.mark.parametrize("df", [
    DF.iloc[:0],
    DF.iloc[:1],
    DF.assign(balance=np.nan),
    DF.assign(balance=5.0),
])
def test_robust_data(df):
    spec = gph.extremes_line_chart(df, max_labels=None, **KW).to_dict()
    assert spec["layer"]


def test_flat_series_marks_only_the_max():
    spec = gph.extremes_line_chart(DF.assign(balance=5.0), **KW).to_dict()
    assert _extreme_texts(spec) == {POSITIVE: [5.0]}


def test_color_floor_lowers_the_color_domain():
    spec = gph.extremes_line_chart(DF, color_floor=0.5, **KW).to_dict()
    scale = _layers(spec, "rule")[0]["encoding"]["color"]["scale"]
    assert scale == {"domain": [-30.0, 150.0]}  # 60 - (150 - 60) * 0.5 / 0.5
    assert "range" not in scale  # the theme sets the palette (Streamlit's or the package's)
    full = gph.extremes_line_chart(DF, color_floor=0, **KW).to_dict()
    assert _layers(full, "rule")[0]["encoding"]["color"]["scale"] == {"domain": [60.0, 150.0]}


def _line_scale(**kwargs) -> dict:
    spec = gph.extremes_line_chart(DF, **KW, **kwargs).to_dict()
    scales = [l["encoding"]["color"]["scale"] for l in spec["layer"]
              if "field" in l["encoding"].get("color", {})]
    assert len(scales) == 2 and scales[0] == scales[1]  # the line and the point under the cursor
    return scales[0]


def test_palette_colors_the_line():
    assert _line_scale(palette="viridis")["scheme"] == "viridis"
    picked = _line_scale(palette=["#ff0000", "#00ff00"], color_floor=0)
    assert picked == {"domain": [60.0, 150.0], "range": ["#ff0000", "#00ff00"]}


def test_palette_keeps_the_colors_of_the_extremes():
    spec = gph.extremes_line_chart(DF, palette="viridis", **KW).to_dict()
    assert _extreme_texts(spec) == {POSITIVE: [150.0], NEGATIVE: [60.0]}


def test_reverse_palette_skips_the_start_at_the_high_end():
    assert _line_scale(reverse_palette=True, color_floor=0.5) == {
        "domain": [60.0, 240.0], "reverse": True}


@pytest.mark.parametrize("kwargs", [{"color_floor": 1}, {"color_floor": -0.1},
                                    {"max_labels": -1}, {"palette": "nope"},
                                    {"palette": ["red"]}])
def test_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError):
        gph.extremes_line_chart(DF, **KW, **kwargs)


def test_x_kinds():
    by_month = DF.assign(date=DF["date"].dt.strftime("%b"))
    by_number = DF.assign(date=range(6))
    for kind, df in {"temporal": DF, "nominal": by_month, "quantitative": by_number}.items():
        rule = _layers(gph.extremes_line_chart(df, **KW).to_dict(), "rule")[0]
        assert rule["encoding"]["x"]["type"] == kind
    nominal = _layers(gph.extremes_line_chart(by_month, **KW).to_dict(), "rule")[0]
    assert nominal["encoding"]["x"]["sort"] == ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]


def test_hover_and_click_on_the_invisible_layer():
    spec = gph.extremes_line_chart(DF, selection_name="sel", **KW).to_dict()
    view = spec["layer"][-1]["name"]  # Altair moves the params up to the top level
    params = {p["name"]: p for p in spec["params"] if p.get("views") == [view]}
    assert len(params) == 2
    assert params["sel"]["select"]["fields"] == ["date"]
    assert all(p["select"]["nearest"] for p in params.values())


def test_click_column_holds_iso_text():
    spec = gph.extremes_line_chart(DF, selection_name="sel", **KW).to_dict()
    rows = _data(spec, spec["layer"][-1])
    assert rows["date"].tolist()[0] == "2026-01-01T00:00:00"


def test_tooltip():
    spec = gph.extremes_line_chart(DF, tooltip_fields=["note"], value_format="$,.0f",
                                   y_title="Balance", **KW).to_dict()
    tooltip = spec["layer"][-1]["encoding"]["tooltip"]
    assert [t.get("title") for t in tooltip] == ["date", "Balance", None]
    assert tooltip[1]["format"] == "$,.0f"
    assert _data(spec, spec["layer"][-1])["note"].tolist() == list("abcdef")
