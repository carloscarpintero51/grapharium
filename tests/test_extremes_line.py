"""Smoke tests for extremes_line_chart."""

import re

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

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


# ---------- Reference lines, bands and notes (also in test_annotations.py) ----------

SIZE = {"width": 600, "height": 400}


def _notes(chart, mark: str = "text") -> dict[str, dict]:
    """{text of the note: properties of the mark} of the layers of the notes."""
    spec = chart.to_dict()
    return {_data(spec, layer)["_gph_annotation_text"][0]: layer["mark"]
            for layer in _layers(spec, mark) if "_gph_note_x" in _data(spec, layer)}


def _texts(chart) -> dict[str, tuple[float, float]]:
    """Position of each text of the drawing."""
    found = re.findall(r'<text[^>]*transform="translate\(([-\d.]+),([-\d.]+)\)[^>]*>([^<]+)<',
                       vlc.vegalite_to_svg(chart.to_dict()))
    return {text: (float(x), float(y)) for x, y, text in found}


def test_order_of_the_layers():
    spec = gph.extremes_line_chart(
        DF, **KW, ref_bands=[gph.RefBand(80, 100, label="Range")], ref_lines=[gph.RefLine("mean")],
        notes=[gph.Note("n", "2026-02-01", 80)]).to_dict()
    columns = [set(_data(spec, layer)) for layer in spec["layer"]]
    assert "_gph_band_start" in columns[0] and "_gph_ref" in columns[1]
    assert "_gph_x2" in columns[2]  # the line
    assert "_gph_note_x" in columns[-2] and spec["layer"][-1]["mark"]["opacity"] == 0


@pytest.mark.parametrize("value", [0.0, 0.4])  # exact or rounded
def test_note_on_an_extreme_goes_after_its_value(value):
    chart = gph.extremes_line_chart(DF, **KW, notes=[
        gph.Note("High", "2026-03-01", 150 + value), gph.Note("Low", "2026-05-01", 60 - value),
        gph.Note("Side", "2026-05-01", 60, position="left"), gph.Note("Other", "2026-02-01", 80)])
    marks = _notes(chart)
    assert marks["High"]["dy"] == -30 and marks["Low"]["dy"] == 30
    assert marks["Side"]["dx"] == -10 and marks["Other"]["dy"] == -10
    assert list(_notes(chart, "point")) == ["Other"]  # the triangle takes the place of the ring


def test_note_on_a_plain_point_if_the_extremes_are_hidden():
    chart = gph.extremes_line_chart(DF, **KW, show_extremes=False,
                                    notes=[gph.Note("Low", "2026-05-01", 60)])
    assert _notes(chart)["Low"]["dy"] == -10 and "Low" in _notes(chart, "point")


def test_note_leaves_the_jump_label_in_between():
    chart = gph.extremes_line_chart(DF, **KW, max_labels=None, notes=[
        gph.Note("Up", "2026-06-01", 90), gph.Note("Down", "2026-02-01", 80),
        gph.Note("Below", "2026-02-01", 80, position="bottom")])
    marks = _notes(chart)
    assert marks["Up"]["dy"] == -26  # its label is above
    assert marks["Down"]["dy"] == -10 and marks["Below"]["dy"] == 26  # and this one, below


@pytest.mark.parametrize("zoom", [False, True])
def test_notes_fit_in_the_data_area(zoom):
    chart = gph.extremes_line_chart(DF, **KW, **SIZE, zoom=zoom, notes=[
        gph.Note("Highest", "2026-03-01", 150, distance=50),
        gph.Note("Lowest", "2026-05-01", 60, distance=40)])
    at = _texts(chart)
    assert at["Highest"][1] >= 9 and at["Lowest"][1] <= 391


def test_value_of_the_maximum_is_below_the_texts_at_the_top():
    at = _texts(gph.extremes_line_chart(
        DF, **KW, **SIZE, value_format=",.0f",
        ref_bands=[gph.RefBand("2026-03-01", "2026-04-01", axis="x", label="Campaign")],
        ref_lines=[gph.RefLine("2026-03-01", axis="x", label="Event")]))
    assert at["Campaign"][1] < at["Event"][1] < at["150"][1] - 10


def test_annotations_over_categories():
    df = pd.DataFrame({"x": ["c", "a", "b"], "y": [1.0, 3.0, 2.0]})
    plain = gph.extremes_line_chart(df, x="x", y="y", **SIZE)
    chart = gph.extremes_line_chart(
        df, x="x", y="y", **SIZE, ref_bands=[gph.RefBand("b", "a", axis="x", label="Two")],
        ref_lines=[gph.RefLine("b", axis="x")], notes=[gph.Note("n", "b", 2)])
    at = _texts(chart)
    assert at["c"][0] < at["a"][0] < at["b"][0]  # the order of the data
    unknown = gph.extremes_line_chart(
        df, x="x", y="y", **SIZE, ref_bands=[gph.RefBand("z", axis="x")],
        ref_lines=[gph.RefLine("z", axis="x")], notes=[gph.Note("n", "z", 2)])
    assert unknown.to_dict() == plain.to_dict()


@pytest.mark.parametrize("rows", [0, 1])
def test_annotations_with_little_data(rows):
    chart = gph.extremes_line_chart(
        DF.iloc[:rows], **KW, ref_bands=[gph.RefBand(80, 100, label="Range")],
        ref_lines=[gph.RefLine("mean", label="Mean")], notes=[gph.Note("n", "2026-01-01", 100)])
    vlc.vegalite_to_vega(chart.to_dict())
    assert len(_layers(chart.to_dict(), "rect")) == 1
