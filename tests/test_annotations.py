"""Bands (core.RefBand) and notes (core.Note) in the charts that accept them."""

import re

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph
from grapharium.core import theme

DATES = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=10, freq="MS"),
                      "value": np.arange(10.0) + 5})
NUMBERS = DATES.assign(date=range(10))
CATEGORIES = DATES.assign(date=list("abcdefghij"))
KW = {"width": 400, "height": 300}

CHARTS = {
    "line": lambda **kw: gph.line_chart(NUMBERS, **KW, **kw),
    "scatter": lambda **kw: gph.scatter_chart(NUMBERS, x="date", y="value", **KW, **kw),
}


def _rows(spec: dict, layer: dict) -> list[dict]:
    source = layer.get("data", spec.get("data"))
    return spec["datasets"][source["name"]]


def _layers(chart, mark: str, column: str) -> list[dict]:
    """Layers of type `mark` whose data has `column`, in order."""
    spec = chart.to_dict()
    return [layer for layer in spec["layer"] if layer["mark"]["type"] == mark
            and column in (_rows(spec, layer) or [{}])[0]]


def _bands(chart) -> list[dict]:
    return _layers(chart, "rect", "_gph_band_start")


def _rects(chart) -> list[tuple[float, float, float, float]]:
    """(left, top, right, bottom) of each band in the drawing."""
    svg = vlc.vegalite_to_svg(chart.to_dict())
    group = re.search(r'mark-rect role-mark[^>]*>(.*?)</g>', svg, re.S)
    found = re.findall(r'd="M([-\d.]+),([-\d.]+)h([-\d.]+)v([-\d.]+)h', group.group(1))
    return [(float(x), float(y), float(x) + float(w), float(y) + float(h))
            for x, y, w, h in found]


@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize("kwargs", [
    {"ref_bands": [gph.RefBand(6, 8, label="Range")]},
    {"ref_bands": [{"start": 6}, {"end": 3, "axis": "x", "label": "Before"}]},
    {"ref_bands": [gph.RefBand(6, 8)], "ref_lines": [gph.RefLine("mean", label="Mean")],
     "notes": [gph.Note("Note", 2, 7)], "zoom": True, "pan": True},
    {"notes": [gph.Note("Note", 2, 7, position=p, distance=d) for p in
               ("top", "bottom", "left", "right") for d in (8, 40)]},
    {"notes": [{"text": "two\nlines", "x": 3, "y": 8, "marker": False, "color": "#123456"}]},
    {"ref_bands": [], "notes": None},
])
def test_builds_and_compiles(name, kwargs):
    vlc.vegalite_to_vega(CHARTS[name](**kwargs).to_dict())


@pytest.mark.parametrize("name", CHARTS)
def test_bands_are_below_everything_and_notes_above_the_data(name):
    spec = CHARTS[name](ref_bands=[gph.RefBand(6, 8, label="Range")],
                        ref_lines=[gph.RefLine(7)], notes=[gph.Note("Note", 2, 7)]).to_dict()
    marks = [layer["mark"]["type"] for layer in spec["layer"]]
    data_mark = marks.index("line" if name == "line" else "point")
    texts = [i for i, mark in enumerate(marks) if mark == "text"]
    assert marks[:2] == ["rect", "rule"]
    assert len(texts) == 2 and min(texts) > data_mark


def test_band_limits_are_ordered():
    for band in (gph.RefBand(6, 8), gph.RefBand(8, 6)):
        spec = CHARTS["line"](ref_bands=[band]).to_dict()
        assert _rows(spec, spec["layer"][0])[0] == {
            "_gph_band_start": 6.0, "_gph_band_end": 8.0, "_gph_annotation_text": None,
        }


@pytest.mark.parametrize("name", CHARTS)
def test_open_bands_reach_the_edge(name):
    width, height = KW["width"], KW["height"]
    for band, side, edge in ((gph.RefBand(start=8), 1, 0), (gph.RefBand(end=8), 3, height),
                             (gph.RefBand(start=4, axis="x"), 2, width),
                             (gph.RefBand(end=4, axis="x"), 0, 0)):
        rect, = _rects(CHARTS[name](ref_bands=[band]))
        assert rect[side] == pytest.approx(edge)
        other = (1, 3) if band.axis == "x" else (0, 2)  # the whole height or width
        assert [rect[i] for i in other] == [0, height if band.axis == "x" else width]


def test_horizontal_band_text_is_at_its_top():
    def text(band):
        return _layers(CHARTS["line"](ref_bands=[band]), "text", "_gph_band_start")[0]

    closed, opened = text(gph.RefBand(6, 8, label="R")), text(gph.RefBand(start=6, label="R"))
    assert closed["encoding"]["y"]["field"] == "_gph_band_end"
    assert opened["mark"]["y"] == 0 and "y" not in opened["encoding"]


def test_band_over_dates():
    chart = gph.line_chart(DATES, **KW, ref_bands=[
        gph.RefBand("2026-03-01", pd.Timestamp("2026-05-01"), axis="x", label="Campaign")])
    (left, _, right, _), = _rects(chart)
    assert 0 < left < right < KW["width"]
    with pytest.raises(ValueError, match="RefBand.start must be a date"):
        gph.line_chart(DATES, ref_bands=[gph.RefBand("soon", axis="x")])


def test_band_over_categories_includes_them_whole():
    step = KW["width"] / len(CATEGORIES)

    def span(*limits):
        chart = gph.line_chart(CATEGORIES, **KW, ref_bands=[gph.RefBand(*limits, axis="x")])
        (left, _, right, _), = _rects(chart)
        return [left / step, right / step]

    assert span("b", "d") == pytest.approx([1, 4])
    assert span("c", "c") == pytest.approx([2, 3])
    assert span("i") == pytest.approx([8, 10])
    assert span(None, "a") == pytest.approx([0, 1])


@pytest.mark.parametrize("legend_zoom", [False, True])
@pytest.mark.parametrize("kwargs", [
    {"ref_bands": [gph.RefBand("Feb", "Mar", axis="x")]},
    {"ref_lines": [gph.RefLine("Mar", axis="x")]},
    {"notes": [gph.Note("n", "Mar", 2)]},
])
def test_annotations_keep_the_order_of_the_categories(kwargs, legend_zoom):
    months = ["Jan", "Feb", "Mar", "Apr"]  # alphabetically: Apr, Feb, Jan, Mar
    df = pd.DataFrame({"date": months * 2, "value": range(8), "s": ["a"] * 4 + ["b"] * 4})
    chart = gph.line_chart(df, series="s", legend_zoom=legend_zoom, **KW, **kwargs)
    svg = vlc.vegalite_to_svg(chart.to_dict())
    at = {label: float(x) for x, label in
          re.findall(r"translate\(([\d.]+),[\d.]+\)[^>]*>(Jan|Feb|Mar|Apr)<", svg)}
    assert sorted(at, key=at.get) == months


def test_band_outside_the_data_extends_the_axis():
    (_, top, _, bottom), = _rects(CHARTS["line"](ref_bands=[gph.RefBand(100, 120)]))
    assert 0 <= top < bottom < KW["height"]


def test_vertical_ref_line_texts_go_below_the_band_labels():
    def text_at(**kwargs):
        chart = CHARTS["line"](ref_lines=[gph.RefLine(5, axis="x", label="Event")], **kwargs)
        return _layers(chart, "text", "_gph_ref")[0]["mark"]["y"]

    assert text_at() == 0
    assert text_at(ref_bands=[gph.RefBand(2, 4, axis="x")]) == 0  # no label
    assert text_at(ref_bands=[gph.RefBand(2, 4, label="Range")]) == 0  # horizontal
    assert text_at(ref_bands=[gph.RefBand(2, 4, axis="x", label="Range")]) > 0


@pytest.mark.parametrize("band", [
    gph.RefBand(),  # no limits
    gph.RefBand(1, 2, axis="z"),
    gph.RefBand(1, 2, opacity=2),
    gph.RefBand("mean"),  # no statistics
])
def test_band_errors(band):
    with pytest.raises(ValueError, match="RefBand"):
        CHARTS["line"](ref_bands=[band])


@pytest.mark.parametrize("name", CHARTS)
def test_note_is_anchored_to_its_point(name):
    chart = CHARTS[name](notes=[gph.Note("Here", 2, 7, color="#123456")])
    text, = _layers(chart, "text", "_gph_note_x")
    ring, = _layers(chart, "point", "_gph_note_x")
    for layer in (text, ring):
        assert layer["mark"]["color"] == "#123456"
        assert layer["encoding"]["x"]["field"] == "_gph_note_x"
        assert layer["encoding"]["y"]["field"] == "_gph_note_y"


def test_note_line_only_when_the_text_is_far():
    near = CHARTS["line"](notes=[gph.Note("n", 2, 7)])
    far = CHARTS["line"](notes=[gph.Note("n", 2, 7, distance=30, position="left")])
    assert not _layers(near, "rule", "_gph_note_x")
    rule, = _layers(far, "rule", "_gph_note_x")
    assert rule["mark"]["x2Offset"] == -27 and rule["mark"]["xOffset"] == -4
    assert rule["mark"]["color"] == theme.NEUTRAL
    plain = CHARTS["line"](notes=[gph.Note("n", 2, 7, distance=30, marker=False)])
    assert not _layers(plain, "point", "_gph_note_x")
    assert _layers(plain, "rule", "_gph_note_x")[0]["mark"]["yOffset"] == 0


def test_multiline_note_keeps_its_distance():
    def dy(position, text):
        chart = CHARTS["line"](notes=[gph.Note(text, 2, 7, position=position)])
        return _layers(chart, "text", "_gph_note_x")[0]["mark"].get("dy", 0)

    assert dy("top", "one") == -10
    assert dy("top", "one\ntwo") == -23  # the last line stays where the only one was
    assert dy("bottom", "one\ntwo") == 10
    assert dy("right", "one\ntwo") == -6.5  # centered on the point


def test_note_without_position_is_skipped():
    empty = NUMBERS.iloc[:0]
    chart = gph.line_chart(empty, notes=[gph.Note("Peak", 3, empty["value"].max()),
                                         gph.Note("None", None, 3)])
    assert not _layers(chart, "text", "_gph_note_x")


@pytest.mark.parametrize("note", [
    gph.Note("n", 2, 7, position="center"),
    gph.Note("n", 2, "high"),
    gph.Note("n", "soon", 7),
])
def test_note_errors(note):
    with pytest.raises(ValueError, match="Note"):
        CHARTS["line"](notes=[note])


@pytest.mark.parametrize("name", CHARTS)
def test_empty_data(name):
    fn = getattr(gph, f"{name}_chart")
    chart = fn(NUMBERS.iloc[:0], x="date", y="value",
               ref_bands=[gph.RefBand(6, 8, label="Range")], notes=[gph.Note("n", 2, 7)])
    assert len(_bands(chart)) == 1
    vlc.vegalite_to_vega(chart.to_dict())


def test_annotations_do_not_block_the_cursor():
    """Vega marks as not interactive the layers without selections or tooltip: the hover of the
    points keeps working below the bands and the notes."""
    chart = CHARTS["scatter"](ref_bands=[gph.RefBand(6, 8, label="Range")],
                              notes=[gph.Note("n", 2, 7, distance=30)])
    marks = vlc.vegalite_to_vega(chart.to_dict())["marks"]
    kinds = {mark["type"] for mark in marks if mark.get("interactive") is False}
    assert {"rect", "text", "rule"} <= kinds
    assert all(mark.get("interactive") is False for mark in marks if mark["type"] == "text")
