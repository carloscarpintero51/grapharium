"""Bands (core.RefBand) and notes (core.Note) in the charts that accept them."""

import re

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph
from grapharium.core import RefLine, theme
from grapharium.core.annotations import on_categories

DATES = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=10, freq="MS"),
                      "value": np.arange(10.0) + 5})
NUMBERS = DATES.assign(date=range(10))
CATEGORIES = DATES.assign(date=list("abcdefghij"))
FORECAST = NUMBERS.assign(actual=NUMBERS["value"].where(NUMBERS["date"] < 7),
                          forecast=NUMBERS["value"].where(NUMBERS["date"] >= 7))
DUAL = DATES.assign(value2=DATES["value"] * 100)
DUAL_NUMBERS = DUAL.assign(date=range(10))
KW = {"width": 400, "height": 300}

CHARTS = {
    "line": lambda **kw: gph.line_chart(NUMBERS, **KW, **kw),
    "scatter": lambda **kw: gph.scatter_chart(NUMBERS, x="date", y="value", **KW, **kw),
    "forecast": lambda **kw: gph.forecast_chart(FORECAST, **KW, **kw),
}
# The layers of each axis of dual_axis go in a group: its tests are apart
ALL = {
    **CHARTS,
    "dual_axis": lambda **kw: gph.dual_axis_chart(DUAL_NUMBERS, **KW, **kw),
    "histogram": lambda **kw: gph.histogram_chart(NUMBERS, x="date", weight="value", bin_width=2,
                                                  **KW, **kw),  # heights of 11, 15, 19, 23, 27
    "extremes_line": lambda **kw: gph.extremes_line_chart(NUMBERS, **KW, **kw),
    "learning_curve": lambda **kw: gph.learning_curve_chart(
        NUMBERS.rename(columns={"date": "epoch", "value": "loss"}), **KW, **kw),
    "cluster": lambda **kw: gph.cluster_chart(NUMBERS[["date", "value"]], None, **KW, **kw),
    "prediction_error": lambda **kw: gph.prediction_error_chart(
        NUMBERS["date"] + NUMBERS["value"], NUMBERS["date"], kind="residuals", **KW, **kw),
}


def _rows(spec: dict, layer: dict) -> list[dict]:
    source = layer.get("data", spec.get("data"))
    return spec["datasets"][source["name"]]


def _layers(chart, mark: str, column: str) -> list[dict]:
    """Layers of type `mark` whose data has `column`, in order (also inside the groups)."""
    spec = chart.to_dict()

    def units(layer):
        if "layer" not in layer:
            return [layer]
        return [unit for child in layer["layer"] for unit in units(child)]

    return [layer for layer in units(spec) if layer["mark"]["type"] == mark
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


@pytest.mark.parametrize("name", ALL)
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
    vlc.vegalite_to_vega(ALL[name](**kwargs).to_dict())


@pytest.mark.parametrize("name", CHARTS)
def test_bands_are_below_everything_and_notes_above_the_data(name):
    spec = CHARTS[name](ref_bands=[gph.RefBand(6, 8, label="Range")],
                        ref_lines=[gph.RefLine(7)], notes=[gph.Note("Note", 2, 7)]).to_dict()
    marks = [layer["mark"]["type"] for layer in spec["layer"]]
    data_mark = marks.index("point" if name == "scatter" else "line")
    texts = [i for i, mark in enumerate(marks) if mark == "text"]
    if name == "forecast":  # the line of the split and its text
        marks.remove("rule")
        texts.pop()
    assert marks[:2] == ["rect", "rule"]
    assert len(texts) == 2 and min(texts) > data_mark


def test_band_limits_are_ordered():
    for band in (gph.RefBand(6, 8), gph.RefBand(8, 6)):
        spec = CHARTS["line"](ref_bands=[band]).to_dict()
        assert _rows(spec, spec["layer"][0])[0] == {
            "_gph_band_start": 6.0, "_gph_band_end": 8.0, "_gph_annotation_text": None,
        }


@pytest.mark.parametrize("name", ALL)
def test_open_bands_reach_the_edge(name):
    width, height = KW["width"], KW["height"]
    for band, side, edge in ((gph.RefBand(start=8), 1, 0), (gph.RefBand(end=8), 3, height),
                             (gph.RefBand(start=4, axis="x"), 2, width),
                             (gph.RefBand(end=4, axis="x"), 0, 0)):
        rect, = _rects(ALL[name](ref_bands=[band]))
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


@pytest.mark.parametrize("name", ALL)
def test_note_is_anchored_to_its_point(name):
    chart = ALL[name](notes=[gph.Note("Here", 2, 7, color="#123456")])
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
    assert _layers(plain, "rule", "_gph_note_x")[0]["mark"].get("yOffset", 0) == 0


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
    columns = {} if name == "forecast" else {"y": "value"}
    chart = fn((FORECAST if name == "forecast" else NUMBERS).iloc[:0], x="date", **columns,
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


@pytest.mark.parametrize("name", ["line", "scatter"])
def test_series_gives_its_color(name):
    df = NUMBERS.assign(s=["a", "b"] * 5)
    kind = {"series": "s"} if name == "line" else {"color": "s"}
    chart = getattr(gph, f"{name}_chart")(
        df, x="date", y="value", **kind, ref_bands=[gph.RefBand(6, 8, series="b", label="B")],
        notes=[gph.Note("n", 2, 7, series="a"), gph.Note("n", 2, 7, series="a", color="#123456")])
    band, = _bands(chart)
    assert band["mark"]["color"] == {"expr": "scale('color', \"b\")"}
    colors = [layer["mark"]["color"] for layer in _layers(chart, "text", "_gph_note_x")]
    assert colors == [{"expr": "scale('color', \"a\")"}, "#123456"]


def test_series_errors():
    for item in ({"ref_bands": [gph.RefBand(0, 1, series="nope")]},
                 {"notes": [gph.Note("n", 1, 1, series="nope")]}):
        for chart in (CHARTS["scatter"], CHARTS["forecast"], ALL["dual_axis"], ALL["histogram"],
                      ALL["extremes_line"], ALL["learning_curve"], ALL["cluster"],
                      ALL["prediction_error"], SQUARE["roc"], SQUARE["precision_recall"]):
            with pytest.raises(ValueError, match="series"):
                chart(**item)


def test_forecast_split_text_goes_below_the_band_label():
    def text_at(**kwargs):
        return _layers(CHARTS["forecast"](**kwargs), "text", "_gph_ref")[0]["mark"]["y"]

    assert text_at() == 0
    assert text_at(ref_bands=[gph.RefBand(7, 9, axis="x", label="Horizon")]) > 0


# ---------- dual_axis: each annotation on one of the axes ----------

@pytest.mark.parametrize("series", ["value2", "Right"])
def test_dual_axis_series_picks_the_axis(series):
    spec = gph.dual_axis_chart(
        DUAL, y2_title="Right", **KW,
        ref_bands=[gph.RefBand(600, 800, series=series), gph.RefBand(6, 8),
                   gph.RefBand("2026-02-01", "2026-03-01", axis="x", series=series)],
        notes=[gph.Note("left", "2026-02-01", 7), gph.Note("right", "2026-02-01", 700,
                                                           series=series)],
    ).to_dict()

    def found(group, mark):
        return [(layer["mark"]["color"], _rows(spec, layer)[0]) for layer in group["layer"]
                if layer["mark"]["type"] == mark and "_gph_annotation_text" in
                (_rows(spec, layer) or [{}])[0]]

    left, right = spec["layer"][:2]
    color = {"expr": "scale('color', \"Right\")"}
    assert [c for c, _ in found(left, "rect")] == [theme.NEUTRAL, color]  # the vertical one
    assert [(c, row["_gph_band_start"]) for c, row in found(right, "rect")] == [(color, 600)]
    assert [row["_gph_annotation_text"] for _, row in found(left, "text")] == ["left"]
    assert [(c, row["_gph_annotation_text"]) for c, row in found(right, "text")] == [
        (color, "right")]


@pytest.mark.parametrize("kwargs", [
    {"ref_bands": [gph.RefBand("2026-02-01", "2026-03-01", axis="x")]},
    {"ref_bands": [gph.RefBand("Mar", "Feb", axis="x")]},
    {"ref_lines": [gph.RefLine("2026-03-01", axis="x")]},
    {"ref_lines": [gph.RefLine("Mar", axis="x")]},
    {"notes": [gph.Note("n", pd.Timestamp("2026-03-01"), 2)]},
])
def test_dual_axis_bars_keep_their_order_and_gap(kwargs):
    def bars(**extra):
        """Left and width of the bars, in the order of the data."""
        chart = gph.dual_axis_chart(DUAL.head(4), y_mark="bar", date_format="%b", **KW, **extra)
        svg = vlc.vegalite_to_svg(chart.to_dict())
        found = re.findall(r'aria-roledescription="bar" d="M([\d.]+),[\d.]+h([\d.]+)v', svg)
        return [(float(x), float(w)) for x, w in found]

    assert len(bars()) == 4 and sorted(bars()) == bars()
    assert sum(bars(**kwargs), ()) == pytest.approx(sum(bars(), ()))


def test_dual_axis_band_covers_whole_bars():
    chart = gph.dual_axis_chart(DUAL, y_mark="bar", date_format="%b", **KW,
                                ref_bands=[gph.RefBand("2026-02-01", "2026-03-01", axis="x")])
    (left, _, right, _), = _rects(chart)
    step = KW["width"] / len(DUAL)
    assert [left / step, right / step] == pytest.approx([1, 3], abs=0.01)


# ---------- categories ----------

def test_on_categories():
    months = ["Mar", "Jan", "Feb"]

    def label(value):
        return pd.Timestamp(value).strftime("%b")

    def limits(*args):
        kept = on_categories([gph.RefBand(*args, axis="x")], months, label)
        return [(band.start, band.end) for band in kept]

    assert limits("2026-03-01", "Jan") == [("Mar", "Jan")]
    assert limits("Feb", "Mar") == [("Mar", "Feb")]  # in the order of the chart
    assert limits("Jan") == [("Jan", None)]
    assert limits("Dec", "Jan") == limits("soon") == []
    kept = on_categories([gph.RefBand(1, 2), gph.Note("n", "2026-01-01", 1), RefLine(3),
                          gph.Note("n", "Dec", 1), gph.Note("n", None, 1),
                          RefLine("Jan", axis="x"), RefLine("Dec", axis="x")], months, label)
    assert kept == [gph.RefBand(1, 2), gph.Note("n", "Jan", 1), RefLine(3),
                    RefLine("Jan", axis="x")]
    assert on_categories([gph.Note("n", 2, 1)], [1, 2]) == [gph.Note("n", 2, 1)]


# ---------- Histogram ----------

def _text_positions(chart) -> dict[str, tuple[float, float]]:
    svg = vlc.vegalite_to_svg(chart.to_dict())
    found = re.findall(r'<text[^>]*transform="translate\(([-\d.]+),([-\d.]+)\)[^>]*>([^<]+)<', svg)
    return {text: (float(x), float(y)) for x, y, text in found}


def test_histogram_bands_are_below_the_bars():
    spec = ALL["histogram"](ref_bands=[gph.RefBand(2, 4, axis="x", label="Range")],
                            ref_lines=[gph.RefLine(7)], notes=[gph.Note("n", 3, 15)]).to_dict()
    marks = [layer["mark"]["type"] for layer in spec["layer"]]
    assert marks == ["rect", "bar", "rule", "text", "point", "text"]


@pytest.mark.parametrize("kwargs", [
    {"series": "s"}, {"series": "s", "series_mode": "overlay", "display": "both"},
    {"series": "s", "display": "curve", "zoom": True}, {"threshold": 4}, {"show_labels": True},
    {"color_scheme": "sequential", "pan": True}, {"stat": "percent"},
])
def test_histogram_modes(kwargs):
    df = NUMBERS.assign(s=["a", "b"] * 5)
    color = {"series": "b"} if "series" in kwargs else {}
    chart = gph.histogram_chart(
        df, x="date", ref_bands=[gph.RefBand(2, 4, axis="x", label="Range", **color),
                                 gph.RefBand(0.1, 0.2, label="Heights")],
        notes=[gph.Note("n", 3, 0.2, **color)], ref_lines=[gph.RefLine(5, axis="x", label="L")],
        **KW, **kwargs)
    vlc.vegalite_to_vega(chart.to_dict())
    expected = {"expr": "scale('color', \"b\")"} if color else theme.NEUTRAL
    assert _bands(chart)[0]["mark"]["color"] == expected
    assert _layers(chart, "text", "_gph_note_x")[0]["mark"]["color"] == expected
    legends = [layer["encoding"]["color"].get("legend") for layer in chart.to_dict()["layer"]
               if layer.get("encoding", {}).get("color", {}).get("field")]
    assert bool(legends and legends[0]) == bool(color or "threshold" in kwargs)


def test_histogram_notes_and_band_labels_fit_above_the_bars():
    chart = ALL["histogram"](ref_bands=[gph.RefBand(6, 10, axis="x", label="Range")],
                             notes=[gph.Note("Peak", 9, 27), gph.Note("Low\nstart", 1, 11)])
    at = _text_positions(chart)
    assert at["Range"][1] + 14 <= at["Peak"][1] - 9  # the label of the band, above the note


def test_histogram_note_leaves_the_label_of_its_bar_in_between():
    def text_at(y, **kwargs):
        chart = ALL["histogram"](show_labels=True, notes=[gph.Note("n", 9, y)], **kwargs)
        return _layers(chart, "text", "_gph_note_x")[0]["mark"]["dy"]

    assert text_at(27) == -26 and text_at(15) == -10
    assert ALL["histogram"](notes=[gph.Note("n", 9, 27, position="left")], show_labels=True)


def test_histogram_axis_reaches_the_heights_with_labels():
    """With labels the domain is fixed: what is higher than the bars counts too."""
    for kwargs in ({"ref_bands": [gph.RefBand(40, 60)]}, {"notes": [gph.Note("n", 3, 60)]},
                   {"ref_lines": [gph.RefLine(60)]}):
        spec = ALL["histogram"](show_labels=True, **kwargs).to_dict()
        domain = next(layer["encoding"]["y"]["scale"]["domain"] for layer in spec["layer"]
                      if layer["mark"]["type"] == "bar")
        assert domain[1] >= 60


def test_histogram_empty_data():
    chart = gph.histogram_chart(NUMBERS.iloc[:0], x="date", notes=[gph.Note("n", 2, 7)],
                                ref_bands=[gph.RefBand(6, 8, label="Range")], show_labels=True)
    assert len(_bands(chart)) == 1
    vlc.vegalite_to_vega(chart.to_dict())


# ---------- Square charts: ROC, precision-recall and prediction error ----------

TRUTH = np.tile([0, 0, 1, 1], 25)
SCORE = np.round(np.random.default_rng(0).random(100) * 0.7 + TRUTH * 0.3, 2)
WIDE = {"width": 700, "height": 300}  # wider than the square

RATES = {
    "roc": lambda score=SCORE, **kw: gph.roc_curve_chart(TRUTH, score, **WIDE, **kw),
    "precision_recall": lambda score=SCORE, **kw: gph.precision_recall_chart(
        TRUTH, score, **WIDE, **kw),
}
SQUARE = {
    **RATES,
    "prediction_error": lambda **kw: gph.prediction_error_chart(
        np.linspace(0, 1, 20), np.linspace(0, 1, 20), **WIDE, **kw),
}


@pytest.mark.parametrize("name", SQUARE)
@pytest.mark.parametrize("legend_position", ["right", "left", "top"])
def test_annotations_end_at_the_edges_of_the_square(name, legend_position):
    def sides(band, **kwargs):
        (left, _, right, _), = _rects(SQUARE[name](
            ref_bands=[band], legend_position=legend_position, **kwargs))
        return pytest.approx((left, right))

    left, right = edges = sides(gph.RefBand(0, 1, axis="x")).expected  # from the scale
    assert right - left == pytest.approx(300)
    assert edges == sides(gph.RefBand(0.2, 0.4))
    assert ((left + right) / 2, right) == sides(gph.RefBand(start=0.5, axis="x"))
    assert (left, (left + right) / 2) == sides(gph.RefBand(end=0.5, axis="x"))
    assert (0, 700) == sides(gph.RefBand(0.2, 0.4), square=False)

    svg = vlc.vegalite_to_svg(SQUARE[name](
        ref_lines=[gph.RefLine(0.5, color="#123456")], legend_position=legend_position).to_dict())
    x, length = re.search(r'translate\(([\d.]+),150\)" x2="([\d.]+)"[^>]*stroke="#123456"',
                          svg).groups()
    assert [float(x), float(length)] == pytest.approx([left, 300])


@pytest.mark.parametrize("name", RATES)
@pytest.mark.parametrize("kwargs", [
    {}, {"square": False}, {"zoom": True, "pan": True, "show_best": True},
    {"score": {"A": SCORE, "B": 1 - SCORE}, "legend_position": "bottom", "show_points": True},
    {"show_legend": False, "show_value_axis": False, "selection_name": "s"},
])
def test_rates_build_and_compile(name, kwargs):
    chart = RATES[name](
        ref_lines=[gph.RefLine(0.9, label="Target", show_value=True), {"value": 0.1, "axis": "x"}],
        ref_bands=[gph.RefBand(0.4, 0.2, axis="x", label="Range"), {"end": 0.1, "label": "Low"}],
        notes=[gph.Note("two\nlines", 0.2, 0.8, distance=30), gph.Note("No point", None, 0.5)],
        **kwargs)
    vlc.vegalite_to_vega(chart.to_dict())
    layers = chart.to_dict()["layer"]
    marks = [layer["mark"]["type"] for layer in layers]
    assert marks[:4] == ["rect", "rect", "rule", "rule"]
    # The legend click only works on the first layer with a color: still the curves
    first = next(layer for layer in layers if "field" in layer["encoding"].get("color", {}))
    assert first["mark"]["type"] == "line"


@pytest.mark.parametrize("name", RATES)
def test_rates_texts_stay_inside_the_square(name):
    """At the bottom (one row each) and on the right, without leaving the square."""
    chart = RATES[name](
        ref_lines=[gph.RefLine(0.1, axis="x", label="Early"), gph.RefLine(0.9, axis="x",
                                                                          label="A late one"),
                   gph.RefLine(0.6, label="Level")],
        ref_bands=[gph.RefBand(start=0.95, axis="x", label="Last stretch"),
                   gph.RefBand(0.3, 0.5, label="Middle"), gph.RefBand(end=0.1, label="Low")])
    (left, _, right, _), = _rects(RATES[name](ref_bands=[gph.RefBand(0, 1, axis="x")]))
    svg = vlc.vegalite_to_svg(chart.to_dict())
    found = {text: (anchor, float(x), float(y)) for anchor, x, y, text in re.findall(
        r'text-anchor="(\w+)" transform="translate\(([-\d.]+),([-\d.]+)\)[^>]*>([^<]+)<', svg)}
    for text, anchor, x in (("Early", "start", left + 34), ("A late one", "end", left + 266),
                            ("Last stretch", "end", right - 4), ("Level", "end", right),
                            ("Middle", "end", right - 4), ("Low", "end", right - 4)):
        assert found[text][:2] == (anchor, pytest.approx(x))
    rows = [found[text][2] for text in ("Last stretch", "Early", "A late one")]
    assert 285 < rows[0] < 300 and list(np.diff(rows)) == pytest.approx([-14, -14])
    # Above the line and above the lower limit of the band
    assert 105 < found["Level"][2] < 120 and 195 < found["Middle"][2] < 210


@pytest.mark.parametrize("name", RATES)
@pytest.mark.parametrize("kwargs, message", [
    ({"ref_lines": [gph.RefLine(90)]}, "RefLine.value must be a rate from 0 to 1; got 90"),
    ({"ref_lines": [gph.RefLine(-0.1, axis="x")]}, "RefLine.value must be a rate"),
    ({"ref_lines": [gph.RefLine("mean")]}, "statistics"),
    ({"ref_bands": [gph.RefBand(0.5, 1.5)]}, "RefBand.end must be a rate"),
    ({"ref_bands": [gph.RefBand("high")]}, "RefBand.start must be a rate from 0 to 1; got 'high'"),
    ({"notes": [gph.Note("n", 0.5, 50)]}, "Note.y must be a rate"),
    ({"notes": [gph.Note("n", "soon", 0.5)]}, "Note.x must be a rate"),
])
def test_rates_errors(name, kwargs, message):
    with pytest.raises(ValueError, match=message):
        RATES[name](**kwargs)


@pytest.mark.parametrize("name", RATES)
def test_rates_note_goes_where_it_fits(name):
    def place(x, **kwargs):
        mark = _layers(RATES[name](notes=[gph.Note("A note", x, 0.5, **kwargs)]), "text",
                       "_gph_note_x")[0]["mark"]
        return mark["align"], mark["baseline"]

    assert place(0.2) == ("left", "middle")
    assert place(0.95) == (("center", "top") if name == "roc" else ("right", "middle"))
    assert place(0.2, position="top") == ("center", "bottom")


@pytest.mark.parametrize("name, columns", [("roc", ("fpr", "tpr")),
                                           ("precision_recall", ("recall", "precision"))])
def test_rates_note_on_the_best_threshold_has_no_ring(name, columns):
    spec = RATES[name](show_best=True).to_dict()
    rows = next(rows for rows in spec["datasets"].values() if rows and "_gph_best" in rows[0])
    best = next(row for row in rows if row["_gph_best"])
    note = gph.Note("Best", *(round(best[column], 2) for column in columns), position="bottom")

    def parts(**kwargs):
        chart = RATES[name](notes=[note], **kwargs)
        return (len(_layers(chart, "point", "_gph_note_x")),
                _layers(chart, "text", "_gph_note_x")[0]["mark"]["dy"])

    assert parts() == (1, 10)
    assert parts(show_best=True) == (0, 16)  # after the ring of the chart


@pytest.mark.parametrize("name", RATES)
def test_rates_series_is_the_name_of_the_curve(name):
    classes = np.tile([0, 1, 2], 30)
    proba = np.full((90, 3), 0.2) + np.eye(3)[classes] * 0.4
    fn = gph.roc_curve_chart if name == "roc" else gph.precision_recall_chart
    chart = fn(classes, proba, **WIDE, ref_lines=[gph.RefLine(0.5, series=1, label="One")],
               ref_bands=[gph.RefBand(0.2, 0.3, series="2")], notes=[gph.Note("n", 0, 0, series=0)])
    text = "AUC" if name == "roc" else "AP"
    layers = (_layers(chart, "rule", "_gph_ref") + _bands(chart)
              + _layers(chart, "text", "_gph_note_x"))
    colors = [layer["mark"]["color"]["expr"] for layer in layers]
    assert colors == [f"scale('color', \"{i} ({text} = 1.000)\")" for i in (1, 2, 0)]


@pytest.mark.parametrize("name", RATES)
def test_rates_without_curves(name):
    fn = gph.roc_curve_chart if name == "roc" else gph.precision_recall_chart
    chart = fn([], [], show_best=True, ref_bands=[gph.RefBand(end=0.2)],
               notes=[gph.Note("n", 0.2, 0.5)])
    vlc.vegalite_to_vega(chart.to_dict())
