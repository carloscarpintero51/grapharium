"""Bands (core.RefBand) and notes (core.Note) in the charts with a category axis: bars, boxplot,
dumbbell, waterfall and target bar."""

import re

import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph
from grapharium.core import theme

# Neither alphabetical nor sorted by value: the order has to be that of the data
DF = pd.DataFrame({
    "category": ["c", "c", "a", "a", "d", "d", "b", "b"],
    "kind": ["x", "y"] * 4,
    "value": [10.0, 20.0, 30.0, 40.0, 50.0, 90.0, 5.0, 10.0],
})
TOTALS = DF.groupby("category", sort=False, as_index=False)["value"].sum()  # 30, 70, 140, 15
SIGNS = pd.DataFrame({"category": ["c", "a", "b"], "value": [8.0, -6.0, 3.0]})
ORDER = ["c", "a", "d", "b"]
KW = {"width": 400, "height": 300}
ORIENTATIONS = ["vertical", "horizontal"]

CHARTS = {
    "bar": lambda **kw: gph.bar_chart(TOTALS, **KW, **kw),
    "lollipop": lambda **kw: gph.bar_chart(TOTALS, style="lollipop", **KW, **kw),
    "grouped_bar": lambda **kw: gph.grouped_bar_chart(DF, series="kind", **KW, **kw),
    "grouped_bar_single": lambda **kw: gph.grouped_bar_chart(TOTALS, **KW, **kw),
    "stacked_bar": lambda **kw: gph.stacked_bar_chart(DF, series="kind", **KW, **kw),
    "percent_stacked_bar": lambda **kw: gph.percent_stacked_bar_chart(DF, series="kind",
                                                                      **KW, **kw),
    "boxplot": lambda **kw: gph.boxplot_chart(DF, series="kind", **KW, **kw),
    "dumbbell": lambda **kw: gph.dumbbell_chart(DF, series="kind", **KW, **kw),
    "waterfall": lambda **kw: gph.waterfall_chart(
        TOTALS, total_label=None, **KW, **{"show_labels": False, **kw}),
    "target_bar": lambda **kw: gph.target_bar_chart(
        TOTALS.assign(target=[40.0, 60.0, 100.0, 20.0]), **KW, **{"show_labels": False, **kw}),
}
# Arguments without a default value that fits the data of each test
NEEDED = {"dumbbell": {"series": "kind"}, "target_bar": {"target": "value"}}
SERIES = ["grouped_bar", "stacked_bar", "percent_stacked_bar", "boxplot", "dumbbell"]
# Ten values per category, from 10 to 50, and a far one (an outlier) in "a"
SAMPLE = pd.DataFrame({"category": [c for c in ORDER for _ in range(10)] + ["a"],
                       "value": [*range(10, 51, 4)][:10] * 4 + [150.0]})


def _range(name: str) -> tuple[float, float]:
    """Two values within the axis of the chart."""
    return (0.4, 0.6) if name == "percent_stacked_bar" else (20, 40)


def _rows(spec: dict, layer: dict) -> list[dict]:
    return spec["datasets"][layer.get("data", spec.get("data"))["name"]]


def _layers(chart, mark: str, column: str) -> list[dict]:
    spec = chart.to_dict()
    return [layer for layer in spec["layer"] if layer["mark"]["type"] == mark
            and column in (_rows(spec, layer) or [{}])[0]]


def _svg(chart) -> str:
    return vlc.vegalite_to_svg(chart.to_dict())


def _texts(chart) -> dict[str, tuple[float, float]]:
    """Position of each text of the drawing (the first of those repeated)."""
    found = re.findall(r'<text[^>]*transform="translate\(([-\d.]+),([-\d.]+)\)[^>]*>([^<]+)<',
                       _svg(chart))
    return {text: (float(x), float(y)) for x, y, text in reversed(found)}


def _bands(chart) -> list[tuple[float, float, float, float]]:
    """(left, top, right, bottom) of each band in the drawing (the bars have an aria-label)."""
    found = re.findall(r'<path d="M([-\d.]+),([-\d.]+)h([-\d.]+)v([-\d.]+)h[^>]*opacity="0.15"',
                       _svg(chart))
    return [(float(x), float(y), float(x) + float(w), float(y) + float(h)) for x, y, w, h in found]


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize("kwargs", [
    {}, {"show_labels": True}, {"ref_lines": True}, {"ref_bands": [], "notes": None},
])
def test_builds_and_compiles(name, orientation, kwargs):
    low, high = _range(name)
    kwargs = {"ref_bands": [gph.RefBand(low, high, label="Range"), {"start": high},
                            {"start": "a", "end": "d", "axis": "x", "label": "Some"}],
              "notes": [gph.Note("one\ntwo", "a", low, distance=30), {"text": "n", "x": "b",
                                                                     "y": high}], **kwargs}
    if kwargs.get("ref_lines"):
        kwargs["ref_lines"] = [gph.RefLine(low, label="Line")]
    vlc.vegalite_to_vega(CHARTS[name](orientation=orientation, **kwargs).to_dict())


@pytest.mark.parametrize("name", CHARTS)
def test_order_of_the_layers(name):
    low, high = _range(name)
    spec = CHARTS[name](ref_bands=[gph.RefBand(low, high, label="Range")],
                        ref_lines=[gph.RefLine(low)], notes=[gph.Note("n", "a", low)]).to_dict()
    marks = [layer["mark"]["type"] for layer in spec["layer"]]
    assert marks[0] == "rect" and marks.count("text") == 2
    if name != "boxplot":
        assert marks.pop() == "bar"  # the hover strip, on top
        assert spec["layer"][-1]["mark"]["opacity"] == 0
    assert marks[-1] == "text"


@pytest.mark.parametrize("name", CHARTS)
def test_bands_do_not_depend_on_the_orientation(name):
    """axis="y" = values and axis="x" = categories, also in horizontal charts."""
    low, high = _range(name)
    for orientation in ORIENTATIONS:
        (left, top, right, bottom), = _bands(CHARTS[name](
            orientation=orientation, ref_bands=[gph.RefBand(low, high)]))
        assert ((left, right) == (0, 400)) == (orientation == "vertical")
        assert ((top, bottom) == (0, 300)) == (orientation == "horizontal")

        (left, top, right, bottom), = _bands(CHARTS[name](
            orientation=orientation, ref_bands=[gph.RefBand("a", "d", axis="x")]))
        if orientation == "vertical":  # the whole step of the two in the middle
            assert (left, right) == pytest.approx((100, 300), abs=6) and (top, bottom) == (0, 300)
        else:
            assert (top, bottom) == pytest.approx((75, 225), abs=6) and (left, right) == (0, 400)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_open_category_bands_reach_the_edge(orientation):
    first, last = (0, 2) if orientation == "vertical" else (1, 3)
    size = 400 if orientation == "vertical" else 300
    until, = _bands(CHARTS["bar"](orientation=orientation,
                                  ref_bands=[gph.RefBand(None, "a", axis="x")]))
    since, = _bands(CHARTS["bar"](orientation=orientation,
                                  ref_bands=[gph.RefBand("d", None, axis="x")]))
    assert until[first] == 0 and until[last] == pytest.approx(size / 2, abs=3)
    assert since[last] == size and since[first] == pytest.approx(size / 2, abs=3)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize("kwargs", [
    {"ref_bands": [gph.RefBand("a", "d", axis="x")]}, {"notes": [gph.Note("n", "b", 0.5)]},
])
def test_categories_keep_their_order(name, orientation, kwargs):
    at = _texts(CHARTS[name](orientation=orientation, **kwargs))
    along = 0 if orientation == "vertical" else 1
    assert sorted(ORDER, key=lambda c: at[c][along]) == ORDER


@pytest.mark.parametrize("name", CHARTS)
def test_texts_of_the_bands_are_outside_the_data_area(name):
    low, high = _range(name)
    bands = [gph.RefBand(low, high, label="Values"), gph.RefBand("a", axis="x", label="Some")]
    at = _texts(CHARTS[name](orientation="vertical", ref_bands=bands))
    assert at["Values"][0] > 400 and at["Some"][1] < 0
    at = _texts(CHARTS[name](orientation="horizontal", ref_bands=bands))
    assert at["Values"][1] < 0 and at["Some"][0] > 400


def test_text_of_a_band_does_not_overlap_that_of_a_line():
    at = _texts(CHARTS["bar"](orientation="vertical", ref_lines=[gph.RefLine(30, label="Line")],
                              ref_bands=[gph.RefBand(20, 40, label="Band")]))
    assert abs(at["Line"][1] - at["Band"][1]) >= 13.9


@pytest.mark.parametrize(("orientation", "position"), [("vertical", "right"), ("vertical", "top"),
                                                       ("horizontal", "right"),
                                                       ("horizontal", "top")])
@pytest.mark.parametrize("name", SERIES)
def test_legend_leaves_room_for_the_texts(name, orientation, position):
    low, high = _range(name)
    on_values = (orientation == "vertical") == (position == "right")
    limits = (low, high) if on_values else ("a", "d", "x")
    spec = CHARTS[name](orientation=orientation, legend_position=position, ref_bands=[
        gph.RefBand(*limits, label="A rather long label")]).to_dict()
    legend = next(layer["encoding"]["color"]["legend"] for layer in spec["layer"]
                  if layer.get("encoding", {}).get("color", {}).get("legend"))
    assert legend["offset"] > 18  # Vega's default


@pytest.mark.parametrize("name", CHARTS)
def test_note_is_anchored_to_its_category_and_value(name):
    value, _ = _range(name)
    for orientation, category, number in (("vertical", "x", "y"), ("horizontal", "y", "x")):
        chart = CHARTS[name](orientation=orientation, notes=[gph.Note("Here", "a", value)])
        ring, = _layers(chart, "point", "_gph_note_x")
        row, = _rows(chart.to_dict(), ring)
        assert row[f"_gph_note_{category}"] == "a" and row[f"_gph_note_{number}"] == value
        assert ring["encoding"][number]["type"] == "quantitative"


def test_note_goes_beyond_the_end_of_its_bar():
    def text(orientation, category, **kwargs):
        value = SIGNS.set_index("category")["value"][category]
        chart = gph.bar_chart(SIGNS, orientation=orientation, **KW,
                              notes=[gph.Note("Note", category, value, **kwargs)])
        return _layers(chart, "text", "_gph_note_x")[0]["mark"]

    assert text("vertical", "c")["dy"] == -10 and text("vertical", "a")["dy"] == 10
    assert text("horizontal", "c")["dx"] == 10 and text("horizontal", "a")["dx"] == -10
    assert text("horizontal", "c", position="top")["dy"] == -10


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("show_labels", [False, True])
def test_notes_fit_in_the_data_area(orientation, show_labels):
    notes = [gph.Note("Best of all", "c", 8), gph.Note("Worst of all", "a", -6)]
    at = _texts(gph.bar_chart(SIGNS, orientation=orientation, show_labels=show_labels, **KW,
                              notes=notes))
    (x1, y1), (x2, y2) = at["Best of all"], at["Worst of all"]
    if orientation == "vertical":
        assert y1 >= 10 and y2 <= 300  # baseline of the one above, top of the one below
    else:
        assert x1 + 6 * len("Best of all") <= 400 and x2 - 6 * len("Worst of all") >= 0


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("name", ["bar", "lollipop", "grouped_bar_single", "stacked_bar"])
def test_note_leaves_the_label_of_its_bar_in_between(name, orientation):
    def text_at(**kwargs):
        chart = CHARTS[name](orientation=orientation, show_labels=True, **kwargs)
        mark = _layers(chart, "text", "_gph_note_x")[0]["mark"]
        return abs(mark["dy"] if orientation == "vertical" else mark["dx"])

    assert text_at(notes=[gph.Note("n", "a", 70)]) >= 26  # on the end of its bar
    assert text_at(notes=[gph.Note("n", "a", 30)]) == 10  # inside it
    assert text_at(notes=[gph.Note("n", "a", 70)], max_labels=1) == 10  # the bar has no label


def test_grouped_note_of_a_series_goes_on_its_bar():
    notes = [gph.Note("x", "a", 30, series="x"), gph.Note("y", "a", 40, series="y"),
             gph.Note("group", "a", 40)]
    at = _texts(CHARTS["grouped_bar"](notes=notes))
    assert at["x"][0] < at["group"][0] < at["y"][0]
    assert at["y"][0] - at["x"][0] == pytest.approx(40, abs=5)  # one bar
    at = _texts(CHARTS["grouped_bar"](notes=notes, orientation="horizontal"))
    assert at["x"][1] < at["group"][1] < at["y"][1]


@pytest.mark.parametrize("name", SERIES)
def test_series_gives_its_color(name):
    value, _ = _range(name)
    chart = CHARTS[name](notes=[gph.Note("n", "a", value, series="y"), gph.Note("n", "a", value)],
                         ref_bands=[gph.RefBand(0, value, series="x")])
    colors = [layer["mark"]["color"] for layer in _layers(chart, "text", "_gph_note_x")]
    # The notes of a series go last: legend_zoom filters them
    assert colors == [theme.NEUTRAL, {"expr": "scale('color', \"y\")"}]
    band, = _layers(chart, "rect", "_gph_band_start")
    assert band["mark"]["color"] == {"expr": "scale('color', \"x\")"}
    with pytest.raises(ValueError, match="nope"):
        CHARTS[name](notes=[gph.Note("n", "a", value, series="nope")])
    with pytest.raises(ValueError, match="not available"):
        CHARTS["bar"](notes=[gph.Note("n", "a", value, series="x")])


def test_legend_zoom():
    options = {"legend_zoom": True, "ref_bands": [gph.RefBand(20, 40)],
               "notes": [gph.Note("n", "a", 30, series="x"), gph.Note("n", "a", 30)]}

    def filtered(name):
        chart = CHARTS[name](**options)
        vlc.vegalite_to_vega(chart.to_dict())
        return [["transform" in layer for layer in _layers(chart, mark, column)]
                for mark, column in (("rect", "_gph_band_start"), ("text", "_gph_note_x"))]

    assert filtered("stacked_bar") == [[True], [True, True]]  # only with the full stack
    assert filtered("grouped_bar") == [[False], [False, True]]  # that of a hidden series


@pytest.mark.parametrize("name", CHARTS)
def test_unknown_categories_are_left_out(name):
    value, _ = _range(name)
    chart = CHARTS[name](ref_bands=[gph.RefBand("z", axis="x")], notes=[gph.Note("n", "z", value)])
    assert chart.to_dict() == CHARTS[name]().to_dict()


def test_bars_left_out_by_max_bars():
    chart = gph.bar_chart(TOTALS, sort="descending", max_bars=2, notes=[gph.Note("n", "b", 15)])
    assert not _layers(chart, "text", "_gph_note_x")


@pytest.mark.parametrize("name", ["bar", "grouped_bar", "stacked_bar", "percent_stacked_bar",
                                  "boxplot", "waterfall", "target_bar"])
def test_dates_are_found_as_dates_or_as_text(name):
    df = pd.DataFrame({"category": pd.date_range("2026-01-01", periods=3, freq="MS"),
                       "value": [1.0, 2.0, 3.0]})
    fn = getattr(gph, f"{name}_chart")
    for value in ("2026-02-01", pd.Timestamp("2026-02-01"), "Feb"):
        chart = fn(df, **NEEDED.get(name, {}), date_format="%b", notes=[gph.Note("n", value, 1)],
                   ref_bands=[gph.RefBand(value, value, axis="x")])
        ring, = _layers(chart, "point", "_gph_note_x")
        row, = _rows(chart.to_dict(), ring)
        assert "Feb" in row.values()
        assert len(_layers(chart, "rect", "_gph_band_start")) == 1


@pytest.mark.parametrize("kwargs", [
    {"ref_bands": [gph.RefBand(40, 60)]}, {"ref_bands": [gph.RefBand(end=1.5)]},
    {"notes": [gph.Note("n", "a", 50)]}, {"notes": [gph.Note("n", "a", "half")]},
])
def test_percentages_must_be_a_share(kwargs):
    with pytest.raises(ValueError, match="from 0 to 1"):
        CHARTS["percent_stacked_bar"](**kwargs)


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("kwargs", [
    {"ref_bands": [gph.RefBand()]}, {"ref_bands": [gph.RefBand("low", "high", label="Text")]},
    {"ref_bands": [gph.RefBand(1, 2, axis="z")]},
    {"notes": [gph.Note("n", "a", 5, position="center")]}, {"notes": [gph.Note("n", "a", "high")]},
])
def test_errors(kwargs, orientation):
    with pytest.raises(ValueError, match="RefBand|Note"):
        CHARTS["bar"](orientation=orientation, **kwargs)


def test_note_without_text_is_only_the_ring():
    chart = CHARTS["bar"](notes=[gph.Note("", "a", 70)])
    assert _layers(chart, "point", "_gph_note_x") and not _layers(chart, "text", "_gph_note_x")


def test_note_without_value_is_skipped():
    chart = CHARTS["bar"](notes=[gph.Note("n", "a", None), gph.Note("n", None, 5)])
    assert not _layers(chart, "text", "_gph_note_x")


@pytest.mark.parametrize("name", CHARTS)
def test_empty_data(name):
    low, high = _range(name)
    names = {"lollipop": "bar", "grouped_bar_single": "grouped_bar"}
    fn = getattr(gph, f"{names.get(name, name)}_chart")
    chart = fn(DF.iloc[:0], **NEEDED.get(name, {}), notes=[gph.Note("n", "a", low)],
               ref_bands=[gph.RefBand(low, high, label="Range")])
    assert len(_layers(chart, "rect", "_gph_band_start")) == 1
    vlc.vegalite_to_vega(chart.to_dict())


def test_input_is_not_modified():
    band, note, df = {"start": 20, "end": 40}, {"text": "n", "x": "a", "y": 30}, DF.copy()
    gph.grouped_bar_chart(df, series="kind", ref_bands=[band], notes=[note])
    pd.testing.assert_frame_equal(df, DF)
    assert band == {"start": 20, "end": 40} and note == {"text": "n", "x": "a", "y": 30}


# ---------- Boxplot ----------

def _note_texts(chart) -> list[dict]:
    return [layer["mark"] for layer in _layers(chart, "text", "_gph_note_x")]


@pytest.mark.parametrize(("orientation", "expected"), [
    ("vertical", [("dy", -10), ("dy", 10), ("dx", 10)]),
    ("horizontal", [("dx", 10), ("dx", -10), ("dy", -10)]),
])
def test_boxplot_note_goes_away_from_its_box(orientation, expected):
    """Beyond the whiskers, away from the box; within them, to its side."""
    chart = gph.boxplot_chart(SAMPLE, orientation=orientation, **KW, notes=[
        gph.Note("outlier", "a", 150), gph.Note("end", "d", 10), gph.Note("inside", "b", 40)])
    for mark, (key, px) in zip(_note_texts(chart), expected):
        assert mark[key] == px


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_boxplot_notes_fit_in_the_data_area(orientation):
    chart = gph.boxplot_chart(SAMPLE, orientation=orientation, **KW, notes=[
        gph.Note("The farthest one", "a", 150), gph.Note("The lowest one", "d", 10)])
    at = _texts(chart)
    if orientation == "vertical":
        assert at["The farthest one"][1] >= 10 and at["The lowest one"][1] <= 300
    else:
        assert at["The farthest one"][0] + 6 * 16 <= 400 and at["The lowest one"][0] - 6 * 14 >= 0


def test_boxplot_axis_still_fits_the_data():
    far = SAMPLE.assign(value=SAMPLE["value"] + 1000)
    chart = gph.boxplot_chart(far, **KW, ref_bands=[gph.RefBand(None, 1020, label="Low")],
                              notes=[gph.Note("n", "a", 1150)])
    numbers = [float(text.replace(",", "")) for text in _texts(chart)
               if re.fullmatch(r"[\d,]+", text)]
    assert min(numbers) >= 1000


def test_boxplot_note_goes_on_the_box_of_its_series():
    notes = [gph.Note("x", "a", 30, series="x"), gph.Note("y", "a", 40, series="y"),
             gph.Note("all", "a", 60)]
    for orientation, along in (("vertical", 0), ("horizontal", 1)):
        at = _texts(CHARTS["boxplot"](orientation=orientation, notes=notes))
        assert at["x"][along] < at["all"][along] < at["y"][along]


def test_boxplot_note_reads_its_place_from_the_scale():
    """The direction of yOffset isn't the same in every version of Vega-Lite."""
    chart = CHARTS["boxplot"](orientation="horizontal", notes=[gph.Note("n", "a", 30, series="x")])
    assert _note_texts(chart)[0]["yOffset"] == {
        "expr": "(scale('yOffset', -0.5) - bandwidth('y') / 2)"}


def test_boxplot_note_follows_the_box_with_the_points_beside():
    def at(**kwargs):
        return _texts(gph.boxplot_chart(SAMPLE, show_points=True, notes=[gph.Note("n", "a", 150)],
                                        **KW, **kwargs))["n"][0]

    assert at(points_position="beside") < at(points_position="over") - 10


def test_boxplot_series_are_gray_with_a_continuous_scale():
    chart = CHARTS["boxplot"](color_scheme="sequential", notes=[gph.Note("n", "a", 30, series="x")],
                              ref_bands=[gph.RefBand(20, 40, series="y")])
    assert _note_texts(chart)[0]["color"] == theme.NEUTRAL
    assert _layers(chart, "rect", "_gph_band_start")[0]["mark"]["color"] == theme.NEUTRAL


def test_boxplot_legend_zoom_hides_the_notes_of_a_series():
    chart = CHARTS["boxplot"](legend_zoom=True, notes=[gph.Note("n", "a", 30, series="x"),
                                                       gph.Note("n", "a", 30)])
    assert ["transform" in layer for layer in _layers(chart, "text", "_gph_note_x")] == [False,
                                                                                         True]
    vlc.vegalite_to_vega(chart.to_dict())


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("name", ["boxplot", "dumbbell"])
def test_zoom_clips_and_keeps_the_texts_inside(name, orientation):
    chart = CHARTS[name](zoom=True, orientation=orientation, legend_position="top",
                         ref_bands=[gph.RefBand(20, 40, label="Values"),
                                    gph.RefBand("a", axis="x", label="Some")],
                         ref_lines=[gph.RefLine(20, label="Line")],
                         notes=[gph.Note("n", "a", 30, distance=30)])
    at = _texts(chart)
    for text in ("Values", "Some", "Line"):
        assert 0 <= at[text][0] <= 400 and 0 <= at[text][1] <= 300
    assert at["Values"] != at["Line"]
    spec = chart.to_dict()
    drawn = [layer["mark"] for layer in spec["layer"]
             if any(key.startswith(("_gph_band", "_gph_note", "_gph_ref"))
                    for row in _rows(spec, layer)[:1] for key in row)]
    assert len(drawn) >= 8 and all(mark["clip"] for mark in drawn)


# ---------- Dumbbell ----------

def _value_domain(chart) -> list[float]:
    return next(layer["encoding"]["x"]["scale"]["domain"] for layer in chart.to_dict()["layer"]
                if layer.get("encoding", {}).get("x", {}).get("field") == "value")


def test_dumbbell_domain_includes_the_bands_and_the_notes():
    low, high = _value_domain(CHARTS["dumbbell"]())
    assert low > -20 and high < 150
    low, high = _value_domain(CHARTS["dumbbell"](
        ref_bands=[gph.RefBand(120, 150), gph.RefBand("a", axis="x")],
        notes=[gph.Note("n", "a", -20)]))
    assert low < -20 and high > 150
    unknown = CHARTS["dumbbell"](notes=[gph.Note("n", "z", 500)])
    assert _value_domain(unknown) == _value_domain(CHARTS["dumbbell"]())


@pytest.mark.parametrize("options", [{}, {"label_mode": "difference"}])
def test_dumbbell_note_goes_after_the_label_of_its_end(options):
    def text_at(value, **kwargs):
        chart = CHARTS["dumbbell"](notes=[gph.Note("n", "a", value)], **options, **kwargs)
        return _note_texts(chart)[0]

    assert text_at(40, show_labels=True)["dx"] > 35 and text_at(40)["dx"] == 10
    first = text_at(30, show_labels=True)["dx"]  # the difference is only next to the last dot
    assert first == -10 if options else first < -35
    assert text_at(35, show_labels=True)["dy"] == -10  # in between: above the line


def test_dumbbell_note_with_a_rounded_value_is_still_at_its_end():
    df = pd.DataFrame({"category": ["a", "a", "b", "b"], "kind": ["x", "y"] * 2,
                       "value": [10.04, 58.22, 30.0, 31.0]})

    def text(category, value):
        return _note_texts(gph.dumbbell_chart(df, series="kind", **KW, notes=[
            gph.Note("n", category, value)]))[0]

    assert text("a", 58.2)["dx"] == 10 and text("a", 10.1)["dx"] == -10
    assert text("b", 31)["dx"] == 10 and text("b", 30)["dx"] == -10  # two dots very close
    assert text("a", 35)["dy"] == -10


def test_dumbbell_center_of_a_diverging_palette_is_gray():
    """Like its dot: the center of the palette is almost white."""
    df = pd.concat([DF, pd.DataFrame({"category": ORDER, "kind": "z", "value": 60.0})])
    chart = gph.dumbbell_chart(df, series="kind", diverging=True, **KW, notes=[
        gph.Note("n", "a", 40, series="y"), gph.Note("n", "a", 60, series="z")])
    assert [mark["color"] for mark in _note_texts(chart)] == [
        theme.NEUTRAL, {"expr": "scale('color', 2.0)"}]


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_dumbbell_ref_line_text_is_outside(orientation):
    x, y = _texts(CHARTS["dumbbell"](orientation=orientation, ref_lines=[
        gph.RefLine(20, label="Line", show_value=True)]))["Line: 20.00"]
    assert x > 400 if orientation == "vertical" else y < 0
