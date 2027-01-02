"""Reference lines (core.RefLine), bands (core.RefBand) and notes (core.Note) in gantt_chart: their x
is a date and the y of a note, a task."""

import re

import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph
from grapharium.core import theme

# Neither alphabetical nor by date: the rows have to keep the order of the data
DF = pd.DataFrame({
    "task": ["Zeta", "Beta", "Mid", "Alpha"],
    "start": ["2026-01-01", "2026-01-11", "2026-01-11", "2026-01-21"],
    "end": ["2026-01-10", "2026-01-20", "2026-01-15", "2026-01-30"],
    "owner": ["Ana", "Luis", "Ana", "Ana"],
    "team": ["x", "y", "x", "y"],
    "progress": [1.0, 0.5, 0.2, 0.0],
})
DAY = pd.Timedelta(days=1)
WIDTH = 600  # 20 px per day


def _chart(df: pd.DataFrame = DF, **kwargs):
    return gph.gantt_chart(df, **{"width": WIDTH, **kwargs})


def _found(chart, mark: str, column: str) -> list[tuple[dict, dict]]:
    """(layer, its first row) of the layers with that mark and that column in their data."""
    spec = chart.to_dict()
    found = []
    for layer in spec["layer"]:
        rows = spec["datasets"][layer.get("data", spec.get("data"))["name"]]
        if layer["mark"]["type"] == mark and rows and column in rows[0]:
            found.append((layer, rows[0]))
    return found


def _svg(chart) -> str:
    return vlc.vegalite_to_svg(chart.to_dict())


def _texts(chart) -> dict[str, tuple[float, float]]:
    """Position of each text of the drawing."""
    found = re.findall(r'<text[^>]*transform="translate\(([-\d.]+),([-\d.]+)\)[^>]*>([^<]+)<',
                       _svg(chart))
    return {text: (float(x), float(y)) for x, y, text in reversed(found)}


def _band(chart) -> tuple[float, float]:
    """(left, right) in px of the band of the chart."""
    (left, width), = re.findall(r'<path d="M([-\d.]+),[-\d.]+h([-\d.]+)v[^>]*opacity="0.15"',
                                _svg(chart))
    return float(left), float(left) + float(width)


@pytest.mark.parametrize("kwargs", [
    {}, {"today": "2026-01-12", "time_unit": "month"}, {"row": "owner", "color": "team"},
    {"color": "team", "legend_zoom": True, "progress": "progress", "show_progress": True},
    {"color": "team", "row": "owner", "legend_zoom": True, "legend_position": "right"},
    {"zoom": True, "pan": True, "selection_name": "sel"}, {"show_labels": False, "height": 300},
])
def test_builds_and_compiles(kwargs):
    chart = _chart(
        ref_lines=[gph.RefLine("2026-01-15", label="Line", show_value=True),
                   {"value": "2026-03-01"}],
        ref_bands=[gph.RefBand("2026-01-05", "2026-01-08", label="Band"), {"start": "2026-01-25"},
                   {"end": "2025-12-20", "label": "Before"}],
        notes=[gph.Note("one\ntwo", "2026-01-12", "Beta", distance=30),
               {"text": "n", "x": pd.Timestamp("2026-01-30"), "y": "Alpha"}], **kwargs)
    vlc.vegalite_to_vega(chart.to_dict())


def test_nothing_changes_without_annotations():
    for kwargs in ({}, {"today": "2026-01-12", "time_unit": "month"}):
        chart = _chart(ref_lines=[], ref_bands=None, notes=[], **kwargs)
        assert chart.to_dict() == _chart(**kwargs).to_dict()


def test_order_of_the_layers():
    spec = _chart(ref_lines=[gph.RefLine("2026-01-15")], notes=[gph.Note("n", "2026-01-12", "Beta")],
                  ref_bands=[gph.RefBand("2026-01-05", "2026-01-08")]).to_dict()
    marks = [layer["mark"]["type"] for layer in spec["layer"]]
    # Band, bars, line, titles and note (ring and text)
    assert marks[:6] == ["rect", "bar", "rule", "text", "point", "text"]
    # Only the tasks have a tooltip: the annotations don't take the cursor away from them
    assert ["tooltip" in layer.get("encoding", {}) for layer in spec["layer"][:6]] == [
        False, True, False, True, False, False]


@pytest.mark.parametrize("axis", ["x", "y"])
def test_lines_and_bands_are_always_vertical(axis):
    chart = _chart(ref_lines=[gph.RefLine("2026-01-16", axis=axis)],
                   ref_bands=[gph.RefBand("2026-01-06", "2026-01-10", axis=axis)])
    (line, row), = _found(chart, "rule", "_gph_ref")
    assert set(line["encoding"]) == {"x"} and row["_gph_ref"].startswith("2026-01-16")
    assert _band(chart) == pytest.approx((100, 200))  # the 10th is included


@pytest.mark.parametrize(("limits", "edges"), [
    (("2026-01-05", "2026-01-05"), (80, 100)),  # a single day
    (("2026-01-10", "2026-01-06"), (100, 200)),  # the other way round
    (("2026-01-26", None), (500, 600)), ((None, "2026-01-05"), (0, 100)),
    ((pd.Timestamp("2026-01-05 18:30"), "2026-01-05 09:00"), (80, 100)),  # without the time
])
def test_bands_cover_whole_days(limits, edges):
    assert _band(_chart(ref_bands=[gph.RefBand(*limits)])) == pytest.approx(edges)


def test_texts_go_above_the_tasks():
    at = _texts(_chart(ref_lines=[gph.RefLine("2026-01-16", label="Line", show_value=True)],
                       ref_bands=[gph.RefBand("2026-01-06", "2026-01-10", label="Band")]))
    assert at["Line: Jan 16, 2026"] == pytest.approx((304, 18), abs=5)
    assert at["Band"] == pytest.approx((104, 18), abs=5)
    assert at["Zeta"][1] > 36  # one empty row above


def test_close_texts_go_in_different_rows():
    at = _texts(_chart(today="2026-01-10", ref_lines=[
        gph.RefLine("2026-01-11", label="Review"), gph.RefLine("2026-01-12", label="Freeze"),
        gph.RefLine("2026-01-25", label="Launch")]))
    assert len({at[text][1] for text in ("Today", "Review", "Freeze")}) == 3
    assert at["Launch"][1] == at["Today"][1]  # with room, in the same row


def test_text_without_room_on_the_right_goes_to_the_left():
    lines = [gph.RefLine("2026-01-31", label="Deadline"), gph.RefLine("2026-01-02", label="Start")]
    at = _texts(_chart(ref_lines=lines))
    assert at["Deadline"][0] < WIDTH and at["Start"][0] > 20
    # At the end of its band, and not before its start
    at = _texts(_chart(ref_bands=[gph.RefBand("2026-01-28", "2026-01-30", label="Very last days")]))
    assert at["Very last days"][0] == pytest.approx(WIDTH - 4)
    at = _texts(_chart(ref_bands=[gph.RefBand(None, "2026-01-05", label="Before")]))
    assert at["Before"][0] == pytest.approx(96)


@pytest.mark.parametrize(("day", "task", "position", "at"), [
    ("2026-01-20", "Beta", "right", "2026-01-21"),  # its last day: the end of the bar
    ("2026-01-25", "Beta", "right", "2026-01-25T12"),
    ("2026-01-08", "Alpha", "left", "2026-01-08T12"),
    ("2026-01-05", "Zeta", "top", "2026-01-05T12"),
    ("2026-01-12", "Mid", "bottom", "2026-01-12T12"),  # Beta takes the row above
])
def test_side_of_a_note(day, task, position, at):
    chart = _chart(notes=[gph.Note("note", day, task)])
    (ring, row), = _found(chart, "point", "_gph_note_x")
    (text, _), = _found(chart, "text", "_gph_note_x")
    assert row["_gph_note_x"].startswith(at)
    key, sign = {"top": ("dy", -1), "bottom": ("dy", 1), "left": ("dx", -1),
                 "right": ("dx", 1)}[position]
    assert text["mark"][key] == 10 * sign
    # Above and below, from the edge of the bar (26 px high)
    shift = {"top": "-13", "bottom": "13"}.get(position, "0")
    assert ring["mark"]["yOffset"] == {"expr": shift}


def test_position_of_a_note_can_be_chosen():
    def text(**kwargs):
        chart = _chart(notes=[gph.Note("note", "2026-01-05", "Zeta", **kwargs)])
        return _found(chart, "text", "_gph_note_x")[0][0]["mark"]

    assert text(position="bottom")["yOffset"] == {"expr": "13"}
    assert text(position="right")["dx"] == 10
    with pytest.raises(ValueError, match="Note.position"):
        text(position="center")


def test_note_leaves_the_percentage_in_between():
    def dx(**kwargs):
        chart = _chart(progress="progress", notes=[gph.Note("n", "2026-01-10", "Zeta")], **kwargs)
        return _found(chart, "text", "_gph_note_x")[0][0]["mark"]["dx"]

    assert dx() == 10 and dx(show_progress=True) > 35  # after "100%"


def test_note_above_the_first_row_gets_its_own():
    """Otherwise it would be written over the date axis."""
    plain, noted = (_texts(_chart(notes=notes)) for notes in (
        [], [gph.Note("Kick-off", "2026-01-05", "Zeta")]))
    assert noted["Kick-off"][1] > 5
    assert noted["Zeta"][1] - plain["Zeta"][1] == pytest.approx(36)
    below = _texts(_chart(notes=[gph.Note("Kick-off", "2026-01-13", "Beta", position="top")]))
    assert below["Zeta"] == plain["Zeta"]  # in the other rows it isn't needed


@pytest.mark.parametrize("kwargs", [{}, {"show_labels": False}, {"row": "owner"},
                                    {"color": "team", "legend_zoom": True}])
def test_rows_keep_their_order(kwargs):
    notes = [gph.Note("n", "2026-01-22", "Alpha"), gph.Note("n", "2026-01-12", "Mid")]
    plain, noted = (_texts(_chart(notes=n, **kwargs)) for n in ([], notes))
    moved = {noted[name][1] - plain[name][1] for name in ("Zeta", "Beta", "Mid", "Alpha")}
    assert moved in ({0}, {36})  # all of them the same: nothing or the row above for a note


def test_note_of_a_repeated_task_goes_to_the_closest_one():
    df = pd.DataFrame({"task": ["Call", "Call"], "start": ["2026-01-01", "2026-02-01"],
                       "end": ["2026-01-05", "2026-02-05"]})
    for day, row in (("2026-01-03", 0), ("2026-02-03", 1), ("2026-01-28", 1), ("2026-01-08", 0)):
        chart = _chart(df, notes=[gph.Note("n", day, "Call")])
        slots = [r["_gph_slot"] for r in next(
            rows for rows in chart.to_dict()["datasets"].values() if len(rows) == 2)]
        assert _found(chart, "point", "_gph_note_x")[0][1]["_gph_slot"] == slots[row]


def test_notes_that_are_not_drawn():
    notes = [gph.Note("n", "2026-01-05", "Nope"), gph.Note("n", None, "Zeta"),
             gph.Note("n", "2026-01-05", None)]
    assert _chart(notes=notes).to_dict() == _chart().to_dict()


def test_legend_zoom_hides_the_notes_with_their_tasks():
    chart = _chart(color="team", legend_zoom=True, notes=[gph.Note("n", "2026-01-05", "Zeta"),
                                                          gph.Note("n", "2026-01-25", "Alpha")],
                   ref_bands=[gph.RefBand("2026-01-05", "2026-01-08")])
    for mark in ("point", "text"):
        found = _found(chart, mark, "_gph_note_x")
        assert [row["team"] for _, row in found] == ["x", "y"]
        assert all(layer["transform"] == [{"filter": {"param": "gph_gantt_legend"}}]
                   for layer, _ in found)
    assert "transform" not in _found(chart, "rect", "_gph_band_start")[0][0]


def test_hidden_notes_do_not_stretch_the_periods():
    chart = _chart(color="team", legend_zoom=True, time_unit="month",
                   notes=[gph.Note("n", "2026-03-05", "Zeta")])
    (tasks, _), (notes, row) = _found(chart, "rule", "_gph_from")
    assert row["_gph_to"].startswith("2026-04-01") and row["team"] == "x"
    assert notes["transform"] == tasks["transform"]


def test_annotations_extend_the_dates():
    def months(**kwargs):
        svg = _svg(_chart(time_unit="month", width=900, **kwargs))
        return re.findall(r">((?:Dec|Jan|Feb|Mar) 202\d)<", svg)

    assert months() == ["Jan 2026"]
    assert months(ref_lines=[gph.RefLine("2026-03-10")]) == ["Jan 2026", "Feb 2026", "Mar 2026"]
    assert months(ref_bands=[gph.RefBand("2025-12-20", "2026-01-31")]) == ["Dec 2025", "Jan 2026"]
    assert months(notes=[gph.Note("n", "2026-02-10", "Zeta")]) == ["Jan 2026", "Feb 2026"]


def test_series_gives_the_color_of_its_group():
    options = {"ref_lines": [gph.RefLine("2026-01-15", label="Line", series="x")],
               "ref_bands": [gph.RefBand("2026-01-05", "2026-01-08", label="Band", series="y")],
               "notes": [gph.Note("n", "2026-01-12", "Beta", series="y"),
                         gph.Note("n", "2026-01-12", "Beta", color="#123456")]}
    chart = _chart(color="team", **options)
    x, y = (theme.scale_color(group).to_dict() for group in "xy")
    assert _found(chart, "rule", "_gph_ref")[0][0]["mark"]["color"] == x
    assert _found(chart, "rect", "_gph_band_start")[0][0]["mark"]["color"] == y
    rings = [layer["mark"]["color"] for layer, _ in _found(chart, "point", "_gph_note_x")]
    assert rings == [y, "#123456"]
    with pytest.raises(ValueError, match="not available"):
        _chart(**options)  # without `color` there are no groups


@pytest.mark.parametrize("position", ["right", "bottom"])
def test_legend_leaves_room_for_the_notes(position):
    def offset(**kwargs):
        spec = _chart(color="team", legend_position=position, **kwargs).to_dict()
        return next(layer["encoding"]["color"]["legend"] for layer in spec["layer"]
                    if "color" in layer.get("encoding", {})).get("offset")

    note = gph.Note("A long note", "2026-01-30", "Alpha", position=position)
    assert offset() is None and offset(notes=[note]) > 18  # Vega's default


@pytest.mark.parametrize("kwargs", [
    {"ref_lines": [gph.RefLine("mean")]}, {"ref_lines": [gph.RefLine(None)]},
    {"ref_bands": [gph.RefBand("soon", "2026-01-05")]}, {"ref_bands": [gph.RefBand()]},
    {"notes": [gph.Note("n", "soon", "Zeta")]},
])
def test_errors(kwargs):
    with pytest.raises(ValueError, match="must be a date|needs start"):
        _chart(**kwargs)


@pytest.mark.parametrize("df", [DF.iloc[:0], DF.iloc[:1], DF.assign(start=None),
                                DF.assign(start=pd.to_datetime(DF["start"]).dt.tz_localize("UTC"),
                                          end=pd.to_datetime(DF["end"]).dt.tz_localize("UTC"))])
def test_robust_data(df):
    chart = _chart(df, today="2026-01-12", ref_lines=[gph.RefLine("2026-01-15", label="Line")],
                   ref_bands=[gph.RefBand("2026-01-05", "2026-01-08", label="Band")],
                   notes=[gph.Note("n", "2026-01-05", "Zeta")])
    vlc.vegalite_to_vega(chart.to_dict())


def test_input_is_not_modified():
    df, note = DF.copy(), {"text": "n", "x": "2026-01-05", "y": "Zeta"}
    band = {"start": "2026-01-05", "end": "2026-01-08", "label": "Band"}
    _chart(df, notes=[note], ref_bands=[band])
    pd.testing.assert_frame_equal(df, DF)
    assert note == {"text": "n", "x": "2026-01-05", "y": "Zeta"}
    assert band == {"start": "2026-01-05", "end": "2026-01-08", "label": "Band"}
