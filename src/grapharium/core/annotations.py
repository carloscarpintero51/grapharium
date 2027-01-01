"""
Annotations that explain the data: bands over a range of an axis (RefBand) and notes anchored to a
point (Note). With the reference lines (core.reference), they are the three kinds of annotation.

Each chart takes them as lists (`ref_bands`, `notes`) and draws them with ref_band_layers and
note_layers, which are told how to encode each axis so that they share scale and axis with the rest.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args

import altair as alt
import pandas as pd

from grapharium.core import theme
from grapharium.core.reference import AxisKind

NotePosition = Literal["top", "bottom", "left", "right"]
NOTE_POSITIONS = get_args(NotePosition)

# Internal columns in the data of each annotation
_START, _END = "_gph_band_start", "_gph_band_end"
_X, _Y = "_gph_note_x", "_gph_note_y"
_TEXT = "_gph_annotation_text"

_FONT_SIZE = 11
_LINE_HEIGHT = 13  # px between the lines of a note
_MARKER_SIZE = 50  # area (px²) of the ring of a note: about 8 px in diameter
_MARKER_RADIUS = 4
_LEADER_FROM = 20  # distance (px) from which a line joins the text with its point
_LEADER_GAP = 3  # px between that line and the text
BAND_LABEL_ROOM = 14  # height (px) of the row of band labels at the top of the chart


@dataclass(frozen=True)
class RefBand:
    """
    A shaded range of an axis: a target range, a recession, a season...

    start / end : limits of the band, in values of the axis: numbers on the y axis; on the x axis,
        dates ("2007-12-01" or pd.Timestamp), numbers or categories, whatever the chart has. With
        categories, both are included whole (start and end can be the same one). None = up to the
        edge of the chart (e.g. RefBand(start=30) = from 30 upwards). One of the two is required.
    axis : "y" (horizontal band, the default) or "x" (vertical band).
    label : text inside the band, at its top: on the left in horizontal bands and next to the start
        in vertical ones (to the end, without a start). None = no text.
    color : CSS color of the band and its text. None = the theme's neutral gray. Prefer mid tones:
        they read well in light and dark mode.
    opacity : of the fill, from 0 to 1. Low, so that the data stands out.

    Examples::

        RefBand(18, 24, label="Comfort zone", color="#00A972")
        RefBand("2007-12-01", "2009-06-01", axis="x", label="Recession")
        RefBand(start=30, label="Too hot", color="#E0262F")
    """

    start: Any = None
    end: Any = None
    axis: Literal["x", "y"] = "y"
    label: str | None = None
    color: str | None = None
    opacity: float = 0.15


@dataclass(frozen=True)
class Note:
    """
    A short text anchored to a point of the chart.

    text : the note. "\\n" starts a new line.
    x / y : the point, in values of each axis (x: a date, a number or a category, whatever the chart
        has). A note without one of them (None or NaN) isn't drawn.
    position : side of the point where the text goes: "top" (the default), "bottom", "left" or
        "right".
    distance : px between the point and the text. From 20 px, a thin line joins them: useful to
        take the text out of a crowded area.
    marker : draws a ring around the point.
    color : CSS color of the note. None = the theme's neutral gray. Prefer mid tones: they read well
        in light and dark mode.

    Examples::

        Note("Record", x="2007-10-01", y=707)
        Note("iPhone\\nlaunch", x="2007-06-01", y=122, position="left", distance=40)
    """

    text: str
    x: Any
    y: float
    position: NotePosition = "top"
    distance: float = 10
    marker: bool = True
    color: str | None = None


def ref_band_layers(
    bands: Sequence[RefBand | dict] | None,
    *,
    x_channel: Callable[[str], alt.X],
    y_channel: Callable[[str], alt.Y],
    x_kind: AxisKind,
    clip: bool = False,
) -> tuple[list[alt.Chart], list[alt.Chart]]:
    """
    Layers of the bands: (rectangles, texts). The rectangles go below everything and the texts on
    top of the data.

    bands : the bands (RefBand or a dict with the same fields). None or [] = none.
    x_channel / y_channel : build the encoding of a field on each axis, with the same title, axis
        and scale as the rest of the chart.
    x_kind : type of the x axis ("T", "Q" or "N"), to convert the limits.
    clip : clips the bands to the data area (with zoom/pan).
    """
    rects, texts = [], []
    for band in bands or []:
        band = RefBand(**band) if isinstance(band, dict) else band
        start, end = _limits(band, x_kind)
        color = band.color or theme.NEUTRAL
        channel, second = (x_channel, alt.X2) if band.axis == "x" else (y_channel, alt.Y2)
        edge = alt.X2Value if band.axis == "x" else alt.Y2Value
        key = band.axis

        def at(column: str, side: int = 0) -> alt.X | alt.Y:
            """Position of a limit: a category takes its whole step (side 0 = its start, 1 = its
            end), so a band covers the first and last ones completely."""
            whole = key == "x" and x_kind == "N"
            return channel(column).bandPosition(side) if whole else channel(column)

        base = alt.Chart(pd.DataFrame({_START: [start], _END: [end], _TEXT: [band.label]}))
        if start is not None and end is not None:
            last = second(_END, bandPosition=1) if key == "x" and x_kind == "N" else second(_END)
            span = {key: at(_START), f"{key}2": last}
        elif end is None:  # up to the right or top edge
            span = {key: at(_START), f"{key}2": edge("width" if key == "x" else 0)}
        else:  # from the left or bottom edge
            span = {key: at(_END, 1), f"{key}2": edge(0 if key == "x" else "height")}
        rects.append(
            base.mark_rect(color=color, opacity=band.opacity, clip=clip).encode(**span)
        )
        if band.label:
            column, place = _band_text(band.axis, start, end)
            where = {} if column is None else {key: at(column, int(column == _END))}
            texts.append(
                # Clipped in horizontal bands: if the axis barely reaches the band, its text would
                # be written over the labels of the axis
                base.mark_text(color=color, fontSize=_FONT_SIZE, clip=clip or key == "y", **place)
                .encode(text=alt.Text(f"{_TEXT}:N"), **where)
            )
    return rects, texts


def band_label_room(bands: Sequence[RefBand | dict] | None) -> float:
    """
    Height (px) taken at the top of the chart by the labels of the vertical bands: the texts of the
    vertical reference lines start below it (`text_top` of ref_line_layers). 0 = no labels there.
    """
    for band in bands or []:
        band = RefBand(**band) if isinstance(band, dict) else band
        if band.axis == "x" and band.label:
            return BAND_LABEL_ROOM
    return 0


def note_layers(
    notes: Sequence[Note | dict] | None,
    *,
    x_channel: Callable[[str], alt.X],
    y_channel: Callable[[str], alt.Y],
    x_kind: AxisKind,
    clip: bool = False,
) -> list[alt.Chart]:
    """
    Layers of the notes (line to the text, ring and text), to put on top of the data. Same
    arguments as ref_band_layers.
    """
    layers = []
    for note in notes or []:
        note = Note(**note) if isinstance(note, dict) else note
        if note.position not in NOTE_POSITIONS:
            raise ValueError(f"Note.position must be one of {list(NOTE_POSITIONS)}; "
                             f"got {note.position!r}")
        if pd.isna(note.x) or pd.isna(note.y):
            continue
        color = note.color or theme.NEUTRAL
        data = pd.DataFrame({_X: [_position(note.x, x_kind, "Note.x")],
                             _Y: [_position(note.y, "Q", "Note.y")], _TEXT: [note.text]})
        base = alt.Chart(data).encode(x=x_channel(_X), y=y_channel(_Y))
        axis, sign = {"top": ("y", -1), "bottom": ("y", 1),
                      "left": ("x", -1), "right": ("x", 1)}[note.position]

        if note.distance >= _LEADER_FROM:
            start = _MARKER_RADIUS if note.marker else 0
            second = {"y2": alt.Y2(_Y)} if axis == "y" else {"x2": alt.X2(_X)}
            layers.append(
                base.mark_rule(color=color, strokeWidth=1, clip=clip, **{
                    f"{axis}Offset": sign * start,
                    f"{axis}2Offset": sign * (note.distance - _LEADER_GAP),
                }).encode(**second)
            )
        if note.marker:
            layers.append(
                base.mark_point(filled=False, size=_MARKER_SIZE, color=color, strokeWidth=1.5,
                                opacity=1, clip=clip)
            )
        layers.append(
            base.mark_text(color=color, fontSize=_FONT_SIZE, lineBreak="\n",
                           lineHeight=_LINE_HEIGHT, clip=clip,
                           **_note_text(note.position, sign * note.distance,
                                        str(note.text).count("\n")))
            .encode(text=alt.Text(f"{_TEXT}:N"))
        )
    return layers


def _limits(band: RefBand, x_kind: AxisKind) -> tuple[Any, Any]:
    """Limits of the band as values of its axis, in order. None = the edge of the chart."""
    if band.axis not in ("x", "y"):
        raise ValueError(f"RefBand.axis must be 'x' or 'y', got {band.axis!r}")
    if band.start is None and band.end is None:
        raise ValueError("RefBand needs start, end or both")
    if not 0 <= band.opacity <= 1:
        raise ValueError(f"RefBand.opacity must be from 0 to 1, got {band.opacity!r}")
    kind = x_kind if band.axis == "x" else "Q"
    start, end = (
        None if value is None else _position(value, kind, f"RefBand.{name}")
        for name, value in (("start", band.start), ("end", band.end))
    )
    if kind != "N" and start is not None and end is not None and start > end:
        start, end = end, start
    return start, end


def _position(value: Any, kind: AxisKind, name: str) -> Any:
    """`value` as a position of an axis of type `kind`, with a clear error if it isn't one."""
    if kind == "N":
        return value
    try:
        return pd.Timestamp(value) if kind == "T" else float(value)
    except (TypeError, ValueError) as error:
        expected = "a date" if kind == "T" else "a number"
        raise ValueError(f"{name} must be {expected} on this axis, got {value!r}") from error


def _band_text(axis: str, start: Any, end: Any) -> tuple[str | None, dict]:
    """
    (column with its position, mark properties) of the text of a band, at the top of it: on the left
    in horizontal bands (without an end, at the top of the chart: column None) and next to the start
    in vertical ones (without a start, next to the end). The texts of the reference lines go on the right and, in vertical lines, one row below
    (band_label_room).
    """
    if axis == "y":
        place = {"x": 0, "align": "left", "dx": 4, "baseline": "top", "dy": 3}
        return (None, {**place, "y": 0}) if end is None else (_END, place)
    after = start is not None
    return (_START if after else _END), {
        "y": 0, "baseline": "top", "dy": 2,
        "align": "left" if after else "right", "dx": 4 if after else -4,
    }


def _note_text(position: NotePosition, offset: float, breaks: int) -> dict:
    """
    Mark properties of the text of a note, `offset` px away from its point (with its sign). Vega
    places the first line and writes the others below: with `breaks` line breaks, the whole block
    moves up (above the point) or is centered (at its sides).
    """
    extra = breaks * _LINE_HEIGHT
    if position == "top":
        return {"align": "center", "baseline": "bottom", "dy": offset - extra}
    if position == "bottom":
        return {"align": "center", "baseline": "top", "dy": offset}
    return {"align": "right" if position == "left" else "left", "baseline": "middle",
            "dx": offset, "dy": -extra / 2}
