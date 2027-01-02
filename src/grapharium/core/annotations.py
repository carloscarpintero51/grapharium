"""
Annotations that explain the data: bands over a range of an axis (RefBand) and notes anchored to a
point (Note). With the reference lines (core.reference), they are the three kinds of annotation.

Each chart takes them as lists (`ref_bands`, `notes`) and draws them with ref_band_layers and
note_layers, which are told how to encode each axis so that they share scale and axis with the rest.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, get_args

import altair as alt
import pandas as pd

from grapharium.core import theme
from grapharium.core.reference import AxisKind, RefLine

NotePosition = Literal["top", "bottom", "left", "right"]
NOTE_POSITIONS = get_args(NotePosition)

# Internal columns in the data of each annotation
_START, _END = "_gph_band_start", "_gph_band_end"
_X, _Y = "_gph_note_x", "_gph_note_y"
_TEXT = "_gph_annotation_text"

_FONT_SIZE = 11
_LINE_HEIGHT = 13  # px between the lines of a note
_MARKER_SIZE = 50  # area (px²) of the ring of a note: about 8 px in diameter
_LEADER_FROM = 20  # distance (px) from which a line joins the text with its point
_LEADER_GAP = 3  # px between that line and the text
_CHAR_PX = 6.5  # average width of a character, to estimate the room of a text
BAND_LABEL_ROOM = 14  # height (px) of the row of band labels at the top of the chart


@dataclass(frozen=True)
class RefBand:
    """
    A shaded range of an axis: a target range, a recession, a season...

    start / end : limits of the band, in values of the axis: numbers on the y axis; on the x axis,
        dates ("2007-12-01" or pd.Timestamp), numbers or categories, whatever the chart has. With
        categories, both are included whole (start and end can be the same one), and in gantt_chart
        so are both days. None = up to the edge of the chart (e.g. RefBand(start=30) = from 30
        upwards). One of the two is required.
    axis : "y" (horizontal band, the default) or "x" (vertical band). In the bar charts, "y" = a
        range of values and "x" = a range of categories, whatever their orientation. In gantt_chart
        it has no effect: the bands are always ranges of dates.
    label : text inside the band, at its top: on the left in horizontal bands and next to the start
        in vertical ones (to the end, without a start). In the bar charts, outside the data area.
        None = no text.
    color : CSS color of the band and its text. None = the theme's neutral gray. Prefer mid tones:
        they read well in light and dark mode.
    opacity : of the fill, from 0 to 1. Low, so that the data stands out.
    series : takes the color of that series (unless `color` is given). In dual_axis_chart it also
        picks the axis of a horizontal band.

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
    series: str | None = None


@dataclass(frozen=True)
class Note:
    """
    A short text anchored to a point of the chart.

    text : the note. "\\n" starts a new line; empty, only the ring is drawn.
    x / y : the point, in values of each axis (x: a date, a number or a category, whatever the chart
        has). In horizontal bars, `x` is still the category and `y` the value. In gantt_chart, `x` is
        a date and `y` the name of a task. A note without one of them (None or NaN) isn't drawn.
    position : side of the point where the text goes: "top", "bottom", "left" or "right". None =
        "top"; in the bar charts and gantt_chart, beyond the end of the bar (e.g. "right" in
        horizontal ones), and in roc_curve_chart and precision_recall_chart, "right" if it fits.
    distance : px between the point and the text. From 20 px, a thin line joins them: useful to
        take the text out of a crowded area.
    marker : draws a ring around the point.
    color : CSS color of the note. None = the theme's neutral gray. Prefer mid tones: they read well
        in light and dark mode.
    series : takes the color of that series (unless `color` is given). In dual_axis_chart it also
        picks the axis of `y`, and in grouped_bar_chart, the bar of the group.

    Examples::

        Note("Record", x="2007-10-01", y=707)
        Note("iPhone\\nlaunch", x="2007-06-01", y=122, position="left", distance=40)
    """

    text: str
    x: Any
    y: float | str
    position: NotePosition | None = None
    distance: float = 10
    marker: bool = True
    color: str | None = None
    series: str | None = None


def ref_band_layers(
    bands: Sequence[RefBand | dict] | None,
    *,
    x_channel: Callable[[str], alt.X],
    y_channel: Callable[[str], alt.Y],
    x_kind: AxisKind,
    y_kind: AxisKind = "Q",
    series_colors: dict[Any, str | alt.ExprRef] | None = None,
    clip: bool = False,
    text_outside: bool = False,
    category_pad: float = 0,
    top: float = 0,
    y_reversed: bool = False,
) -> tuple[list[alt.Chart], list[alt.Chart]]:
    """
    Layers of the bands: (rectangles, texts). The rectangles go below everything and the texts on
    top of the data.

    bands : the bands (RefBand or a dict with the same fields). None or [] = none.
    x_channel / y_channel : build the encoding of a field on each axis, with the same title, axis
        and scale as the rest of the chart.
    x_kind / y_kind : type of each axis ("T", "Q" or "N"), to convert the limits. A y axis of
        categories has the first one at the top (horizontal bars).
    series_colors : color of each series (theme.scale_color), for RefBand.series. None = the chart
        has no series: RefBand.series raises ValueError.
    clip : clips the bands to the data area (with zoom/pan).
    text_outside : writes the texts outside the data area (above vertical bands, to the right of
        horizontal ones), for charts whose marks would cover them.
    category_pad : on an axis of categories with a gap between them (bars), half of that gap as a
        fraction of the width of a category: the band covers it too.
    top : px from the top edge of the chart to the area of the y scale, when something else takes
        the top part (the box of histogram_boxplot). The horizontal bands without an end stop there
        and the texts of the vertical ones start there; the vertical bands cross everything.
    y_reversed : the numbers of the y axis go down (ranks, with 1 at the top).
    """
    rects, texts = [], []
    for band in bands or []:
        band = RefBand(**band) if isinstance(band, dict) else band
        kind = x_kind if band.axis == "x" else y_kind
        start, end = _limits(band, kind)
        color = _color(band, series_colors)
        channel, second = (x_channel, alt.X2) if band.axis == "x" else (y_channel, alt.Y2)
        edge = alt.X2Value if band.axis == "x" else alt.Y2Value
        key = band.axis
        categories = kind == "N"
        # Edges of the chart before the start and after the end: numbers go up, categories down
        down = categories or y_reversed
        first, last = ((0, "width") if key == "x" else (0, "height") if down
                       else ("height", top))

        def at(column: str, side: int = 0) -> alt.X | alt.Y:
            """Position of a limit: a category takes its whole step (side 0 = its start, 1 = its
            end), so a band covers the first and last ones completely."""
            return channel(column).bandPosition(side) if categories else channel(column)

        def pad(sign: int) -> alt.ExprRef:
            return alt.expr(f"{sign * category_pad:.6g} * bandwidth('{key}')")

        base = alt.Chart(pd.DataFrame({_START: [start], _END: [end], _TEXT: [band.label]}))
        if start is not None and end is not None:
            limit = second(_END, bandPosition=1) if categories else second(_END)
            span, pads = {key: at(_START), f"{key}2": limit}, {"": -1, "2": 1}
        elif end is None:  # up to the edge after the start
            span, pads = {key: at(_START), f"{key}2": edge(last)}, {"": -1}
        else:  # from the edge before the end
            span, pads = {key: at(_END, 1), f"{key}2": edge(first)}, {"": 1}
        offsets = ({f"{key}{n}Offset": pad(sign) for n, sign in pads.items()}
                   if categories and category_pad else {})
        rects.append(
            base.mark_rect(color=color, opacity=band.opacity, clip=clip, **offsets).encode(**span)
        )
        if band.label:
            column, place = _band_text(key, start, end, down, text_outside, top)
            where = {} if column is None else {key: at(column, int(column == _END))}
            # Clipped in horizontal bands: if the axis barely reaches the band, its text would be
            # written over the labels of the axis
            cut = clip or (key == "y" and not text_outside)
            texts.append(
                base.mark_text(color=color, fontSize=_FONT_SIZE, clip=cut, **place)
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
    y_kind: AxisKind = "Q",
    series_colors: dict[Any, str | alt.ExprRef] | None = None,
    clip: bool = False,
    rooms: Sequence[float] | None = None,
    series_field: str | None = None,
    series_shift: Callable[[Any], str | None] | None = None,
    y_field: str = _Y,
    marker_size: float = _MARKER_SIZE,
) -> list[alt.Chart]:
    """
    Layers of the notes (line to the text, ring and text), to put on top of the data. The arguments
    in common are those of ref_band_layers.

    rooms : px already taken next to the point of each note (the label of its bar): its line and its
        text go after them. None = nothing.
    series_field : column where the series of the note goes, to filter it with the legend. None =
        without it.
    series_shift : Vega expression with the px from the center of the category to the mark of a
        series (grouped bars), along the axis of categories; for a note without a series it gets
        None. None = at the center.
    y_field : column where the `y` of the notes goes. An axis of categories with `sort` and without
        a fixed domain needs the same one as the data, or Vega-Lite ignores the order.
    marker_size : area (px²) of the ring, for charts whose points are larger than the default one.
    """
    layers = []
    radius = math.ceil(marker_size ** 0.5 / 2)
    notes = as_list(notes, Note)
    for note, room in zip(notes, rooms or [0] * len(notes)):
        position = note.position or "top"
        if position not in NOTE_POSITIONS:
            raise ValueError(f"Note.position must be one of {list(NOTE_POSITIONS)}; "
                             f"got {note.position!r}")
        color = _color(note, series_colors)
        if pd.isna(note.x) or pd.isna(note.y):
            continue
        data = pd.DataFrame({_X: [_position(note.x, x_kind, "Note.x")],
                             y_field: [_position(note.y, y_kind, "Note.y")], _TEXT: [note.text]})
        if series_field:
            data[series_field] = note.series
        base = alt.Chart(data).encode(x=x_channel(_X), y=y_channel(y_field))
        axis, sign = {"top": ("y", -1), "bottom": ("y", 1),
                      "left": ("x", -1), "right": ("x", 1)}[position]
        shifted = "x" if x_kind == "N" else "y"  # axis along which series_shift moves the note
        shift = series_shift(note.series) if series_shift else None

        def offset(key: str, px: float = 0) -> dict:
            """Offset of a position of the mark ("x", "x2"...), with the shift of the series."""
            if shift is not None and key[0] == shifted:
                return {f"{key}Offset": alt.expr(f"{shift} + {px:g}" if px else shift)}
            return {f"{key}Offset": px} if px else {}

        if note.distance >= _LEADER_FROM:
            start = max(room, radius if note.marker else 0)
            second = {"y2": alt.Y2(y_field)} if axis == "y" else {"x2": alt.X2(_X)}
            layers.append(
                base.mark_rule(
                    color=color, strokeWidth=1, clip=clip,
                    **offset("y" if axis == "x" else "x"), **offset(axis, sign * start),
                    **offset(f"{axis}2", sign * (room + note.distance - _LEADER_GAP)),
                ).encode(**second)
            )
        if note.marker:
            layers.append(
                base.mark_point(filled=False, size=marker_size, color=color, strokeWidth=1.5,
                                opacity=1, clip=clip, **offset(shifted))
            )
        if note.text != "":
            layers.append(
                base.mark_text(color=color, fontSize=_FONT_SIZE, lineBreak="\n",
                               lineHeight=_LINE_HEIGHT, clip=clip, **offset(shifted),
                               **_note_text(position, sign * (room + note.distance),
                                            str(note.text).count("\n")))
                .encode(text=alt.Text(f"{_TEXT}:N"))
            )
    return layers


def on_categories(
    annotations: Sequence[RefLine | RefBand | Note], order: Sequence,
    label: Callable[[Any], Any] = str,
) -> list:
    """
    The annotations of a chart with categories on x, with each position as it is in `order`.
    Those on a category that isn't there (removed by a filter, by a maximum of bars...) are left
    out: they would add an empty category. Horizontal lines and bands don't depend on x.

    label : how the chart writes a value of x (e.g. a date as a month).
    """
    known = {str(category): i for i, category in enumerate(order)}

    def find(value: Any) -> int | None:
        if str(value) in known:
            return known[str(value)]
        try:
            return known.get(str(label(value)))
        except (TypeError, ValueError):
            return None

    kept = []
    for item in annotations:
        if isinstance(item, Note):
            at = find(item.x)
            if at is not None:
                kept.append(replace(item, x=order[at]))
            continue
        if item.axis == "x" and isinstance(item, RefLine):
            at = find(item.value)
            if at is None:
                continue
            item = replace(item, value=order[at])
        elif item.axis == "x":
            limits = [None if v is None else find(v) for v in (item.start, item.end)]
            if any(at is None and v is not None for at, v in zip(limits, (item.start, item.end))):
                continue
            if None not in limits:
                limits.sort()
            start, end = (None if at is None else order[at] for at in limits)
            item = replace(item, start=start, end=end)
        kept.append(item)
    return kept


def as_list(annotations: Sequence | None, cls: type) -> list:
    """The annotations as objects of `cls` (they can come as dicts). None = []."""
    return [cls(**item) if isinstance(item, dict) else item for item in annotations or []]


def note_size(note: Note, axis: Literal["x", "y"]) -> float:
    """Estimated px that a note takes along an axis, from its point to the end of its text, when
    the text is on one of the sides of that axis."""
    lines = str(note.text).split("\n")
    return note.distance + (max(map(text_width, lines)) if axis == "x"
                            else _LINE_HEIGHT * len(lines))


def text_width(text: str) -> float:
    """Estimated width (px) of the text of an annotation."""
    return _CHAR_PX * len(text)


def _color(
    item: RefBand | Note, series_colors: dict[Any, str | alt.ExprRef] | None,
) -> str | alt.ExprRef:
    """Color of a band or a note: its own, that of its series or gray."""
    if item.series is not None and item.series not in (series_colors or {}):
        name = type(item).__name__
        raise ValueError(f"{name}.series {item.series!r} not found in {list(series_colors)}"
                         if series_colors else
                         f"{name}.series is not available: the chart has no series with a color")
    return item.color or (series_colors or {}).get(item.series) or theme.NEUTRAL


def _limits(band: RefBand, kind: AxisKind) -> tuple[Any, Any]:
    """Limits of the band as values of its axis, of type `kind`, in order. None = the edge of the
    chart."""
    if band.axis not in ("x", "y"):
        raise ValueError(f"RefBand.axis must be 'x' or 'y', got {band.axis!r}")
    if band.start is None and band.end is None:
        raise ValueError("RefBand needs start, end or both")
    if not 0 <= band.opacity <= 1:
        raise ValueError(f"RefBand.opacity must be from 0 to 1, got {band.opacity!r}")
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


def _band_text(
    axis: str, start: Any, end: Any, down: bool, outside: bool, top: float = 0,
) -> tuple[str | None, dict]:
    """
    (column with its position, mark properties) of the text of a band, at the top of it: on the left
    in horizontal bands (without a limit there, at the top of the chart: column None) and next to
    the start in vertical ones (without a start, next to the end). The texts of the reference lines
    go on the right and, in vertical lines, one row below (band_label_room).

    With `outside`, past the right edge in horizontal bands and above the chart in vertical ones.
    `down`: the y axis goes down (its start is at the top). `top`: see ref_band_layers.
    """
    if axis == "y":
        place = {"x": "width" if outside else 0, "align": "left", "baseline": "top", "dy": 3,
                 "dx": 4}
        limit, column = (start, _START) if down else (end, _END)
        return (None, {**place, "y": top}) if limit is None else (column, place)
    if outside:
        place = {"y": 0, "align": "left", "baseline": "bottom", "dy": -2}
        return (None, {**place, "x": 0}) if start is None else (_START, place)
    after = start is not None
    return (_START if after else _END), {
        "y": top, "baseline": "top", "dy": 2,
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
