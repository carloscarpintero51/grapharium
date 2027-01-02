"""
Extremes line: the evolution of a single series colored by its level, with the maximum and the
minimum marked. Designed for balances, prices or inventories: where it peaked and bottomed out and,
on request, which were the largest jumps.

Layers, from bottom to top: the bands, the reference lines, the line (one stretch per pair of
consecutive points), the points isolated between gaps, the point under the cursor (or the selected
one), the jump labels, the markers and texts of the maximum and the minimum, the texts of the bands
and the reference lines, the notes and, on top of everything, an invisible layer with one point per
x value that receives the hover, the click and the tooltip.
"""

from collections.abc import Sequence
from dataclasses import replace

import altair as alt
import pandas as pd

from grapharium.core import (
    ChartWidth,
    Note,
    Palette,
    RefBand,
    RefLine,
    ValueFormat,
    add_params,
    as_list,
    band_label_room,
    build_tooltip,
    click_selection,
    finalize,
    grid_kwargs,
    hover_selection,
    note_layers,
    note_size,
    on_categories,
    ref_band_layers,
    ref_line_layers,
    scale_selection,
    static_domains,
    top_n_mask,
    value_axis,
)
from grapharium.core.reference import AxisKind
from grapharium.core import theme
from grapharium.distribution import _bars as b

# Sizes (area in px² of the points) and separations (px)
_MARKER_SIZE = 70  # markers of the maximum and the minimum
_HOVER_SIZE = 80  # point under the cursor or selected
_ISOLATED_SIZE = 30  # point isolated between gaps
_EXTREME_DY = 14  # text of the maximum above, that of the minimum below
_LABEL_GAP = 4  # jump labels: separation from the point in x and in y
_Y_PADDING = 20  # margin of the y axis so the texts of the extremes fit
_AXIS_PX = 30  # px of the height taken by the x axis in Streamlit (in Jupyter it goes outside)
_MAX_Y_MARGIN = 0.3  # cap on the margin of each side (share of the height) with notes
_JUMP_PX = 16  # height taken by a jump label, from its point
_TEXT_ROW = 14  # height of each row of texts at the top of the chart (vertical reference lines)
_NOTE_NEAR = 0.01  # a note this close to a point (share of the range) is on it: usually rounded

# Internal columns (prefixed so they don't clash with the user's)
# Copy of x encoded by all the layers. The original column is not encoded, so Vega doesn't
# convert it to a date and the click returns it as ISO text ("2026-01-01T00:00:00") and not as
# milliseconds in the browser's local time.
_X = "_gph_x"
_X2 = "_gph_x2"  # x of the next point (end of the stretch)
_Y2 = "_gph_y2"  # value of the next point
_SEGMENT = "_gph_segment"  # mean value of the stretch: its color
_ISOLATED = "_gph_isolated"  # point without valid neighbors: without a dot it wouldn't show
_DIFF = "_gph_diff"  # change from the previous point (the jump)
_LABEL = "_gph_label"  # point with a jump label


def extremes_line_chart(
    df: pd.DataFrame,
    x: str = "date",
    y: str = "value",
    *,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = True,
    date_format: str = "%b %d, %Y",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    x_axis_format: str | None = None,
    auto_scale_y: bool = True,
    line_width: float = 2,
    palette: Palette | None = None,
    reverse_palette: bool = False,
    color_floor: float = 0.3,
    show_extremes: bool = True,
    max_labels: int | None = 0,
    max_color: str | None = None,
    min_color: str | None = None,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Extremes line: evolution of a single series (e.g. the balance of an account) colored by its
    level, with the maximum and the minimum marked with their value.

    The color of the line comes from the theme's sequential palette (in Streamlit,
    chartSequentialColors, which switches on its own between light and dark modes) or from
    `palette`: by default, the highest stretches get the most intense tones. The maximum has a triangle pointing up (green) and the
    minimum one pointing down (red), each one with its value. Hovering highlights the point of the
    closest x and the tooltip gives its value. For several series, line_chart.

    Sample data (one row per x)::

        | date       | balance  |
        | 2026-01-01 | 1,250.00 |
        | 2026-01-02 |   980.50 |
        | 2026-01-05 | 1,730.25 |

    Parameters
    ----------
    df : DataFrame with one row per x value. It is not modified.
    x : column of the horizontal axis. Depending on its type:
        dates (datetime) -> time axis (supports zoom/pan);
        numbers -> numeric axis (supports zoom/pan);
        text -> categories in order of appearance in `df` (no zoom/pan).
        Dates as text ("2020-01-31") are treated as categories: convert them first with
        pd.to_datetime. Rows with an empty `x` are dropped.
    y : numeric column with the value of each point. A NaN breaks the line (the gap is visible); a
        point isolated between gaps is drawn as a dot. Rows with the same `x` are averaged. The
        chart doesn't accumulate: for a balance from transactions, compute the cumulative sum first
        (df["amount"].cumsum()).
    width : "container" fits the container; an int sets the width in px.
    height : height in px.
    title : chart title (None = no title).
    x_title : title of the x axis. None = no title. It also titles `x` in the tooltip.
    y_title : title of the y axis. None = no title. It is also the name of the value in the
        tooltip.
    value_format : d3 format of the values in the tooltip and the texts (extremes and jumps), e.g.
        "$,.2f" -> $1,234.56.
    axis_format : d3 format of the y axis tick labels (e.g. "$.2s" -> $1.5k).
        None = Vega's automatic format.
    show_value_axis : shows the tick labels (numbers) of the y axis. False hides them along with
        its title.
    show_grid : shows the y axis grid (horizontal lines).
    date_format : format of the dates in the tooltip (strftime / d3-time-format directives, e.g.
        "%b %Y" -> "Oct 2026").
    tooltip_fields : extra columns in the tooltip (the first value of each x is taken).
    selection_name : name of the click selection: it picks the closest value of `x` (it leaves its
        point marked; another click on the same x releases it, shift+click adds several). Use it
        with st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. With dates, the value arrives as ISO text
        ("2026-01-01T00:00:00"): pd.to_datetime converts it. None = no selection.
    zoom : mouse wheel zoom on the x axis (double click resets it). Only with an `x` of dates or
        numbers; with categories it has no effect.
    pan : drag to move along the x axis (double click resets it). Same as zoom.
    x_axis_format : format of the x axis tick labels: d3-time-format with dates (e.g. "%Y", "%b
        %y") or d3-format with numbers (e.g. "d" for years without a comma). None = automatic: with
        dates that span 2 years or more (and no zoom/pan), one tick per year ("%Y"); otherwise,
        Vega's.
    auto_scale_y : the y axis fits the range of the data instead of starting at 0 (default: in a
        balance the variation matters). False = the axis includes 0.
    line_width : thickness of the line in px.
    palette : custom colors of the line instead of the theme's sequential palette: a Vega scheme
        ("blues", "viridis"...) or a list of CSS colors from the lowest to the highest value.
        Unlike the theme's, it looks the same in light and dark modes. None = the theme's palette.
        The maximum and the minimum have their own colors (max_color, min_color).
    reverse_palette : reverses the order of the colors.
    color_floor : share of the palette (0-1) skipped at its start (the colors of the lowest values
        or, with reverse_palette, of the highest ones). The first tones of the sequential palette
        are close to the background (almost white in light mode, almost black in dark mode), so
        those values would barely show. It also applies to `palette`: use 0 for the whole palette,
        e.g. so the lowest value gets exactly the first color of a list.
    show_extremes : marks the maximum and the minimum with their triangle and their value. If they
        are repeated, the first time is marked; if they coincide (a flat or one-point series), only
        the maximum.
    max_labels : besides the extremes, labels the n points with the largest change from the
        previous one (the jumps, up or down). 0 = none; None = all the points.
    max_color : custom CSS color of the triangle and the value of the maximum. None = the theme's
        green. It looks the same in light and dark modes: a mid tone works best.
    min_color : same for the minimum. None = the theme's red.
    ref_lines : reference lines (list of core.RefLine or dicts with its fields): vertical at a
        value of x (an event) or horizontal at a value of y or a statistic ("mean", "median",
        "min", "max"), with their own dash, color, thickness and text. RefLine.series is not
        available: there is a single series. See core.RefLine.
    ref_bands : shaded ranges below the line (list of core.RefBand or dicts with its fields):
        vertical over a range of x (a recession) or horizontal over a range of y (a target range).
        Their limits count for the domain of the axis. See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), to explain
        a peak or a change. On the maximum, the minimum or a labeled jump, the text goes after
        their value; on the first two there is no ring: the triangle marks the point. See core.Note.

    With categories in `x`, the lines, bands and notes on one that isn't in the chart aren't drawn.
    """
    high_color = theme.own_color(max_color, theme.POSITIVE, "max_color")
    low_color = theme.own_color(min_color, theme.NEGATIVE, "min_color")
    colors = theme.palette_scale(palette, diverging=False, reverse=reverse_palette)
    if not 0 <= color_floor < 1:
        raise ValueError(f"extremes_line_chart: color_floor must be in [0, 1); "
                         f"got {color_floor!r}.")
    if max_labels is not None and max_labels < 0:
        raise ValueError(f"extremes_line_chart: max_labels must be >= 0 or None; "
                         f"got {max_labels!r}.")

    data, x_kind = _prepare(df, x, y, tooltip_fields)
    order = data[x].tolist()
    points = data.dropna(subset=[y])
    high, low = _extremes(points[y])
    shown_extremes = [i for i in (high, low) if i is not None] if show_extremes else []
    data[_DIFF] = data[y].diff()
    data[_LABEL] = (
        top_n_mask(data[_DIFF], max_labels) & data[y].notna()
        & ~data.index.isin(shown_extremes)  # the extremes already have their text
    )
    segments = _segments(data, y)
    if x_kind == "T":
        # Only the click reads the original column: dates as ISO text so the event arrives the same
        # in Streamlit (Arrow) and in Jupyter (JSON)
        data[x] = _iso(data[x])
    points = data.dropna(subset=[y])

    continuous = x_kind in ("T", "Q")
    clip = continuous and (zoom or pan)  # with zoom/pan the marks leave the data area
    # Dates over 2+ years: one tick per year (see line_chart). Not with zoom/pan.
    yearly_ticks = (
        x_kind == "T" and not clip and len(order) > 1
        and (order[-1] - order[0]) >= pd.Timedelta(days=730)
    )

    lines, bands = as_list(ref_lines, RefLine), as_list(ref_bands, RefBand)
    notes = as_list(notes, Note)
    if x_kind == "N":
        lines, bands, notes = (on_categories(items, order) for items in (lines, bands, notes))
    notes, rooms = _place_notes(notes, points, y, x_kind, low, shown_extremes)

    axis = grid_kwargs(False)
    if x_axis_format:
        axis["format"] = x_axis_format
    elif yearly_ticks:
        axis.update(format="%Y", tickCount={"interval": "year", "step": 1})
    x_kwargs = {}
    if x_kind == "N":
        axis.update(labelAngle=0, labelOverlap=True)
        x_kwargs["sort"] = order
    elif x_kind == "Q":
        x_kwargs["scale"] = alt.Scale(zero=False)
    y_scale = _y_scale(lines, bands, notes, rooms, points[y], height) if auto_scale_y else {}

    def x_channel(field: str) -> alt.X:
        return alt.X(f"{field}:{x_kind}", title=x_title, axis=alt.Axis(**axis), **x_kwargs)

    def y_channel(field: str) -> alt.Y:
        return alt.Y(f"{field}:Q", title=y_title, scale=alt.Scale(**y_scale),
                     axis=value_axis(axis_format, show_value_axis, show_grid))

    x_enc, y_enc = x_channel(_X), y_channel(y)

    def ramp(field: str) -> alt.Color:
        """Color by level with `palette` or the theme's sequential one (without range: in
        Streamlit its theme picks it, also in dark mode)."""
        return alt.Color(f"{field}:Q", scale=_color_scale(points[y], color_floor, colors),
                         legend=None)

    hover = hover_selection(_X)  # nearest: the x closest to the cursor
    click = click_selection(selection_name, x, nearest=True)
    scales = scale_selection(zoom, pan, encodings=["x"]) if continuous else None

    # 0. Bands and reference lines, below the line; their texts, at the end
    channels = {"x_channel": x_channel, "y_channel": y_channel, "x_kind": x_kind, "clip": clip}
    layers, band_texts = ref_band_layers(bands, **channels)
    rules, line_texts = ref_line_layers(
        lines, values=points[y], value_format=value_format, date_format=date_format,
        text_top=band_label_room(bands), **channels,
    )
    layers += rules

    # 1. Line: one stretch (rule) per pair of consecutive points, colored with the mean of its
    #    ends. mark_line doesn't work: Vega-Lite groups the strokes by the color field, even if it
    #    is quantitative, and each point would end up as a loose (invisible) stroke. It carries the
    #    zoom/pan.
    line = alt.Chart(segments).mark_rule(
        strokeWidth=line_width, strokeCap="round", clip=clip,
    ).encode(x=x_enc, x2=alt.X2(_X2), y=y_enc, y2=alt.Y2(_Y2), color=ramp(_SEGMENT))
    layers.append(add_params(line, scales))

    # 2. Points isolated between gaps (without stretches on the sides they wouldn't show)
    isolated = points[points[_ISOLATED]]
    if len(isolated):
        layers.append(
            alt.Chart(isolated).mark_point(filled=True, size=_ISOLATED_SIZE, opacity=1,
                                           clip=clip)
            .encode(x=x_enc, y=y_enc, color=ramp(y))
        )

    # 3. Point under the cursor (and the one selected with a click), in the color of its level. In
    #    a filtered layer (only those points exist) and not with a conditional opacity, which would
    #    re-encode all the points on each cursor movement
    focus = [_selected(hover)] + ([_selected(click)] if click is not None else [])
    layers.append(
        alt.Chart(points).transform_filter({"or": focus})
        .mark_point(filled=True, size=_HOVER_SIZE, opacity=1, clip=clip)
        .encode(x=x_enc, y=y_enc, color=ramp(y))
    )

    # 4. Labels of the largest jumps, to the left of the point: above if it went up and below if it
    #    went down, in the gap left by the incoming stretch (one layer per side: dy and baseline
    #    don't support conditions). Without a jump (the first point, or the one after a gap), at
    #    the top right: on the left it would collide with the axis.
    labeled = points[points[_LABEL]]
    change = labeled[_DIFF]
    sides = (
        (labeled[change >= 0], "right", -_LABEL_GAP, "bottom"),
        (labeled[change < 0], "right", _LABEL_GAP, "top"),
        (labeled[change.isna()], "left", -_LABEL_GAP, "bottom"),
    )
    for side, align, dy, baseline in sides:
        if len(side):
            dx = _LABEL_GAP if align == "left" else -_LABEL_GAP
            layers.append(
                alt.Chart(side).mark_text(
                    align=align, baseline=baseline, dx=dx, dy=dy, fontSize=11,
                    color=theme.NEUTRAL, clip=clip,
                ).encode(x=x_enc, y=y_enc, text=alt.Text(f"{y}:Q", format=value_format))
            )

    # 5. Maximum and minimum: triangle and value (above the maximum, below the minimum so the line
    #    isn't covered). Fixed mid-tone colors: they are readable in light and dark and aren't
    #    confused with the palette of the line.
    extremes = [(high, high_color, "triangle-up", -_EXTREME_DY),
                (low, low_color, "triangle-down", _EXTREME_DY)]
    for index, color, shape, dy in extremes:
        if index not in shown_extremes:
            continue
        row = alt.Chart(points.loc[[index]])
        layers.append(
            row.mark_point(filled=True, shape=shape, size=_MARKER_SIZE, color=color,
                           opacity=1, clip=clip)
            .encode(x=x_enc, y=y_enc)
        )
        layers.append(
            row.mark_text(dy=dy, fontSize=11, fontWeight="bold", color=color, clip=clip,
                          **_edge_align(index, points.index))
            .encode(x=x_enc, y=y_enc, text=alt.Text(f"{y}:Q", format=value_format))
        )

    # 6. Texts of the bands and the reference lines, and the notes
    layers += band_texts + line_texts + note_layers(notes, rooms=rooms, **channels)

    # 7. Invisible layer (one point per x, on top of everything): hover, click and tooltip. Without
    #    y, all the points sit at half height and the voronoi of nearest becomes vertical strips:
    #    only the distance in x counts.
    x_tooltip = {"format": date_format} if x_kind == "T" else {}
    tooltip = build_tooltip([
        alt.Tooltip(f"{_X}:{x_kind}", title=x_title or x, **x_tooltip),
        alt.Tooltip(f"{y}:Q", title=y_title or y, format=value_format),
    ], [f for f in tooltip_fields or [] if f != y])
    selectors = alt.Chart(points).mark_point(opacity=0, clip=clip).encode(
        x=x_enc, tooltip=tooltip,
    )
    layers.append(add_params(selectors, hover, click))

    # Fixed domains: the layer of the point under the cursor (filtered by the hover) doesn't force
    # the scales to be recomputed on every movement (core.static_domains)
    fixed = [c for c in ("x", "y", "color", "size") if c != "y" or "domain" not in y_scale]
    chart = static_domains(alt.layer(*layers), channels=fixed, copy=False)
    return finalize(chart, width=width, height=height, title=title)


def _prepare(
    df: pd.DataFrame, x: str, y: str, tooltip_fields: list[str] | None,
) -> tuple[pd.DataFrame, AxisKind]:
    """
    One row per x, sorted (from lowest to highest if x is continuous, in order of appearance if it
    holds categories), with the NaN of `y` kept (they break the line), the copy of x encoded by the
    layers, the isolated point flag and the extra tooltip columns. It also returns the type of the
    x axis ("T", "Q" or "N").
    """
    data = df[[x, y]].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna(subset=[x])
    x_kind = _x_kind(data[x])
    # Repeated (same x) -> mean. If they are all NaN, it stays NaN (break).
    data = data.groupby(x, sort=x_kind != "N", as_index=False)[y].mean()
    data[_X] = data[x]
    values = data[y]
    data[_ISOLATED] = values.notna() & values.shift(1).isna() & values.shift(-1).isna()
    extra = [f for f in tooltip_fields or [] if f not in (x, y)]
    if extra:
        first = df[[x, *extra]].dropna(subset=[x]).drop_duplicates(subset=x)
        data = data.merge(first, on=x, how="left")
    return data, x_kind


def _x_kind(values: pd.Series) -> AxisKind:
    """Type of the x axis by the column: dates -> "T", numbers -> "Q", the rest -> "N"."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return "T"
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        return "Q"
    return "N"


def _iso(dates: pd.Series) -> pd.Series:
    """Dates -> ISO 8601 text ("2026-01-01T00:00:00"; with a time zone, its offset)."""
    return dates.map(pd.Timestamp.isoformat).astype(object)


def _extremes(values: pd.Series) -> tuple[object | None, object | None]:
    """
    Indexes of the maximum and the minimum (the first time they appear). Without values, None; if
    they coincide (a flat or one-point series), the minimum is None: the maximum wins.
    """
    if values.empty:
        return None, None
    high, low = values.idxmax(), values.idxmin()
    return high, (None if low == high else low)


def _place_notes(
    notes: list[Note], points: pd.DataFrame, y: str, x_kind: AxisKind, low: object,
    shown_extremes: list,
) -> tuple[list[Note], list[float]]:
    """
    The notes and the px already taken next to the point of each one, on the side of its text: the
    value of an extreme (above the maximum and below the minimum: without `position`, the note goes
    on that side too) or a jump label. On an extreme, without the ring: its triangle is there.
    """
    near = _NOTE_NEAR * (points[y].max() - points[y].min()) if len(points) else 0
    placed, rooms = [], []
    for note in notes:
        index = _point_of(note, points, y, x_kind, near)
        side, px = None, 0  # where the chart writes the value of the point, and its height
        if index in shown_extremes:
            side, px = "bottom" if index == low else "top", _Y_PADDING
            note = replace(note, position=note.position or side, marker=False)
        elif index is not None and points.at[index, _LABEL]:
            side, px = "bottom" if points.at[index, _DIFF] < 0 else "top", _JUMP_PX
        placed.append(note)
        rooms.append(px if side == (note.position or "top") else 0)
    return placed, rooms


def _point_of(
    note: Note, points: pd.DataFrame, y: str, x_kind: AxisKind, near: float,
) -> object | None:
    """Index of the point where the note is, with its value at most `near` away. None = none."""
    try:
        x = (pd.Timestamp(note.x) if x_kind == "T" else float(note.x) if x_kind == "Q"
             else note.x)
        found = points.index[(points[_X] == x) & ((points[y] - float(note.y)).abs() <= near)]
    except (TypeError, ValueError):  # not a position of these axes: note_layers explains it
        return None
    return found[0] if len(found) else None


def _y_scale(
    lines: list[RefLine], bands: list[RefBand], notes: list[Note], rooms: list[float],
    values: pd.Series, height: int,
) -> dict:
    """
    Arguments of the y scale that fits the data, with a margin above and below for the texts of the
    extremes. If a note close to an edge or the texts at the top of the chart (those of the vertical
    bands and lines) need more on one side, with the domain that leaves it there.
    """
    heights = [pd.to_numeric(note.y, errors="coerce") for note in notes]
    drawn = pd.Series([
        *values, *b.marked_values([line for line in lines if line.axis == "y"], bands), *heights,
    ], dtype=float).dropna()
    rows = sum(line.axis == "x" and bool(line.label or line.show_value) for line in lines)
    top_texts = band_label_room(bands) + rows * _TEXT_ROW
    low, high = (drawn.min(), drawn.max()) if len(drawn) else (0.0, 0.0)
    above = below = _Y_PADDING
    size = height - _AXIS_PX - top_texts
    if high > low:
        for _ in range(3):  # the margins of one side change the px of the other: it converges
            unit = (high - low) / max(size - above - below, 1)  # value of a px
            for note, room, value in zip(notes, rooms, heights):
                need, side = room + note_size(note, "y"), note.position or "top"
                if side == "top" and pd.notna(value):
                    above = max(above, need - (high - value) / unit)
                elif side == "bottom" and pd.notna(value):
                    below = max(below, need - (value - low) / unit)
            above, below = (min(px, _MAX_Y_MARGIN * size) for px in (above, below))
    if high == low or (above == below == _Y_PADDING and not top_texts):
        # padding (px). Not with 0: it would extend the axis below 0 (e.g. down to -200)
        return {"zero": False, "padding": _Y_PADDING}
    unit = (high - low) / max(size - above - below, 1)
    return {"domain": [low - below * unit, high + (above + top_texts) * unit], "nice": True}


def _segments(data: pd.DataFrame, y: str) -> pd.DataFrame:
    """
    Stretches of the line: from each point to the next one, with the mean value of the two (its
    color). Stretches that touch a NaN are dropped: the gap stays visible.
    """
    segments = pd.DataFrame({
        _X: data[_X], _X2: data[_X].shift(-1), y: data[y], _Y2: data[y].shift(-1),
    }).dropna()
    segments[_SEGMENT] = (segments[y] + segments[_Y2]) / 2
    return segments


def _color_scale(values: pd.Series, color_floor: float, colors: dict) -> alt.Scale:
    """
    Color scale of the line, with the arguments of theme.palette_scale in `colors`. Without a
    palette it has no `range`, so Streamlit applies the sequential palette of its theme (and the
    package's theme, in notebooks). With color_floor, the minimum of the domain goes down so the
    lowest value falls at that height of the palette; if it is reversed, its start is at the
    highest value and the maximum goes up.

    Explicit domain, of all the values: if it came from the data of the layers, the point under the
    cursor (a layer filtered by the hover) would change it when passing over the maximum, and Vega
    would recompute the color of the whole line on each movement.
    """
    values = values.dropna()
    if values.empty:
        return alt.Scale(**colors)
    low, high = float(values.min()), float(values.max())
    if color_floor and high > low:
        skipped = (high - low) * color_floor / (1 - color_floor)
        if colors.get("reverse"):
            high += skipped
        else:
            low -= skipped
    return alt.Scale(domain=[low, high], **colors)


def _edge_align(index: object, order: pd.Index) -> dict:
    """
    Alignment of the text of an extreme: centered over its point, except on the first one (it
    starts at the point, towards the right) and on the last one (it ends at the point), so it
    doesn't leave the chart and isn't cut by the zoom clipping.
    """
    if len(order) > 1 and index == order[0]:
        return {"align": "left"}
    if len(order) > 1 and index == order[-1]:
        return {"align": "right"}
    return {}


def _selected(param: alt.Parameter) -> alt.ParameterPredicate:
    """Selection predicate that is false with nothing selected (it doesn't highlight
    everything)."""
    return alt.ParameterPredicate(param=param.name, empty=False)
