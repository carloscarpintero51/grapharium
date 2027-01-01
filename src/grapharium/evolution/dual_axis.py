"""
Dual axis: two variables with different units over the same ordered x axis, each with its own
y axis (left and right). Two lines, or bars (left) and a line (right).

Layers, from bottom to top: those of the left axis (bands, reference rules, bars or line, points,
texts of both and notes), those of the right axis (the same, with a line), the cursor rule and, on
top of everything, an invisible layer with one point per x value that receives the hover, the
click and the tooltip (with both values). Each axis groups its layers in a layer of its own:
this way they share their scale and those of one axis don't mix with those of the other
(resolve_scale(y="independent") between the two groups).
"""

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any, Literal

import altair as alt
import pandas as pd

from grapharium.core import (
    ChartWidth,
    LineDash,
    Note,
    Palette,
    PointShape,
    RefBand,
    RefLine,
    ValueFormat,
    add_params,
    as_list,
    band_label_room,
    click_selection,
    finalize,
    hover_selection,
    legend_selection,
    note_layers,
    on_categories,
    ref_band_layers,
    ref_line_layers,
    scale_selection,
    static_domains,
    value_axis,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.core.theme import palette_scale
from grapharium.distribution import _bars as b
from grapharium.evolution import _lines as ln
from grapharium.evolution.line import Interpolate

YMark = Literal["line", "bar"]

_VALUE = "_gph_value"  # value of each row in long format (one series per axis)
_SIDE = "_gph_side"  # original column of each row (y or y2) before preparing it
_LEGEND_PARAM = "gph_dual_axis_legend"  # fixed name of the legend selection (see
# core.legend_selection)
_BAND_GAP = 0.1  # gap between bars of Vega-Lite (category_gap=None), as a fraction of the step


def dual_axis_chart(
    df: pd.DataFrame,
    x: str = "date",
    y: str = "value",
    y2: str = "value2",
    *,
    y_mark: YMark = "line",
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    y2_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    y2_value_format: ValueFormat | str = ",.2f",
    axis_format: ValueFormat | str | None = None,
    y2_axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = True,
    date_format: str = "%b %d, %Y",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    show_x_grid: bool = False,
    x_axis_format: str | None = None,
    auto_scale_y: bool = False,
    auto_scale_y2: bool = False,
    interpolate: Interpolate = "linear",
    line_width: float = 2,
    line_dash: dict[str, LineDash | list[float]] | None = None,
    show_points: bool = False,
    point_shape: PointShape = "circle",
    point_size: int = 30,
    corner_radius: float = 4,
    category_gap: float | None = None,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    legend_highlight: bool = True,
    palette: Palette | None = None,
    reverse_palette: bool = False,
) -> alt.LayerChart:
    """
    Dual axis: two variables with different units or magnitudes over the same x axis, e.g. the
    rain (mm) and the temperature (°C) of each month.

    `y` goes against the left axis (as a line or as bars, according to `y_mark`) and `y2` against
    the right one (always a line). Colors: the first two of the categorical palette. Hovering
    highlights the points (and the bar) of the closest x and the tooltip gives both values.

    Only two series: with more, it is no longer clear which line is read against which axis.
    Beware: as each axis has its own scale, changing one of them changes where the lines cross; a
    crossing or a parallel means nothing on its own.

    Sample data (wide format: one row per x, one column per axis)::

        | month | precipitation | temp_max |
        | Jan   | 145.2         | 9.1      |
        | Feb   | 101.7         | 10.9     |

    Parameters
    ----------
    df : DataFrame in wide format (one row per x). It is not modified.
    x : column of the horizontal axis. Depending on its type:
        dates (datetime) -> time axis (supports zoom/pan);
        numbers -> numeric axis (supports zoom/pan);
        text -> categories in order of appearance in `df` (no zoom/pan).
        With y_mark="bar", x always holds categories: dates and numbers are sorted from lowest
        to highest and dates are written with `date_format` (with "%b", the months of different
        years would merge: choose a format that doesn't repeat values). Rows with an empty `x`
        are dropped.
    y : numeric column of the left axis. A NaN breaks the line (or leaves the bar empty).
        Repeated rows (same x) are averaged.
    y2 : numeric column of the right axis, always as a line. Different from `y`.
    y_mark : mark of `y`: "line" or "bar" (bars from 0, e.g. amounts by month, with the line of
        `y2` on top).
    width : "container" fits the container; an int sets the width in px.
    height : height in px.
    title : chart title (None = no title).
    x_title : title of the x axis. None = no title. It also titles `x` in the tooltip.
    y_title : title of the left axis. None = the name of the `y` column (without titles it isn't
        clear what each axis measures); "" = no title. It is also the name of the series in the
        legend and the tooltip.
    y2_title : same for the right axis and `y2`.
    value_format : d3 format of the value of `y` in the tooltip and in the reference lines of its
        axis.
    y2_value_format : same for `y2`.
    axis_format : d3 format of the left axis tick labels (e.g. "$.2s" -> $1.5k).
        None = Vega's automatic format.
    y2_axis_format : same for the right axis.
    show_value_axis : shows the tick labels (numbers) of both y axes. False hides them along with
        their titles.
    show_grid : shows the grid of the left axis (horizontal lines). The right one never has one:
        its ticks almost never fall at the same height and two grids get tangled.
    date_format : format of the dates in the tooltip, in the text of the reference lines and, with
        bars, in the x axis labels (strftime / d3-time-format directives, e.g.
        "%b %Y" -> "Oct 2026").
    tooltip_fields : extra columns in the tooltip (the first value of each x).
    selection_name : name of the click selection: it picks the closest value of `x` (it leaves the
        points of that x marked and, with bars, dims the others; another click on the same x
        releases it, shift+click adds several). Use it with st.altair_chart(on_select="rerun"); the
        event arrives as event.selection[selection_name] -> [{x: value}]. With dates, the value
        arrives as ISO text ("2026-01-01T00:00:00"; pd.to_datetime converts it); with bars, as the
        axis label ("Jan"). None = no selection.
    zoom : mouse wheel zoom on the x axis (double click resets it). Only with lines and an `x` of
        dates or numbers; with bars or categories it has no effect.
    pan : drag to move along the x axis (double click resets it). Same as zoom.
    show_x_grid : shows the x axis grid (vertical lines).
    x_axis_format : format of the x axis tick labels: d3-time-format with dates (e.g. "%Y") or
        d3-format with numbers (e.g. "d" for years without a comma). None = automatic (with dates
        over 2 years or more, one tick per year).
    auto_scale_y : the left axis fits the range of the data instead of starting at 0. It doesn't
        apply to bars (they always start at 0).
    auto_scale_y2 : same for the right axis.
    interpolate : shape of the lines between points: "linear", "monotone" (smooth curve), "step",
        "step-before" or "step-after".
    line_width : thickness of the lines in px.
    line_dash : dash of each line, as {column: dash}; e.g. {"temp_max": "dotted"}. The key can be
        the column (`y` / `y2`) or its title. Dashes: "solid", "dashed", "dotted", "dashdot" (they
        grow with line_width) or a list of px [dash, gap, ...]. With bars, the key of `y` is
        ignored. With line_dash the legend shows the dash of each series. None = solid.
    show_points : draws a marker at each point of the lines.
    point_shape : shape of the markers ("circle", "square", "diamond"...).
    point_size : area of the markers in px² (30 ≈ 6 px in diameter).
    corner_radius : with y_mark="bar", radius in px of the corners at the end of the bars (Vega
        caps it at half the width of the bar). 0 = square corners.
    category_gap : with y_mark="bar", gap between bars, as a fraction of the space of each
        category: 0 = touching, 0.5 = as wide as the bar; it must be less than 1. None = 0.1 (in
        Streamlit it looks like 0.25, because its theme narrows the bars; with a value, the gap
        is the same everywhere).
    ref_lines : reference lines (list of core.RefLine or dicts with its fields). Horizontal: they
        go against the axis of their `series` (the `y` / `y2` column or its title) and take its
        color, e.g. RefLine("mean", series="temp_max") is the mean of that line on the right axis;
        without `series`, against the left axis and in gray. Vertical (axis="x"): an event at a
        value of x (with bars, one of the categories or its date). See core.RefLine.
    ref_bands : shaded ranges behind the data (list of core.RefBand or dicts with its fields).
        Horizontal: a range of the axis of their `series` (the `y` / `y2` column or its title), in
        its color; without `series`, of the left axis and in gray. Vertical (axis="x"): a range of
        x; with bars or categories, from one category to another (one that isn't in the chart
        leaves the band out). Those of the right axis tint the marks of the left one. See
        core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields). `y` is a
        value of the axis of their `series`, as in the bands; without `series`, of the left one.
        See core.Note.
    show_legend : shows the legend.
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right".
    legend_highlight : clicking a series in the legend highlights it and dims the other one;
        clicking the other one switches to it, and a second click on the same one releases it. A
        click on an empty space (next to the legend) or inside the data area clears the selection
        (the invisible hover layer covers the whole area, including the bars and the lines). Only
        with a legend.
    palette : custom colors instead of the theme's categorical palette: a Vega scheme by name
        ("tableau10", "set2", "dark2"...) or a list of CSS colors, the first for `y` and the second
        for `y2`. A custom palette looks the same in Streamlit's light and dark modes. None = the
        theme's (in Streamlit, the one in config.toml).
        A dict {name: color} uses the names of the series (y_title / y2_title or the columns).
    reverse_palette : reverses the order of the colors (of the custom palette or the theme's).
    """
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    if y == y2:
        raise ValueError(f"dual_axis_chart: y and y2 must be different columns; got {y!r}.")
    if y_mark not in ("line", "bar"):
        raise ValueError(f"dual_axis_chart: y_mark must be 'line' or 'bar'; got {y_mark!r}.")
    bars = y_mark == "bar"
    check_legend_position("dual_axis_chart", legend_position)
    b.check_radius("dual_axis_chart", corner_radius)
    _, size = b.gap_and_size("dual_axis_chart", category_gap, "vertical")

    # Name of each series (legend, tooltip): the title of the axis or the column
    left, right = y_title or y, y2_title or y2
    if left == right:
        raise ValueError(f"dual_axis_chart: both axes are named {left!r}; pass different "
                         f"y_title / y2_title.")
    names = [left, right]
    palette_kwargs = palette_scale(palette, diverging=False, reverse=reverse_palette,
                                   domain=names)
    columns_of = {left: y, right: y2}

    src = _source(df, x, y, y2, bars, date_format, tooltip_fields)
    long = pd.concat([
        src[[x, y]].rename(columns={y: _VALUE}).assign(**{_SIDE: left}),
        src[[x, y2]].rename(columns={y2: _VALUE}).assign(**{_SIDE: right}),
    ], ignore_index=True)
    data, x_kind, order, _ = ln.prepare(long, x, _VALUE, _SIDE)
    columns = ln.columns(data, src, x, _VALUE, order, names,
                         [value_format, y2_value_format], tooltip_fields)
    if x_kind == "T":
        # Only the click reads the original column: dates as ISO text (see line.py)
        data[x], columns[x] = ln.iso(data[x]), ln.iso(columns[x])

    continuous = x_kind in ("T", "Q") and not bars
    clip = continuous and (zoom or pan)  # with zoom/pan the marks leave the data area
    lines, bands, labels = (as_list(ref_lines, RefLine), as_list(ref_bands, RefBand),
                            as_list(notes, Note))
    if x_kind == "N":
        label = _category_label(df[x], bars, date_format)
        bands, labels = on_categories(bands, order, label), on_categories(labels, order, label)
        if bars:
            lines = on_categories(lines, order, label)
    # With bars static_domains doesn't fix x, and a layer that only has some categories would put
    # them in alphabetical order; a band would also remove the gap between the bars
    partial = bars and bool(labels or any(item.axis == "x" for item in [*lines, *bands]))
    gap = (_BAND_GAP if category_gap is None else category_gap) if bars else 0
    x_channel = ln.x_encoder(x_kind, order, title=x_title, show_grid=show_x_grid,
                             axis_format=x_axis_format, clip=clip, fix_order=partial,
                             gap=gap if partial else category_gap if bars else None)

    def y_channel(side: int):
        """Encoding of the y axis of one side (0 = left, 1 = right) for a field."""
        fmt = (axis_format, y2_axis_format)[side]
        axis = value_axis(fmt, show_value_axis, show_grid and side == 0)
        axis.orient = ("left", "right")[side]
        axis_title = ((y, y_title), (y2, y2_title))[side]
        shown = axis_title[0] if axis_title[1] is None else axis_title[1] or None
        auto = (auto_scale_y and not bars, auto_scale_y2)[side]
        scale = alt.Scale(zero=False) if auto else alt.Undefined

        def encode(field: str) -> alt.Y:
            return alt.Y(f"{field}:Q", title=shown, axis=axis, scale=scale)

        return encode

    hover = hover_selection(ln.X)  # nearest: the x closest to the cursor
    click = click_selection(selection_name, x, nearest=True)
    legend = (
        legend_selection(ln.SERIES, _LEGEND_PARAM)
        if show_legend and legend_highlight else None
    )
    scales = scale_selection(zoom, pan, encodings=["x"]) if continuous else None

    # The first two colors of `palette` or of the theme's palette (in Streamlit, the one in
    # config.toml).
    # The reference lines of each series read theirs from this scale (core.theme.scale_color).
    # Same domain in color and strokeDash: a single legend.
    colors = [theme.scale_color(name) for name in names]
    legend_def = ln.series_legend(show_legend, line_dash, line_width, legend_position)
    color = alt.Color(f"{ln.SERIES}:N", title=None, legend=legend_def,
                      scale=alt.Scale(**{**palette_kwargs, "domain": names}))
    dash = alt.Undefined
    if line_dash:
        by_name = {n: _lookup(line_dash, n, columns_of[n]) for n in names}
        if bars:
            by_name.pop(left)
        by_name = {n: d for n, d in by_name.items() if d is not None}
        dash = alt.StrokeDash(
            f"{ln.SERIES}:N", title=None, legend=legend_def,
            scale=alt.Scale(domain=names,
                            range=ln.dash_range(by_name, names, line_width)),
        )

    def opacity():
        """Opacity of a line: dimmed if the legend picks the other series."""
        if legend is None:
            return alt.value(1)
        return alt.when(~legend).then(alt.value(ln.DIM_LEGEND)).otherwise(alt.value(1))

    x_enc = x_channel(ln.X)
    refs, bands, labels = (_split_by_axis(items, y, y2, names, colors)
                           for items in (lines, bands, labels))
    groups = []
    for side, name in enumerate(names):
        y_enc = y_channel(side)
        rows = data[data[ln.SERIES] == name]
        channels = {"x_channel": x_channel, "y_channel": y_enc, "x_kind": x_kind, "clip": clip}
        layers, band_texts = ref_band_layers(bands[side], **channels,
                                             category_pad=gap / 2 / (1 - gap))  # the gap too
        rules, texts = ref_line_layers(
            refs[side], **channels, values=rows[_VALUE],
            value_format=(value_format, y2_value_format)[side], date_format=date_format,
            text_top=band_label_room(bands[side]),
        )
        layers += rules
        # The legend selection goes on the left series (bars or line): it is the first layer with
        # color, the one that provides the legend (see core.legend_selection). The zoom/pan, on the
        # right line (there is always one): each parameter on one layer.
        own = [legend] if side == 0 else [scales]
        if side == 0 and bars:
            layers.append(add_params(
                alt.Chart(rows).mark_bar(cornerRadiusEnd=corner_radius, **size)
                .encode(x=x_enc, y=y_enc(_VALUE), color=color,
                        opacity=b.bar_opacity(hover, click, legend)),
                *own,
            ))
        else:
            line = alt.Chart(rows).mark_line(
                strokeWidth=line_width, interpolate=interpolate, clip=clip,
                invalid="break-paths-show-domains",
            ).encode(x=x_enc, y=y_enc(_VALUE), color=color, strokeDash=dash,
                     opacity=opacity())
            layers.append(add_params(line, *own))
            layers += ln.point_layers(
                rows.dropna(subset=[_VALUE]), {"x": x_enc, "y": y_enc(_VALUE), "color": color},
                hover, click, legend, show_points, point_size,
                {"filled": True, "shape": point_shape, "clip": clip},
            )
        groups.append(alt.layer(*layers, *band_texts, *texts,
                                *note_layers(labels[side], **channels)))

    # Cursor rule (only with lines: with bars the bar is already highlighted) and invisible layer
    # (one point per x, on top of everything) with the hover, the click and the tooltip
    top = [] if bars else [ln.cursor_rule(columns, x_enc, hover, click, clip)]
    tooltip = ln.tooltip(x, x_kind, x_title, names, date_format, tooltip_fields)
    selectors = alt.Chart(columns).mark_point(opacity=0, clip=clip).encode(
        x=x_enc, tooltip=tooltip,
    )
    top.append(add_params(selectors, hover, click))

    chart = alt.layer(*groups, *top).resolve_scale(y="independent")
    # Fixed domains (each y axis separately): the layers of the x under the cursor (filtered by the
    # hover) don't force the scales to be recomputed on every movement
    chart = static_domains(chart, copy=False)
    return finalize(chart, width=width, height=height, title=title)


def _source(
    df: pd.DataFrame,
    x: str,
    y: str,
    y2: str,
    bars: bool,
    date_format: str,
    tooltip_fields: list[str] | None,
) -> pd.DataFrame:
    """
    Copy of the columns the chart uses. With bars, x becomes categories: dates and numbers sorted
    from lowest to highest and dates written with date_format.
    """
    cols = list(dict.fromkeys([x, y, y2, *(tooltip_fields or [])]))
    src = df[cols].copy()
    if bars and ln.x_kind(src[x]) != "N":
        src = src.dropna(subset=[x]).sort_values(x, kind="stable")
        if pd.api.types.is_datetime64_any_dtype(src[x]):
            src[x] = src[x].dt.strftime(date_format)
        else:
            src[x] = src[x].map(lambda v: f"{v:g}")
    return src


def _category_label(values: pd.Series, bars: bool, date_format: str) -> Callable[[Any], str]:
    """How the chart writes a value of x when it holds categories (see _source)."""
    kind = ln.x_kind(values) if bars else "N"
    if kind == "T":
        return lambda v: pd.Timestamp(v).strftime(date_format)
    return (lambda v: f"{v:g}") if kind == "Q" else str


def _lookup(mapping: dict, name: str, column: str):
    """Value of a series in a dict by column or by title (None if it isn't there)."""
    if column in mapping:
        return mapping[column]
    return mapping.get(name)


def _split_by_axis(
    items: list, y: str, y2: str, names: list[str], colors: list,
) -> tuple[list, list]:
    """
    Splits the reference lines, the bands or the notes between the left and right axes by their
    `series` (column or title). Vertical ones and those without a series go to the left.

    The series is replaced by its color: each axis only has the values of its own, so nothing else
    is needed (this way an axis without data doesn't raise an error, it just doesn't draw them).
    """
    split = [], []
    sides = {names[0]: 0, names[1]: 1, y: 0, y2: 1}
    for item in items:
        side = 0
        if item.series is not None:
            if item.series not in sides:
                raise ValueError(f"{type(item).__name__}.series {item.series!r} not found in "
                                 f"{[y, y2]}")
            side = sides[item.series]
            item = dataclasses.replace(item, series=None, color=item.color or colors[side])
        split[side if getattr(item, "axis", "y") == "y" else 0].append(item)
    return split
