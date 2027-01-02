"""
Gantt chart: tasks as pills over a date axis at the top, with optional progress, icon and title
inside each bar and the line of today's date.

Layers, from bottom to top: the bands, the whole bar (translucent if there is progress), the
completed stretch (opaque, only in unfinished tasks), the today line and the reference lines, the
icons, the titles, the today label, the texts of the lines and bands and the notes. The layers of
the tasks carry the tooltip, so the text and the icon don't take the cursor away from the bar.

Tasks that share a row (`row`) and overlap in time go in sub-rows (lanes), computed in pandas; the
name of the row is centered among them. The today label and the texts of the lines and bands go in
empty rows above the tasks, spread in the same way.
"""

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Any, Literal

import altair as alt
import pandas as pd

from grapharium.core import (
    ChartWidth,
    Note,
    Palette,
    RefBand,
    RefLine,
    add_params,
    as_list,
    escape_field,
    format_value,
    build_tooltip,
    click_selection,
    finalize,
    grid_kwargs,
    hover_selection,
    legend_selection,
    note_layers,
    note_size,
    ref_band_layers,
    ref_line_layers,
    ref_line_text,
    scale_selection,
    text_width,
)
from grapharium.core import theme
from grapharium.core.icons import icon_path
from grapharium.core.legend import LegendPosition, check_legend_position, is_horizontal
from grapharium.core.theme import palette_scale

# Measurements (px)
_BAR_RATIO = 0.72  # height of the bar relative to that of the row
_PAD = 10  # inner margin of the bar (before the icon or the title)
_ICON_GAP = 6  # separation between the icon and the title
_FONT_SIZE = 12
_CHAR_PX = 0.58  # average width of a character, in font sizes (estimate)
# The character that falls on the edge of the completed stretch is drawn in the contrast color if
# at least ~half of it is over the opaque stretch (Vega cuts by whole characters)
_STRADDLE = 3
# Cut without "…": a space, invisible at the end (Vega treats an ellipsis "" as the default one).
# Not a zero-width space: vl-convert measures it as wide and the title came out empty in exported
# images. Vega subtracts the width of the ellipsis from the limit: that of the space (~0.28 em in
# sans-serif fonts) is added to cut at the same spot.
_NO_ELLIPSIS = " "
_NO_ELLIPSIS_PX = _FONT_SIZE * 0.28
_MIN_LABEL_PX = 14  # below this free space the title isn't drawn
_TODAY_BOX_H = 18  # height of the today label
_TODAY_BOX_W = round(len("Today") * 11 * _CHAR_PX) + 12  # and its width
_PROGRESS_GAP = 6  # separation between the end of the bar and its percentage (outside)
_LABEL_GAP = 4  # separation between a reference line (or the start of a band) and its text
_LEGEND_GAP = 12  # separation between the legend and the texts beyond the data area
_ASSUMED_WIDTH = 600  # width of the data area with width="container", to place the texts

# Opacities
_PENDING = 0.28  # pending stretch of a task with progress
_DIM_HOVER = 0.6  # tasks other than the one under the cursor
_DIM_CLICK = 0.35  # tasks not selected with a click
_DIM_LEGEND = 0.2  # tasks of the groups not chosen in the legend (legend_highlight)
_TEXT_LIGHTNESS = (50, 60)  # L* of the text in the color of the series (readable in both themes)

# Fixed name of the legend selection with legend_zoom (see core.legend_selection)
_LEGEND_PARAM = "gph_gantt_legend"

# Separator of the identifier of each sub-row (it doesn't appear in normal text)
_SEP = chr(0x2063)  # invisible Unicode separator

# Empty sub-row at the top, where the today label goes (without a name or a separator). If the texts
# of the lines and bands don't fit next to it, there are more above (_top_slot).
_TOP_SLOT = _SEP.join(["", "top", "0", "0"])

_DAY = pd.Timedelta(days=1)

# Internal columns
_ID = "_gph_id"
_START = "_gph_start"
_END = "_gph_end"  # exclusive end: the day after the last day of the task
_LAST = "_gph_last"  # last day of the task (the one shown in the tooltip)
_DONE = "_gph_done"  # end of the completed stretch
_P = "_gph_progress"
_SLOT = "_gph_slot"  # sub-row of the y axis
_LABEL = "_gph_label"
_ICON = "_gph_icon"
_TEXT_PX = "_gph_text_px"  # estimated width of the title
_DAYS = "_gph_days"
_PCT = "_gph_pct"  # progress percentage, already formatted
_PCT_PX = "_gph_pct_px"  # its estimated width
_NEXT = "_gph_next"  # start of the next task in the same sub-row (or empty)
_FROM = "_gph_from"  # start of the period (time_unit) where the task starts
_TO = "_gph_to"  # exclusive end of the period where it ends

ProgressFormat = Literal[".0%", ".1%"]
GridLines = Literal["both", "vertical", "horizontal"]
TimeUnit = Literal["auto", "day", "week", "month", "quarter", "year"]

# Each time_unit: pandas period, Vega unit and how many of them, and format of its label. Weeks
# start on Sunday, like Vega's.
_UNITS = {
    "day": ("D", "day", 1, "%b %d"),
    "week": ("W-SAT", "week", 1, "%b %d"),
    "month": ("M", "month", 1, "%b %Y"),
    "quarter": ("Q", "month", 3, "Q%q %Y"),
    "year": ("Y", "year", 1, "%Y"),
}
_MIN_GRID_PX = 4  # periods narrower than this have no grid lines (they would be a gray block)


def gantt_chart(
    df: pd.DataFrame,
    task: str = "task",
    start: str = "start",
    end: str = "end",
    *,
    row: str | None = None,
    color: str | None = None,
    palette: Palette | None = None,
    progress: str | None = None,
    show_progress: bool = False,
    progress_format: ProgressFormat | str = ".0%",
    label: str | None = None,
    icon: str | None = None,
    show_labels: bool = True,
    today: date | datetime | str | bool | None = None,
    today_color: str | None = None,
    width: ChartWidth = "container",
    height: int | None = None,
    row_height: int = 36,
    corner_radius: float | None = None,
    title: str | None = None,
    row_title: str | None = None,
    date_format: str = "%b %d, %Y",
    axis_format: str | None = None,
    time_unit: TimeUnit = "auto",
    show_grid: bool = True,
    grid_lines: GridLines = "both",
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    legend_highlight: bool = True,
    legend_zoom: bool = False,
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Gantt chart: one pill per task, from its start date to its end date, over a date axis at the
    top.

    Sample data (one row per task)::

        | task      | start      | end        | owner | team   | progress |
        | Research  | 2026-12-01 | 2026-12-21 | Ana   | Design | 1.0      |
        | Prototype | 2026-12-15 | 2027-01-10 | Ana   | Design | 0.4      |
        | Backend   | 2026-12-10 | 2027-02-01 | Luis  | Dev    | 0.2      |

    Parameters
    ----------
    df : DataFrame with one row per task. It is not modified.
    task : column with the name of each task. It is the title of the bar (unless `label` is passed)
        and the value the click returns.
    start : column with the start date (a date or text that pd.to_datetime understands).
    end : column with the end date, inclusive: a task from the 1st to the 3rd takes 3 days. It
        works with days: the time is dropped. If end < start they are swapped. Rows without a task,
        start or end are dropped.
    row : column of the dimension of the y axis (owner, stage...). Tasks of the same row that
        overlap in time are spread over sub-rows. None = one row per task, in the order of `df`.
    color : categorical column that colors the bars with the theme's categorical palette (with a
        legend at the top). None = all of them in the theme's color.
    palette : custom colors for the groups of `color` instead of the theme's:
        - a dict {group: CSS color}: each group with its color, e.g. a traffic light
          {"On time": "#00A972", "In progress": "#C28800", "Late": "#FF3621"}. The legend follows
          the order of the dict; groups that aren't in it go in gray (theme.NEUTRAL) at the end.
        - a list of CSS colors: one per group, in order of appearance in `df` (cycling if there are
          more groups than colors).
        - a Vega scheme by name ("tableau10", "set2", "dark2"...).
        Custom colors look the same in light and dark modes (the theme's change on their own in
        Streamlit). None = the theme's palette. Without `color` it has no effect.
    progress : column with the progress of each task, from 0 to 1. The completed stretch is opaque
        and the remaining one, translucent. Values out of range are clipped; NaN = 0. None = opaque
        bars.
    show_progress : writes the progress ("70%") to the right of each bar, outside, in the color of
        its group. If it doesn't fit (right edge of the chart or the next task of the same
        sub-row), it goes inside the bar, at the end, and the title is cut earlier. Only with
        `progress`.
    progress_format : d3 format of the progress (".0%" -> 70%, ".1%" -> 70.5%).
    label : column with the title of the bar. None = that of `task`. A title that doesn't fit is
        cut with "…"; if there is almost no space, it isn't drawn.
    show_labels : draws the title (and the icon) inside each bar. With row=None, the y axis has no
        names if there are titles (they would be repeated) and has the name of each task if there
        are none.
    icon : column with a Material Symbols icon per task ("school" or ":material/school:", see
        core.icons.ICON_NAMES, or the SVG of any icon from fonts.google.com/icons). Empty = no icon
        in that task. None = no icons.
    today : date of the today line. True = the current date (it changes every day: for something
        reproducible pass a date). None = no line.
    today_color : custom CSS color of the today line and its label. None = the theme's red. It
        looks the same in light and dark modes: a mid tone works best.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. None = the number of sub-rows times `row_height`.
    row_height : height of each sub-row in px (the bar takes up ~72%). Used with height=None.
    corner_radius : radius of the corners of the bars in px, the same in all of them (narrow or
        wide). The completed stretch is the bar cut at its progress: it fits its corners even if it
        is very short, almost complete or the bar gets narrower when zooming out. At most, half the
        height of the bar. None = that half: pills. 0 = square corners.
    title : chart title (None = no title).
    row_title : title of the y axis and name of `row` in the tooltip. None = no title on the axis.
    date_format : format of the tooltip dates (d3-time-format).
    axis_format : format of the axis dates (e.g. "%b %d"). None = depending on the range: up to ~4
        months, one tick per week ("%b %d"); up to ~2 years, one per month ("%b %Y"); beyond that,
        one per year ("%Y"). With `time_unit`, the format of its periods.
    time_unit : periods of the date axis: "day", "week" (from Sunday), "month", "quarter" or
        "year". The axis covers whole periods, with a grid line where each one starts and its name
        centered between lines (the names that don't fit are skipped); the bars keep their exact
        dates. "auto" = ticks on specific dates, depending on the range (see axis_format). With
        `zoom`, only the periods whose start is in view have a name.
    show_grid : shows the grid. False hides all of it.
    grid_lines : which grid lines are visible (with show_grid=True): "both", "vertical" (one per
        tick of the date axis) or "horizontal" (the separators between rows).
    show_legend : shows the legend of `color`.
    legend_position : side of the chart for the legend: "top" (default, above the date axis),
        "bottom", "left" or "right".
    legend_highlight : clicking the legend highlights the tasks of that group and dims the others
        (shift+click for several; double click clears). Only with `color` and `show_legend`.
    legend_zoom : clicking the legend leaves only the tasks of that group (the others are hidden,
        not dimmed) and the date axis adjusts to them, like a zoom (if there is a today line, its
        date stays within the axis). With row=None the empty rows are removed too (the chart gets
        shorter); with `row` the rows stay, so their names and separators aren't lost. A second
        click on the same group, a click on an empty space or a double click show them all again;
        shift+click adds several. The legend keeps all the groups. Only with `color` and
        `show_legend`; it replaces legend_highlight.
    tooltip_fields : extra columns in the tooltip.
    selection_name : name of the click selection: it picks the task (it highlights all the tasks
        with that name). Use it with st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{task: value}]. None = no selection.
    zoom : mouse wheel zoom on the date axis (double click resets it).
    pan : drag to move along the date axis (double click resets it).
    ref_lines : reference lines on a date (list of core.RefLine or dicts with its fields): a
        deadline, a launch... They are always vertical, whatever RefLine.axis is, and go at the
        start of that day, like the today line: for a deadline that includes the day, use the next
        one. Their text goes in an empty row above the tasks. `series` gives them the color of a
        group of `color`. Statistics ("mean"...) are not available. See core.RefLine.
    ref_bands : shaded ranges of dates behind the bars (list of core.RefBand or dicts with its
        fields): holidays, a phase of the plan... Like in the tasks, both days are included (the same
        one twice = that day). They are always vertical, whatever RefBand.axis is, with their text
        next to those of the lines. `series` gives them the color of a group of `color`. See
        core.RefBand.
    notes : short texts anchored to a task (list of core.Note or dicts with its fields), with a date
        in `x` and the name of the task in `y` (if several have it, the closest to that date).
        Without `position`, the text goes to the right of the bar from its last day on, to the left
        before its start and, on the other days, above it (or below, if only that row is free). A
        note on a task that isn't in the chart isn't drawn; with legend_zoom, those of the hidden
        tasks are hidden too. See core.Note.

    The lines, bands and notes out of the dates of the tasks extend the date axis.
    """
    extra = [color, *(tooltip_fields or [])]
    data, slots = _prepare(df, task, start, end, row, progress, label, icon, extra)
    show_progress = bool(show_progress and progress)
    if show_progress:
        data[_PCT] = [format_value(v, progress_format) for v in data[_P]]
        # With margin: the font of the theme (or Streamlit's) may be wider
        data[_PCT_PX] = data[_PCT].str.len() * _FONT_SIZE * _CHAR_PX * 1.15
    row_labels = row is not None or not show_labels  # without row, the title goes in the bar
    today_ts = _today(today)
    today_fill = theme.own_color(today_color, theme.NEGATIVE, "today_color")
    has_color = color is not None
    if has_color:
        data[color] = data[color].astype(str).where(data[color].notna())
    else:
        data = theme.with_theme_color(data)
    color_field = color if has_color else theme.THEME_COLOR
    color_key = f"datum[{_js(color_field)}]"

    check_legend_position("gantt_chart", legend_position)
    if grid_lines not in ("both", "vertical", "horizontal"):
        raise ValueError(
            f"grid_lines must be 'both', 'vertical' or 'horizontal'; got {grid_lines!r}")
    if time_unit != "auto" and time_unit not in _UNITS:
        raise ValueError(f"time_unit must be 'auto' or one of {list(_UNITS)}; got {time_unit!r}")
    vertical_grid = show_grid and grid_lines != "horizontal"  # ticks of the date axis
    horizontal_grid = show_grid and grid_lines != "vertical"  # separators between rows

    if corner_radius is not None and corner_radius < 0:
        raise ValueError(f"corner_radius must be >= 0, got {corner_radius!r}")
    bar_h = max(4, round(row_height * _BAR_RATIO))
    groups = _first_seen(data[color_field]) if has_color else []
    group_colors = {group: theme.scale_color(group) for group in groups} or None
    marks = _place_annotations(
        as_list(ref_lines, RefLine), as_list(ref_bands, RefBand), as_list(notes, Note), data, task,
        slots, today_ts, group=color, colors=group_colors or {}, date_format=date_format,
        row_height=row_height, bar_h=bar_h,
        plot_px=width if isinstance(width, int) else _ASSUMED_WIDTH)
    slots = [*marks.top_slots, *slots]
    radius = bar_h / 2 if corner_radius is None else min(corner_radius, bar_h / 2)
    clip = zoom or pan

    hover = hover_selection(_ID, nearest=False)
    click = click_selection(selection_name, task)
    with_legend = has_color and show_legend
    legend_zoom = bool(legend_zoom and with_legend)
    if legend_zoom:
        # Fixed name: a click on the same group releases it and one on an empty space clears
        # (otherwise there would be no way to see the others again)
        legend = legend_selection(color_field, _LEGEND_PARAM)
    elif legend_highlight and with_legend:
        legend = alt.selection_point(fields=[color_field], bind="legend")
    else:
        legend = None
    zoom_param = scale_selection(zoom, pan, encodings=["x"])

    x_axis = alt.Axis(orient="top", domain=False, ticks=False, labelPadding=8,
                      **_time_ticks(data, axis_format, time_unit,
                                    [*marks.days, *(placed.day for placed in marks.notes)]),
                      **grid_kwargs(vertical_grid))

    def x_at(column: str) -> alt.X:
        return alt.X(f"{column}:T", title=None, axis=x_axis)

    x = x_at(_START)
    y = alt.Y(
        f"{_SLOT}:N", sort=slots, title=row_title,
        # With legend_zoom and `row`, fixed domain: the rows stay even if they become empty (a row
        # without its middle sub-row would lose its name)
        scale=alt.Scale(paddingInner=0, paddingOuter=0,
                        **({"domain": slots} if legend_zoom and row else {})),
        axis=alt.Axis(
            labelExpr=(f"split(datum.value, '{_SEP}')[2] == '1' ? "
                       f"split(datum.value, '{_SEP}')[0] : ''") if row_labels else "''",
            labelOffset=alt.ExprRef(
                f"split(datum.value, '{_SEP}')[3] == '1' ? bandwidth('y') / 2 : 0"),
            labelFlush=False, domain=False, ticks=False, labelPadding=10,
            labelFontSize=_FONT_SIZE, grid=horizontal_grid, bandPosition=0,
            gridOpacity=alt.ExprRef(
                f"split(datum.value, '{_SEP}')[1] == '0' ? 1 : 0"),
        ),
    )
    scale = _color_scale(palette, groups, legend_zoom) if has_color else {}
    color_enc = alt.Color(
        f"{escape_field(color_field)}:N", title=None,
        sort=None if "domain" in scale or not has_color else groups,
        legend=(_legend(scale.get("domain", groups), legend_position,
                        marks.legend_offset(legend_position))
                if with_legend else None),
        scale=alt.Scale(**scale) if scale else alt.Undefined,
    )
    tooltip = build_tooltip(_tooltip(task, row, row_title, color, progress, date_format),
                            tooltip_fields)

    # Opacity: legend > click > hover (with legend_zoom the legend doesn't dim: it hides)
    opacity = None
    if legend is not None and not legend_zoom:
        opacity = alt.when(~legend).then(alt.value(_DIM_LEGEND))
    if click is not None:
        opacity = (opacity.when if opacity else alt.when)(~click).then(
            alt.value(_DIM_CLICK))
    not_hovered = alt.LogicalNotPredicate(
        **{"not": alt.ParameterPredicate(param=hover.name, empty=True)})
    opacity = (opacity.when if opacity else alt.when)(not_hovered).then(
        alt.value(_DIM_HOVER)).otherwise(alt.value(1))

    # Pixels of the bar and of the completed stretch, read from the scale (they follow the zoom)
    bar_px = f"(scale('x', datum.{_END}) - scale('x', datum.{_START}))"
    done_px = f"(scale('x', toDate(datum.{_DONE})) - scale('x', datum.{_START}))"
    icon_px = round(bar_h * 0.62)
    text_dx = _PAD + ((icon_px + _ICON_GAP) if icon and show_labels else 0)
    room = f"({bar_px} - {text_dx + _PAD})"  # space for the title inside the bar
    if show_progress:
        # The percentage goes outside if it fits before the right edge and the next task of its
        # sub-row; otherwise, inside the bar and the title gets shorter
        end_px = f"scale('x', datum.{_END})"
        # (without a next task, Altair writes the empty date as "": falsy in Vega)
        limit_px = (f"(datum.{_NEXT} ? min(width, scale('x', toDate(datum.{_NEXT}))) "
                    f": width)")
        outside = f"({end_px} + {_PROGRESS_GAP} + datum.{_PCT_PX} <= {limit_px})"
        room = f"({room} - ({outside} ? 0 : datum.{_PCT_PX} + {_PROGRESS_GAP}))"
    on_solid = theme.TEXT_ON_LIGHT_FILL, theme.TEXT_ON_DARK_FILL
    light = f"luminance(scale('color', {color_key})) > {theme.DARK_TEXT_LUMINANCE}"
    contrast = f"({light}) ? '{on_solid[0]}' : '{on_solid[1]}'"  # over the opaque stretch
    low, high = _TEXT_LIGHTNESS
    hcl = f"hcl(scale('color', {color_key}))"
    series = f"'' + hcl({hcl}.h, {hcl}.c, clamp({hcl}.l, {low}, {high}))"  # over the translucent
                                                                           # one

    # With legend_zoom, each task layer keeps the groups chosen in the legend (all of them if there
    # is none): Vega-Lite computes the domain of the axes with what is left
    base = alt.Chart(data).transform_filter(legend) if legend_zoom else alt.Chart(data)

    def title_layer(where: str | None, fill: str, limit: str, ellipsis: str = "…") -> alt.Chart:
        """Titles of the tasks that match `where` (None = all of them), cut at `limit` px."""
        chart = base.transform_filter(where) if where else base
        return chart.mark_text(
            align="left", baseline="middle", dx=text_dx, fontSize=_FONT_SIZE,
            fontWeight=600, clip=clip, fill=alt.ExprRef(fill), ellipsis=ellipsis,
            limit=alt.ExprRef(f"max(1, {limit})"),
            fillOpacity=alt.ExprRef(f"{room} >= {_MIN_LABEL_PX} && {limit} >= 2 ? 1 : 0"),
        ).encode(x=x, y=y, text=f"{_LABEL}:N", opacity=opacity, tooltip=tooltip)

    # 1. Whole pill: opaque, or translucent in unfinished tasks if there is progress
    fill_opacity = (
        alt.when(f"datum.{_P} >= 1").then(alt.value(1)).otherwise(alt.value(_PENDING))
        if progress else alt.value(1)
    )
    bar = add_params(
        base.mark_bar(height=bar_h, cornerRadius=radius, clip=clip).encode(
            x=x, x2=f"{_END}:T", y=y, color=color_enc, fillOpacity=fill_opacity,
            opacity=opacity, tooltip=tooltip,
        ),
        hover, click, zoom_param, legend,  # the legend, on the first layer with color
    )
    on_dates = {"x_channel": x_at, "y_channel": lambda _: y, "x_kind": "T",
                "series_colors": group_colors, "clip": clip}
    bands, _ = ref_band_layers(marks.bands, **on_dates)
    layers = [*bands, bar]

    if progress and show_labels:
        # 2. Title of the unfinished tasks, in the color of the series (readable over the
        #    translucent stretch); the completed stretch covers it
        layers.append(title_layer(f"datum.{_P} < 1", series, room))
    if progress:
        # 3. Completed stretch: the bar cut where the progress ends. With corners, a path and not a
        #    rect: Vega caps the radius of a rect at half its width, so a short stretch (or the
        #    whole bar, when zooming out) didn't fit the corners of the bar, and an almost complete
        #    one stuck out of the right ones
        partial = base.transform_filter(f"datum.{_P} > 0 && datum.{_P} < 1")
        if radius > 0:
            done = partial.mark_point(
                filled=True, size=4, strokeWidth=0, clip=clip,  # size 4: the path goes in px
                shape=alt.ExprRef(_done_path(bar_px, done_px, bar_h, radius)))
        else:
            done = partial.mark_bar(height=bar_h, clip=clip)
            done = done.encode(x2=f"{_DONE}:T")
        layers.append(done.encode(x=x, y=y, color=color_enc, opacity=opacity,
                                  tooltip=tooltip))

    # 4. Today line and reference lines (above the bars, below the texts)
    if today_ts is not None:
        today_df = pd.DataFrame({_START: [today_ts], _SLOT: [marks.today_slot]})
        layers.append(
            alt.Chart(today_df).mark_rule(color=today_fill, strokeWidth=1.5, clip=clip)
            .encode(x=x)
        )
    rules, _ = ref_line_layers(marks.lines, **on_dates, values=pd.Series(dtype=float))
    layers += rules

    # 5. Icons: at the start of the bar, if they fit
    if icon and show_labels:
        layers.append(
            base.transform_filter(f"datum.{_ICON} != null")
            .mark_point(filled=True, size=icon_px**2, strokeWidth=0, clip=clip,
                        fill=alt.ExprRef(
                            f"{done_px} >= {_PAD + icon_px * 0.6} ? ({contrast}) : {series}"),
                        fillOpacity=alt.ExprRef(f"{bar_px} >= {_PAD * 2 + icon_px} ? 1 : 0"))
            .encode(x=x, y=y, xOffset=alt.value(_PAD + icon_px / 2),
                    shape=alt.Shape(f"{_ICON}:N", scale=None),
                    opacity=opacity, tooltip=tooltip)
        )

    # 6. Title over the opaque stretch, in a contrast color. In unfinished tasks it is cut (without
    #    "…") where the completed stretch ends, and the one in the color of the series continues.
    if not show_labels:
        pass
    elif progress:
        layers.append(title_layer(f"datum.{_P} >= 1", contrast, room))
        layers.append(title_layer(
            f"datum.{_P} > 0 && datum.{_P} < 1", contrast,
            f"min({room}, {done_px} - {text_dx} + {_STRADDLE + _NO_ELLIPSIS_PX})",
            ellipsis=_NO_ELLIPSIS,
        ))
    else:
        layers.append(title_layer(None, contrast, room))

    # 7. Progress percentage: outside on the right, or inside at the end if it doesn't fit
    if show_progress:
        inside_fill = f"datum.{_P} >= 1 ? ({contrast}) : {series}"
        layers.append(
            base.mark_text(
                baseline="middle", fontSize=_FONT_SIZE, fontWeight=600, clip=clip,
                align=alt.ExprRef(f"{outside} ? 'left' : 'right'"),
                dx=alt.ExprRef(f"{outside} ? {_PROGRESS_GAP} : {-_PAD}"),
                fill=alt.ExprRef(f"{outside} ? {series} : ({inside_fill})"),
                fillOpacity=alt.ExprRef(
                    f"{outside} || {bar_px} >= datum.{_PCT_PX} + {_PAD * 2} ? 1 : 0"),
            ).encode(x=x_at(_END), y=y, text=f"{_PCT}:N", opacity=opacity, tooltip=tooltip)
        )

    # 8. Today label: box (red or today_color) with the text, attached to the line at the top
    if today_ts is not None:
        layers.append(
            alt.Chart(today_df).mark_bar(color=today_fill, cornerRadius=3, clip=clip,
                                         height=_TODAY_BOX_H, x2Offset=_TODAY_BOX_W)
            .encode(x=x, x2=alt.X2(f"{_START}:T"), y=y)
        )
        layers.append(
            alt.Chart(today_df).mark_text(
                align="left", baseline="middle", dx=6, fontSize=11, fontWeight=600,
                color=_today_text(today_fill), clip=clip,
            ).encode(x=x, y=y, text=alt.value("Today"))
        )

    # 9. Texts of the lines and bands, in the rows above the tasks, and notes
    for text in marks.texts:
        layers.append(
            alt.Chart(pd.DataFrame({_START: [text.start or text.end], _END: [text.end],
                                    _SLOT: [text.slot], _LABEL: [text.text]}))
            .mark_text(**_text_side(text), baseline="middle", fontSize=11, color=text.color,
                       clip=clip)
            .encode(x=x, y=y, text=f"{_LABEL}:N")
        )
    for placed in marks.notes:
        # Same column of rows as the tasks: with another one, Vega-Lite would lose their order
        for layer in note_layers([placed.note], **on_dates, y_kind="N", y_field=_SLOT,
                                 rooms=[placed.room], series_shift=lambda _: f"{placed.shift:g}"):
            if legend_zoom:  # the note goes with its task
                layer.data = layer.data.assign(**{color_field: [placed.group]})
                layer = layer.transform_filter(legend)
            layers.append(layer)
    if marks.top_slots and not (today_ts is not None and len(marks.top_slots) == 1):
        # Nothing visible: a row above the tasks exists even if a note only needs its space
        layers.append(alt.Chart(pd.DataFrame({_SLOT: marks.top_slots}))
                      .mark_rule(strokeWidth=0).encode(y=y))

    # 10. Nothing visible: it stretches the date axis to whole periods. As a layer and not as a fixed
    #     domain, so that it follows legend_zoom. Without stroke it doesn't catch the cursor.
    if time_unit != "auto":
        def whole_periods(chart: alt.Chart) -> alt.Chart:
            return chart.mark_rule(strokeWidth=0, clip=clip).encode(
                x=x_at(_FROM), x2=f"{_TO}:T")

        data[_FROM], data[_TO] = _period(data[_START], data[_LAST], time_unit)
        layers.append(whole_periods(base))
        if today_ts is not None:
            today_df[_FROM], today_df[_TO] = _period(today_df[_START], today_df[_START], time_unit)
            layers.append(whole_periods(alt.Chart(today_df)))
        if marks.days:
            edges = pd.DataFrame({_START: [min(marks.days)], _LAST: [max(marks.days)]})
            edges[_FROM], edges[_TO] = _period(edges[_START], edges[_LAST], time_unit)
            layers.append(whole_periods(alt.Chart(edges)))
        if marks.notes:
            days = pd.DataFrame({_START: [placed.day for placed in marks.notes],
                                 color_field: [placed.group for placed in marks.notes]})
            days[_FROM], days[_TO] = _period(days[_START], days[_START], time_unit)
            noted = alt.Chart(days)
            layers.append(whole_periods(noted.transform_filter(legend) if legend_zoom else noted))

    chart_height = height if height is not None else alt.Step(row_height)
    return finalize(alt.layer(*layers), width=width, height=chart_height, title=title)


def _prepare(df, task, start, end, row, progress, label, icon, extra):
    """
    Data ready for Altair (one row per task) and the order of the sub-rows.
    extra : other columns to keep (color, tooltip_fields).
    """
    cols = [task, start, end] + [c for c in (row, progress, label, icon, *extra) if c]
    data = df[list(dict.fromkeys(cols))].reset_index(drop=True)
    data[_START] = pd.to_datetime(data[start], errors="coerce").dt.normalize()
    data[_LAST] = pd.to_datetime(data[end], errors="coerce").dt.normalize()
    data = data[data[task].notna() & data[_START].notna() & data[_LAST].notna()]
    swap = data[_LAST] < data[_START]
    data.loc[swap, [_START, _LAST]] = data.loc[swap, [_LAST, _START]].to_numpy()
    data[_END] = data[_LAST] + pd.Timedelta(days=1)
    data[_DAYS] = (data[_END] - data[_START]).dt.days
    data[_ID] = range(len(data))

    p = pd.to_numeric(data[progress], errors="coerce").fillna(0).clip(0, 1) if progress \
        else pd.Series(1.0, index=data.index)
    data[_P] = p
    data[_DONE] = data[_START] + (data[_END] - data[_START]) * p

    data[_LABEL] = (data[label] if label else data[task]).astype(str)
    data.loc[(data[label] if label else data[task]).isna(), _LABEL] = ""
    data[_TEXT_PX] = data[_LABEL].str.len() * _FONT_SIZE * _CHAR_PX
    if icon:
        data[_ICON] = [icon_path(v) if isinstance(v, str) and v.strip() else None
                       for v in data[icon]]

    # Sub-rows: each task goes to the first free sub-row of its row, by start date
    row_names = data[row].astype(str) if row else data[task].astype(str)
    group_key = row_names if row else data[_ID].astype(str)
    lanes = pd.Series(0, index=data.index)
    n_lanes: dict[str, int] = {}
    for key, part in data.groupby(group_key, sort=False):
        ends: list[pd.Timestamp] = []
        for idx in part.sort_values(_START, kind="stable").index:
            s = data.at[idx, _START]
            lane = next((i for i, e in enumerate(ends) if e <= s), len(ends))
            if lane == len(ends):
                ends.append(data.at[idx, _END])
            else:
                ends[lane] = data.at[idx, _END]
            lanes[idx] = lane
        n_lanes[key] = len(ends)

    # Identifier of the sub-row: name, sub-row, does it carry the name?, half a step down?
    def slot(name: str, key: str, lane: int) -> str:
        n = n_lanes[key]
        mid = (n - 1) // 2
        return _SEP.join([name, str(lane), "1" if lane == mid else "0",
                          "1" if lane == mid and n % 2 == 0 else "0"])

    data[_SLOT] = [slot(n, k, l) for n, k, l in zip(row_names, group_key, lanes)]
    names = dict(zip(group_key, row_names))
    slots = [slot(names[k], k, l) for k in dict.fromkeys(group_key) for l in range(n_lanes[k])]
    # Start of the next task in the same sub-row: the percentage fits up to there
    order = data.sort_values([_SLOT, _START], kind="stable")
    data[_NEXT] = order.groupby(_SLOT, sort=False)[_START].shift(-1).reindex(data.index)
    return data, slots


@dataclass
class _Text:
    """Text of a reference line or a band, in a row above the tasks."""

    text: str
    start: pd.Timestamp | None  # of the band (None = without a start); in a line, its date
    end: pd.Timestamp  # of the band (its start if it has no end); in a line, its date
    wide: float  # px it takes, with its margins
    color: Any
    slot: str


@dataclass
class _TaskNote:
    """A note with its date and its row, ready for note_layers."""

    note: Note
    day: pd.Timestamp
    group: Any  # group of its task in `color`
    shift: float = 0  # px from the center of the row to the edge of the bar where the note is
    room: float = 0  # px already taken next to the bar (its progress percentage)


@dataclass
class _Annotations:
    """Reference lines, bands and notes of the chart, ready to draw (_place_annotations)."""

    lines: list[RefLine] = field(default_factory=list)
    bands: list[RefBand] = field(default_factory=list)  # without text
    texts: list[_Text] = field(default_factory=list)
    notes: list[_TaskNote] = field(default_factory=list)
    days: list[pd.Timestamp] = field(default_factory=list)  # those of the lines and bands
    top_slots: list[str] = field(default_factory=list)  # rows above the tasks, from the top
    today_slot: str = _TOP_SLOT
    beyond: dict[str, float] = field(default_factory=dict)  # px out of the data area, by side

    def legend_offset(self, position: LegendPosition) -> float | None:
        """Offset of the legend (px) so it doesn't cover the texts of its side. None = Vega's."""
        px = self.beyond.get(position, 0)
        return round(px) + _LEGEND_GAP if px > 0 else None


def _place_annotations(
    lines: list[RefLine], bands: list[RefBand], notes: list[Note], data: pd.DataFrame, task: str,
    slots: list[str], today: pd.Timestamp | None, *, group: str | None, colors: dict,
    date_format: str, row_height: float, bar_h: float, plot_px: float,
) -> _Annotations:
    """
    Places the annotations: the date and the row of each one, and the rows above the tasks that
    their texts need (and the today label) so that they don't overlap.

    data, slots : output of _prepare. group : its column with the group of each task (None = there
        are no groups). colors : color of each group.
    plot_px : width of the data area. With width="container" it is only an estimate: in a much
        narrower chart, two texts with close dates may touch.
    """
    out = _Annotations()
    labels = []  # (text, line or band, its start, its end)
    for line in lines:
        line = replace(line, axis="x", value=_date(line.value, "RefLine.value"))
        out.lines.append(line)
        out.days.append(line.value.normalize())
        text = ref_line_text(line, line.value, "T", date_format=date_format)
        labels.append((text, line, line.value, line.value))
    for band in bands:
        limits = [None if value is None else _date(value, f"RefBand.{name}").normalize()
                  for name, value in (("start", band.start), ("end", band.end))]
        if None not in limits:
            limits.sort()
        out.days += [day for day in limits if day is not None]
        start, end = limits
        end = None if end is None else end + _DAY  # its last day is included, like in the tasks
        out.bands.append(replace(band, axis="x", start=start, end=end, label=None))
        labels.append((band.label, band, start, end))

    tasks = pd.DataFrame({
        "name": data[task].astype(str), "row": data[_SLOT].map({s: i for i, s in enumerate(slots)}),
        "first": _naive(data[_START]), "last": _naive(data[_LAST]), "next": _naive(data[_NEXT]),
        "percent": data[_PCT_PX] if _PCT_PX in data else 0.0,
        "group": data[group] if group else None, "slot": data[_SLOT],
    })
    on_tasks = []
    for note in notes:
        if pd.isna(note.x) or pd.isna(note.y):
            continue
        day = _date(note.x, "Note.x").normalize()
        same = tasks[tasks["name"] == str(note.y)]
        if len(same):
            away = (same["first"] - day).clip(lower=_DAY * 0) + (day - same["last"]).clip(
                lower=_DAY * 0)
            on_tasks.append((note, day, same.loc[away.idxmin()]))

    # Position of each date in px, to know which texts fit
    dates = [*tasks["first"], *(tasks["last"] + _DAY), *out.days, *(day for _, day, _ in on_tasks)]
    if today is not None:
        today = _naive(today)
        dates.append(today)
    first = min(dates, default=pd.Timestamp(0))
    day_px = plot_px / max((max(dates, default=first) - first) / _DAY, 1)

    def px(at: pd.Timestamp) -> float:
        return (at - first) / _DAY * day_px

    used: list[list[tuple[float, float]]] = []  # px taken in each row above, from the lowest one
    beyond_right, beyond_bottom = [0.0], [0.0]  # px of the texts out of the data area

    def is_free(row: int, left: float, right: float) -> bool:
        """Whether a row of tasks has nothing in that stretch (there is none beyond the ends)."""
        there = tasks[tasks["row"] == row]
        return all(right <= px(a) or left >= px(b + _DAY)
                   for a, b in zip(there["first"], there["last"]))

    def take(row: int, left: float, right: float) -> str:
        used.extend([] for _ in range(row + 1 - len(used)))
        used[row].append((left, right))
        beyond_right.append(right - plot_px)
        return _top_slot(row)

    def free_row(left: float, right: float) -> int:
        """The lowest row above the tasks with that stretch free."""
        return next((i for i, row in enumerate(used)
                     if all(right <= a or left >= b for a, b in row)), len(used))

    # The notes go first: their row is given
    for note, day, of in on_tasks:
        placed = _place_note(note, day, of, px, is_free, bar_h)
        out.notes.append(placed)
        position, at = placed.note.position, px(placed.note.x)
        if position == "right":
            beyond_right.append(at + placed.room + note_size(note, "x") - plot_px)
        if position not in ("top", "bottom"):
            continue
        half = _half_width(note)
        beyond_right.append(at + half - plot_px)
        rows = of["row"] if position == "top" else len(slots) - 1 - of["row"]
        over = abs(placed.shift) + note_size(note, "y") - (rows + 0.5) * row_height
        if position == "bottom":
            beyond_bottom.append(over)
        else:
            for row in range(math.ceil(max(over, 0) / row_height)):
                take(row, at - half, at + half)
    if today is not None:
        left, right = px(today), px(today) + _TODAY_BOX_W + _LABEL_GAP
        out.today_slot = take(free_row(left, right), left, right)
    labels = [label for label in labels if label[0]]
    for text, item, start, end in sorted(labels, key=lambda label: label[2] or label[3]):
        wide = text_width(text) + 2 * _LABEL_GAP
        end = end or start
        # Same side as in the drawing (_text_side)
        before_end = start is None or (px(start) + wide > plot_px and px(end) >= wide)
        left = px(end) - wide if before_end else px(start)
        slot = take(free_row(left, left + wide), left, left + wide)
        color = item.color or colors.get(item.series) or theme.NEUTRAL
        out.texts.append(_Text(text, start, end, wide, color, slot))

    out.top_slots = [_top_slot(row) for row in reversed(range(len(used)))]
    out.beyond = {"right": max(beyond_right), "bottom": max(beyond_bottom)}
    return out


def _place_note(
    note: Note, day: pd.Timestamp, of: pd.Series, px: Callable[[pd.Timestamp], float],
    is_free: Callable[[int, float, float], bool], bar_h: float,
) -> _TaskNote:
    """
    The note on its task (`of`), with the side of its text and its exact point: on the edge of the
    bar, so that it doesn't cover its title, and in the middle of its day or, in the last one, at the
    end of the bar.

    px : position of a date. is_free : whether a row has nothing between two positions. bar_h :
        height of the bar.
    """
    first, last, end = of["first"], of["last"], of["last"] + _DAY
    percent = of["percent"] + _PROGRESS_GAP if of["percent"] and day == last else 0
    at = day + _DAY / 2
    position = note.position
    if position is None:
        wide = percent + note_size(note, "x")
        fits_right = pd.isna(of["next"]) or px(of["next"]) - px(max(day, end)) >= wide
        around = px(at) - _half_width(note), px(at) + _half_width(note)
        if day < first and px(day) >= wide:
            position = "left"
        elif day >= last and fits_right:
            position = "right"
        else:
            above, below = (is_free(of["row"] + step, *around) for step in (-1, 1))
            position = "bottom" if below and not above else "top"
    if position == "right" and day == last:
        at = end
    elif position == "left" and day == first:
        at = first
    edge = {"top": -bar_h / 2, "bottom": bar_h / 2}.get(position, 0) if first <= day <= last else 0
    return _TaskNote(replace(note, x=at, y=of["slot"], position=position), day, of["group"], edge,
                     percent if position == "right" else 0)


def _text_side(text: _Text) -> dict:
    """
    Mark properties with the side of the text of a line or a band: on the right of its start or, if
    it doesn't fit up to the right edge (or there is no start), on the left of its end. Vega decides
    it, with the real width of the chart and following the zoom and legend_zoom.
    """
    if text.start is None:
        return {"align": "right", "dx": -_LABEL_GAP}
    start, end = f"scale('x', datum.{_START})", f"scale('x', toDate(datum.{_END}))"
    before_end = f"({start} + {text.wide:g} > width && {end} >= {text.wide:g})"
    return {"align": alt.ExprRef(f"{before_end} ? 'right' : 'left'"),
            "dx": alt.ExprRef(f"{before_end} ? {end} - {start} - {_LABEL_GAP} : {_LABEL_GAP}")}


def _half_width(note: Note) -> float:
    """Half the width (px) of the text of a note, estimated."""
    return max(map(text_width, str(note.text).split("\n"))) / 2


def _top_slot(row: int) -> str:
    """Identifier of a row above the tasks (0 = the lowest one)."""
    return _SEP.join(["", f"top{row}", "0", "0"]) if row else _TOP_SLOT


def _date(value: Any, name: str) -> pd.Timestamp:
    """`value` as a date, with a clear error if it isn't one."""
    try:
        found = pd.Timestamp(value)
    except (TypeError, ValueError):
        found = pd.NaT
    if pd.isna(found):
        raise ValueError(f"gantt_chart: {name} must be a date; got {value!r}")
    return _naive(found)


def _naive(dates: Any) -> Any:
    """A date, or a column of them, without its time zone, to compare it with the others."""
    return getattr(dates, "dt", dates).tz_localize(None)


def _done_path(bar_px: str, done_px: str, bar_h: float, radius: float) -> str:
    """
    Vega expression with the SVG path (in px, from the start of the bar and its vertical center) of
    the completed stretch: the bar with its corners, cut at `done_px`.

    The radius is the one Vega draws on the bar: `radius`, at most half its width. If the cut falls
    in the corners on the left (short stretch) or in those on the right (almost complete), the edge
    follows their arc.
    """
    w, d = bar_px, done_px
    r = f"max(0.01, min({radius}, {w} / 2))"
    a = f"min({d}, {r})"  # end of the stretch within the left corners
    inset_left = f"({r} - sqrt(max(0, {r} * {r} - pow({r} - {a}, 2))))"
    in_right = f"({d} > {w} - {r})"  # the cut falls in the right corners
    inset_right = f"({r} - sqrt(max(0, {r} * {r} - pow({d} - {w} + {r}, 2))))"
    top, bottom = -bar_h / 2, bar_h / 2

    def num(expr: str) -> str:
        return f"round(100 * ({expr})) / 100"

    def arc(x: str, y: str) -> str:
        return f"'A' + {num(r)} + ',' + {num(r)} + ' 0 0 1 ' + {num(x)} + ',' + {num(y)}"

    parts = [
        f"'M' + {num(a)} + ',' + {num(f'{top} + {inset_left}')}",
        f"'L' + {num(f'min({d}, {w} - {r})')} + ',' + {num(f'{top} + {inset_left}')}",
        f"({in_right} ? {arc(d, f'{top} + {inset_right}')} : '')",
        f"'L' + {num(d)} + ',' + "
        f"{num(f'{bottom} - {inset_left} - ({in_right} ? {inset_right} : 0)')}",
        f"({in_right} ? {arc(f'{w} - {r}', str(bottom))} : '')",
        f"'L' + {num(a)} + ',' + {num(f'{bottom} - {inset_left}')}",
        arc("0", f"{bottom} - {r}"),
        f"'L0,' + {num(f'{top} + {r}')}",
        arc(a, f"{top} + {inset_left}"),
        "'Z'",
    ]
    return " + ".join(parts)


def _period(first: pd.Series, last: pd.Series, time_unit: str) -> tuple[pd.Series, pd.Series]:
    """Start of the period of `first` and exclusive end of the period of `last`."""
    freq = _UNITS[time_unit][0]
    return first.dt.to_period(freq).dt.start_time, (last.dt.to_period(freq) + 1).dt.start_time


def _time_ticks(data: pd.DataFrame, axis_format: str | None, time_unit: str,
                marked: Sequence[pd.Timestamp] = ()) -> dict:
    """Format and ticks of the date axis: by `time_unit` or according to the range of the tasks and
    of the `marked` days (those of the annotations)."""
    if time_unit != "auto":
        _, unit, step, label_format = _UNITS[time_unit]
        start = "scale('x', datum.value)"
        end = f"scale('x', timeOffset('{unit}', datum.value, {step}))"
        return {
            "format": axis_format or label_format,
            "tickCount": {"interval": unit, "step": step},
            # Centered in the visible part of its period. The last tick only closes the last
            # period: without text (hiding it isn't enough, it would still take up margin)
            "labelOffset": alt.ExprRef(f"(min(width, {end}) - {start}) / 2"),
            "labelExpr": f"{start} >= width - 1 ? '' : datum.label",
            "labelFlush": False, "labelBound": True,
            "gridOpacity": alt.ExprRef(f"{end} - {start} < {_MIN_GRID_PX} ? 0 : 1"),
        }
    if axis_format:
        return {"format": axis_format}
    dates = [*_naive(data[_START]), *_naive(data[_END]), *marked]
    if not dates:
        return {}
    days = (max(dates) - min(dates)).days
    if days <= 120:
        return {"format": "%b %d", "tickCount": "week"}
    if days <= 730:
        return {"format": "%b %Y", "tickCount": "month"}
    return {"format": "%Y", "tickCount": "year"}


def _today(today) -> pd.Timestamp | None:
    if today is None or today is False:
        return None
    if today is True:
        return pd.Timestamp.today().normalize()
    return pd.Timestamp(today).normalize()


def _first_seen(values: pd.Series) -> list:
    return list(dict.fromkeys(values.dropna()))


def _legend(groups: list, position: LegendPosition, offset: float | None) -> alt.Legend:
    """Legend in a single row (at the top, above the date axis, or at the bottom) or, at the
    sides, in a column. offset : px from the data area (None = Vega's)."""
    layout = (dict(direction="horizontal", columns=max(1, len(groups)), columnPadding=16)
              if is_horizontal(position) else dict(direction="vertical", columns=1))
    if offset is not None:
        layout["offset"] = offset
    return alt.Legend(orient=position, symbolType="circle", symbolSize=90, labelFontSize=11,
                      **layout)


def _color_scale(palette, groups: list, legend_zoom: bool) -> dict:
    """
    Arguments of alt.Scale for the color of the groups.

    With a dict, explicit domain and colors (groups that aren't in the dict go in gray at the end).
    With legend_zoom, always a fixed domain: otherwise, the legend would keep only the chosen group
    and no other could be picked.
    """
    if isinstance(palette, Mapping):
        mapped = {str(k): v for k, v in palette.items()}
        if not all(isinstance(v, str) and v for v in mapped.values()):
            raise ValueError(f"palette dict values must be CSS colors; got {palette!r}")
        domain = [g for g in mapped if g in groups] + [g for g in groups if g not in mapped]
        colors = [mapped.get(g, theme.NEUTRAL) for g in domain]
        return {"domain": domain, "range": colors} if domain else {}
    scale = palette_scale(palette, diverging=False)
    if legend_zoom:
        scale["domain"] = groups
    return scale


def _today_text(fill: str) -> str:
    """Text of the today label: light over the theme's red; over a hex today_color, the most
    readable one (a CSS name can't be measured: the light one)."""
    if re.fullmatch(r"#[0-9a-fA-F]{6}", fill):
        return theme.text_color_on(fill)
    return theme.TEXT_ON_DARK_FILL


def _tooltip(task, row, row_title, color, progress, date_format) -> list[alt.Tooltip]:
    tips = [alt.Tooltip(f"{escape_field(task)}:N", title="Task")]
    if row:
        tips.append(alt.Tooltip(f"{escape_field(row)}:N", title=row_title or row))
    tips += [
        alt.Tooltip(f"{_START}:T", title="Start", format=date_format),
        alt.Tooltip(f"{_LAST}:T", title="End", format=date_format),
        alt.Tooltip(f"{_DAYS}:Q", title="Days", format=",d"),
    ]
    if progress:
        tips.append(alt.Tooltip(f"{_P}:Q", title="Progress", format=".0%"))
    if color:
        tips.append(alt.Tooltip(f"{escape_field(color)}:N", title=color))
    return tips


def _js(field: str) -> str:
    """Column name as a Vega string literal."""
    return "'" + field.replace("\\", "\\\\").replace("'", "\\'") + "'"
