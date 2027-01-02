"""
Bars against a target: how much of a limit or a goal has been reached, per category.

Simplified variant of the bullet chart: a wide, dimmed bar marks the target (spending limit,
sales goal...), a thin bar above shows the value reached and a vertical mark points out where
the target is (`target_style` chooses whether the target is drawn with the bar, with the mark
or with both). The thin bar is colored when it goes over the target: red if exceeding it is
bad (a limit) or green if it is good (a goal).

Layers, from bottom to top: bands, target bars, value bars, target marks, reference lines, labels,
notes and an invisible hover strip, which carries the hover, the click and the tooltip.
"""

import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    ChartWidth,
    Note,
    Orientation,
    RefBand,
    RefLine,
    ValueFormat,
    add_params,
    approx_text_len,
    as_list,
    build_tooltip,
    click_selection,
    finalize,
    hover_selection,
    note_size,
    on_categories,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition, check_legend_position

# Pieces shared with the other bar charts (axes, orientation, opacity, hover strip). They live
# in distribution because they were born with the bars by series.
from grapharium.distribution import _bars as b

OverTarget = Literal["bad", "good"]
LabelPart = Literal["value", "target", "percent"]
TargetStyle = Literal["both", "bar", "line"]

# Default legend texts: (not exceeded, exceeded) by over_target
_STATUS_LABELS = {
    "bad": ("Within limit", "Over limit"),
    "good": ("Below target", "Target met"),
}

_TRACK_OPACITY = 0.25  # background bar (the target): dimmed over the app's background
# Thickness of the background bar and the target mark, as a fraction of the band. Explicit in
# both: without it the bar takes the theme's default (Streamlit's is 0.85) and the mark, which
# needs a size, would stick out of it.
_TRACK_SIZE = 0.85
_BAR_SIZE = 0.5  # thickness of the value bar, as a fraction of the band
_TICK_THICKNESS = 2  # thickness of the target mark (px)

# Approximate text sizes, to reserve room for the labels (see _label_room)
_CHAR_PX = 6.5  # average width of a character at fontSize 11
_LINE_PX = 13  # height of a line at fontSize 11
_MAX_LABEL_FRACTION = 0.6  # cap on the data area that a label can reserve

# Internal columns (prefixed so they don't clash with the user's)
_VALUE = "_gph_value"
_TARGET = "_gph_target"
_PCT = "_gph_pct"  # value / target (NaN if the target is not > 0)
_DIFF = "_gph_diff"  # value - target
_STATUS = "_gph_status"  # legend text
_LABEL_AT = "_gph_label_at"  # end where the label goes: the larger of value and target


def target_bar_chart(
    df: pd.DataFrame,
    x: str = "category",
    y: str = "value",
    target: str = "target",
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
    date_format: str = "%b %Y",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    over_target: OverTarget = "bad",
    target_style: TargetStyle = "both",
    status_labels: tuple[str, str] | None = None,
    show_labels: bool = True,
    label_parts: tuple[LabelPart, ...] = ("value", "target", "percent"),
    percent_format: str = ".0%",
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    legend_highlight: bool = True,
    corner_radius: float = 4,
    category_gap: float | None = None,
    orientation: Orientation = "horizontal",
    below_color: str | None = None,
    over_color: str | None = None,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Bars against a target: for each category, the value reached versus a limit or a goal, and
    whether it has been exceeded.

    Each category has two overlaid bars: a wide, dimmed one, from 0 to the target (with a mark at
    its end), and a thin one above it, from 0 to the value. With `target_style` the target can be
    only a bar or only a mark. The thin one is gray while the target is not exceeded and changes
    color when it is, according to `over_target`. The label, next to the farther end of the two,
    says by default "value / target · %" (e.g. "$593 / $580 · 102%"). Hovering over a category
    highlights it and the tooltip gives the value, the target, the percentage and the difference.
    No zoom/pan: the category axis is discrete. A single series (no `series`): the colors come
    from the status of each bar.

    Designed for values and targets >= 0. A negative value is drawn towards the other side of 0,
    but its label stays on the positive side.

    Sample data (spending limits)::

        | category  | value | target |
        | Housing   | 593   | 580    |   -> exceeded: red, "$593 / $580 · 102%"
        | Food      | 451   | 520    |   -> gray, "$451 / $520 · 87%"

    Parameters
    ----------
    df : DataFrame with one row per category. It is not modified.
    x : column with the categories (vertical axis in horizontal charts; horizontal axis in
        vertical ones). The order is the order of appearance in `df` (top to bottom, or left to
        right); to sort by percentage, sort `df` first. If it holds dates, it is converted to
        text with `date_format`. Rows without a category (NaN) are dropped.
    y : numeric column with the value reached (spending, sales...). Rows with NaN are dropped (to
        show a category without a value, fill it with 0). Repeated rows (same category) are added
        up, and so are their targets.
    target : numeric column with the target (limit or goal) of each category. NaN = no target:
        only the value bar is drawn, in gray, and the label only has the value. If the target is
        <= 0 there is no percentage.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. In horizontal charts with many categories, increase it (~40 px per
        category).
    title : chart title (None = no title).
    x_title : title of the category axis (column `x`), wherever the orientation places it.
        None = no title.
    y_title : title of the value axis. None = no title. Also used as the name of the value in the
        tooltip (otherwise, the name of the `y` column).
    value_format : d3 format of the value, the target and the difference in the tooltip and the
        labels (e.g. "$,.0f" -> $593).
    axis_format : d3 format of the value axis tick labels (e.g. "$.2s" -> $1.5k).
        None = Vega's automatic format.
    show_value_axis : shows the tick labels (numbers) of the value axis: the x axis in horizontal
        charts, the y axis in vertical ones. False hides them along with the axis title; useful
        with show_labels, which already give each value (as in a spending dashboard).
    show_grid : shows the grid lines of the value axis.
    date_format : strftime format used to show `x` when it holds dates. The selection event
        returns that text (e.g. "Oct 2026").
    tooltip_fields : extra columns in the tooltip (first value of each category).
    selection_name : name of the click selection (per category, field `x`). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. None = no selection.
    over_target : what exceeding the target means.
        "bad" (a limit, e.g. of spending): the bar turns red when the value is higher than the
        target; matching it is not exceeding it.
        "good" (a goal, e.g. of sales): the bar turns green when the value reaches the target
        (higher or equal).
    target_style : how the target is drawn.
        "both" (default): wide, dimmed bar from 0 to the target and a mark (line) at its end.
        "bar": only the dimmed bar, without a mark: the target is read at the end of the
        background bar.
        "line": only the mark, without a background bar: cleaner with many categories.
    status_labels : legend texts (not exceeded, exceeded). None = ("Within limit", "Over limit")
        with over_target="bad" and ("Below target", "Target met") with "good". The legend always
        lists both statuses, to explain the color even if no bar exceeds its target.
    show_labels : writes the label of each category next to the farther end of its two bars, in
        the color of the value bar.
    label_parts : what the label has and in which order: "value" (value), "target" (target) and
        "percent" (value / target). In horizontal charts they go on one line
        ("$593 / $580 · 102%"); in vertical ones, on several lines so they don't overlap with
        their neighbors: value and target in a row share a line ("593/580") and the other parts
        go on their own. Parts without data (NaN target) are left out.
    percent_format : d3 format of the percentage in the label and the tooltip
        (e.g. ".1%" -> 102.2%).
    show_legend : shows the legend of the statuses (e.g. "Within limit" / "Over limit").
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right".
    legend_highlight : clicking the legend highlights one status (e.g. "Over limit") and dims the
        other (double click clears). Only with `show_legend`.
    corner_radius : radius in px of the corners at the end of each bar (value and target) away
        from 0 (Vega caps it at half the thickness of the bar). 0 = square corners.
    category_gap : gap between the background bars, as a fraction of the space of each category:
        0 = touching, 0.5 = as wide as the bar; it must be less than 1. The value bar keeps its
        proportion to the background one. None = the usual gap (about 0.3).
    orientation : "horizontal" (default, like a budget dashboard: bars going right, better with
        long names) or "vertical" (bars going up).
    below_color : custom CSS color of the value bar (and its label) while the target is not
        exceeded. None = the theme's gray. It looks the same in light and dark modes: a mid tone
        works best.
    over_color : same when it is exceeded. None = red with over_target="bad" and green with
        "good".
    ref_lines : reference lines on the value axis, common to all the categories (list of
        core.RefLine or dicts with its fields): a fixed value or a statistic ("mean", "median",
        "min", "max") of the values reached, not of the targets. They always go on the value axis
        (vertical in horizontal charts), whatever RefLine.axis is, over the bars and with their text
        outside the data area. RefLine.series is not available: there are no series. See
        core.RefLine.
    ref_bands : shaded ranges behind the bars (list of core.RefBand or dicts with its fields):
        of values (axis="y", the default) or of categories (axis="x", e.g. the fixed expenses),
        whatever the orientation. A band on a category that isn't in the chart isn't drawn.
        Their text goes outside the data area. See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with the
        category in `x` and the value in `y`, whatever the orientation. Without `position`, the text
        goes past the farther end of the two bars, after the label, and the ring stays at its point.
        Two notes on the same bar need a `position`, or their texts overlap. A note on a category
        that isn't in the chart isn't drawn. See core.Note.
    """
    check_legend_position("target_bar_chart", legend_position)
    b.check_radius("target_bar_chart", corner_radius)
    gap, _ = b.gap_and_size("target_bar_chart", category_gap, orientation)
    # With a gap of its own, the background bar fills the band and the value bar keeps its
    # proportion to it
    track_size = _TRACK_SIZE if category_gap is None else 1
    bar_size = _BAR_SIZE * track_size / _TRACK_SIZE
    if target_style not in ("both", "bar", "line"):
        raise ValueError(f"target_bar_chart: target_style must be 'both', 'bar' or "
                         f"'line', got {target_style!r}.")
    if over_target not in _STATUS_LABELS:
        raise ValueError(f"target_bar_chart: over_target must be 'bad' or 'good', "
                         f"got {over_target!r}.")
    below_label, over_label = status_labels or _STATUS_LABELS[over_target]
    status_colors = [
        theme.own_color(below_color, theme.NEUTRAL, "below_color"),
        theme.own_color(over_color,
                        theme.NEGATIVE if over_target == "bad" else theme.POSITIVE,
                        "over_color"),
    ]
    parts = [p for p in label_parts if p in ("value", "target", "percent")]
    show_labels = show_labels and bool(parts)

    data = _prepare(df, x, y, target, over_target, below_label, over_label, date_format)
    order = data[x].tolist()

    marked = b.marked_values(ref_lines, ref_bands)
    lowest = data[[_VALUE, _TARGET]].min(axis=1).clip(upper=0)  # farther end of the negative bars
    low = min(lowest.min() if len(data) else 0.0, 0.0, *marked)
    high = max(data[_LABEL_AT].max() if len(data) else 0.0, 0.0, *marked)
    label_parts_shown = parts if show_labels else []
    if not show_labels:
        label_px = [0.0] * len(data)
    elif orientation == "horizontal":
        label_px = _label_px(data, parts, value_format, percent_format)
    else:
        label_px = [_label_lines(parts) * _LINE_PX + 8.0] * len(data)
    bar_notes = b.bar_notes(
        _notes_past_the_end(
            on_categories(as_list(notes, Note), order, b.category_label(df[x], date_format)),
            {name: ends for name, *ends in zip(order, lowest, data[_LABEL_AT])}),
        df, x, order, orientation, date_format, (low, high),
        labels={name: [(at, px)] for name, at, px in zip(order, data[_LABEL_AT], label_px)},
    )
    low, high = bar_notes.extent
    data[b.YMIN] = float(low)
    # The notes beyond the end of the bars need room like the labels: (value, px)
    value_axis, beyond = ("x", "right") if orientation == "horizontal" else ("y", "top")
    ends = [(float(note.y), room + note_size(note, value_axis))
            for note, room in zip(bar_notes.notes, bar_notes.rooms) if note.position == beyond]
    # The notes of the negative bars shorten the range of the scale; the positive side has its room
    # in the domain
    scale = b.label_scale(orientation, notes=replace(bar_notes, high=[]))
    # Room for the labels at the end of the value axis. In horizontal charts it depends on the real
    # width, which only the browser knows (and in Streamlit it may not be `width`): Vega computes
    # it with an expression over the `width` signal.
    room_expr = None
    if orientation == "horizontal":
        room_expr = _label_room_expr(data, float(high), label_parts_shown, value_format,
                                     percent_format, ends, float(low),
                                     scale.rangeMin.expr if scale else None)
    if room_expr:
        # The hover strip goes beyond any possible domain (and is clipped to the data area), to also
        # cover the label zone.
        data[b.YMAX] = float(low) + float(high - low) / (1 - _MAX_LABEL_FRACTION) * 2
    else:
        data[b.YMAX] = _label_room(float(high), label_parts_shown, orientation, height, ends,
                                   float(low), max((px for px, _ in bar_notes.low), default=0))
    if tooltip_fields:
        data = b.merge_tooltip_fields(data, df, x, tooltip_fields, date_format)

    if ends and low < 0 and orientation == "vertical":
        # A rounded domain would grow on the negative side and take the room of the notes
        scale = scale or alt.Scale()
        scale.nice = False
    if room_expr:
        scale = scale or alt.Scale()
        scale.domainMax = alt.ExprRef(room_expr)

    def value_enc(field: str) -> alt.X | alt.Y:
        return b.value_encoding(field, y_title, axis_format, orientation, scale=scale,
                                show_axis=show_value_axis, show_grid=show_grid)

    marks = b.annotations(
        "target_bar_chart", df, x, order,
        lambda field: b.category_encoding(field, order, x_title, orientation, gap, True),
        value_enc, orientation, ref_lines=ref_lines, ref_bands=ref_bands, notes=bar_notes,
        values=data[_VALUE], value_format=value_format, date_format=date_format, gap=gap,
    )

    category = b.category_encoding(x, order, x_title, orientation, gap, marks.fix_order)
    hover = hover_selection(x, nearest=False)  # nearest doesn't apply to bars
    click = click_selection(selection_name, x)
    legend = (
        alt.selection_point(fields=[_STATUS], bind="legend")
        if legend_highlight and show_legend else None
    )
    opacity = b.bar_opacity(hover, click, legend)
    offset = marks.legend_offset(legend_position)
    color = alt.Color(
        f"{_STATUS}:N", title=None,
        scale=alt.Scale(
            domain=[below_label, over_label],
            range=status_colors,
        ),
        legend=(alt.Legend(orient=legend_position, symbolType="circle",
                           **({} if offset is None else {"offset": offset}))
                if show_legend else None),
    )
    # Thickness of the marks on the category axis ("height" in horizontal charts)
    size = "height" if orientation == "horizontal" else "width"

    def encode(field: str | alt.X | alt.Y) -> dict:
        return b.bar_encoding(orientation, category=category, value=field)

    # 1. Background bar: from 0 to the target, dimmed. It carries the value axis (if it isn't
    # drawn, the target mark carries it: same field).
    track = alt.Chart(data).encode(
        opacity=b.bar_opacity(hover, click, legend, full=_TRACK_OPACITY),
        **encode(value_enc(_TARGET)),
    )
    track_pos, track_neg = _rounded_ends(track, _TARGET, orientation, corner_radius,
                                         color=theme.NEUTRAL,
                                         **{size: {"band": track_size}})
    # 2. Value bar: thinner, gray or in the color of the status
    bar = alt.Chart(data).encode(color=color, opacity=opacity, **encode(f"{_VALUE}:Q"))
    bar_pos, bar_neg = _rounded_ends(bar, _VALUE, orientation, corner_radius,
                                     **{size: {"band": bar_size}})
    # 3. Target mark: as thick as the background bar (it crosses it), above the value
    tick = alt.Chart(data).mark_tick(
        color=theme.NEUTRAL, thickness=_TICK_THICKNESS, **{size: {"band": track_size}},
    ).encode(
        opacity=opacity,
        **encode(value_enc(_TARGET) if target_style == "line" else f"{_TARGET}:Q"),
    )
    layers = [*marks.bands, *([track_pos, track_neg] if target_style != "line" else [])]
    layers += [add_params(bar_pos, legend), bar_neg]
    if target_style != "bar":
        layers.append(tick)
    layers += marks.rules

    if show_labels:
        # Text composed with Vega's format(): same d3 formats as the tooltip. In the color of its
        # bar (mid tones, readable in light and dark themes).
        vertical = orientation == "vertical"
        # In vertical charts, several lines (see _label_lines). Vega places the first one at the
        # point and the others below it: the whole block is moved up so it sits above the bar.
        position = (
            {"dy": -4 - (_label_lines(parts) - 1) * _LINE_PX, "baseline": "bottom",
             "lineBreak": "\n", "lineHeight": _LINE_PX} if vertical
            else {"dx": 6, "align": "left"}
        )
        layers.append(
            alt.Chart(data).mark_text(
                fontSize=11,
                text=alt.expr(_label_expr(parts, value_format, percent_format, vertical)),
                **position,
            ).encode(color=color, opacity=opacity, **encode(f"{_LABEL_AT}:Q"))
        )
    layers += marks.texts + marks.notes

    tooltip = build_tooltip([
        alt.Tooltip(f"{x}:N", title=x_title or x),
        alt.Tooltip(f"{_VALUE}:Q", title=y_title or y, format=value_format),
        alt.Tooltip(f"{_TARGET}:Q", title=target, format=value_format),
        alt.Tooltip(f"{_PCT}:Q", title="Progress", format=percent_format),
        alt.Tooltip(f"{_DIFF}:Q", title="Difference", format=value_format),
        alt.Tooltip(f"{_STATUS}:N", title="Status"),
    ], tooltip_fields)
    layers.append(b.hover_layer(data, category, tooltip, hover, click, orientation,
                                clip=room_expr is not None, gap=gap))

    return finalize(alt.layer(*layers), width=width, height=height, title=title)


def _prepare(
    df: pd.DataFrame,
    x: str,
    y: str,
    target: str,
    over_target: OverTarget,
    below_label: str,
    over_label: str,
    date_format: str,
) -> pd.DataFrame:
    """One row per category (in order) with value, target, percentage and status."""
    data = pd.DataFrame({
        x: df[x],
        _VALUE: pd.to_numeric(df[y], errors="coerce"),
        _TARGET: pd.to_numeric(df[target], errors="coerce"),
    }).dropna(subset=[x, _VALUE])
    data[x] = b.x_labels(data[x], date_format).astype(str)
    data = data.groupby(x, sort=False, as_index=False).agg(
        **{_VALUE: (_VALUE, "sum"), _TARGET: (_TARGET, lambda s: s.sum(min_count=1))},
    )

    value, goal = data[_VALUE], data[_TARGET]
    data[_PCT] = (value / goal).where(goal > 0)
    data[_DIFF] = value - goal
    # Comparing with NaN gives False: without a target it is never "exceeded"
    over = value > goal if over_target == "bad" else value >= goal
    data[_STATUS] = np.where(over, over_label, below_label)
    data[_LABEL_AT] = data[[_VALUE, _TARGET]].max(axis=1).clip(lower=0)
    return data


def _notes_past_the_end(notes: list[Note], ends: dict[str, list[float]]) -> list[Note]:
    """
    The notes without `position` before the farther end of their bars, in two: the ring at its point
    and the text at that end. Next to its point, the text would be over the target mark and the
    label. ends : {category: [negative end, positive end]}.
    """
    split = []
    for note in notes:
        value = pd.to_numeric(note.y, errors="coerce")
        end = ends[note.x][int(value >= 0)]
        if note.position is None and abs(value) < abs(end):
            if note.marker:
                split.append(replace(note, text="", distance=0))
            note = replace(note, y=end, marker=False)
        split.append(note)
    return split


def _rounded_ends(
    chart: alt.Chart, field: str, orientation: Orientation, radius: float,
    **mark: object,
) -> tuple[alt.Chart, alt.Chart]:
    """
    Bars that go from 0 towards + and towards -, in separate layers to round only the end away
    from 0, as in the other bar charts: mark properties can't depend on datum. Rows without data
    (NaN -> null) pass the filter of positives (in JavaScript null >= 0), but Vega-Lite doesn't
    draw bars with a null value.
    """
    positive = chart.transform_filter(alt.datum[field] >= 0).mark_bar(
        **b.end_corners(orientation, positive=True, radius=radius), **mark,
    )
    negative = chart.transform_filter(alt.datum[field] < 0).mark_bar(
        **b.end_corners(orientation, positive=False, radius=radius), **mark,
    )
    return positive, negative


def _label_expr(
    parts: list[str], value_format: str, percent_format: str, vertical: bool,
) -> str:
    """
    Vega expression that composes the label, e.g. "$593 / $580 · 102%".

    Parts without data (NaN target, percentage without a target > 0) are left out along with their
    separator. In vertical charts they go on several lines ("\\n" + the mark's lineBreak), with
    value and target together on one ("593/580").
    """
    fields = {
        "value": (_VALUE, value_format),
        "target": (_TARGET, value_format),
        "percent": (_PCT, percent_format),
    }
    expr = "''"
    for i, part in enumerate(parts):
        field, fmt = fields[part]
        piece = f"format(datum.{field}, {json.dumps(fmt, ensure_ascii=False)})"
        if i > 0:
            # "/" between value and target; "·" before the rest. In vertical charts, value
            # and target share a line ("20/22", without spaces so it reads as a single
            # figure) and the other parts go after a line break.
            fraction = part == "target" and parts[i - 1] == "value"
            if vertical:
                sep = "/" if fraction else "\n"
            else:
                sep = " / " if fraction else " · "
            piece = f"{json.dumps(sep, ensure_ascii=False)} + {piece}"
        expr += f" + (isValid(datum.{field}) ? {piece} : '')"
    return expr


def _label_lines(parts: list[str]) -> int:
    """Lines of the label in vertical charts: one per part, except "target" after "value"."""
    joined = sum(1 for prev, part in zip(parts, parts[1:])
                 if (prev, part) == ("value", "target"))
    return len(parts) - joined


def _label_room(
    high: float, parts: list[str], orientation: Orientation, height: int,
    notes: Sequence[tuple[float, float]] = (), low: float = 0.0, low_px: float = 0.0,
) -> float:
    """
    End of the value axis in vertical charts, with room above the tallest bar for its label. It
    is applied to the invisible hover strip, which is part of the axis domain.

    The text measures pixels and the axis data units: if the label takes a fraction f of the
    height, the axis must reach high / (1 - f), measured from its other end (`low`). The height is
    fixed (`height`) and the label
    measures the same in all the bars (its lines), so Python is enough. Horizontal charts use
    _label_room_expr.

    notes : (value, px) of those that go above their point: they need room like the labels.
    low : lowest value of the axis. low_px : px of the height taken by the notes below it.
    """
    if orientation != "vertical":
        return high
    texts = [(high, _label_lines(parts) * _LINE_PX + 8)] if parts else []
    size = max(height - low_px, 1)
    return max([high, *(low + (at - low) / (1 - min(px / size, _MAX_LABEL_FRACTION))
                        for at, px in [*texts, *notes])])


def _label_px(
    data: pd.DataFrame, parts: list[str], value_format: str, percent_format: str,
) -> list[float]:
    """Estimated width (px) of the label of each row in horizontal charts, with its margin."""
    fields = {
        "value": (_VALUE, value_format),
        "target": (_TARGET, value_format),
        "percent": (_PCT, percent_format),
    }
    widths = []
    for _, row in data.iterrows():
        present = [p for p in parts if pd.notna(row[fields[p][0]])]
        chars = sum(approx_text_len(float(row[fields[p][0]]), fields[p][1])
                    for p in present) + 3 * max(len(present) - 1, 0)  # separators
        widths.append(chars * _CHAR_PX + 10)
    return widths


def _label_room_expr(
    data: pd.DataFrame,
    high: float,
    parts: list[str],
    value_format: str,
    percent_format: str,
    notes: Sequence[tuple[float, float]] = (),
    low: float = 0.0,
    low_px: str | None = None,
) -> str | None:
    """
    Vega expression with the end of the value axis in horizontal charts, with room for the label
    of each bar and for the `notes`, as (value, px), on the right of their point. None = not needed
    (no texts or no values).

    Each row needs the axis to reach end / (1 - text / width), measured from `low`: its label takes
    `text` px of the `width` of the data area, which is read from Vega's `width` signal (the real
    width: with width="container" or in Streamlit it isn't known when the spec is built). The axis
    takes the maximum of all the rows. Only those that can win are included: a row with a lower end
    and a label no longer than another one never needs more axis.

    low : lowest value of the axis. low_px : Vega expression with the px of the width taken by the
        notes before it. None = nothing.
    """
    size = f"width - {low_px}" if low_px else "width"
    rows = list(notes)
    if parts:
        rows += zip(data[_LABEL_AT].astype(float),
                    _label_px(data, parts, value_format, percent_format))

    terms, longest = [], 0.0
    for at, text_px in sorted(rows, key=lambda r: (-r[0], -r[1])):
        if at > low and text_px > longest:
            longest = text_px
            terms.append(f"{at - low:.6g} / (1 - min({text_px:.4g} / max({size}, 1), "
                         f"{_MAX_LABEL_FRACTION}))")
    if not terms:
        return None
    return (f"{low:.6g} + " if low else "") + f"max({high - low:.6g}, {', '.join(terms)})"
