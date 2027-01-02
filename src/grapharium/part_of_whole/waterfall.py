"""
Waterfall: how a value goes up and down step by step until a final result.

Layers, from bottom to top: bands, connectors, bars, reference lines, labels, notes and an invisible
hover strip, which carries the hover, the click and the tooltip.
"""

from collections.abc import Sequence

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
    build_tooltip,
    click_selection,
    finalize,
    hover_selection,
    top_n_mask,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition, check_legend_position

# Pieces shared with the bar charts (axes, orientation, opacity, hover strip). They live in
# distribution because they were born with the bars by series.
from grapharium.distribution import _bars as b

# Types of bar: text shown in the legend and their semantic color in the theme
INCREASE, DECREASE, TOTAL = "Increase", "Decrease", "Total"


def _colors(
    invert: bool = False,
    increase: str | None = None,
    decrease: str | None = None,
    total: str | None = None,
) -> dict[str, str]:
    """
    Color of each type of bar: the custom one or the theme's semantic one, read on each call (see
    set_palette). With `invert`, going up is red and going down green (when going up is bad: costs,
    debt...); custom colors are not inverted.
    """
    up, down = (theme.NEGATIVE, theme.POSITIVE) if invert else (theme.POSITIVE, theme.NEGATIVE)
    return {
        INCREASE: theme.own_color(increase, up, "increase_color"),
        DECREASE: theme.own_color(decrease, down, "decrease_color"),
        TOTAL: theme.own_color(total, theme.NEUTRAL, "total_color"),
    }


# Internal columns (prefixed so they don't clash with the user's)
_IS_TOTAL = "_gph_is_total"
_TYPE = "_gph_type"
_START, _END = "_gph_start", "_gph_end"  # start and end of each bar (value axis)
_VALUE = "_gph_value"  # change in the steps; level in the totals
_LABEL_AT = "_gph_label_at"  # end of the bar where its label goes
_LABEL_UP = "_gph_label_up"  # True: label above (or to the right); False: below
_LEVEL = "_gph_level"  # height of each connector
_PAIR = "_gph_pair"  # one connector (2 points) per pair of consecutive bars


def waterfall_chart(
    df: pd.DataFrame,
    x: str = "category",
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
    date_format: str = "%b %Y",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    totals: list | None = None,
    total_label: str | None = "Total",
    show_labels: bool = True,
    max_labels: int | None = None,
    show_connectors: bool = True,
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    legend_highlight: bool = True,
    corner_radius: float = 2,
    category_gap: float | None = None,
    orientation: Orientation = "vertical",
    invert_colors: bool = False,
    increase_color: str | None = None,
    decrease_color: str | None = None,
    total_color: str | None = None,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Waterfall: how a starting value goes up and down with a series of positive and negative changes
    until a final result.

    Each row is a step: its bar floats from the previous running total and goes up (green,
    "Increase") or down (red, "Decrease"); with `invert_colors`, the other way round. The rows in
    `totals` and the final `total_label` bar are full bars from 0 (gray, "Total"). A thin line joins
    the end of each bar with the next one. Hovering over a bar highlights it and the tooltip shows
    its value and the running total. No zoom/pan: the category axis is discrete. A single series (no
    `series`): the colors come from the types of bar.

    Parameters
    ----------
    df : DataFrame with one row per step, in the order in which they are applied. It is not
        modified.
    x : column with the name of each step (horizontal axis in vertical charts; vertical axis in
        horizontal ones). The order of the bars is the order of appearance in `df`. If it holds
        dates, it is converted to text with `date_format`. Rows without a name (NaN) are dropped.
    y : numeric column with the change of each step (positive goes up, negative goes down). In the
        rows of `totals` it is the level of the subtotal; if it is NaN, the running total up to that
        point is used. In normal steps, NaN is dropped. Repeated rows (same name) are added up.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. In horizontal charts with many steps, increase it.
    title : chart title (None = no title).
    x_title : title of the step axis (column `x`), wherever the orientation places it. None = no
        title.
    y_title : title of the value axis. None = no title. Also used as the name of the value in the
        tooltip (otherwise, the name of the `y` column).
    value_format : d3 format of the values in the tooltip and the labels.
    axis_format : d3 format of the value axis tick labels (e.g. "$.2s" -> $1.5k).
        None = Vega's automatic format.
    show_value_axis : shows the tick labels (numbers) of the value axis: the y axis in vertical
        charts, the x axis in horizontal ones. False hides them along with the axis title; useful
        with show_labels, which already give each value.
    show_grid : shows the grid lines of the value axis.
    date_format : strftime format used to show `x` when it holds dates. The selection event returns
        that text (e.g. "Oct 2026").
    tooltip_fields : extra columns in the tooltip (first value of each step; empty in the
        `total_label` bar, which doesn't exist in `df`).
    selection_name : name of the click selection (per bar, field `x`). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. None = no selection.
    totals : names in `x` that are subtotals (full bar from 0). They are compared with the original
        value and with its text (e.g. ["Q1"] or ["2026-01-01"]).
    total_label : name of the final bar with the result (the running total of everything), added at
        the end. It must be a name that isn't already in `x` (if your data already has the row of
        the total, pass it in `totals` and use total_label=None). None = no final bar.
    show_labels : writes the change of each bar (or the level, in the totals) in the color of the
        bar, next to its end away from 0: above (or to the right) if the bar rises above 0; below
        (or to the left) if it is entirely below.
    max_labels : with show_labels, labels only the n steps with the highest |change|; the totals
        always have theirs. None = all of them.
    show_connectors : draws the line that joins the end of each bar with the next one.
    show_legend : shows the legend of the types of bar (Increase, Decrease, Total).
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right".
    legend_highlight : clicking the legend highlights one type of bar (Increase, Decrease, Total)
        and dims the others (shift+click for several; double click clears). Only with
        `show_legend`.
    corner_radius : radius in px of the four corners of each bar (they are floating bars: there is
        no end attached to 0). Vega caps it at half the width or height of the bar. 0 = square
        corners.
    category_gap : gap between bars, as a fraction of the space of each category: 0 = touching,
        0.5 = as wide as the bar; it must be less than 1. None = 0.2 (in Streamlit it looks
        like 0.3, because its theme narrows the bars; with a value, the gap is the same
        everywhere).
    orientation : "vertical" (the steps from left to right) or "horizontal" (from top to bottom;
        better with long step names or many steps).
    invert_colors : inverts the colors of the steps: "Increase" in red and "Decrease" in green. For
        metrics where going up is bad (costs, debt, emissions...). The names in the legend don't
        change; the totals stay gray. It doesn't affect custom colors (increase_color,
        decrease_color).
    increase_color : custom CSS color of the steps that go up. None = the theme's semantic one
        (green; red with invert_colors). It looks the same in light and dark modes: a mid tone works
        best.
    decrease_color : same for the steps that go down. None = red (green with invert_colors).
    total_color : same for the totals. None = the theme's gray.
    ref_lines : reference lines on the value axis (list of core.RefLine or dicts with its
        fields): a fixed value (a target, a credit limit) or a statistic ("mean", "median", "min",
        "max") of the running total after each step, not of the changes. They always go on the
        value axis (vertical in horizontal charts), whatever RefLine.axis is, over the bars and with
        their text outside the data area. RefLine.series is not available: there are no series. See
        core.RefLine.
    ref_bands : shaded ranges behind the bars (list of core.RefBand or dicts with its fields):
        of values (axis="y", the default: a target range) or of steps (axis="x", e.g. the months of
        a campaign), whatever the orientation. A band on a step that isn't in the chart isn't drawn.
        Their text goes outside the data area. See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with the
        step in `x` and the value in `y`, whatever the orientation. `y` is a height of the value
        axis, like that of the end of the bar (the running total), and not the change of the step.
        Without `position`, the text goes beyond the end of the bar it is on, above or below. A note
        on a step that isn't in the chart isn't drawn. See core.Note.
    """
    check_legend_position("waterfall_chart", legend_position)
    b.check_radius("waterfall_chart", corner_radius)
    gap, size = b.gap_and_size("waterfall_chart", category_gap, orientation)
    colors = _colors(invert_colors, increase_color, decrease_color, total_color)
    data = _prepare_steps(df, x, y, totals, total_label, date_format)
    order = data[x].tolist()
    is_total = data[_TYPE] == TOTAL
    # The totals don't compete in the ranking (they would always win) and are always labeled
    data[b.SHOW_LABEL] = is_total | top_n_mask(data[_VALUE].where(~is_total), max_labels)

    low = min(data[_START].min(), data[_END].min(), 0.0) if len(data) else 0.0
    high = max(data[_START].max(), data[_END].max(), 0.0) if len(data) else 0.0
    data[b.YMIN], data[b.YMAX] = float(low), float(high)
    # Room for the labels next to the end of each bar and for the notes, in px
    label_px, bar_labels = {}, {}
    if show_labels:
        shown = data[data[b.SHOW_LABEL]]
        label_px = {
            "high_px": b.label_px(shown.loc[shown[_LABEL_UP], _VALUE], value_format, orientation),
            "low_px": b.label_px(shown.loc[~shown[_LABEL_UP], _VALUE], value_format, orientation),
        }
        bar_labels = b.bar_labels(shown[x], shown[_LABEL_AT], shown[_VALUE], value_format,
                                  orientation)
    spans = {step: (min(ends), max(ends)) for step, *ends in zip(data[x], data[_START], data[_END])}
    bar_notes = b.bar_notes(notes, df, x, order, orientation, date_format, (low, high), bar_labels,
                            spans)
    scale = b.label_scale(orientation, **label_px, notes=bar_notes)

    def value_enc(field: str) -> alt.X | alt.Y:
        return b.value_encoding(field, y_title, axis_format, orientation, scale=scale,
                                show_axis=show_value_axis, show_grid=show_grid)

    # A total that only repeats the running total doesn't count twice in the statistics
    repeated = is_total & (data[_END] == data[_END].shift(fill_value=0.0))
    marks = b.annotations(
        "waterfall_chart", df, x, order,
        lambda field: b.category_encoding(field, order, x_title, orientation, gap, True),
        value_enc, orientation, ref_lines=ref_lines, ref_bands=ref_bands, notes=bar_notes,
        values=data.loc[~repeated, _END], value_format=value_format, date_format=date_format,
        gap=gap,
    )
    if tooltip_fields:
        data = b.merge_tooltip_fields(data, df, x, tooltip_fields, date_format)

    category = b.category_encoding(x, order, x_title, orientation, gap, marks.fix_order)
    hover = hover_selection(x, nearest=False)  # nearest doesn't apply to bars
    click = click_selection(selection_name, x)
    legend = (
        alt.selection_point(fields=[_TYPE], bind="legend")
        if legend_highlight and show_legend else None
    )
    opacity = b.bar_opacity(hover, click, legend)
    color = _color_encoding(data, show_legend, legend_position, colors,
                            marks.legend_offset(legend_position))

    layers = [*marks.bands]
    if show_connectors:
        # Connector points at the center of each band (the bar half covers them)
        at_center = category.copy()
        at_center.bandPosition = 0.5
        layers.append(
            alt.Chart(_connectors(data, x))
            .mark_line(color=theme.NEUTRAL, strokeWidth=1, opacity=0.6)
            .encode(
                detail=f"{_PAIR}:N",
                **b.bar_encoding(orientation, category=at_center, value=f"{_LEVEL}:Q"),
            )
        )

    bars = alt.Chart(data).mark_bar(cornerRadius=corner_radius, **size).encode(
        color=color,
        opacity=opacity,
        **b.bar_encoding(orientation, category=category, value=value_enc(_START),
                         value2=f"{_END}:Q"),
    )
    layers += [add_params(bars, legend), *marks.rules]

    if show_labels:
        # Same color as its bar: mid tones, readable in light and dark themes. Two layers
        # because the position (dy / dx + align) can't depend on datum.
        labels = alt.Chart(data).transform_filter(alt.datum[b.SHOW_LABEL]).encode(
            text=alt.Text(f"{_VALUE}:Q", format=value_format),
            color=color,
            opacity=opacity,
            **b.bar_encoding(orientation, category=category, value=f"{_LABEL_AT}:Q"),
        )
        layers += [
            labels.transform_filter(alt.datum[_LABEL_UP]).mark_text(
                fontSize=11, **b.end_label(orientation, positive=True),
            ),
            labels.transform_filter(~alt.datum[_LABEL_UP]).mark_text(
                fontSize=11, **b.end_label(orientation, positive=False),
            ),
        ]
    layers += marks.texts + marks.notes

    tooltip = build_tooltip([
        alt.Tooltip(f"{x}:N", title=x_title or x),
        alt.Tooltip(f"{_VALUE}:Q", title=y_title or y, format=value_format),
        alt.Tooltip(f"{_END}:Q", title="Running total", format=value_format),
    ], tooltip_fields)
    layers.append(b.hover_layer(data, category, tooltip, hover, click, orientation,
                                full_span=show_labels or bool(marks), gap=gap))

    return finalize(alt.layer(*layers), width=width, height=height, title=title)


def _prepare_steps(
    df: pd.DataFrame,
    x: str,
    y: str,
    totals: list | None,
    total_label: str | None,
    date_format: str,
) -> pd.DataFrame:
    """
    One row per bar (in order) with its start, end, type and value to show.

    Steps: they float from the previous running total. Totals: they go from 0 to their value (or to
    the running total if their value is NaN) and the running total continues from there.
    """
    totals = list(totals or [])
    data = df[[x, y]].dropna(subset=[x]).copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data[_IS_TOTAL] = data[x].isin(totals)
    data[x] = b.x_labels(data[x], date_format).astype(str)
    data[_IS_TOTAL] |= data[x].isin([str(t) for t in totals])

    # NaN in a step adds nothing; in a total it means "use the running total"
    data = data[data[y].notna() | data[_IS_TOTAL]]
    data = data.groupby(x, sort=False, as_index=False).agg(
        **{y: (y, lambda s: s.sum(min_count=1)), _IS_TOTAL: (_IS_TOTAL, "any")},
    )

    if total_label is not None:
        if (data[x] == total_label).any():
            raise ValueError(
                f"waterfall_chart: total_label={total_label!r} is already a value of "
                f"{x!r}. Pass totals=[{total_label!r}] and total_label=None instead.",
            )
        final = pd.DataFrame({x: [total_label], y: [np.nan], _IS_TOTAL: [True]})
        data = pd.concat([data, final], ignore_index=True) if len(data) else final

    starts, ends, running = [], [], 0.0
    for value, is_total in zip(data[y], data[_IS_TOTAL]):
        if is_total:
            running = running if pd.isna(value) else float(value)
            starts.append(0.0)
        else:
            starts.append(running)
            running += float(value)
        ends.append(running)

    data[_START] = np.array(starts, dtype=float)
    data[_END] = np.array(ends, dtype=float)
    data[_VALUE] = data[_END] - data[_START]
    data[_TYPE] = np.select(
        [data[_IS_TOTAL], data[_VALUE] >= 0], [TOTAL, INCREASE], default=DECREASE,
    )
    # Label at the end away from 0: above if the bar rises above 0, below if it is entirely below
    # (negative running total)
    top, bottom = data[[_START, _END]].max(axis=1), data[[_START, _END]].min(axis=1)
    data[_LABEL_UP] = (top > 0) | (bottom >= 0)
    data[_LABEL_AT] = top.where(data[_LABEL_UP], bottom)
    return data.drop(columns=[y, _IS_TOTAL])


def _connectors(data: pd.DataFrame, x: str) -> pd.DataFrame:
    """Two points per pair of consecutive bars, at the height of the end of the first one."""
    n = max(len(data) - 1, 0)
    names = data[x].to_numpy()
    return pd.DataFrame({
        x: np.concatenate([names[:n], names[1:n + 1]]),
        _LEVEL: np.tile(data[_END].to_numpy()[:n], 2),
        _PAIR: np.tile(np.arange(n), 2),
    })


def _color_encoding(data: pd.DataFrame, show_legend: bool, legend_position: LegendPosition,
                    colors: dict[str, str], legend_offset: float | None = None) -> alt.Color:
    """
    Color by type of bar (`colors`, from _colors). The legend only lists the types present (e.g.
    without "Decrease" if nothing goes down); without it if show_legend is False.

    legend_offset : see _bars.color_encoding.
    """
    offset = {} if legend_offset is None else {"offset": legend_offset}
    present = [t for t in colors if t in set(data[_TYPE])] or list(colors)
    return alt.Color(
        f"{_TYPE}:N", title=None,
        scale=alt.Scale(domain=present, range=[colors[t] for t in present]),
        legend=(alt.Legend(orient=legend_position, symbolType="circle", **offset)
                if show_legend else None),
    )
