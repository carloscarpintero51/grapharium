"""Stacked bars: one bar per category, split into segments by series."""

from collections.abc import Sequence

import altair as alt
import pandas as pd

from grapharium.core import (
    ChartWidth,
    Note,
    Orientation,
    Palette,
    RefBand,
    RefLine,
    ValueFormat,
    add_params,
    finalize,
    legend_selection,
    top_n_mask,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.core.theme import palette_scale
from grapharium.distribution import _bars as b

_TOP = "_gph_top"  # height of the positive stack of each x (labels and crosshair)
_MID = "_gph_mid"  # center of each segment (segment labels)
_SEGMENT_LABEL = "_gph_segment_label"  # True if the segment has a label
# With legend_zoom: True if the segment has a label with its series alone on the axis
_ZOOM_LABEL = "_gph_zoom_label"
# Fixed name of the legend selection with legend_zoom (see core.legend_selection)
_LEGEND_PARAM = "gph_stacked_bar_legend"
# No series chosen in the legend (all visible)
_NO_LEGEND = f"length(data('{_LEGEND_PARAM}_store')) == 0"


def stacked_bar_chart(
    df: pd.DataFrame,
    x: str = "category",
    y: str = "value",
    *,
    series: str | None = None,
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
    show_total: bool = True,
    show_labels: bool = False,
    max_labels: int | None = None,
    show_segment_labels: bool = False,
    min_label_share: float = 0.05,
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    legend_highlight: bool = True,
    legend_zoom: bool = False,
    crosshair: bool = False,
    corner_radius: float = 4,
    category_gap: float | None = None,
    orientation: Orientation = "vertical",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Stacked bars: one bar per value of `x`, with one segment per series.

    Hovering over a bar highlights it and the tooltip shows the value of `x` and of each
    series (plus the total). No zoom/pan: the category axis is discrete.

    Parameters
    ----------
    df : DataFrame in long format (one row per x and series). It is not modified.
    x : column with the categories (horizontal axis in vertical charts; vertical axis in
        horizontal ones). The order of the bars is the order of appearance in `df` (left to
        right, or top to bottom). If it holds dates, it is converted to text with
        `date_format`.
    y : numeric column with the value of each segment. Negatives are stacked towards the
        opposite side of 0. Repeated rows (same x and series) are added up.
    series : column that splits each bar into segments (one color per value). The stacking
        order (from 0 outwards) and the legend order are the order of appearance in `df`.
        None = a single series (simple bars, no legend).
    width : "container" fits the container; an int sets the width in px.
    height : height in px. In horizontal charts with many categories, increase it.
    title : chart title (None = no title).
    x_title : title of the category axis (column `x`), wherever the orientation places it.
        None = no title.
    y_title : title of the value axis (column `y`). None = no title. Also used as the name
        of the value in the tooltip when there is no `series`.
    value_format : d3 format of the values in the tooltip and the labels.
    axis_format : d3 format of the value axis tick labels (e.g. "$.2s" -> $1.5k).
        None = Vega's automatic format.
    show_value_axis : shows the tick labels (numbers) of the value axis: the y axis in
        vertical charts, the x axis in horizontal ones. False hides them along with the axis
        title; useful with show_labels, which already give each value.
    show_grid : shows the grid lines of the value axis.
    date_format : strftime format used to show `x` when it holds dates. The selection event
        returns that text (e.g. "Oct 2026").
    tooltip_fields : extra columns in the tooltip. As the tooltip is per column, the first
        value of each x is taken.
    selection_name : name of the click selection (per column, field `x`). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. None = no selection.
    show_total : adds the "Total" row to the tooltip (only if there is more than one
        series).
    show_labels : writes the total at the end of each bar (above, or to the right).
    max_labels : with show_labels, labels only the n bars with the highest |total|.
        None = all of them.
    show_segment_labels : writes the value of each segment at its center, in light or dark
        text according to the real color of the segment, which Vega reads from the scale (in
        Streamlit, the palette in config.toml). Only with `series`; it can be combined with
        show_labels (total above the bar).
    min_label_share : with show_segment_labels, only the segments whose size is at least
        this fraction of the axis range are labeled (0.05 = 5% of the tallest stack); the
        text doesn't fit in thinner ones. In horizontal charts the text takes its width: you
        may want to increase it (e.g. 0.08).
    show_legend : shows the legend of the series. Only with `series`.
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right". With many series use a side: at the top and bottom the legend
        doesn't wrap.
    legend_highlight : clicking the legend highlights that series and dims the others
        (shift+click for several; double click clears). Only with `series` and
        `show_legend`.
    legend_zoom : clicking the legend leaves only that series (the others are hidden, not
        dimmed): its segments are stacked again from 0 and the value axis adjusts to them,
        like a zoom. Useful when one series is much smaller than the others. A second click
        on the same series, a click on an empty space or a double click show them all again;
        shift+click adds several. The legend and the tooltip keep all the series. While
        there are chosen series, the totals (show_labels) and the crosshair are hidden (they
        belong to the full stack) and, with show_labels or show_segment_labels, each visible
        segment shows its value (with the min_label_share threshold computed over its
        series). Only with `series` and `show_legend`; it replaces legend_highlight.
    crosshair : dotted line at the height of the total of the bar under the cursor
        (horizontal in vertical charts, vertical in horizontal ones), to compare it with the
        others.
    corner_radius : radius in px of the corners at the end of each stack away from 0 (only
        the segment at the end is rounded; Vega caps it at half the thickness of the bar).
        0 = square corners.
    category_gap : gap between bars, as a fraction of the space of each category: 0 = touching,
        0.5 = as wide as the bar; it must be less than 1. None = 0.2 (in Streamlit it looks
        like 0.3, because its theme narrows the bars; with a value, the gap is the same
        everywhere).
    orientation : "vertical" (bars going up) or "horizontal" (bars going right; better with
        long category labels or many categories).
    palette : custom colors for the series instead of the theme's categorical palette: a
        Vega scheme by name ("tableau10", "set2", "dark2"...) or a list of CSS colors, one
        per series in the order of `series` (cycling if there are more). Without `series`,
        all the bars get the first color. A custom palette looks the same in Streamlit's
        light and dark modes. None = the theme's (in Streamlit, the one in config.toml).
        A dict {series: color} sets the color of each series, whatever their order (the
        missing ones, in gray).
    reverse_palette : reverses the order of the colors (of the custom palette or the
        theme's).
    ref_lines : reference lines on the value axis (list of core.RefLine or dicts with its
        fields): a fixed value (a target) or a statistic ("mean", "median", "min", "max") of
        the totals of the bars. They always go on the value axis (vertical in horizontal
        charts), whatever RefLine.axis is, over the bars and with their text outside the data
        area. RefLine.series is not available: the segments of a series don't start at 0, so
        they can't be compared with a line. With legend_zoom, they are only visible when no
        series is chosen. See core.RefLine.
    ref_bands : shaded ranges behind the bars (list of core.RefBand or dicts with its fields):
        of values (axis="y", the default: a target range) or of categories (axis="x"), whatever the
        orientation. A band on a category that isn't in the chart isn't drawn. Their text goes
        outside the data area. With legend_zoom, they are only visible when no series is chosen.
        See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with the
        category in `x` and the value in `y`, whatever the orientation. A note on a category that
        isn't in the chart isn't drawn. With legend_zoom, they are only visible when no series is
        chosen. See core.Note.
    """
    check_legend_position("stacked_bar_chart", legend_position)
    b.check_radius("stacked_bar_chart", corner_radius)
    gap, size = b.gap_and_size("stacked_bar_chart", category_gap, orientation)
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    data, order, series_order = _prepare_segments(df, x, y, series, date_format)
    palette_kwargs = palette_scale(palette, diverging=False, reverse=reverse_palette,
                                   domain=series_order)
    segment_labels = show_segment_labels and series is not None
    if segment_labels:
        low, high = _stack_extent(data, x, y)
        data[_MID] = (data[b.Y0] + data[b.Y1]) / 2
        data[_SEGMENT_LABEL] = (data[y].abs() >= min_label_share * (high - low)) & (data[y] != 0)
    columns, wide = b.prepare_columns(
        data, df, x, y, order, series_order, date_format, tooltip_fields,
        extent=_stack_extent(data, x, y),
    )
    columns[_TOP] = wide.clip(lower=0).sum(axis=1).to_numpy()  # height of the positive stack
    label_px, bar_labels = 0, {}
    if show_labels:
        columns[b.SHOW_LABEL] = top_n_mask(columns[b.TOTAL], max_labels)
        # Room for the totals (always at the end of the positive stack), in px
        shown = columns[columns[b.SHOW_LABEL]]
        label_px = b.label_px(shown[b.TOTAL], value_format, orientation)
        bar_labels = b.bar_labels(shown[x], shown[_TOP], shown[b.TOTAL], value_format, orientation)
    bar_notes = b.bar_notes(notes, df, x, order, orientation, date_format,
                            _stack_extent(data, x, y), bar_labels)
    scale = b.label_scale(orientation, high_px=label_px, notes=bar_notes)

    legend_zoom = bool(legend_zoom and series and show_legend)
    hover, click, legend = b.selections(x, series, selection_name,
                                        legend_highlight and show_legend and not legend_zoom)
    if legend_zoom:
        # Fixed name: a click on the same series releases it and one on an empty space clears
        # (otherwise there would be no way to see the others again)
        legend = legend_selection(b.SERIES, _LEGEND_PARAM)

    def value_enc(field: str) -> alt.X | alt.Y:
        return b.value_encoding(field, y_title, axis_format, orientation, scale=scale,
                                show_axis=show_value_axis, show_grid=show_grid)

    marks = b.annotations(
        "stacked_bar_chart", df, x, order,
        lambda field: b.category_encoding(field, order, x_title, orientation, gap, True),
        value_enc, orientation, ref_lines=ref_lines, ref_bands=ref_bands, notes=bar_notes,
        values=columns[b.TOTAL], value_format=value_format, extent=_stack_extent(data, x, y),
        date_format=date_format,
        gap=gap,
        colors=b.series_colors(series_order) if series else None,
    )
    category = b.category_encoding(x, order, x_title, orientation, gap, marks.fix_order)
    value = value_enc(y if legend_zoom else b.Y0)
    # With legend_zoom the legend doesn't dim: it hides
    opacity = b.bar_opacity(hover, click, None if legend_zoom else legend)
    # Without series, a custom palette gives the color of all the bars (the first one)
    color = (b.color_encoding(series_order, legend=bool(series) and show_legend,
                              fixed_domain=legend_zoom, palette=palette_kwargs,
                              legend_position=legend_position,
                              legend_offset=marks.legend_offset(legend_position))
             if series or palette is not None else None)

    tooltip = b.column_tooltip(x, x_title, series, series_order, y_title or y,
                               value_format, show_total, tooltip_fields)

    if legend_zoom:
        layers = _zoom_layers(data, x, y, category, value, opacity, color, legend,
                              orientation, value_format,
                              show_segment_labels, show_labels, min_label_share,
                              corner_radius, size)
    else:
        encoding = b.bar_encoding(orientation, category=category, value=value,
                                  value2=f"{b.Y1}:Q")
        encoding["opacity"] = opacity
        if color is not None:
            encoding["color"] = color
        layers = b.segment_layers(data, encoding, legend, orientation, corner_radius, size)
        if segment_labels:
            at_mid = b.bar_encoding(orientation, category=category, value=f"{_MID}:Q")
            layers.append(
                alt.Chart(data).transform_filter(alt.datum[_SEGMENT_LABEL])
                .mark_text(fontSize=11)
                .encode(text=alt.Text(f"{y}:Q", format=value_format),
                        color=_segment_text_color(), **at_mid)
            )

    def full_stack(chart: alt.Chart) -> alt.Chart:
        """
        With legend_zoom, the layer (computed with the full stack) is only visible when no
        series is chosen in the legend.
        """
        return chart.transform_filter(_NO_LEGEND) if legend_zoom else chart

    # The bands, behind the bars; the reference lines, over them (they would be covered) and below
    # the labels
    layers = [*map(full_stack, marks.bands), *layers, *map(full_stack, marks.rules)]
    at_top = b.bar_encoding(orientation, category=category, value=f"{_TOP}:Q")
    if crosshair:
        # Only the value channel: without a category, the rule crosses the whole chart
        value_channel = {"y" if orientation == "vertical" else "x": f"{_TOP}:Q"}
        layers.append(
            full_stack(alt.Chart(columns))
            .mark_rule(color=theme.NEUTRAL, strokeDash=[4, 4], strokeWidth=1)
            .encode(
                opacity=alt.when(hover).then(alt.value(1.0)).otherwise(alt.value(0.0)),
                **value_channel,
            )
        )
    if show_labels:
        layers.append(
            full_stack(alt.Chart(columns)).transform_filter(alt.datum[b.SHOW_LABEL])
            .mark_text(fontSize=11, color=theme.NEUTRAL, **b.end_label(orientation, True))
            .encode(text=alt.Text(f"{b.TOTAL}:Q", format=value_format), **at_top)
        )
    layers += map(full_stack, marks.texts + marks.notes + marks.series_notes)
    # With annotations the strip takes the full height in px: they can be beyond the bars
    layers.append(b.hover_layer(columns, category, tooltip, hover, click, orientation,
                                full_span=legend_zoom or show_labels or bool(marks),
                                gap=gap))

    return finalize(alt.layer(*layers), width=width, height=height, title=title)


def _segment_text_color():
    """Light or dark text according to the color of its segment, read from the scale."""
    on_light = (
        f"luminance(scale('color', datum['{b.SERIES}'])) > {theme.DARK_TEXT_LUMINANCE}"
    )
    return (
        alt.when(on_light).then(alt.value(theme.TEXT_ON_LIGHT_FILL))
        .otherwise(alt.value(theme.TEXT_ON_DARK_FILL))
    )


def _zoom_layers(
    data: pd.DataFrame,
    x: str,
    y: str,
    category: alt.X | alt.Y,
    value: alt.X | alt.Y,
    opacity,
    color: alt.Color,
    legend: alt.Parameter,
    orientation: Orientation,
    value_format: str,
    show_segment_labels: bool,
    show_labels: bool,
    min_label_share: float,
    corner_radius: float,
    size: dict,
) -> list[alt.Chart]:
    """
    Layers of the segments with legend_zoom: each layer keeps the series chosen in the
    legend and Vega-Lite stacks them (stack in the encoding, sorted by series).

    Exception to "the data is prepared in pandas": the positions of the stack depend on
    which series stay visible, something only known in the browser. With stack, Vega-Lite
    rounds the end of the whole stack (not that of each segment): one layer for the
    positives and another for the negatives is enough.
    """
    stacked = value.copy()
    stacked.stack = "zero"
    order = alt.Order(f"{b.ORDER}:Q")
    encoding = b.bar_encoding(orientation, category=category, value=stacked)
    base = alt.Chart(data).transform_filter(legend).encode(
        opacity=opacity, color=color, order=order, **encoding,
    )
    positive = base.transform_filter(alt.datum[y] >= 0).mark_bar(
        **b.end_corners(orientation, positive=True, radius=corner_radius), **size,
    )
    negative = base.transform_filter(alt.datum[y] < 0).mark_bar(
        **b.end_corners(orientation, positive=False, radius=corner_radius), **size,
    )
    layers = [add_params(positive, legend), negative]

    if show_segment_labels or show_labels:
        # With no series chosen, the labels of show_segment_labels (threshold over the full
        # stack); with chosen series, those of each series alone (threshold over its range)
        data = data.copy()
        data[_ZOOM_LABEL] = _zoom_label_mask(data, x, y, min_label_share)
        visible = f"!({_NO_LEGEND}) && datum['{_ZOOM_LABEL}']"
        if show_segment_labels:
            visible = f"({_NO_LEGEND} && datum['{_SEGMENT_LABEL}']) || ({visible})"
        # All the visible rows are stacked (those without a label, transparent): filtering them
        # would move the others. bandPosition=0.5 = center of the segment
        mid = value.copy()
        mid.stack = "zero"
        mid.bandPosition = 0.5
        mid.axis = alt.Undefined
        mid.title = alt.Undefined
        text = b.bar_encoding(orientation, category=category, value=mid)
        layers.append(
            alt.Chart(data).transform_filter(legend).mark_text(fontSize=11).encode(
                text=alt.Text(f"{y}:Q", format=value_format),
                color=_segment_text_color(),
                opacity=alt.when(visible).then(alt.value(1)).otherwise(alt.value(0)),
                detail=f"{b.SERIES}:N", order=order, **text,
            )
        )
    return layers


def _zoom_label_mask(
    data: pd.DataFrame, x: str, y: str, min_label_share: float,
) -> pd.Series:
    """
    True in the segments that have a label when their series is seen alone: size of at
    least min_label_share of the range of that series (from 0) and other than 0.
    """
    by_series = data[y].groupby(data[b.SERIES])
    high = by_series.transform(lambda v: v.clip(lower=0).max())
    low = by_series.transform(lambda v: v.clip(upper=0).min())
    return (data[y].abs() >= min_label_share * (high - low)) & (data[y] != 0)


def _stack_extent(data: pd.DataFrame, x: str, y: str) -> tuple[float, float]:
    """Lowest (sum of negatives) and highest (sum of positives) stack among all the x."""
    if data.empty:
        return 0.0, 0.0
    low = data[y].clip(upper=0).groupby(data[x]).sum().min()
    high = data[y].clip(lower=0).groupby(data[x]).sum().max()
    return float(low), float(high)


def _prepare_segments(
    df: pd.DataFrame, x: str, y: str, series: str | None, date_format: str,
) -> tuple[pd.DataFrame, list, list]:
    """One row per (x, series) with the start and end of its segment in the stack."""
    data, order, series_order = b.prepare_long(df, x, y, series, date_format)
    return b.stack_segments(data, x, y), order, series_order
