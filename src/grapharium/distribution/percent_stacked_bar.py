"""100% stacked bars: each bar shows how its total is split among the series."""

import warnings
from collections.abc import Sequence
from numbers import Real

import altair as alt
import pandas as pd

from grapharium.core import (
    ChartWidth,
    Orientation,
    Palette,
    RefLine,
    ValueFormat,
    finalize,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.core.theme import palette_scale
from grapharium.distribution import _bars as b

_SHARE = "_gph_share"  # share of the series in the total of its x (0-1)
_MID = "_gph_mid"  # center of the segment on the value axis (label position)
_ABS_TOTAL = "_gph_abs_total"  # absolute total of each x (for the tooltip)


def percent_stacked_bar_chart(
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
    percent_format: ValueFormat | str = ".1%",
    axis_format: ValueFormat | str = ".0%",
    show_value_axis: bool = True,
    show_grid: bool = True,
    date_format: str = "%b %Y",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    show_total: bool = True,
    show_labels: bool = False,
    min_label_share: float = 0.05,
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    legend_highlight: bool = True,
    corner_radius: float = 4,
    category_gap: float | None = None,
    orientation: Orientation = "vertical",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    ref_lines: Sequence[RefLine | dict] | None = None,
) -> alt.LayerChart:
    """
    100% stacked bars: they all have the same length and each segment is the share of its
    series in the total of that x.

    Variant of stacked_bar_chart to compare the composition across categories when the
    totals are very different (the normal stacked one is better for comparing the total).
    Hovering over a bar highlights it and the tooltip shows the value of `x`, the
    percentage of each series and the absolute total. No zoom/pan: the category axis is
    discrete.

    Parameters
    ----------
    df : DataFrame in long format (one row per x and series). It is not modified.
    x : column with the categories (horizontal axis in vertical charts; vertical axis in
        horizontal ones). The order of the bars is the order of appearance in `df` (left to
        right, or top to bottom). If it holds dates, it is converted to text with
        `date_format`.
    y : numeric column with the value of each segment; the percentage is computed over the
        sum of each x. Repeated rows (same x and series) are added up. Negatives make no
        sense in a split: they count as 0 and a warning is issued. An x whose total is 0
        gets no bar.
    series : column that splits each bar into segments (one color per value). The stacking
        order (from 0 outwards) and the legend order are the order of appearance in `df`.
        None = a single series (all the bars at 100%; not very useful, but it doesn't
        fail).
    width : "container" fits the container; an int sets the width in px.
    height : height in px. In horizontal charts with many categories, increase it.
    title : chart title (None = no title).
    x_title : title of the category axis (column `x`), wherever the orientation places it.
        None = no title.
    y_title : title of the percentage axis. None = no title.
    value_format : d3 format of the absolute total in the tooltip.
    percent_format : d3 format of the percentages in the tooltip and the labels.
    axis_format : d3 format of the percentage axis tick labels (it goes from 0 to 1).
    show_value_axis : shows the tick labels (numbers) of the percentage axis: the y axis in
        vertical charts, the x axis in horizontal ones. False hides them along with the axis
        title; useful with show_labels, which already give each value.
    show_grid : shows the grid lines of the percentage axis.
    date_format : strftime format used to show `x` when it holds dates. The selection event
        returns that text (e.g. "Oct 2026").
    tooltip_fields : extra columns in the tooltip. As the tooltip is per column, the first
        value of each x is taken.
    selection_name : name of the click selection (per column, field `x`). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. None = no selection.
    show_total : adds to the tooltip the "Total" row with the absolute sum of the x.
    show_labels : writes the percentage inside each segment, in light or dark text according
        to the real color of the segment, which Vega reads from the scale (in Streamlit, the
        palette in config.toml): luminance() against core.theme.DARK_TEXT_LUMINANCE.
    min_label_share : with show_labels, only the segments of at least this share are labeled
        (0.05 = 5%); the text doesn't fit in thinner ones. In horizontal charts the text
        takes its width within the segment: you may want to increase it (e.g. 0.08).
    show_legend : shows the legend of the series. Only with `series`.
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right". With many series use a side: at the top and bottom the legend
        doesn't wrap.
    legend_highlight : clicking the legend highlights that series and dims the others
        (shift+click for several; double click clears). Only with `series` and
        `show_legend`.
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
    ref_lines : reference lines on the percentage axis (list of core.RefLine or dicts with
        its fields), at a fixed value from 0 to 1 (0.5 = 50%). They always go on the percentage
        axis (vertical in horizontal charts), whatever RefLine.axis is, over the bars and with
        their text outside the data area. Statistics and RefLine.series are not available: all
        the bars measure 100% and the segments don't start at 0. See core.RefLine.
    """
    check_legend_position("percent_stacked_bar_chart", legend_position)
    b.check_radius("percent_stacked_bar_chart", corner_radius)
    gap, size = b.gap_and_size("percent_stacked_bar_chart", category_gap, orientation)
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    data, order, series_order = b.prepare_long(df, x, y, series, date_format)
    palette_kwargs = palette_scale(palette, diverging=False, reverse=reverse_palette,
                                   domain=series_order)
    data = _add_shares(data, x, y)
    data = b.stack_segments(data, x, _SHARE)
    data[_MID] = (data[b.Y0] + data[b.Y1]) / 2
    data[b.SHOW_LABEL] = data[_SHARE] >= min_label_share

    columns, _ = b.prepare_columns(
        data, df, x, _SHARE, order, series_order, date_format, tooltip_fields,
        extent=(0.0, 1.0),
    )
    columns[_ABS_TOTAL] = data.groupby(x)[y].sum().reindex(order).to_numpy()

    category = b.category_encoding(x, order, x_title, orientation, gap)
    hover, click, legend = b.selections(x, series, selection_name,
                                        legend_highlight and show_legend)

    def value_enc(field: str) -> alt.X | alt.Y:
        return b.value_encoding(field, y_title, axis_format, orientation,
                                scale=alt.Scale(domain=[0, 1]),
                                show_axis=show_value_axis, show_grid=show_grid)

    _check_ref_lines(ref_lines)
    ref_rules, ref_texts = b.ref_layers("percent_stacked_bar_chart", ref_lines, value_enc,
                                        orientation, data[_SHARE], percent_format)
    encoding = b.bar_encoding(orientation, category=category, value=value_enc(b.Y0),
                              value2=f"{b.Y1}:Q")
    encoding["opacity"] = b.bar_opacity(hover, click, legend)
    # Always with a palette color (also with a single series, without a legend) to know which
    # color each label sits on
    encoding["color"] = b.color_encoding(series_order, legend=bool(series) and show_legend,
                                         palette=palette_kwargs,
                                         legend_position=legend_position,
                                         legend_offset=b.ref_legend_offset(
                                             ref_texts, orientation, legend_position))
    layers = b.segment_layers(data, encoding, legend, orientation, corner_radius, size)
    layers += ref_rules  # over the bars (which would cover them) and below the labels

    if show_labels:
        # Light or dark text according to the color of its segment, read from the scale
        on_light = (
            f"luminance(scale('color', datum['{b.SERIES}'])) > {theme.DARK_TEXT_LUMINANCE}"
        )
        text_color = (
            alt.when(on_light).then(alt.value(theme.TEXT_ON_LIGHT_FILL))
            .otherwise(alt.value(theme.TEXT_ON_DARK_FILL))
        )
        at_mid = b.bar_encoding(orientation, category=category, value=f"{_MID}:Q")
        layers.append(
            alt.Chart(data).transform_filter(alt.datum[b.SHOW_LABEL])
            .mark_text(fontSize=11)
            .encode(
                text=alt.Text(f"{_SHARE}:Q", format=percent_format),
                color=text_color,
                **at_mid,
            )
        )

    layers += ref_texts

    # Tooltip: percentage of each series and, separately, the absolute total
    tooltip = b.column_tooltip(x, x_title, series, series_order, "Share",
                               percent_format, False, tooltip_fields)
    if show_total:
        total = alt.Tooltip(f"{_ABS_TOTAL}:Q", title="Total", format=value_format)
        tooltip.insert(1 + (len(series_order) if series else 1), total)
    layers.append(b.hover_layer(columns, category, tooltip, hover, click, orientation,
                                gap=gap))

    return finalize(alt.layer(*layers), width=width, height=height, title=title)


def _check_ref_lines(ref_lines: Sequence[RefLine | dict] | None) -> None:
    """ValueError if a line isn't a share: the axis is fixed, so it would fall outside."""
    for line in ref_lines or []:
        value = line.get("value") if isinstance(line, dict) else line.value
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
            raise ValueError("percent_stacked_bar_chart: the value of a RefLine must be a "
                             f"number from 0 to 1 (0.5 = 50%); got {value!r}.")


def _add_shares(data: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    """Negatives -> 0 (with a warning) and share of each row in the total of its x."""
    if (data[y] < 0).any():
        warnings.warn(
            "percent_stacked_bar_chart: negative values are counted as 0.", stacklevel=3,
        )
        data[y] = data[y].clip(lower=0)
    total = data.groupby(x)[y].transform("sum")
    data[_SHARE] = (data[y] / total.where(total != 0)).fillna(0.0)
    return data
