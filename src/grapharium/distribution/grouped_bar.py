"""Grouped bars: one group per category, with one bar per series side by side."""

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

_POSITIVE = "_gph_positive"  # True if the bar goes from 0 towards + (rounding and label)
_BAR_GAP = 0.2  # gap between the bars of the same group
# Fixed name of the legend selection with legend_zoom (see core.legend_selection)
_LEGEND_PARAM = "gph_grouped_bar_legend"


def grouped_bar_chart(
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
    show_total: bool = False,
    show_labels: bool = False,
    max_labels: int | None = None,
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    legend_highlight: bool = True,
    legend_zoom: bool = False,
    corner_radius: float = 4,
    category_gap: float = b.PADDING,
    bar_gap: float = _BAR_GAP,
    orientation: Orientation = "vertical",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Grouped bars: one group per value of `x`, with one bar per series.

    Variant of stacked_bar_chart to compare the series with each other within each
    category (the stacked one is better for comparing the total). Hovering over a group
    highlights it and the tooltip shows the value of `x` and of each series. No zoom/pan:
    the category axis is discrete.

    Parameters
    ----------
    df : DataFrame in long format (one row per x and series). It is not modified.
    x : column with the categories (one group per value; horizontal axis in vertical
        charts, vertical axis in horizontal ones). The order of the groups is the order of
        appearance in `df` (left to right, or top to bottom). If it holds dates, it is
        converted to text with `date_format`.
    y : numeric column with the value of each bar. Negatives go to the opposite side of 0.
        Repeated rows (same x and series) are added up.
    series : column that defines the bars of each group (one color per value). The order
        within the group (left to right, or top to bottom) and in the legend is the order
        of appearance in `df`. If an x lacks a series, its place is left empty. None = a
        single series (simple bars, no legend).
    width : "container" fits the container; an int sets the width in px. With many
        categories and series the bars become thin: limit the series or widen the chart.
    height : height in px. In horizontal charts with many categories and series, increase
        it.
    title : chart title (None = no title).
    x_title : title of the category axis (column `x`), wherever the orientation places
        it. None = no title.
    y_title : title of the value axis (column `y`). None = no title. Also used as the name
        of the value in the tooltip when there is no `series`.
    value_format : d3 format of the values in the tooltip and the labels.
    axis_format : d3 format of the value axis tick labels (e.g. "$.2s" -> $1.5k).
        None = Vega's automatic format.
    show_value_axis : shows the tick labels (numbers) of the value axis: the y axis in
        vertical charts, the x axis in horizontal ones. False hides them along with the
        axis title; useful with show_labels, which already give each value.
    show_grid : shows the grid lines of the value axis.
    date_format : strftime format used to show `x` when it holds dates. The selection
        event returns that text (e.g. "Oct 2026").
    tooltip_fields : extra columns in the tooltip. As the tooltip is per group, the first
        value of each x is taken.
    selection_name : name of the click selection (per group, field `x`). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. None = no selection.
    show_total : adds the "Total" row to the tooltip (only if there is more than one
        series). False by default: in grouped bars the total is not usually what matters.
    show_labels : writes the value at the end of each bar, on the outside (above or to the
        right; on the other side if it is negative).
    max_labels : with show_labels, labels only the n bars with the highest |value|.
        None = all of them.
    show_legend : shows the legend of the series. Only with `series`.
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right". With many series use a side: at the top and bottom the legend
        doesn't wrap.
    legend_highlight : clicking the legend highlights that series and dims the others
        (shift+click for several; double click clears). Only with `series` and
        `show_legend`.
    legend_zoom : clicking the legend leaves only that series (the others are hidden, not
        dimmed) and the value axis adjusts to its bars, like a zoom: useful when one series
        is much smaller than the others. The remaining bars take the full width of their
        group. A second click on the same series, a click on an empty space or a double
        click show them all again; shift+click adds several. The legend and the tooltip
        keep all the series. Only with `series` and `show_legend`; it replaces
        legend_highlight.
    corner_radius : radius in px of the corners at the end of each bar away from 0 (Vega
        caps it at half the thickness of the bar). 0 = square corners.
    category_gap : gap between groups, as a fraction of the space of each category: 0 =
        touching, 0.5 = as wide as the group; it must be less than 1.
    bar_gap : gap between the bars of a group, as a fraction of the space of each bar: 0 =
        touching; it must be less than 1. Only with `series`. Keep it smaller than
        category_gap, or the groups are hard to tell apart.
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
        all the bars or of one series (RefLine.series, which takes its color). They always go
        on the value axis (vertical in horizontal charts), whatever RefLine.axis is, over the
        bars and with their text outside the data area. legend_zoom doesn't filter them (they
        keep their value within the axis). See core.RefLine.
    ref_bands : shaded ranges behind the bars (list of core.RefBand or dicts with its fields):
        of values (axis="y", the default: a target range) or of categories (axis="x"), whatever the
        orientation. A band on a category that isn't in the chart isn't drawn.
        Their text goes outside the data area. See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with the
        category in `x` and the value in `y`, whatever the orientation. With Note.series, on the
        bar of that series and in its color; otherwise, at the center of the group. A note on a
        category that isn't in the chart isn't drawn. With legend_zoom, the notes of a hidden
        series are hidden too. See core.Note.
    """
    check_legend_position("grouped_bar_chart", legend_position)
    b.check_radius("grouped_bar_chart", corner_radius)
    b.check_gap("grouped_bar_chart", "category_gap", category_gap)
    b.check_gap("grouped_bar_chart", "bar_gap", bar_gap)
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    data, order, series_order = b.prepare_long(df, x, y, series, date_format)
    palette_kwargs = palette_scale(palette, diverging=False, reverse=reverse_palette,
                                   domain=series_order)
    data[_POSITIVE] = data[y] >= 0
    data[b.SHOW_LABEL] = top_n_mask(data[y], max_labels)

    low, high = (data[y].min(), data[y].max()) if len(data) else (0.0, 0.0)
    columns, _ = b.prepare_columns(
        data, df, x, y, order, series_order, date_format, tooltip_fields,
        extent=(float(low), float(high)),
    )
    # Room for the labels at the end of the bars, in px (also with legend_zoom: the domain
    # follows the visible series and the gap doesn't change)
    label_px, bar_labels = {}, {}
    if show_labels:
        shown = data[data[b.SHOW_LABEL]]
        label_px = {
            "high_px": b.label_px(shown.loc[shown[_POSITIVE], y], value_format, orientation),
            "low_px": b.label_px(shown.loc[~shown[_POSITIVE], y], value_format, orientation),
        }
        keys = zip(shown[x], shown[b.SERIES]) if series else shown[x]
        bar_labels = b.bar_labels(keys, shown[y], shown[y], value_format, orientation)
    bar_notes = b.bar_notes(notes, df, x, order, orientation, date_format,
                            (float(low), float(high)), bar_labels)
    scale = b.label_scale(orientation, **label_px, notes=bar_notes)

    legend_zoom = bool(legend_zoom and series and show_legend)
    hover, click, legend = b.selections(x, series, selection_name,
                                        legend_highlight and show_legend and not legend_zoom)
    if legend_zoom:
        # Fixed name: a click on the same series releases it and one on an empty space clears
        # (otherwise there would be no way to see the others again)
        legend = legend_selection(b.SERIES, _LEGEND_PARAM)

    def by_legend(chart: alt.Chart) -> alt.Chart:
        """
        With legend_zoom, keeps in the layer only the series chosen in the legend (all of
        them if there is none): Vega-Lite computes the axis domain with what is left.
        """
        return chart.transform_filter(legend) if legend_zoom else chart

    # The offset (xOffset / yOffset) spreads the bars of each group within its band
    offset = dict(offset=b.SERIES, offset_order=series_order,
                  offset_padding=bar_gap) if series else {}

    def value_enc(field: str) -> alt.X | alt.Y:
        return b.value_encoding(field, y_title, axis_format, orientation, scale=scale,
                                show_axis=show_value_axis, show_grid=show_grid)

    marks = b.annotations(
        "grouped_bar_chart", df, x, order,
        lambda field: b.category_encoding(field, order, x_title, orientation, category_gap, True),
        value_enc, orientation, ref_lines=ref_lines, ref_bands=ref_bands, notes=bar_notes,
        values=data[y], value_format=value_format, extent=(float(low), float(high)),
        date_format=date_format,
        gap=category_gap,
        groups=data[b.SERIES] if series else None,
        colors=b.series_colors(series_order) if series else None,
        series_shift=lambda s: b.offset_center(s, orientation),
    )
    category = b.category_encoding(x, order, x_title, orientation, category_gap, marks.fix_order)
    encoding = b.bar_encoding(orientation, category=category, value=value_enc(y), **offset)
    # With legend_zoom the legend doesn't dim: it hides
    encoding["opacity"] = b.bar_opacity(hover, click, None if legend_zoom else legend)
    if series or palette is not None:
        # Without series, a custom palette gives the color of all the bars (the first one)
        encoding["color"] = b.color_encoding(series_order, legend=bool(series) and show_legend,
                                             fixed_domain=legend_zoom,
                                             palette=palette_kwargs,
                                             legend_position=legend_position,
                                             legend_offset=marks.legend_offset(
                                                 legend_position))

    # Positive and negative bars in separate layers to round the end away from 0
    # (cornerRadiusEnd always rounds the same side, also in the negative ones).
    # Each bar fills its whole sub-band (the gap is only bar_gap). Otherwise the
    # Streamlit theme (bar.discreteBandSize = 0.85) narrows it and Vega-Lite centers it with
    # the width of the group's band instead of the sub-band's: it ends up shifted down/right
    # from its label and from the center of the group.
    size = b.full_band(orientation)
    base = by_legend(alt.Chart(data)).encode(**encoding)
    positive = base.transform_filter(alt.datum[_POSITIVE]).mark_bar(
        **b.end_corners(orientation, positive=True, radius=corner_radius), **size,
    )
    negative = base.transform_filter(~alt.datum[_POSITIVE]).mark_bar(
        **b.end_corners(orientation, positive=False, radius=corner_radius), **size,
    )
    # The bands, behind the bars; the reference lines, over them (they would be covered) and below
    # the labels
    layers = [*marks.bands, add_params(positive, legend), negative, *marks.rules]

    if show_labels:
        text = b.bar_encoding(orientation, category=category, value=f"{y}:Q", **offset)
        labels = by_legend(alt.Chart(data)).transform_filter(alt.datum[b.SHOW_LABEL]).encode(
            text=alt.Text(f"{y}:Q", format=value_format), **text,
        )
        layers += [
            labels.transform_filter(alt.datum[_POSITIVE]).mark_text(
                fontSize=11, color=theme.NEUTRAL, **b.end_label(orientation, True),
            ),
            labels.transform_filter(~alt.datum[_POSITIVE]).mark_text(
                fontSize=11, color=theme.NEUTRAL, **b.end_label(orientation, False),
            ),
        ]

    layers += marks.texts + marks.notes + [by_legend(note) for note in marks.series_notes]

    tooltip = b.column_tooltip(x, x_title, series, series_order, y_title or y,
                               value_format, show_total, tooltip_fields)
    # With annotations the strip takes the full height in px: they can be beyond the bars
    layers.append(b.hover_layer(columns, category, tooltip, hover, click, orientation,
                                full_span=legend_zoom or show_labels or bool(marks),
                                gap=category_gap))

    return finalize(alt.layer(*layers), width=width, height=height, title=title)

