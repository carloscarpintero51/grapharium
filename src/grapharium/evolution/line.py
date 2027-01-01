"""
Lines: the evolution of one or several numeric variables along an ordered axis (dates, numbers or
ordered categories such as months).

Layers, from bottom to top: area fill (optional), rules of the reference lines, cursor rule,
lines, points, texts (at the end of each line and of the reference lines) and, on top of
everything, an invisible layer with one point per x value that receives the hover, the click and
the tooltip (with the value of each series).
"""

from collections.abc import Sequence
from typing import Literal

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
    band_label_room,
    click_selection,
    finalize,
    format_value,
    hover_selection,
    legend_selection,
    note_layers,
    ref_band_layers,
    ref_line_layers,
    scale_selection,
    static_domains,
    value_axis,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.core.theme import palette_scale
from grapharium.evolution import _lines as ln

AreaStyle = Literal["gradient", "solid"]
EndLabels = Literal["value", "series", "both"]
Interpolate = Literal["linear", "monotone", "step", "step-before", "step-after"]

# Fill opacities
_GRADIENT_TOP = 0.35  # opacity of the color at the top of the gradient (0 at the bottom)
_SOLID_FILL = 0.15  # opacity of the solid fill
_END_DX = 8  # px between the end of a line and its label
_CHAR_PX = 6  # average width of a character of the end labels (to reserve their room)
_LEGEND_GAP = 18  # px between the end labels and a legend on the right (Vega's default offset)
_LABEL_GAP_PX = 13  # minimum separation between end labels (height of a line)

# Internal columns (prefixed so they don't clash with the user's)
_END_TEXT = "_gph_end_text"
_END_Y = "_gph_end_y"  # height of the end label, separated from its neighbors
# Fixed name of the legend selection with legend_zoom (see core.legend_selection)
_LEGEND_PARAM = "gph_line_legend"


def line_chart(
    df: pd.DataFrame,
    x: str = "date",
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
    date_format: str = "%b %d, %Y",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    show_x_grid: bool = False,
    x_axis_format: str | None = None,
    auto_scale_y: bool = False,
    interpolate: Interpolate = "linear",
    line_width: float = 2,
    line_dash: dict[str, LineDash | list[float]] | None = None,
    palette: Palette | None = None,
    reverse_palette: bool = False,
    show_points: bool = False,
    point_shape: PointShape = "circle",
    point_size: int = 30,
    area: AreaStyle | None = None,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
    end_labels: EndLabels | None = None,
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    legend_highlight: bool = True,
    legend_zoom: bool = False,
) -> alt.LayerChart:
    """
    Lines: evolution of one or several numeric variables, e.g. the price of several stocks over
    time.

    One line per series, colored with the theme's categorical palette. On hover a vertical rule
    appears at the closest value of `x`, the points of each series at that x are highlighted and
    the tooltip gives the value of all the series. No horizontal version: in an evolution the
    ordered axis always goes on x.

    Sample data (long format; for wide data, core.to_long)::

        | date       | symbol | price |
        | 2000-01-01 | MSFT   | 39.81 |
        | 2000-01-01 | AMZN   | 64.56 |
        | 2000-02-01 | MSFT   | 36.35 |

    Parameters
    ----------
    df : DataFrame in long format (one row per x and series). It is not modified.
    x : column of the horizontal axis. Depending on its type:
        dates (datetime) -> time axis (supports zoom/pan);
        numbers -> numeric axis (supports zoom/pan);
        text -> categories in order of appearance in `df` (e.g. "Jan", "Feb"...; no zoom/pan).
        Dates as text ("2020-01-31") are treated as categories: convert them first with
        pd.to_datetime. Rows with an empty `x` are dropped.
    y : numeric column with the value of each point. A NaN breaks the line (the gap is visible, it
        isn't bridged); a point isolated between gaps is drawn as a dot. Repeated rows (same x and
        series) are averaged.
    series : column that defines the lines (one color per value). The order of the colors and of
        the legend is the order of appearance in `df`. None = a single line, without a legend.
    width : "container" fits the container; an int sets the width in px.
    height : height in px.
    title : chart title (None = no title).
    x_title : title of the x axis. None = no title. It also titles `x` in the tooltip.
    y_title : title of the y axis. None = no title. Without `series`, it is also the name of the
        value in the tooltip.
    value_format : d3 format of the values in the tooltip and the labels.
    axis_format : d3 format of the y axis tick labels (e.g. "$.2s" -> $1.5k).
        None = Vega's automatic format.
    show_value_axis : shows the tick labels (numbers) of the y axis. False hides them along with
        its title; useful with end_labels.
    show_grid : shows the y axis grid (horizontal lines).
    date_format : format of the dates in the tooltip and in the text of the reference lines
        (strftime / d3-time-format directives, e.g. "%b %Y" -> "Oct 2026").
    tooltip_fields : extra columns in the tooltip. As the tooltip is per x value, the first value
        of each x is taken.
    selection_name : name of the click selection: it picks the closest value of `x` (it leaves the
        rule and the points of that x marked; another click on the same x releases it, shift+click
        adds several). Use it with st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. With dates, the value arrives as ISO text
        ("2026-01-01T00:00:00"): pd.to_datetime converts it.
        None = no selection.
    zoom : mouse wheel zoom on the x axis (double click resets it). Only with an `x` of dates or
        numbers; with categories it has no effect.
    pan : drag to move along the x axis (double click resets it). Same as zoom.
    show_x_grid : shows the x axis grid (vertical lines). Together with show_grid it sets the
        combination: only y (default), only x, both or none.
    x_axis_format : format of the x axis tick labels: d3-time-format with dates (e.g. "%Y", "%b
        %y") or d3-format with numbers (e.g. "d" for years without a comma). None = automatic: with
        dates that span 2 years or more (and no zoom/pan), one tick per year ("%Y"); otherwise,
        Vega's.
    auto_scale_y : the y axis fits the range of the data instead of starting at 0. Useful when the
        variation matters and not the magnitude (temperatures, prices with little variation...).
    interpolate : shape of the line between points: "linear" (straight lines), "monotone" (smooth
        curve that doesn't overshoot the values), "step" (centered step), "step-before" /
        "step-after" (step before / after each point).
    line_width : thickness of the lines in px.
    line_dash : dash of each series, as {series: dash}; e.g. {"Forecast": "dotted"}. Dashes:
        "solid", "dashed", "dotted" (square dots as large as the thickness) or "dashdot", which
        grow in proportion to line_width; or a list of px [dash, gap, ...] (fixed). Series that
        aren't listed are solid; without `series`, the key is the name of `y`. Keys that aren't
        series are ignored. With line_dash the legend shows the dash of each series (longer and as
        thick as the line) instead of a circle. None = all solid.
    palette : custom colors for the series instead of the theme's categorical palette: a Vega
        scheme by name ("tableau10", "set2", "dark2"...) or a list of CSS colors, one per series in
        the order of `series` (cycling if there are more). The fill of `area` and the reference
        lines of a series take its color. A custom palette looks the same in Streamlit's light and
        dark modes. None = the theme's (in Streamlit, the one in config.toml).
        A dict {series: color} sets the color of each series, whatever their order (the missing
        ones, in gray).
    reverse_palette : reverses the order of the colors (of the custom palette or the theme's).
    show_points : draws a marker at each point. Without markers, only the points under the cursor
        are visible (and those isolated between gaps).
    point_shape : shape of the markers ("circle", "square", "diamond", "triangle-up"...).
    point_size : area of the markers in px² (30 ≈ 6 px in diameter).
    area : fill below each line down to the axis (or to the bottom edge with auto_scale_y).
        "gradient": from the color of the series at the top to transparent at the bottom; "solid":
        translucent solid color; None = no fill. The areas aren't stacked (each one goes all the
        way down): with many series they cover each other, better with few. The fill takes the
        color of its line from the color scale (in Streamlit, the palette in config.toml).
    ref_lines : reference lines (list of core.RefLine or dicts with its fields): vertical at a
        value of x (an event) or horizontal at a value of y or a statistic ("mean", "median",
        "min", "max"), with their own dash, color, thickness and text. See core.RefLine.
    ref_bands : shaded ranges below the data (list of core.RefBand or dicts with its fields):
        vertical over a range of x (a recession) or horizontal over a range of y (a target range).
        Their limits count for the domain of the axis. See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), to explain
        a peak or a change. See core.Note.
    end_labels : text at the end (on the right) of each line, at its last point with data: "value"
        (the last value), "series" (the name of the series: it can replace the legend) or "both".
        None = no text. If the last values are very close, the texts overlap.
    show_legend : shows the legend. Only with `series`.
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right". With many series use a side: at the top and bottom the legend doesn't wrap.
    legend_highlight : clicking the legend highlights that series and dims the others (shift+click
        for several; double click clears). Only with `series` and a legend.
    legend_zoom : clicking the legend leaves only that series (the others are hidden, not dimmed)
        and the y axis adjusts to its values, like a zoom: useful when one series is much smaller
        than the others and looks flat. A second click on the same series, a click on an empty
        space or a double click show them all again; shift+click adds several. The legend keeps all
        the series. Reference lines, bands and notes are not filtered (the axis keeps their
        values). Only with `series` and a legend; it replaces legend_highlight.
    """
    check_legend_position("line_chart", legend_position)
    if area not in (None, "gradient", "solid"):
        raise ValueError(f"line_chart: area must be None, 'gradient' or 'solid'; "
                         f"got {area!r}.")
    if end_labels not in (None, "value", "series", "both"):
        raise ValueError(f"line_chart: end_labels must be None, 'value', 'series' or "
                         f"'both'; got {end_labels!r}.")
    palette_scale(palette, diverging=False)  # validates the palette before preparing data

    data, x_kind, order, series_order = ln.prepare(df, x, y, series)
    palette_kwargs = palette_scale(palette, diverging=False, reverse=reverse_palette,
                                   domain=series_order)
    columns = ln.columns(data, df, x, y, order, series_order,
                         [value_format] * len(series_order), tooltip_fields)
    if x_kind == "T":
        # Only the click reads the original column: dates as ISO text so the event arrives the same
        # in Streamlit (which sends the data in Arrow: a datetime would arrive as milliseconds in
        # the browser's time) and in Jupyter (JSON)
        data[x], columns[x] = ln.iso(data[x]), ln.iso(columns[x])
    points = data.dropna(subset=[y])
    continuous = x_kind in ("T", "Q")
    clip = continuous and (zoom or pan)  # with zoom/pan the marks leave the data area
    x_channel = ln.x_encoder(x_kind, order, title=x_title, show_grid=show_x_grid,
                             axis_format=x_axis_format, clip=clip,
                             fix_order=bool(legend_zoom and series and show_legend))

    def y_channel(field: str) -> alt.Y:
        axis = value_axis(axis_format, show_value_axis, show_grid)
        scale = alt.Scale(zero=False) if auto_scale_y else alt.Undefined
        # stack=None: the areas aren't stacked (Vega-Lite stacks them by default)
        return alt.Y(f"{field}:Q", title=y_title, axis=axis, scale=scale, stack=None)

    hover = hover_selection(ln.X)  # nearest: the x closest to the cursor
    click = click_selection(selection_name, x, nearest=True)
    legend_on = bool(series and show_legend)
    legend_zoom = legend_zoom and legend_on
    if legend_zoom:
        # Selection with a fixed name: a click on the same series releases it and one on an empty
        # space clears (otherwise there would be no way to see the others again)
        legend = legend_selection(ln.SERIES, _LEGEND_PARAM)
    elif legend_on and legend_highlight:
        legend = alt.selection_point(fields=[ln.SERIES], bind="legend")
    else:
        legend = None
    scales = scale_selection(zoom, pan, encodings=["x"]) if continuous else None

    # The colors come from `palette` or from the theme's palette (in Streamlit, the one in
    # config.toml); the fill and the reference lines read them from this scale
    # (core.theme.scale_color)
    color_scale = alt.Scale(**palette_kwargs) if palette_kwargs else alt.Undefined
    if line_dash or legend_zoom:
        # legend_zoom: the filter leaves only the chosen series and, without a fixed domain, the
        # legend would lose the others (no other could be picked).
        # Same explicit domain in color and strokeDash: otherwise, Vega-Lite doesn't merge their
        # legends and two come out (one of colors and another of dashes in gray)
        color_scale = alt.Scale(**{**palette_kwargs, "domain": series_order})
    # The end labels stick out of the data area (with zoom/pan they are clipped to it) and Vega
    # doesn't count them when placing the legend: on the right, it goes after the longest one
    ends = points.groupby(ln.SERIES, sort=False).tail(1)
    end_texts = [_end_text(s, v, end_labels, value_format)
                 for s, v in zip(ends[ln.SERIES], ends[y])] if end_labels else []
    offset = (_END_DX + _CHAR_PX * max(map(len, end_texts)) + _LEGEND_GAP
              if end_texts and legend_position == "right" and not clip else None)
    legend_def = ln.series_legend(legend_on, line_dash, line_width, legend_position, offset)
    color = alt.Color(f"{ln.SERIES}:N", sort=series_order, title=None, legend=legend_def,
                      scale=color_scale)
    dash = (
        alt.StrokeDash(f"{ln.SERIES}:N", sort=series_order, title=None, legend=legend_def,
                       scale=alt.Scale(domain=series_order,
                                       range=ln.dash_range(line_dash, series_order,
                                                           line_width)))
        if line_dash and series_order else alt.Undefined
    )

    def by_legend(chart: alt.Chart) -> alt.Chart:
        """
        With legend_zoom, keeps in the layer only the series chosen in the legend (all of them if
        there is none): Vega-Lite computes the domain of the y axis with what is left.
        """
        return chart.transform_filter(legend) if legend_zoom else chart

    def opacity():
        """Opacity of a layer per series: dimmed if the legend picks others."""
        if legend is None or legend_zoom:
            return alt.value(1)
        return alt.when(~legend).then(alt.value(ln.DIM_LEGEND)).otherwise(alt.value(1))

    x_enc, y_enc = x_channel(ln.X), y_channel(y)
    layers = []

    # 0. Bands: below everything; their texts, at the end
    series_colors = {s: theme.scale_color(s) for s in series_order}
    bands, band_texts = ref_band_layers(ref_bands, x_channel=x_channel, y_channel=y_channel,
                                        x_kind=x_kind, series_colors=series_colors, clip=clip)
    layers += bands

    # 1. Fill below each line (one layer per series: a gradient can't depend on the color
    #    encoding, so each layer reads the color of its series from the scale)
    if area:
        for s in series_order:
            layers.append(by_legend(
                alt.Chart(data[data[ln.SERIES] == s])
                .mark_area(**_area_fill(s, area), interpolate=interpolate, clip=clip,
                           invalid="break-paths-show-domains")
                .encode(x=x_enc, y=y_enc, opacity=opacity())
            ))

    # 2. Reference lines: the rules below the data, the texts at the end
    ref_rules, ref_texts = ref_line_layers(
        ref_lines, x_channel=x_channel, y_channel=y_channel, x_kind=x_kind,
        values=data[y], groups=data[ln.SERIES],
        series_colors=series_colors,
        value_format=value_format, date_format=date_format, clip=clip,
        text_top=band_label_room(ref_bands),
    )
    layers += ref_rules

    # 3. Vertical rule at the x of the cursor (and at the one selected with a click)
    layers.append(ln.cursor_rule(columns, x_enc, hover, click, clip))

    # 4. Lines. They carry the legend and the zoom/pan. invalid="break-paths...": a NaN breaks
    #    the line instead of joining the points on either side.
    lines = by_legend(alt.Chart(data)).mark_line(
        strokeWidth=line_width, interpolate=interpolate, clip=clip,
        invalid="break-paths-show-domains",
    ).encode(x=x_enc, y=y_enc, color=color, strokeDash=dash, opacity=opacity())
    layers.append(add_params(lines, legend, scales))

    # 5. Points: markers (show_points), those at the x under the cursor (larger) and those
    #    isolated between gaps
    layers += [
        by_legend(layer) for layer in ln.point_layers(
            points, {"x": x_enc, "y": y_enc, "color": color}, hover, click, legend,
            show_points, point_size, {"filled": True, "shape": point_shape, "clip": clip},
        )
    ]

    # 6. Texts: at the end of each line (in the color of its series), of the bands and of the
    #    reference lines, and the notes. Above the data so they aren't covered.
    if end_labels:
        last = ends.copy()
        last[_END_TEXT] = end_texts
        values = data[y].dropna()
        low = float(values.min()) if len(values) else 0.0
        high = float(values.max()) if len(values) else 0.0
        if not auto_scale_y:
            low, high = min(low, 0.0), max(high, 0.0)
        last[_END_Y] = _spread(last[y], (high - low) * _LABEL_GAP_PX / max(height, 1))
        layers.append(
            by_legend(alt.Chart(last)).mark_text(align="left", dx=_END_DX, fontSize=11, clip=clip)
            .encode(x=x_enc, y=y_channel(_END_Y), color=color, opacity=opacity(),
                    text=alt.Text(f"{_END_TEXT}:N"))
        )
    layers += band_texts + ref_texts
    layers += note_layers(notes, x_channel=x_channel, y_channel=y_channel, x_kind=x_kind,
                          series_colors=series_colors, clip=clip)

    # 7. Invisible layer (one point per x, on top of everything): hover, click and tooltip.
    #    Without y, all the points sit at half height and the voronoi of nearest becomes
    #    vertical strips: only the distance in x counts.
    titles = [str(s) if series else y_title or y for s in series_order]
    tooltip = ln.tooltip(x, x_kind, x_title, titles, date_format, tooltip_fields)
    selectors = alt.Chart(columns).mark_point(opacity=0, clip=clip).encode(
        x=x_enc, tooltip=tooltip,
    )
    layers.append(add_params(selectors, hover, click))

    chart = alt.layer(*layers)
    if not legend_zoom:
        # Fixed domains: the layers of the x under the cursor (filtered by the hover) don't force
        # the scales to be recomputed on every movement (core.static_domains). With legend_zoom the
        # y axis must adjust to the chosen series.
        chart = static_domains(chart, copy=False)
    return finalize(chart, width=width, height=height, title=title)








def _area_fill(series: object, style: AreaStyle) -> dict:
    """
    Mark properties of the fill of a series: vertical gradient (color at the top, transparent at
    the bottom) or translucent solid. Vega reads the color from the chart's color scale (that of
    the line of the series), it isn't written in Python.
    """
    if style == "solid":
        return {"color": theme.scale_color(series), "fillOpacity": _SOLID_FILL}
    return {"color": theme.scale_gradient(series, _GRADIENT_TOP)}


def _spread(values: pd.Series, gap: float) -> pd.Series:
    """
    Positions of the end labels: each one at the height of its value, but at least `gap` (in
    units of the y axis) above the previous one, so they don't overlap. The groups that had to be
    separated are placed again, centered on their original values.

    The gap is estimated from the range of the data and the height of the chart: it is approximate
    (Vega rounds the axis domain), enough to separate texts.
    """
    if len(values) < 2 or gap <= 0:
        return values.astype(float)
    ordered = values.sort_values(kind="stable").astype(float)
    original = ordered.to_numpy()
    positions = original.copy()
    groups = [[0]]  # indexes of labels that ended up together in the same block
    for i in range(1, len(positions)):
        if positions[i] < positions[i - 1] + gap:
            groups[-1].append(i)
        else:
            groups.append([i])
        # Each block: consecutive heights separated by gap, centered on their mean
        block = groups[-1]
        center = original[block].mean()
        start = center - gap * (len(block) - 1) / 2
        positions[block] = [start + gap * k for k in range(len(block))]
        # Once centered, the block can reach the previous one: they are merged
        while len(groups) > 1 and positions[groups[-1][0]] < positions[groups[-2][-1]] + gap:
            merged = groups[-2] + groups.pop()
            groups[-1] = merged
            center = original[merged].mean()
            start = center - gap * (len(merged) - 1) / 2
            positions[merged] = [start + gap * k for k in range(len(merged))]
    return pd.Series(positions, index=ordered.index).reindex(values.index)




def _end_text(series: str, value: float, mode: EndLabels, value_format: str) -> str:
    """Final text of a line: value, name of the series or "series: value"."""
    shown = format_value(value, value_format)
    if mode == "value":
        return shown
    return series if mode == "series" else f"{series}: {shown}"
