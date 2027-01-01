"""
Scatter: the relationship between two numeric variables, one point per row. With `size` it
is a bubble chart; with `color`, a third variable (categorical, sequential or diverging).

Layers, from bottom to top: rules of the reference lines, points (they carry the hover,
the click, the legend, the zoom/pan and the brush), the point under the cursor or selected
redrawn on top, point labels and texts of the reference lines.
"""

from collections.abc import Sequence
from functools import reduce
from operator import and_
from typing import Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    PLAIN_DRAG,
    ChartWidth,
    Note,
    PointShape,
    RefBand,
    RefLine,
    ValueFormat,
    add_params,
    band_label_room,
    build_tooltip,
    click_radius,
    click_selection,
    escape_field,
    finalize,
    hover_selection,
    legend_selection,
    note_layers,
    ref_band_layers,
    ref_line_layers,
    scale_selection,
    static_domains,
    top_n_mask,
    value_axis,
)
from grapharium.core.formatting import Palette
from grapharium.core import theme
from grapharium.core.legend import (
    SPACED_LABELS,
    LegendPosition,
    check_legend_position,
    is_horizontal,
)
from grapharium.core.theme import palette_scale

ColorScheme = Literal["auto", "categorical", "sequential", "diverging"]
# Range of an axis: (start, end); None at one end = automatic
AxisDomain = tuple[float | None, float | None]

_COLOR_SCHEMES = ("auto", "categorical", "sequential", "diverging")

_DIM = 0.15  # opacity of the dimmed points (legend, click or outside the brush)
_HOLLOW_WIDTH = 1.5  # thickness of the outline of hollow markers
_FOCUS_OUTLINE = 1.5  # outline of the point under the cursor (filled markers)
_FOCUS_HOLLOW = 3  # thickness of the point under the cursor (hollow markers)
# Fixed name of the legend selection with legend_zoom (see core.legend_selection)
_LEGEND_PARAM = "gph_scatter_legend"
_BRUSH_FILL = 0.12  # opacity of the brush rectangle
_LABEL_FLIP = 0.75  # in the last 25% of the x axis, the label goes to the left of the point
# With a log scale, Vega puts ticks (and grid lines) at every 2, 3... 9 of each power of 10.
# Those of the powers are left as normal and the others, faint.
_LOG_MINOR_GRID = 0.3  # opacity of the lines that are not powers of 10
_IS_POWER_OF_10 = "abs(log(datum.value) / LN10 - round(log(datum.value) / LN10)) < 1e-6"

# Internal columns (prefixed so they don't clash with the user's)
_ROW = "_gph_row"  # unique identifier of each point (hover)
_LABEL_ON = "_gph_show_label"
_LABEL_LEFT = "_gph_label_left"  # label to the left of the point (near the right edge)


def scatter_chart(
    df: pd.DataFrame,
    x: str = "x",
    y: str = "y",
    *,
    color: str | None = None,
    size: str | None = None,
    label: str | None = None,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    x_value_format: ValueFormat | str | None = None,
    axis_format: ValueFormat | str | None = None,
    x_axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = True,
    show_x_grid: bool = True,
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    brush_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    x_domain: AxisDomain | None = None,
    y_domain: AxisDomain | None = None,
    log_x: bool = False,
    log_y: bool = False,
    color_scheme: ColorScheme = "auto",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    color_midpoint: float = 0,
    color_title: str | None = None,
    size_title: str | None = None,
    legend_format: ValueFormat | str | None = None,
    size_range: tuple[int, int] = (20, 400),
    point_shape: PointShape = "circle",
    point_size: int = 60,
    filled: bool = True,
    opacity: float = 0.7,
    show_legend: bool = True,
    legend_position: LegendPosition = "right",
    legend_highlight: bool = True,
    legend_zoom: bool = False,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
    show_labels: bool = False,
    max_labels: int | None = None,
) -> alt.LayerChart:
    """
    Scatter: relationship between two numeric variables, e.g. the power and fuel economy of
    each car. Each row of `df` is a point: its value of `x` on the horizontal axis and that
    of `y` on the vertical one.

    A third and a fourth variable are encoded with color (`color`) and size (`size`, bubble
    chart). Hovering highlights the closest point (it is redrawn on top of the others) and
    the tooltip gives its values.

    Sample data (one row per point)::

        | Name               | Horsepower | Miles_per_Gallon | Origin |
        | chevrolet chevelle | 130        | 18.0             | USA    |
        | toyota corona      | 95         | 24.0             | Japan  |
        | volkswagen 1131    | 46         | 26.0             | Europe |

    Parameters
    ----------
    df : DataFrame with one row per point. It is not modified.
    x : numeric column of the horizontal axis.
    y : numeric column of the vertical axis. Rows without `x` or without `y` (NaN or text
        that is not a number) are dropped.
    color : column that colors the points. The palette comes from `color_scheme`. Rows
        without a value in this column are dropped. None = a single color, no legend.
    size : numeric column that gives the size (area) of each point: bubble chart. The lowest
        value is drawn with the area size_range[0] and the highest with size_range[1] (the
        size scale doesn't start at 0). Large points are drawn below the small ones so they
        don't cover them. Rows without a value are dropped. None = all the same size
        (`point_size`).
    label : column with the name of each point (e.g. the car model). It goes first in the
        tooltip and is the text of show_labels.
    width : "container" fits the container; an int sets the width in px.
    height : height in px.
    title : chart title (None = no title).
    x_title : title of the x axis. None = no title. It also titles `x` in the tooltip.
    y_title : title of the y axis. None = no title. It also titles `y` in the tooltip.
    value_format : d3 format of `y` in the tooltip and in the horizontal reference lines, and
        of `size` and `color` (if they are numbers) in the tooltip.
    x_value_format : d3 format of `x` in the tooltip and in the vertical reference lines.
        None = the same as value_format.
    axis_format : d3 format of the y axis tick labels (e.g. "$.2s" -> $1.5k).
        None = Vega's automatic format.
    x_axis_format : d3 format of the x axis tick labels. None = automatic.
    show_value_axis : shows the tick labels (numbers) of the y axis. False hides them along
        with its title.
    show_grid : shows the y axis grid (horizontal lines).
    show_x_grid : shows the x axis grid (vertical lines). Together with show_grid it sets the
        combination: both (default), only one or none.
    tooltip_fields : extra columns in the tooltip.
    selection_name : name of the click selection: it picks the closest point (the others are
        dimmed; shift+click for several; a click far from the points, on an empty space, or
        another click on the only chosen one clears it). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{"index": value}], with the index of the row in
        `df` (df.loc[...] retrieves it). If `df` has an "index" column, the key is
        "_gph_index". None = no selection.
    brush_name : name of the brush selection: dragging draws a rectangle and the points
        outside it are dimmed (double click removes it). In Streamlit the event arrives as
        event.selection[brush_name] -> {x: [from, to], y: [from, to]}, with the names of the
        columns. With pan, panning becomes shift+drag. None = no brush.
    zoom : mouse wheel zoom on both axes (double click resets it).
    pan : drag to move along both axes (double click resets it).
    x_domain : range of the x axis as (start, end); None at one end leaves it automatic, e.g.
        (0, None) makes the axis start at 0. None = automatic: fitted to the data (without
        forcing 0) and rounded to "nice" values. Points outside the range are not drawn.
    y_domain : same as x_domain, for the y axis.
    log_x : logarithmic scale on the x axis (for data that spans several orders of magnitude,
        e.g. population or income). Rows with x <= 0 are dropped.
    log_y : same as log_x, for the y axis.
    color_scheme : palette of `color`:
        "auto" (default): categorical if the column is text, sequential if it is numeric;
        "categorical": one color per value, also for numbers (e.g. number of cylinders),
        sorted from lowest to highest; with text, in order of appearance;
        "sequential": from light to dark, for a magnitude (numeric column);
        "diverging": two colors that move apart from `color_midpoint`, for values with a
        meaningful center (positive and negative changes, deviations from a mean...).
        Numeric column.
        Without `palette`, the three palettes come from the theme (in Streamlit, from
        config.toml).
    palette : custom colors for `color` instead of the theme's, e.g. to match the style of a
        dashboard. `color_scheme` still decides the type of palette:
        the name of a Vega scheme: categorical ones such as "tableau10", "set2", "dark2";
        sequential ones such as "blues", "viridis"; diverging ones such as "redblue",
        "blueorange" (the editor suggests them all; list at
        https://vega.github.io/vega/docs/schemes/);
        a list of CSS colors: with categories, one per category in their order (if there are
        more categories than colors, they repeat); with numbers, from the lowest to the
        highest value (diverging: the one at the center is that of color_midpoint) and Vega
        interpolates.
        A custom palette looks the same in Streamlit's light and dark modes. The reference
        lines of a category (RefLine.series) take their color from the list; with a scheme
        name they are gray unless RefLine.color is given.
        Without `color` it has no effect. None = the theme's palette.
        A dict {category: color} sets the color of each category, whatever their order (the
        missing ones, in gray; only with a categorical scale).
    reverse_palette : reverses the order of the colors (of the custom palette or the
        theme's), e.g. "redblue" goes from red (low) to blue (high); reversed, the other way
        round.
    color_midpoint : center of the diverging palette (the neutral color). Only with
        color_scheme="diverging".
    color_title : title of the color legend. None = the name of the column; "" = no title.
    size_title : title of the size legend. None = the name of the column; "" = no title.
    legend_format : d3 format of the numbers of the size and numeric color legends (e.g.
        ".2s" -> 1.2G for population). None = Vega's automatic format.
    size_range : minimum and maximum area of the points in px², with `size`.
    point_shape : shape of the markers ("circle", "square", "diamond", "cross",
        "triangle-up", "triangle-down"...).
    point_size : area of the markers in px² without `size` (60 ≈ 9 px in diameter).
    filled : filled markers (True) or only the outline (False), which makes overlapping
        points easier to see.
    opacity : opacity of the points (0-1). Below 1 it shows where they pile up.
    show_legend : shows the legends (color and size).
    legend_position : side of the chart for the legend: "right" (default), "top", "bottom" or
        "left".
    legend_highlight : clicking the color legend highlights that category and dims the others
        (shift+click for several; double click clears). Only with categorical colors and a
        legend.
    legend_zoom : clicking the color legend leaves only that category (the others are hidden,
        not dimmed) and both axes adjust to its points, like a zoom: useful when a group is
        squeezed into a corner of the cloud. A second click on the same category, a click on
        an empty space or a double click show them all again; shift+click adds several. The
        legend keeps all the categories and the size of the bubbles doesn't change. Axes with
        x_domain / y_domain don't adjust, nor do those moved with zoom/pan (double click
        brings them back). Reference lines, bands and notes are not filtered. Only with
        categorical colors and a legend; it replaces legend_highlight.
    ref_lines : reference lines (list of core.RefLine or dicts with its fields), on both
        axes: horizontal (axis="y") or vertical (axis="x"), at a fixed value or at a statistic
        of the data ("mean", "median", "min", "max"), of all the points or of one category of
        `color` (RefLine.series). See core.RefLine.
    ref_bands : shaded ranges of one of the axes, below the points (list of core.RefBand or dicts
        with its fields). Two that cross mark a quadrant. Their limits count for the domain of
        the axis. See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), to explain
        an outlier. See core.Note.
    show_labels : writes the `label` of each point next to it (requires `label`): above to the
        right, or to the left in the points near the right edge.
    max_labels : with show_labels, writes only the n points farthest from the center of the
        cloud (the outliers), so they don't overlap. None = all of them.

    No horizontal version: both axes are already numeric. No `series`: the groups are told
    apart with `color`.
    """
    check_legend_position("scatter_chart", legend_position)
    _validate(color_scheme, show_labels, label, selection_name, brush_name, size_range,
              x_domain, y_domain)
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    data, color_kind, color_order, index_key = _prepare(
        df, x, y, color, size, label, tooltip_fields, color_scheme, log_x, log_y,
    )
    if show_labels:
        data[_LABEL_ON] = _label_mask(data, x, y, label, max_labels, log_x, log_y)
        data[_LABEL_LEFT] = _near_right_edge(data[x], log_x)
    x_format = x_value_format or value_format
    # With zoom/pan or a fixed range, the points can fall outside the data area
    clip = zoom or pan or x_domain is not None or y_domain is not None

    x_scale = _scale(data[x], x_domain, log_x)
    y_scale = _scale(data[y], y_domain, log_y)
    x_axis = value_axis(x_axis_format, True, show_x_grid)
    y_axis = value_axis(axis_format, show_value_axis, show_grid)
    if log_x and show_x_grid:
        x_axis.gridOpacity = _log_grid_opacity()
    if log_y and show_grid:
        y_axis.gridOpacity = _log_grid_opacity()

    def x_channel(field: str) -> alt.X:
        return alt.X(field=escape_field(field), type="quantitative", title=x_title,
                     axis=x_axis, scale=x_scale)

    def y_channel(field: str) -> alt.Y:
        return alt.Y(field=escape_field(field), type="quantitative", title=y_title,
                     axis=y_axis, scale=y_scale)

    # Selections: all on the point layer
    hover = hover_selection(_ROW)  # nearest: the point closest to the cursor
    # A click far from all the points (more than the radius of the largest one) clears
    click = click_selection(selection_name, index_key, nearest=True,
                            radius=click_radius(size_range[1] if size else point_size))
    legend_on = color_kind == "N" and show_legend
    legend_zoom = legend_zoom and legend_on
    if legend_zoom:
        # Fixed name: a click on the same category releases it and one on an empty space clears
        # (otherwise there would be no way to see the others again)
        legend = legend_selection(escape_field(color), _LEGEND_PARAM)
    elif legend_on and legend_highlight:
        legend = alt.selection_point(fields=[escape_field(color)], bind="legend")
    else:
        legend = None
    brush = (
        alt.selection_interval(
            name=brush_name, encodings=["x", "y"], zoom=False,
            on=PLAIN_DRAG if pan else alt.Undefined,
            mark=alt.BrushConfig(fill=theme.NEUTRAL, fillOpacity=_BRUSH_FILL,
                                 stroke=theme.NEUTRAL),
        )
        if brush_name else None
    )
    scales = scale_selection(zoom, pan, pan_with_shift=brush is not None)

    x_enc, y_enc = x_channel(x), y_channel(y)
    color_enc = _color_encoding(color, color_kind, color_order, color_scheme,
                                color_midpoint, color_title, show_legend, legend_position,
                                legend_format, palette, reverse_palette, legend_zoom)
    size_scale = {"range": list(size_range), "zero": False}
    if legend_zoom and size and len(data):
        # The legend filter would leave the size domain on the visible points and the bubbles would
        # change size when choosing a category: fixed domain
        size_scale["domain"] = [float(data[size].min()), float(data[size].max())]
    size_enc = (
        alt.Size(field=escape_field(size), type="quantitative",
                 title=size if size_title is None else size_title,
                 scale=alt.Scale(**size_scale),
                 legend=_legend(show_legend, legend_position, legend_format))
        if size else alt.value(point_size)
    )

    def by_legend(chart: alt.Chart) -> alt.Chart:
        """
        With legend_zoom, keeps in the layer only the categories chosen in the legend (all of
        them if there is none): Vega-Lite computes the domain of the axes with what is left.
        """
        return chart.transform_filter(legend) if legend_zoom else chart

    # Opacity: full unless the legend, the click or the brush leave the point out (with
    # legend_zoom the legend doesn't dim: it hides)
    filters = [p for p in (None if legend_zoom else legend, click, brush) if p is not None]
    dim = min(_DIM, opacity)
    point_opacity = (
        alt.when(reduce(and_, filters)).then(alt.value(opacity)).otherwise(alt.value(dim))
        if filters else alt.value(opacity)
    )

    tooltip = _tooltip(x, y, color, color_kind, size, label, x_title, y_title,
                       color_title, size_title, value_format, x_format, tooltip_fields)
    stroke = {} if filled else {"strokeWidth": _HOLLOW_WIDTH}

    # 1. Bands and reference lines: below the points; their texts, at the end
    series_colors = ({str(c): theme.scale_color(c) for c in color_order}
                     if color_kind == "N" else None)
    layers, band_texts = ref_band_layers(ref_bands, x_channel=x_channel, y_channel=y_channel,
                                         x_kind="Q", series_colors=series_colors, clip=clip)
    ref_rules, ref_texts = ref_line_layers(
        ref_lines, x_channel=x_channel, y_channel=y_channel, x_kind="Q",
        values=data[y], x_values=data[x],
        groups=data[color].astype(str) if color_kind == "N" else None,
        series_colors=series_colors,
        value_format=value_format, x_format=x_format, clip=clip,
        text_top=band_label_room(ref_bands),
    )
    layers += ref_rules

    # 2. Points. They carry all the selections and the tooltip (nearest: the voronoi copies it)
    points = by_legend(alt.Chart(data)).mark_point(
        shape=point_shape, filled=filled, clip=clip, **stroke,
    ).encode(x=x_enc, y=y_enc, color=color_enc, size=size_enc, opacity=point_opacity,
             tooltip=tooltip)
    layers.append(add_params(points, hover, click, legend, scales, brush))

    # 3. The point under the cursor (and those chosen with a click), redrawn on top of the
    #    others and opaque: with a gray outline if filled, thicker if hollow
    focus = [{"param": hover.name, "empty": False}]
    if click is not None:
        focus.append({"param": click.name, "empty": False})
    focus_style = (
        {"stroke": theme.NEUTRAL, "strokeWidth": _FOCUS_OUTLINE} if filled
        else {"strokeWidth": _FOCUS_HOLLOW}
    )
    layers.append(
        by_legend(alt.Chart(data)).transform_filter({"or": focus})
        .mark_point(shape=point_shape, filled=filled, opacity=1, clip=clip, **focus_style)
        .encode(x=x_enc, y=y_enc, color=color_enc, size=size_enc)
    )

    # 4. Point labels: above to the right of each one, or above to the left near the right
    #    edge. Two layers because the alignment can't depend on the datum.
    if show_labels:
        gap = int(np.sqrt(size_range[0] if size else point_size) / 2) + 2
        label_opacity = (
            alt.when(reduce(and_, filters)).then(alt.value(1)).otherwise(alt.value(dim))
            if filters else alt.value(1)
        )
        for left in (False, True):
            side = alt.datum[_LABEL_LEFT] if left else ~alt.datum[_LABEL_LEFT]
            layers.append(
                by_legend(alt.Chart(data)).transform_filter(alt.datum[_LABEL_ON] & side)
                .mark_text(align="right" if left else "left", baseline="bottom",
                           dx=-gap if left else gap, dy=-gap, fontSize=11, color=theme.NEUTRAL,
                           clip=clip)
                .encode(x=x_enc, y=y_enc,
                        text=alt.Text(field=escape_field(label), type="nominal"),
                        opacity=label_opacity)
            )
    layers += band_texts + ref_texts
    layers += note_layers(notes, x_channel=x_channel, y_channel=y_channel, x_kind="Q",
                          series_colors=series_colors, clip=clip)

    chart = alt.layer(*layers)
    if not legend_zoom:
        # Fixed domains: the layer of the point under the cursor (filtered by the hover) doesn't
        # force the scales to be recomputed on every movement (core.static_domains). With
        # legend_zoom the axes must adjust to the chosen categories.
        chart = static_domains(chart, copy=False)
    return finalize(chart, width=width, height=height, title=title)


def _validate(
    color_scheme: str,
    show_labels: bool,
    label: str | None,
    selection_name: str | None,
    brush_name: str | None,
    size_range: tuple[int, int],
    x_domain: AxisDomain | None,
    y_domain: AxisDomain | None,
) -> None:
    """Parameter errors with a clear message (before Vega fails)."""
    if color_scheme not in _COLOR_SCHEMES:
        raise ValueError(f"scatter_chart: color_scheme must be one of "
                         f"{list(_COLOR_SCHEMES)}; got {color_scheme!r}.")
    if show_labels and not label:
        raise ValueError("scatter_chart: show_labels needs a `label` column.")
    if selection_name and selection_name == brush_name:
        raise ValueError("scatter_chart: selection_name and brush_name must be different.")
    if len(size_range) != 2:
        raise ValueError(f"scatter_chart: size_range must be (min, max); got {size_range!r}.")
    for name, domain in (("x_domain", x_domain), ("y_domain", y_domain)):
        if domain is not None and len(domain) != 2:
            raise ValueError(f"scatter_chart: {name} must be (start, end); got {domain!r}.")


def _prepare(
    df: pd.DataFrame,
    x: str,
    y: str,
    color: str | None,
    size: str | None,
    label: str | None,
    tooltip_fields: list[str] | None,
    color_scheme: ColorScheme,
    log_x: bool,
    log_y: bool,
) -> tuple[pd.DataFrame, str | None, list, str]:
    """
    One row per drawable point: numbers converted, incomplete rows dropped, the index of `df`
    in a column (the click returns it) and, with `size`, from largest to smallest (the large
    ones are drawn first, below).

    Also returns the color type ("N", "Q" or None), the order of the color categories and the
    name of the index column.
    """
    cols = list(dict.fromkeys(
        c for c in [x, y, color, size, label, *(tooltip_fields or [])] if c is not None
    ))
    data = df[cols].copy()
    index_key = "_gph_index" if "index" in df.columns else "index"
    index = df.index.to_series()
    if pd.api.types.is_datetime64_any_dtype(index):
        # As ISO text: Streamlit sends the data in Arrow and a datetime would reach the click as
        # milliseconds in the browser's time
        index = index.map(pd.Timestamp.isoformat).astype(object)
    data[index_key] = index.to_numpy()

    numeric = [x, y] + ([size] if size else [])
    for c in numeric:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    color_kind = _color_kind(data[color], color, color_scheme) if color else None
    if color_kind == "Q":
        data[color] = pd.to_numeric(data[color], errors="coerce")
    data = data.dropna(subset=list(dict.fromkeys(numeric + ([color] if color else []))))
    if log_x:
        data = data[data[x] > 0]
    if log_y:
        data = data[data[y] > 0]

    color_order = []
    if color_kind == "N":
        values = pd.unique(data[color]).tolist()
        color_order = sorted(values) if _is_number(data[color]) else values
    if size:
        data = data.sort_values(size, ascending=False, kind="stable")
    data = data.reset_index(drop=True)
    data[_ROW] = np.arange(len(data))
    data = theme.with_theme_color(data)  # the color of the points without `color`
    return data, color_kind, color_order, index_key


def _is_number(values: pd.Series) -> bool:
    """Numeric column (booleans don't count: they are categories)."""
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)


def _color_kind(values: pd.Series, name: str, scheme: ColorScheme) -> str:
    """Type of the color scale: "N" (categorical) or "Q" (sequential or diverging)."""
    if scheme == "categorical" or (scheme == "auto" and not _is_number(values)):
        return "N"
    if not _is_number(values):
        raise ValueError(f"scatter_chart: color_scheme={scheme!r} needs a numeric color "
                         f"column; {name!r} is not numeric.")
    return "Q"


def _color_encoding(
    color: str | None,
    kind: str | None,
    order: list,
    scheme: ColorScheme,
    midpoint: float,
    title: str | None,
    show_legend: bool,
    legend_position: LegendPosition,
    legend_format: str | None,
    palette: Palette | None,
    reverse: bool,
    fixed_domain: bool = False,
) -> alt.Color | dict:
    """
    Color of the points: a single one (without `color`: the first of the theme's palette,
    which in Streamlit is the one in config.toml), categorical, sequential or diverging, with
    the colors of `palette` or the theme's (core.theme.palette_scale).

    fixed_domain : explicit categorical domain (`order`). With legend_zoom, the legend filter
        would leave only the chosen categories in it.
    """
    if color is None:
        return theme.theme_color()
    kwargs = {"field": escape_field(color), "title": color if title is None else title}
    diverging = kind == "Q" and scheme == "diverging"
    scale = palette_scale(palette, diverging=diverging, reverse=reverse,
                          domain=order if kind == "N" else None)
    if diverging:
        scale["domainMid"] = midpoint  # the color at the center of the palette
    if kind == "N" and fixed_domain:
        scale["domain"] = order
    if scale:
        kwargs["scale"] = alt.Scale(**scale)
    if kind == "N":
        return alt.Color(type="nominal", sort=order,
                         legend=_legend(show_legend, legend_position, None), **kwargs)
    kwargs["legend"] = _legend(show_legend, legend_position, legend_format)
    return alt.Color(type="quantitative", **kwargs)


def _log_grid_opacity() -> dict:
    """Opacity of the grid of a log axis: normal at the powers of 10, faint elsewhere
    (Vega-Lite condition on the value of each line)."""
    return {"condition": {"test": _IS_POWER_OF_10, "value": 1}, "value": _LOG_MINOR_GRID}


def _legend(
    show: bool, position: LegendPosition, number_format: str | None,
) -> alt.Legend | None:
    """
    Legend on the side given by `position` (at the sides, legends stack from the top). None = no
    legend.
    """
    if not show:
        return None
    kwargs = {"format": number_format} if number_format else {}
    if is_horizontal(position):
        kwargs.update(SPACED_LABELS)
    return alt.Legend(orient=position, **kwargs)


def _scale(values: pd.Series, domain: AxisDomain | None, log: bool) -> alt.Scale:
    """
    Scale of an axis: fitted to the data (without forcing 0), linear or logarithmic.

    With `domain`, the range is computed here: the given ends are respected and the free ones
    are rounded outwards (_nice_domain). Vega-Lite can't do this: with domainMin/domainMax it
    turns off the rounding (the highest point ends up at the edge), and forcing nice=True also
    moves the given end (start 3 -> 0).
    """
    kwargs = {"zero": False}
    if log:
        kwargs["type"] = "log"
    if domain is None:
        return alt.Scale(**kwargs)
    start, end = domain
    nice = _nice_domain(values, start, end, log)
    if nice is not None:
        return alt.Scale(domain=nice, nice=False, **kwargs)
    # No data to complete the range with: only the given ends
    if start is not None:
        kwargs["domainMin"] = start
    if end is not None:
        kwargs["domainMax"] = end
    return alt.Scale(**kwargs)


def _nice_domain(
    values: pd.Series, start: float | None, end: float | None, log: bool,
) -> list[float] | None:
    """
    [start, end] of the axis: the given ends as they are and the free ones (None) at the
    lowest / highest datum, rounded outwards as Vega does with nice: to multiples of the tick
    step (linear, ~10 ticks) or to powers of 10 (log). None = can't be computed (no data, or
    the range ends up empty or inverted).
    """
    values = values[values > 0] if log else values
    if start is not None and end is not None:
        return [float(start), float(end)] if start < end else None
    if values.empty:
        return None
    low = float(start) if start is not None else float(values.min())
    high = float(end) if end is not None else float(values.max())
    if not low < high:
        return None
    if log:
        if start is None:
            low = 10 ** np.floor(np.log10(low))
        if end is None:
            high = 10 ** np.ceil(np.log10(high))
        return [float(low), float(high)]
    step = _tick_step(low, high)
    if start is None:
        low = np.floor(low / step) * step
    if end is None:
        high = np.ceil(high / step) * step
    return [float(low), float(high)]


def _tick_step(low: float, high: float, count: int = 10) -> float:
    """"Nice" step between ticks (1, 2 or 5 times a power of 10), like d3.tickStep."""
    raw = (high - low) / count
    step = 10 ** np.floor(np.log10(raw))
    error = raw / step
    if error >= np.sqrt(50):
        step *= 10
    elif error >= np.sqrt(10):
        step *= 5
    elif error >= np.sqrt(2):
        step *= 2
    return float(step)


def _tooltip(
    x: str,
    y: str,
    color: str | None,
    color_kind: str | None,
    size: str | None,
    label: str | None,
    x_title: str | None,
    y_title: str | None,
    color_title: str | None,
    size_title: str | None,
    value_format: str,
    x_format: str,
    tooltip_fields: list[str] | None,
) -> list[alt.Tooltip]:
    """Point tooltip: label, x, y, color and size (each column only once)."""
    entries = []
    if label:
        entries.append((label, "nominal", label, None))
    entries.append((x, "quantitative", x_title or x, x_format))
    entries.append((y, "quantitative", y_title or y, value_format))
    if color:
        numeric = color_kind == "Q"
        entries.append((color, "quantitative" if numeric else "nominal",
                        color_title or color, value_format if numeric else None))
    if size:
        entries.append((size, "quantitative", size_title or size, value_format))

    tooltip, seen = [], set()
    for field, kind, title, fmt in entries:
        if field in seen:
            continue
        seen.add(field)
        kwargs = {"format": fmt} if fmt else {}
        tooltip.append(alt.Tooltip(field=escape_field(field), type=kind, title=str(title),
                                   **kwargs))
    extra = [f for f in (tooltip_fields or []) if f not in seen]
    return build_tooltip(tooltip, extra)


def _label_mask(
    data: pd.DataFrame,
    x: str,
    y: str,
    label: str,
    max_labels: int | None,
    log_x: bool,
    log_y: bool,
) -> pd.Series:
    """
    Points with a label: all those that have a `label`, or with max_labels the n farthest from
    the center of the cloud (distance in standard deviations of each axis, on a log scale if
    the axis is one).
    """
    distance = pd.Series(0.0, index=data.index)
    for col, log in ((x, log_x), (y, log_y)):
        values = np.log10(data[col]) if log else data[col]
        std = values.std()
        spread = std if std and not pd.isna(std) else 1.0
        distance += ((values - values.mean()) / spread) ** 2
    return top_n_mask(distance, max_labels) & data[label].notna()


def _near_right_edge(values: pd.Series, log: bool) -> pd.Series:
    """True for the points in the last stretch of the x axis (_LABEL_FLIP), on a log scale if the
    axis is one: their label goes to the left so it doesn't leave the chart."""
    values = np.log10(values) if log else values
    low, high = values.min(), values.max()
    if values.empty or not high > low:
        return pd.Series(False, index=values.index)
    return (values - low) / (high - low) > _LABEL_FLIP

