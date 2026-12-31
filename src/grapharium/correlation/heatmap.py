"""
Heatmap: a matrix of values in which each cell (a row of y and a column of x) is colored
by its value. It is like looking at a table from above: it shows at a glance where the
high and low values are concentrated.

Use cases: correlation matrix, value by day and month, activity by day of the week and
hour, calendar of a month, or 2D histogram of two numeric variables (x_bins / y_bins: how
many rows fall in each rectangle).

Layers, from bottom to top: cells (squares or circles; they carry the color, the tooltip,
the hover and the click), outline of the cell under the cursor and text of the cells
(show_labels).
"""

import math
from dataclasses import dataclass
from typing import Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    ChartWidth,
    ValueFormat,
    add_params,
    build_tooltip,
    click_selection,
    escape_field,
    finalize,
    format_value,
    hover_selection,
)
from grapharium.core.bins import bin_format, bin_index, bin_layout
from grapharium.core.formatting import Palette
from grapharium.core import theme
from grapharium.core.legend import (
    GRADIENT_WIDTH_SHARE,
    SPACED_LABELS,
    LegendPosition,
    center_legend,
    check_legend_position,
    is_horizontal,
)
from grapharium.core.theme import palette_scale

HeatmapColorScheme = Literal["auto", "sequential", "diverging"]
Aggregate = Literal["mean", "sum", "median", "min", "max", "count"]
CellShape = Literal["square", "circle"]
AxisPosition = Literal["bottom", "top"]
# Range of the color scale: (start, end); None at one end = automatic
ColorDomain = tuple[float | None, float | None]

_COLOR_SCHEMES = ("auto", "sequential", "diverging")
_AGGREGATES = ("mean", "sum", "median", "min", "max", "count")
_SHAPES = ("square", "circle")
_AXIS_POSITIONS = ("bottom", "top")

_DIM = 0.3  # opacity of the cells not selected with a click
_HOVER_STROKE = 2  # thickness of the outline of the cell under the cursor
_LABEL_SIZE = 12  # size of the cell text
_X_LABEL_LIMIT = 120  # maximum length (px) of the x axis labels before they are cut
_Y_LABEL_LIMIT = 160
# Square cells: px to estimate the room that each axis takes (see _Square), with the sizes of
# Streamlit's theme, the largest ones
_AXIS_CHAR = 6.5  # width per character of the labels
_AXIS_LINE = 12  # height of the labels
_AXIS_GAP = 16  # between the cells and the labels
_AXIS_TITLE = 30  # title and its separation from the labels
_AXIS_SHARE = 0.8  # maximum share of the area for an axis, so the matrix is seen in tiny charts
# Length of the vertical legend gradient: the height of the data area minus the room for the legend
# title and for the half label that sticks out at the bottom, between these limits (px)
_LEGEND_TITLE_SPACE = 36
_GRADIENT_MIN, _GRADIENT_MAX = 50, 200

# Internal columns (prefixed so they don't clash with the user's)
_VALUE = "_gph_value"  # value of the cell (the one that gives the color)
_X0, _X1, _X_MID, _X_LABEL = "_gph_x0", "_gph_x1", "_gph_x_mid", "_gph_x_label"  # with x_bins
_Y0, _Y1, _Y_MID, _Y_LABEL = "_gph_y0", "_gph_y1", "_gph_y_mid", "_gph_y_label"  # with y_bins


def heatmap_chart(
    df: pd.DataFrame,
    x: str = "x",
    y: str = "y",
    value: str | None = "value",
    *,
    aggregate: Aggregate = "mean",
    x_bins: int | None = None,
    y_bins: int | None = None,
    x_order: list | None = None,
    y_order: list | None = None,
    label: str | None = None,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    date_format: str = "%Y-%m-%d",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    color_scheme: HeatmapColorScheme = "auto",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    color_midpoint: float = 0,
    color_domain: ColorDomain | None = None,
    color_title: str | None = None,
    legend_format: ValueFormat | str | None = None,
    show_legend: bool = True,
    legend_position: LegendPosition = "right",
    shape: CellShape = "square",
    square_cells: bool = False,
    corner_radius: int = 0,
    cell_padding: float = 0.05,
    x_axis_position: AxisPosition = "bottom",
    x_label_angle: int = 0,
    show_x_axis: bool = True,
    show_y_axis: bool = True,
    show_labels: bool = False,
    label_format: ValueFormat | str | None = None,
) -> alt.LayerChart:
    """
    Heatmap: one cell for each combination of `x` and `y`, colored by `value`. Hovering over
    a cell outlines it and the tooltip gives its value.

    The axes are categories (in the order of the data, or that of x_order / y_order) or, with
    x_bins / y_bins, bins of a numeric column: this builds a 2D histogram (`value=None`
    counts the rows of each cell).

    If several rows fall in the same cell they are aggregated with `aggregate` (by default,
    the mean). This way you can pass the daily data and ask for, e.g., the maximum by day and
    month.

    Sample data (long format, one row per cell)::

        | month | day | temp_max |
        | Jan   | 1   | 12.8     |
        | Jan   | 2   | 10.6     |
        | Feb   | 1   | 8.9      |

    A matrix in wide format (e.g. df.corr()) is converted to long with core.to_long.

    Parameters
    ----------
    df : DataFrame in long format. It is not modified.
    x : column with the columns of the matrix (horizontal axis).
    y : column with the rows of the matrix (vertical axis).
    value : numeric column that gives the color of each cell. None = counts the rows of each
        cell (2D histogram). Rows without a value (NaN or text that is not a number) are
        dropped; cells without rows are left empty.
    aggregate : how the rows that fall in the same cell are combined: "mean" (default),
        "sum", "median", "min", "max" or "count" (number of rows with a value). With one row
        per cell it has no effect.
    x_bins : groups a numeric `x` into bins of equal width (~x_bins, with round limits: 0.2,
        0.5, 5...). The x axis becomes numeric and each cell covers its bin. Rows without a
        numeric `x` are dropped. None = `x` holds categories.
    y_bins : same as x_bins, for `y`.
    x_order : order of the columns, from left to right (e.g. the days of the week). Rows with
        an `x` that is not in the list are dropped; values in the list without data leave
        their column empty. None = order of the data: numbers and dates from lowest to
        highest, pandas categories in their order and text in the order in which it appears.
    y_order : same as x_order, for the rows, from top to bottom.
    label : column with the text of each cell (with show_labels) instead of the value, e.g.
        the day of the month in a calendar. It also goes first in the tooltip.
    width : "container" fits the container; an int sets the width in px (for square cells,
        choose width and height to match the number of cells).
    height : height in px.
    title : chart title (None = no title).
    x_title : title of the x axis. None = no title. It also titles `x` in the tooltip.
    y_title : title of the y axis. None = no title. It also titles `y` in the tooltip.
    value_format : d3 format of the value in the tooltip (and in the cells, unless there is a
        label_format).
    date_format : strftime format used to show `x` or `y` when they are dates (without bins).
        The click event returns the date in this format.
    tooltip_fields : extra columns in the tooltip. If several rows fall in the same cell, the
        first one is shown.
    selection_name : name of the click selection: it picks the cell (the others are dimmed;
        shift+click for several, double click clears). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value, y: value}], with the names of the
        columns. With x_bins / y_bins, the value is the start of the bin.
        None = no selection.
    color_scheme : color palette:
        "auto" (default): diverging if the values fall on both sides of `color_midpoint`
        (e.g. correlations from -1 to 1), sequential otherwise;
        "sequential": from light to dark, for a magnitude;
        "diverging": two colors that move apart from `color_midpoint`, for values with a
        meaningful center (correlations, changes, temperatures below zero...).
        Without `palette`, the colors come from the theme (in Streamlit, from config.toml;
        the sequential one is reversed in dark mode).
    palette : custom colors instead of the theme's, e.g. to match the style of a dashboard.
        `color_scheme` still decides how they are spread (sequential, or diverging from
        `color_midpoint`):
        the name of a Vega scheme: sequential ones such as "blues", "greens", "viridis",
        "magma"; diverging ones such as "redblue", "blueorange", "purplegreen" (the editor
        suggests them all; list at https://vega.github.io/vega/docs/schemes/);
        a list of CSS colors from the lowest to the highest value, e.g.
        ["#f7fbff", "#08306b"] (sequential) or ["#2166ac", "#f7f7f7", "#b2182b"] (diverging:
        the one at the center is that of color_midpoint). Vega interpolates between them.
        Unlike the theme's, a custom palette looks the same in Streamlit's light and dark
        modes. The text of the cells (show_labels) still picks light or dark according to
        each color. None = the theme's palette.
    reverse_palette : reverses the order of the colors (of the custom palette or the
        theme's), e.g. "redblue" goes from red (low) to blue (high); reversed, the other way
        round.
    color_midpoint : center of the diverging palette (the neutral color).
    color_domain : range of the color scale as (start, end); None at one end leaves it
        automatic. E.g. (-1, 1) in a correlation matrix, so the color doesn't depend on the
        highest correlation in the data. Values outside the range take the color of the end.
        None = from the lowest to the highest value.
    color_title : legend title. None = the name of `value` ("Count" if it is None); "" = no
        title. It also titles the value in the tooltip.
    legend_format : d3 format of the legend numbers. None = Vega's automatic format.
    show_legend : shows the color legend.
    legend_position : side of the chart for the legend: "right" (default), "top", "bottom" or
        "left". At the top and bottom the gradient is horizontal and, with square_cells, centered
        like the matrix.
    shape : shape of the cells: "square" (rectangles that fill the cell) or "circle" (one
        circle per cell, the size of the shortest side). "circle" doesn't support
        x_bins / y_bins.
    square_cells : cells with the same width and height. The side is the one that fits on
        both axes (the smaller of width / columns and height / rows), so the matrix doesn't
        fill the area: the cells stay together (with only the cell_padding gap) and the
        leftover space goes to the margins, with the matrix (and its axes) centered along
        that side.
        Useful when there are many more columns than rows (a calendar of a year, e.g.) and
        the cells would come out elongated. It needs category axes (it doesn't support
        x_bins / y_bins). It also squares the circles (shape="circle"), which otherwise take
        the shortest side of an elongated cell.
    corner_radius : radius of the corners of the square cells in px (0 = square corners).
    cell_padding : gap between cells, as a fraction of the size of each one (0 = no gap,
        0.2 = 20%).
    x_axis_position : "bottom" (default) or "top", x axis above the matrix (like the header
        of a table or a calendar).
    x_label_angle : angle of the x axis labels (0 = horizontal; -45 or -90 for long names,
        e.g. in a correlation matrix with many variables).
    show_x_axis : shows the labels (and the title) of the x axis.
    show_y_axis : shows the labels (and the title) of the y axis.
    show_labels : writes in each cell its value (with label_format) or its `label`. The text
        color (light or dark) is chosen in the browser according to the color of the cell, so
        it is also readable in Streamlit's dark mode.
    label_format : d3 format of the value written in the cells. None = value_format.

    No zoom or pan: the axes are categories or fixed bins. No value axis (the value is the
    color), so there is no axis_format, show_value_axis or show_grid.
    No hover on the legend: with a continuous palette there are no categories to highlight.
    """
    check_legend_position("heatmap_chart", legend_position)
    _validate(x, y, value, aggregate, x_bins, y_bins, x_order, y_order, color_scheme,
              color_domain, shape, square_cells, cell_padding, x_axis_position)
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    data, x_axis_info, y_axis_info = _prepare(
        df, x, y, value, aggregate, x_bins, y_bins, x_order, y_order, label,
        tooltip_fields, date_format, cell_padding,
    )
    scheme = _resolve_scheme(color_scheme, data[_VALUE], color_midpoint, color_domain)
    value_title = (value or "Count") if color_title is None else color_title

    # Square cells: the size of the matrix (columns, rows) is needed to compute the side;
    # without categories on some axis (bins or empty data) it doesn't apply
    square = None
    if square_cells and x_axis_info.order and y_axis_info.order:
        square = _Square(
            len(x_axis_info.order), len(y_axis_info.order), cell_padding, x_axis_position,
            x_room=(_axis_room(x_axis_info.order, x_title, _X_LABEL_LIMIT, 90 - x_label_angle)
                    if show_x_axis else 0),
            y_room=(_axis_room(y_axis_info.order, y_title, _Y_LABEL_LIMIT, 0)
                    if show_y_axis else 0),
        )

    x_enc, x2_enc, x_text = _position(
        "x", x, x_axis_info, x_title, cell_padding, shape, square,
        _axis(show_x_axis, x_title, x_axis_info, orient=x_axis_position,
              labelAngle=x_label_angle, labelLimit=_X_LABEL_LIMIT,
              **(square.offset("x") if square else {})),
    )
    y_enc, y2_enc, y_text = _position(
        "y", y, y_axis_info, y_title, cell_padding, shape, square,
        _axis(show_y_axis, y_title, y_axis_info, labelLimit=_Y_LABEL_LIMIT,
              **(square.offset("y") if square else {})),
    )
    position = {"x": x_enc, "y": y_enc}
    if x2_enc is not None:
        position["x2"] = x2_enc
    if y2_enc is not None:
        position["y2"] = y2_enc
    text_position = {"x": x_text, "y": y_text}

    # Selections: both on the cell layer. A cell = its x and its y.
    keys = [escape_field(x), escape_field(y)]
    hover = hover_selection(keys, nearest=False)
    click = click_selection(selection_name, keys)
    opacity = (
        alt.when(click).then(alt.value(1)).otherwise(alt.value(_DIM))
        if click is not None else alt.value(1)
    )

    color_enc = alt.Color(
        field=_VALUE, type="quantitative", title=value_title,
        scale=_color_scale(scheme, color_midpoint, color_domain, palette,
                           reverse_palette),
        legend=_legend(show_legend, legend_position, legend_format),
    )
    tooltip = _tooltip(x, y, value, value_title, label, x_axis_info, y_axis_info,
                       x_title, y_title, value_format, tooltip_fields)

    # 1. Cells: they carry the color, the tooltip and the selections
    if shape == "circle":
        cell_mark = alt.Chart(data).mark_circle(size=_circle_size(), opacity=1)
    else:
        cell_mark = alt.Chart(data).mark_rect(cornerRadius=corner_radius)
    cells = cell_mark.encode(color=color_enc, opacity=opacity, tooltip=tooltip, **position)
    layers = [add_params(cells, hover, click)]

    # 2. Outline of the cell under the cursor, above its neighbors (a stroke on the cell layer
    #    would be half covered by the ones drawn afterwards)
    hovered = alt.Chart(data).transform_filter({"param": hover.name, "empty": False})
    if shape == "circle":
        outline = hovered.mark_point(shape="circle", size=_circle_size(), filled=False,
                                     color=theme.NEUTRAL, strokeWidth=_HOVER_STROKE, opacity=1)
    else:
        outline = hovered.mark_rect(cornerRadius=corner_radius, fillOpacity=0,
                                    stroke=theme.NEUTRAL, strokeWidth=_HOVER_STROKE)
    layers.append(outline.encode(**position))

    # 3. Text of the cells: light or dark according to the real color of the cell, which Vega
    #    reads from the scale (in Streamlit the palette changes with the light/dark mode)
    if show_labels:
        text_enc = (
            alt.Text(field=escape_field(label), type="nominal") if label
            else alt.Text(field=_VALUE, type="quantitative",
                          format=label_format or value_format)
        )
        on_light_cell = (
            f"luminance(scale('color', datum['{_VALUE}'])) > {theme.DARK_TEXT_LUMINANCE}"
        )
        text_color = (
            alt.when(on_light_cell).then(alt.value(theme.TEXT_ON_LIGHT_FILL))
            .otherwise(alt.value(theme.TEXT_ON_DARK_FILL))
        )
        layers.append(
            alt.Chart(data).mark_text(fontSize=_LABEL_SIZE)
            .encode(text=text_enc, color=text_color, opacity=opacity, tooltip=tooltip,
                    **text_position)
        )

    chart = finalize(alt.layer(*layers), width=width, height=height, title=title)
    # Square cells: the matrix is centered in the width, and the legend goes with it. Otherwise the
    # cells fill the width and the legend is aligned to their left edge, as in the other charts
    centered = square is not None and show_legend and is_horizontal(legend_position)
    return center_legend(chart) if centered else chart


def _validate(
    x: str,
    y: str,
    value: str | None,
    aggregate: str,
    x_bins: int | None,
    y_bins: int | None,
    x_order: list | None,
    y_order: list | None,
    color_scheme: str,
    color_domain: ColorDomain | None,
    shape: str,
    square_cells: bool,
    cell_padding: float,
    x_axis_position: str,
) -> None:
    """Parameter errors with a clear message (before Vega fails)."""
    if x == y:
        raise ValueError(f"heatmap_chart: x and y must be different columns; got {x!r}.")
    if value is not None and value in (x, y):
        raise ValueError(f"heatmap_chart: value must differ from x and y; got {value!r}.")
    choices = (("aggregate", aggregate, _AGGREGATES),
               ("color_scheme", color_scheme, _COLOR_SCHEMES),
               ("shape", shape, _SHAPES),
               ("x_axis_position", x_axis_position, _AXIS_POSITIONS))
    for name, given, options in choices:
        if given not in options:
            raise ValueError(f"heatmap_chart: {name} must be one of {list(options)}; "
                             f"got {given!r}.")
    for axis, bins, order in (("x", x_bins, x_order), ("y", y_bins, y_order)):
        if bins is None:
            continue
        if not isinstance(bins, int) or bins < 1:
            raise ValueError(f"heatmap_chart: {axis}_bins must be a positive int; "
                             f"got {bins!r}.")
        if order is not None:
            raise ValueError(f"heatmap_chart: {axis}_bins and {axis}_order can't be "
                             "used together (bins are always in numeric order).")
        if shape == "circle":
            raise ValueError("heatmap_chart: shape='circle' needs category axes; "
                             f"remove {axis}_bins.")
        if square_cells:
            raise ValueError("heatmap_chart: square_cells needs category axes; "
                             f"remove {axis}_bins.")
    if color_domain is not None and len(color_domain) != 2:
        raise ValueError(f"heatmap_chart: color_domain must be (start, end); "
                         f"got {color_domain!r}.")
    if not 0 <= cell_padding < 1:
        raise ValueError(f"heatmap_chart: cell_padding must be in [0, 1); "
                         f"got {cell_padding!r}.")


class _AxisInfo:
    """
    What an axis is like once the data is prepared: categories (with their order) or numeric
    bins (with their domain and width).
    """

    def __init__(self, order: list | None = None, domain: list | None = None,
                 step: float | None = None) -> None:
        self.order = order  # categories, in order (discrete axis)
        self.domain = domain  # [start, end] of the axis (with bins)
        self.step = step  # width of each bin (with bins)

    @property
    def binned(self) -> bool:
        return self.domain is not None


def _prepare(
    df: pd.DataFrame,
    x: str,
    y: str,
    value: str | None,
    aggregate: Aggregate,
    x_bins: int | None,
    y_bins: int | None,
    x_order: list | None,
    y_order: list | None,
    label: str | None,
    tooltip_fields: list[str] | None,
    date_format: str,
    cell_padding: float,
) -> tuple[pd.DataFrame, _AxisInfo, _AxisInfo]:
    """
    One row per cell with a value: sorted categories or rows grouped into bins, rows
    aggregated by (x, y) and, with bins, the start, end, center and text of each bin.
    """
    extra = [c for c in dict.fromkeys([label, *(tooltip_fields or [])])
             if c is not None and c not in (x, y, value)]
    cols = list(dict.fromkeys(c for c in [x, y, value, *extra] if c is not None))
    data = df[cols].copy()

    if value is not None:
        data[_VALUE] = pd.to_numeric(data[value], errors="coerce").astype(float)
        data = data.dropna(subset=[_VALUE])
        if value not in extra:
            data = data.drop(columns=value)

    axes = {}
    for col, bins, order in ((x, x_bins, x_order), (y, y_bins, y_order)):
        if bins is None:
            data[col], axis_order = _discrete(data[col], order, date_format)
            data = data[data[col].isin(axis_order)]
            axes[col] = _AxisInfo(order=axis_order)
        else:
            data[col] = pd.to_numeric(data[col], errors="coerce").astype(float)
            data = data.dropna(subset=[col])
            data[col], domain, step = _bin(data[col], bins)
            axes[col] = _AxisInfo(domain=domain, step=step)

    data = _aggregate(data, [x, y], value, aggregate, extra)

    for col, (start, end, mid, text) in ((x, (_X0, _X1, _X_MID, _X_LABEL)),
                                         (y, (_Y0, _Y1, _Y_MID, _Y_LABEL))):
        info = axes[col]
        if not info.binned:
            continue
        # Each cell covers its bin minus the gap (cell_padding) split between both sides; the text
        # goes at the center and the tooltip shows the full bin
        gap = info.step * cell_padding / 2
        data[start] = data[col] + gap
        data[end] = data[col] + info.step - gap
        data[mid] = data[col] + info.step / 2
        fmt = bin_format(info.step)
        data[text] = [
            f"{format_value(v, fmt)} – {format_value(v + info.step, fmt)}"
            for v in data[col]
        ]
    return data.reset_index(drop=True), axes[x], axes[y]


def _is_number(values: pd.Series) -> bool:
    """Numeric column (booleans don't count: they are categories)."""
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)


def _discrete(
    values: pd.Series, order: list | None, date_format: str,
) -> tuple[pd.Series, list]:
    """
    Column of a category axis and its order. Dates are converted to text with date_format
    (sorted from oldest to newest).
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        dates = values.dropna().drop_duplicates().sort_values()
        default = list(dict.fromkeys(dates.dt.strftime(date_format)))
        values = values.dt.strftime(date_format).astype(object)
    elif isinstance(values.dtype, pd.CategoricalDtype):
        default = values.cat.categories.tolist()
        values = values.astype(object)
    elif _is_number(values):
        default = sorted(values.dropna().unique().tolist())
        values = values.astype(object)
    else:
        default = pd.unique(values.dropna()).tolist()
    if order is not None:
        default = list(dict.fromkeys(order))
    values = values.where(values.notna(), None)
    return values, [_native(v) for v in default]


def _native(v):
    """Numpy scalar -> Python type (the Vega-Lite spec is JSON)."""
    return v.item() if isinstance(v, np.generic) else v


def _bin(values: pd.Series, max_bins: int) -> tuple[pd.Series, list[float], float]:
    """
    Groups a numeric column into ~max_bins bins of equal width with round limits. Returns the
    start of the bin of each row, the axis domain [start, end] and the width. As in
    numpy.histogram, the last bin includes its upper limit (the maximum falls inside).
    """
    if values.empty:
        return values, [0.0, 1.0], 1.0
    low, high = float(values.min()), float(values.max())
    step, start, count = bin_layout(low, high, max_bins)
    index = bin_index(values.to_numpy(dtype=float), start, step, count)
    starts = pd.Series(start + index * step, index=values.index).round(10)
    return starts, [round(start, 10), round(start + count * step, 10)], step


def _aggregate(
    data: pd.DataFrame,
    keys: list[str],
    value: str | None,
    aggregate: Aggregate,
    extra: list[str],
) -> pd.DataFrame:
    """
    One row per cell: the aggregated value (or the number of rows if there is no `value`)
    and, from the extra columns (label, tooltip_fields), the first row of the cell.
    """
    grouped = data.groupby(keys, sort=False, dropna=True, observed=True)
    if value is None or aggregate == "count":
        out = grouped.size().astype(float).rename(_VALUE).to_frame()
    else:
        out = grouped[_VALUE].agg(aggregate).to_frame()
    if extra:
        out = out.join(grouped[extra].first())
    return out.reset_index()


def _resolve_scheme(
    scheme: HeatmapColorScheme,
    values: pd.Series,
    midpoint: float,
    domain: ColorDomain | None,
) -> str:
    """Final palette: "auto" picks diverging if the values cross `midpoint`."""
    if scheme != "auto":
        return scheme
    low, high = (domain or (None, None))
    low = values.min() if low is None else low
    high = values.max() if high is None else high
    if pd.isna(low) or pd.isna(high):
        return "sequential"
    return "diverging" if low < midpoint < high else "sequential"


def _color_scale(
    scheme: str,
    midpoint: float,
    domain: ColorDomain | None,
    palette: Palette | None,
    reverse: bool,
) -> alt.Scale:
    """
    Color scale: the colors of `palette` or the theme's (core.theme.palette_scale) and, if it
    is diverging, the center at `midpoint` (domainMid).
    """
    diverging = scheme == "diverging"
    kwargs = palette_scale(palette, diverging=diverging, reverse=reverse)
    if diverging:
        kwargs["domainMid"] = midpoint
    if domain is not None:
        start, end = domain
        if start is not None and end is not None:
            kwargs["domain"] = [start, end]
        elif start is not None:
            kwargs["domainMin"] = start
        elif end is not None:
            kwargs["domainMax"] = end
        kwargs["clamp"] = True
    return alt.Scale(**kwargs)


def _legend(
    show: bool, position: LegendPosition, number_format: str | None,
) -> alt.Legend | None:
    """
    Color legend: a vertical gradient at the sides, horizontal at the top and bottom. None = no
    legend.

    The length of the vertical gradient is the height of the data area minus the legend title. By
    default Vega-Lite gives it the full height (up to 200 px) without counting the title, and
    in short charts the legend overflows at the bottom and Streamlit cuts it off. It is
    computed in Vega (`height` signal) and not in Python because the data area is not the
    chart's `height`: in Streamlit (autosize "fit") that height includes the axes, and in
    full screen it changes. The horizontal one is a fraction of the width.
    """
    if not show:
        return None
    kwargs = {"format": number_format} if number_format else {}
    room = f"height - {_LEGEND_TITLE_SPACE}"
    if is_horizontal(position):
        room = f"width * {GRADIENT_WIDTH_SHARE}"
        kwargs.update(SPACED_LABELS)
    length = alt.expr(f"clamp({room}, {_GRADIENT_MIN}, {_GRADIENT_MAX})")
    return alt.Legend(orient=position, gradientLength=length, **kwargs)


def _axis(show: bool, title: str | None, info: _AxisInfo, **kwargs) -> alt.Axis:
    """
    Axis of a heatmap: no grid, no ticks and no domain line (the cells already mark the
    positions). When hidden, the labels and the title are turned off instead of using
    axis=None (which in layers fails when merging the axes, see core.value_axis).

    On category axes labelFlush is turned off: the Streamlit theme enables it on all the
    axes, and Vega decides which label to push to the edge by looking at the start of each
    band, not its center. As the bands have no outer margin, the first one starts right at
    the edge and its label ended up aligned to the left (x axis) or downwards (y axis),
    off-center from its cell.
    """
    kwargs.update(grid=False, ticks=False, domain=False, labelOverlap=True)
    if info.binned:
        # Numeric axis: labels are not cut (number labels are short)
        kwargs.pop("labelLimit", None)
    else:
        kwargs["labelFlush"] = False
    if not show:
        kwargs.update(labels=False, title=None)
    return alt.Axis(**kwargs)


def _position(
    channel: str,
    field: str,
    info: _AxisInfo,
    title: str | None,
    cell_padding: float,
    shape: str,
    square: "_Square | None",
    axis: alt.Axis,
) -> tuple:
    """
    Encoding of an axis: (cell channel, x2/y2 channel or None, text channel).

    Categories: band scale (also with circles, which would otherwise have a point scale
    without a width) with the gap between cells and, with square cells, the range shortened
    and centered. Bins: numeric scale from the start to the end of the range; each cell goes
    from its start to its end (x/x2) and the text, to the center.
    """
    enc = alt.X if channel == "x" else alt.Y
    enc2 = alt.X2 if channel == "x" else alt.Y2
    if not info.binned:
        band = square.band_range(channel) if square else {}
        scale = alt.Scale(type="band", domain=info.order, paddingInner=cell_padding,
                          paddingOuter=0, **band)
        cell = enc(field=escape_field(field), type="nominal", title=title, axis=axis,
                   scale=scale)
        return cell, None, cell
    start, end, mid = (_X0, _X1, _X_MID) if channel == "x" else (_Y0, _Y1, _Y_MID)
    scale = alt.Scale(domain=info.domain, nice=False, zero=False)
    cell = enc(field=start, type="quantitative", title=title, axis=axis, scale=scale)
    text = enc(field=mid, type="quantitative", title=title, axis=axis, scale=scale)
    return cell, enc2(field=end), text


def _axis_room(order: list, title: str | None, limit: int, angle: float) -> int:
    """
    Estimated px that an axis takes, measured away from the cells: the gap, its longest label and
    the title. `limit`: maximum length of a label. `angle`: degrees between the text of the labels
    and that direction (0 = y axis, 90 = horizontal labels of an x axis).
    """
    length = min(limit, _AXIS_CHAR * max(len(str(v)) for v in order))
    turn = math.radians(angle)
    labels = length * abs(math.cos(turn)) + _AXIS_LINE * abs(math.sin(turn))
    return round(_AXIS_GAP + labels + (_AXIS_TITLE if title else 0))


@dataclass
class _Square:
    """
    Place of the matrix with square cells, in Vega expressions. The side of the cell is the one
    that fits on both axes (the smaller one), so the bands of one of them don't fill the area: its
    range is shortened to the size of the matrix, which is centered in the leftover space.
    Otherwise the bands would fill the area and the gap would be spread between the cells.

    It is computed in Vega (`width` and `height` signals) and not in Python because with
    width="container" the width isn't known until it is drawn.

    x_room, y_room : px that the matrix always leaves inside the area for each axis: the x axis,
        above or below it (x_axis_position), and the y axis, on its left. The axes move with the
        matrix, and Vega (autosize "fit") discounts what sticks out of the area only once, with a
        provisional size: if that amount depended on the size, the axis titles and the legend
        would be cut in the containers where the margin of the matrix is narrower than the axis.
    """

    columns: int
    rows: int
    cell_padding: float
    x_axis_position: AxisPosition
    x_room: int
    y_room: int

    def _steps(self, channel: str) -> float:
        """
        Length of an axis in band steps: n cells take n - cell_padding (the gap is a fraction of
        the step and the ends don't have it).
        """
        return round((self.columns if channel == "x" else self.rows) - self.cell_padding, 10)

    def _room(self, channel: str) -> str:
        """Px reserved in the width (channel "x", for the y axis) or in the height."""
        size, room = ("width", self.y_room) if channel == "x" else ("height", self.x_room)
        return f"min({room}, {size} * {_AXIS_SHARE})"

    def _span(self, channel: str) -> str:
        """Length (px) of the matrix on an axis."""
        side = (f"min((width - {self._room('x')}) / {self._steps('x')}, "
                f"(height - {self._room('y')}) / {self._steps('y')})")
        return f"{side} * {self._steps(channel)}"

    def _margin(self, channel: str) -> str:
        """
        Margin (px) of the matrix on the side of the area where the other axis goes: the left one
        (channel "x") or the one of the x axis (channel "y").
        """
        size = "width" if channel == "x" else "height"
        return f"max({self._room(channel)}, ({size} - {self._span(channel)}) / 2)"

    def band_range(self, channel: str) -> dict:
        """rangeMin / rangeMax of the band scale of an axis."""
        margin, span = self._margin(channel), self._span(channel)
        if channel == "y" and self.x_axis_position == "bottom":
            start, end = f"height - {margin} - {span}", f"height - {margin}"
        else:
            start, end = margin, f"{margin} + {span}"
        return {"rangeMin": alt.expr(start), "rangeMax": alt.expr(end)}

    def offset(self, channel: str) -> dict:
        """
        Moves an axis to the edge of the matrix; otherwise it would stay at the edge of the area,
        far from the cells.
        """
        return {"offset": alt.expr(f"-{self._margin('y' if channel == 'x' else 'x')}")}


def _circle_size() -> alt.ExprRef:
    """
    Area of the circles (px²): the circle inscribed in the cell, whose diameter is the
    shortest side of the band. Vega computes the bandwidth when drawing, so it adapts to the
    width of the container.
    """
    return alt.expr("PI / 4 * pow(min(bandwidth('x'), bandwidth('y')), 2)")


def _tooltip(
    x: str,
    y: str,
    value: str | None,
    value_title: str,
    label: str | None,
    x_info: _AxisInfo,
    y_info: _AxisInfo,
    x_title: str | None,
    y_title: str | None,
    value_format: str,
    tooltip_fields: list[str] | None,
) -> list[alt.Tooltip]:
    """Cell tooltip: label, x, y (the bin, with bins) and the value."""
    tooltip = []
    if label:
        tooltip.append(alt.Tooltip(field=escape_field(label), type="nominal", title=label))
    for col, info, text, axis_title in ((x, x_info, _X_LABEL, x_title),
                                         (y, y_info, _Y_LABEL, y_title)):
        field = text if info.binned else escape_field(col)
        tooltip.append(alt.Tooltip(field=field, type="nominal", title=axis_title or col))
    tooltip.append(alt.Tooltip(field=_VALUE, type="quantitative",
                               title=value_title or "Value", format=value_format))
    seen = {x, y, value, label}  # the value is already there (as _VALUE)
    extra = [escape_field(f) for f in (tooltip_fields or []) if f not in seen]
    return build_tooltip(tooltip, extra)
