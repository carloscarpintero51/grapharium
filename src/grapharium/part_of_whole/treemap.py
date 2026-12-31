"""
Treemap: how a total is split among categories, as nested rectangles whose area is
proportional to the value. With `series`, the categories are grouped (two levels): each group
takes a block in the color of its series and its categories share that block.

The position of each rectangle is computed in Python (Vega-Lite has no treemap layout), on a
canvas of `width × height` px:

- "squarify" (Bruls, Huizing and van Wijk, 2000): rectangles as square as possible, the large
  ones at the top left. It is the classic treemap.
- "slice_dice": columns (one per group, with a width set by its total) split into rows (one
  per category). With two levels it is a mosaic; it keeps the order and is easier to compare
  within each column.

With width="container" the real width isn't known in Python: _CONTAINER_WIDTH is assumed and
Vega stretches the canvas to the width of the container (the rectangles widen a little, the
area is still proportional to the value). For that reason, and because Streamlit can change
the height (st.altair_chart(..., height=...)), whether the labels fit is decided in Vega with
the real width and height (`width` and `height` signals), not in pandas.

Layers, from bottom to top: rectangles (color, tooltip, hover, click and legend), name of each
category and its value (show_labels).

With legend_zoom, each row appears twice: with its position in the full treemap and with the
one it has when its group is alone, spread over the whole canvas (_ZOOM). The layers filter
one or the other depending on whether a group is chosen in the legend: this way the zoom
recomputes the layout of the group (well-proportioned rectangles, labels that now fit) without
transforms in Vega. That's why the legend picks a single group (core.legend_selection with
multi=False): the layout of several groups together isn't computed.
"""

from typing import Literal

import altair as alt
import pandas as pd

from grapharium.core import (
    NO_PADDING,
    ChartWidth,
    Palette,
    ValueFormat,
    add_params,
    approx_text_len,
    build_tooltip,
    click_selection,
    escape_field,
    finalize,
    hover_selection,
    legend_selection,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.core.theme import palette_scale
from grapharium.distribution import _bars as b

TreemapLayout = Literal["squarify", "slice_dice"]
_LAYOUTS = ("squarify", "slice_dice")

# Assumed width (px) with width="container": that of Streamlit's centered column
_CONTAINER_WIDTH = 700

# Labels (px)
_LABEL_SIZE = 12
_LINE = 15  # height of a line of text
_PAD = 6  # margin of the text from the edge of the rectangle
_CHAR = 7  # average width of a character at 12 px (to estimate if the text fits)
_MIN_NAME_CHARS = 3  # the name is written if at least 3 letters fit (and cut with "…")

# Internal columns (prefixed so they don't clash with the user's)
_ID = "_gph_id"  # identifier of each rectangle (for the hover)
_X0, _X1 = "_gph_x0", "_gph_x1"  # left and right edges (canvas px)
_Y0, _Y1 = "_gph_y0", "_gph_y1"  # top and bottom edges (canvas px)
_SHARE = "_gph_share"  # share of the total
_GROUP_SHARE = "_gph_group_share"  # share of the total of its group
_VALUE_W = "_gph_value_w"  # estimated width of the formatted value (px)
_ZOOM = "_gph_zoom"  # with legend_zoom: True in the copy with the group alone on the canvas

# Fixed name of the legend selection with legend_zoom (see core.legend_selection)
_LEGEND_PARAM = "gph_treemap_legend"
# No group chosen in the legend (the full treemap is shown)
_NO_LEGEND = f"length(data('{_LEGEND_PARAM}_store')) == 0"

Rect = tuple[float, float, float, float]  # (x0, y0, x1, y1)


def treemap_chart(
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
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    layout: TreemapLayout = "squarify",
    sort: bool = True,
    show_labels: bool = True,
    show_values: bool = True,
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    legend_highlight: bool = True,
    legend_zoom: bool = False,
    gap: int = 2,
    corner_radius: int = 4,
    palette: Palette | None = None,
    reverse_palette: bool = False,
) -> alt.LayerChart:
    """
    Treemap: one rectangle per category with an area proportional to its value, grouped by series
    (one color per series) if `series` is passed.

    It answers "what part of the total is each category (and each group)?" when there are too many
    categories for a donut. Hovering highlights the rectangle and the tooltip gives its value and
    its share of the total and of its group. No axes, no zoom/pan (the positions are not a data
    scale) and no value axis.

    Parameters
    ----------
    df : DataFrame in long format (one row per category, or per series and category). It is not
        modified.
    x : column with the categories (one rectangle per value; within its series if there is a
        `series`). It is shown, and returned in the selection, as text.
    y : numeric column with the value (the area of the rectangle). Repeated rows (same series and
        category) are added up. Values <= 0 and NaN are dropped: they have no area.
    series : column with the group of each category (first level of the hierarchy). Each group
        takes a contiguous block in a color of the categorical palette, with a legend. None =
        a single level, all in the first color and without a legend.
    width : "container" fits the container; an int sets the width in px. With "container" the
        layout is computed for 700 px and stretched to the real width.
    height : height in px (of the rectangle area; the legend goes separately, outside).
    title : chart title (None = no title).
    x_title : name of the categories in the tooltip. None = the name of the column.
    y_title : name of the value in the tooltip. None = the name of the column.
    value_format : d3 format of the value in the tooltip and the labels.
    tooltip_fields : extra columns in the tooltip (the first value of each category is taken).
    selection_name : name of the click selection (per rectangle). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{series: value, x: value}] (only x if there is no
        `series`). None = no selection.
    layout : "squarify" (almost square rectangles; the classic treemap) or "slice_dice" (one
        column per group split into rows, like a mosaic; without `series`, one column per
        category).
    sort : sorts groups and categories from largest to smallest (the large ones at the top left;
        the legend follows that order). False = order of appearance in `df` (with "squarify" the
        rectangles come out more elongated).
    show_labels : writes the name of each category at the top left of its rectangle, if it fits
        (long names are cut with "…").
    show_values : with show_labels, also writes the value below the name, if it fits.
    show_legend : shows the color legend (only with `series`).
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right".
    legend_highlight : clicking the legend highlights that series and dims the others (shift+click
        for several; double click clears). Only with `series` and the legend.
    legend_zoom : clicking the legend leaves only that group, which takes the whole canvas with its
        layout recomputed (like opening the block): useful to read the small categories of a group,
        which have no label in the full treemap. A second click on the same group or a click on an
        empty space (the gap between rectangles, the legend background) goes back to the full
        treemap; a click on another group jumps to it. One group at a time (shift+click doesn't
        add). The tooltip keeps the share of the total. Only with `series` and the legend; it
        replaces legend_highlight.
    gap : separation between rectangles (px).
    corner_radius : radius of the corners of the rectangles (px). 0 = square corners.
    palette : custom colors instead of the theme's categorical palette: a Vega scheme by name
        ("tableau10", "set2", "dark2"...) or a list of CSS colors, one per group of `series` in
        order (cycling if there are more); without `series`, all the rectangles get the first one.
        A custom palette looks the same in Streamlit's light and dark modes. None = the theme's (in
        Streamlit, the one in config.toml).
        A dict {series: color} sets the color of each series, whatever their order (the missing
        ones, in gray).
    reverse_palette : reverses the order of the colors (of the custom palette or the theme's).
    """
    check_legend_position("treemap_chart", legend_position)
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    _validate(layout, gap, corner_radius)
    canvas_w = width if isinstance(width, int) else _CONTAINER_WIDTH
    data, series_order = _prepare(df, x, y, series, sort)
    palette_kwargs = palette_scale(palette, diverging=False, reverse=reverse_palette,
                                   domain=series_order)
    _place(data, x, y, layout, bool(series), canvas_w, height)
    legend_zoom = bool(legend_zoom and series and show_legend)
    if legend_zoom:
        data = _with_zoom(data, y, layout, canvas_w, height)
    data[_VALUE_W] = data[y].map(lambda v: approx_text_len(v, value_format)) * _CHAR
    if tooltip_fields:
        data = _merge_tooltip_fields(data, df, x, series, tooltip_fields)

    keys = [escape_field(series), escape_field(x)] if series else [escape_field(x)]
    hover = hover_selection(_ID, nearest=False)
    click = click_selection(selection_name, keys)
    if legend_zoom:
        # Fixed name: the filter of each layer names its store in an expression
        legend = legend_selection(b.SERIES, _LEGEND_PARAM, multi=False)
    elif series and show_legend and legend_highlight:
        legend = alt.selection_point(fields=[b.SERIES], bind="legend")
    else:
        legend = None
    # With legend_zoom the legend doesn't dim: it changes what is shown
    opacity = b.bar_opacity(hover, click, None if legend_zoom else legend)
    tooltip = _tooltip(x, y, series, x_title, y_title, value_format, tooltip_fields)

    # Canvas in px: x from 0 to canvas_w; y from 0 (top) to height (bottom)
    position = {
        "x": alt.X(f"{_X0}:Q", axis=None, scale=_canvas_scale(canvas_w)),
        "y": alt.Y(f"{_Y0}:Q", axis=None, scale=_canvas_scale(height, reverse=True)),
    }
    # With legend_zoom, fixed domain: otherwise, the legend would keep only the chosen group
    color = b.color_encoding(series_order, legend=bool(series) and show_legend,
                             fixed_domain=legend_zoom, palette=palette_kwargs,
                             legend_position=legend_position)

    def by_legend(chart: alt.Chart) -> alt.Chart:
        """
        With legend_zoom, the layer keeps the full treemap (no group chosen) or the copy of
        the chosen group over the whole canvas.
        """
        if not legend_zoom:
            return chart
        return chart.transform_filter(
            f"datum['{_ZOOM}'] ? !({_NO_LEGEND}) : {_NO_LEGEND}"
        ).transform_filter(legend)

    # 1. Rectangles. The separation is subtracted in px (xOffset...) so it is the same at any
    #    container width.
    half = gap / 2
    rects = by_legend(alt.Chart(data)).mark_rect(
        cornerRadius=corner_radius, xOffset=half, x2Offset=-half, yOffset=half,
        y2Offset=-half,
    ).encode(
        x2=alt.X2(_X1), y2=alt.Y2(_Y1), color=color, opacity=opacity, tooltip=tooltip,
        **position,
    )
    layers = [add_params(rects, hover, click, legend)]

    # 2. Name (bold) and value below, at the top left. Light or dark according to the real color
    #    of the rectangle, which Vega reads from the scale (in Streamlit the palette comes from
    #    config.toml).
    if show_labels:
        on_light = (
            f"luminance(scale('color', datum['{b.SERIES}'])) > {theme.DARK_TEXT_LUMINANCE}"
        )
        text_color = (
            alt.when(on_light).then(alt.value(theme.TEXT_ON_LIGHT_FILL))
            .otherwise(alt.value(theme.TEXT_ON_DARK_FILL))
        )
        # Available width in real px (that of the container): cuts the text with "…"
        limit = alt.ExprRef(
            f"max(0, scale('x', datum['{_X1}']) - scale('x', datum['{_X0}'])"
            f" - {gap + 2 * _PAD})"
        )
        text = {"align": "left", "baseline": "top", "fontSize": _LABEL_SIZE,
                "dx": half + _PAD, "limit": limit}
        labels = by_legend(alt.Chart(data)).encode(
            color=text_color, opacity=opacity, tooltip=tooltip, **position,
        )
        fits_name = _fits(canvas_w, height, gap, _LINE, str(_MIN_NAME_CHARS * _CHAR))
        layers.append(
            labels.transform_filter(fits_name)
            .mark_text(fontWeight="bold", dy=half + _PAD, **text)
            .encode(text=alt.Text(f"{escape_field(x)}:N"))
        )
        if show_values:
            fits_value = _fits(canvas_w, height, gap, 2 * _LINE, f"datum['{_VALUE_W}']")
            layers.append(
                labels.transform_filter(fits_value)
                .mark_text(dy=half + _PAD + _LINE, **text)
                .encode(text=alt.Text(f"{escape_field(y)}:Q", format=value_format))
            )

    return finalize(alt.layer(*layers), width=width, height=height, title=title,
                    padding=NO_PADDING)


def _validate(layout: str, gap: float, corner_radius: float) -> None:
    if layout not in _LAYOUTS:
        raise ValueError(f"layout must be one of {list(_LAYOUTS)}, got {layout!r}")
    if gap < 0:
        raise ValueError(f"gap must be >= 0, got {gap!r}")
    if corner_radius < 0:
        raise ValueError(f"corner_radius must be >= 0, got {corner_radius!r}")


def _prepare(
    df: pd.DataFrame, x: str, y: str, series: str | None, sort: bool,
) -> tuple[pd.DataFrame, list]:
    """
    One row per (series, category) with a value > 0, sorted by group and within the group (from
    largest to smallest with `sort`; otherwise, in order of appearance). Also returns the order of
    the series.
    """
    keys = [series, x] if series else [x]
    data = df[[*keys, y]].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna()
    data = data[data[y] > 0]
    for key in keys:
        data[key] = data[key].astype(str)
    data = data.groupby(keys, sort=False, as_index=False)[y].sum()
    data[b.SERIES] = data[series] if series else str(y)

    totals = data.groupby(b.SERIES, sort=False)[y].sum()
    if sort:
        totals = totals.sort_values(ascending=False, kind="stable")
    series_order = totals.index.tolist()

    data[b.ORDER] = data[b.SERIES].map({s: i for i, s in enumerate(series_order)})
    if sort:
        data = data.sort_values([b.ORDER, y], ascending=[True, False], kind="stable")
    else:
        data = data.sort_values(b.ORDER, kind="stable")
    data = data.reset_index(drop=True)
    data[_ID] = range(len(data))
    return data, series_order


def _place(
    data: pd.DataFrame,
    x: str,
    y: str,
    layout: str,
    nested: bool,
    canvas_w: float,
    canvas_h: float,
) -> None:
    """
    Adds to `data` (output of _prepare) the edges of each rectangle on the canvas and its share of
    the total and of its group. First the canvas is split among the groups and then each group
    among its categories.
    """
    total = data[y].sum()
    group_total = data.groupby(b.SERIES, sort=False)[y].transform("sum")
    data[_SHARE] = data[y] / total if total else 0.0
    data[_GROUP_SHARE] = data[y] / group_total

    groups = data.groupby(b.SERIES, sort=False)[y]
    canvas = (0.0, 0.0, float(canvas_w), float(canvas_h))
    # slice_dice: groups in columns and categories in rows; without groups, columns
    group_rects = _split(groups.sum().tolist(), canvas, layout, columns=True)
    rects: list[Rect] = []
    for (_, values), rect in zip(groups, group_rects):
        rects += _split(values.tolist(), rect, layout, columns=not nested)
    bounds = pd.DataFrame(rects, columns=[_X0, _Y0, _X1, _Y1], index=data.index)
    data[[_X0, _Y0, _X1, _Y1]] = bounds if len(data) else 0.0


def _with_zoom(
    data: pd.DataFrame, y: str, layout: str, canvas_w: float, canvas_h: float,
) -> pd.DataFrame:
    """
    Returns `data` (output of _place) plus a copy (_ZOOM = True) with each group spread alone over
    the whole canvas, with the same layout as inside the treemap.
    """
    zoom = data.copy()
    canvas = (0.0, 0.0, float(canvas_w), float(canvas_h))
    rects: list[Rect] = []
    for _, values in zoom.groupby(b.SERIES, sort=False)[y]:
        rects += _split(values.tolist(), canvas, layout, columns=False)
    if len(zoom):
        zoom[[_X0, _Y0, _X1, _Y1]] = pd.DataFrame(
            rects, columns=[_X0, _Y0, _X1, _Y1], index=zoom.index,
        )
    return pd.concat([data.assign(**{_ZOOM: False}), zoom.assign(**{_ZOOM: True})],
                     ignore_index=True)


def _split(values: list[float], rect: Rect, layout: str, columns: bool) -> list[Rect]:
    """Splits `rect` among `values` (> 0) with the chosen layout, in the same order."""
    if layout == "squarify":
        return _squarify(values, rect)
    return _slice(values, rect, columns)


def _slice(values: list[float], rect: Rect, columns: bool) -> list[Rect]:
    """Strips proportional to each value: columns (from left to right) or rows (from top to
    bottom)."""
    x0, y0, x1, y1 = rect
    total = sum(values)
    out, start = [], 0.0
    for v in values:
        end = start + v / total
        if columns:
            out.append((x0 + (x1 - x0) * start, y0, x0 + (x1 - x0) * end, y1))
        else:
            out.append((x0, y0 + (y1 - y0) * start, x1, y0 + (y1 - y0) * end))
        start = end
    return out


def _squarify(values: list[float], rect: Rect) -> list[Rect]:
    """
    Squarified layout: it fills rows along the short side of the free space and adds rectangles to
    the row as long as that improves the worst aspect ratio (the most elongated one). It works best
    with the values from largest to smallest.
    """
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    total = sum(values)
    if not values or total <= 0 or w <= 0 or h <= 0:
        return [(x0, y0, x0, y0) for _ in values]
    areas = [v * w * h / total for v in values]

    out: list[Rect] = []
    i = 0
    while i < len(areas):
        side = min(w, h)
        row = [areas[i]]
        i += 1
        while i < len(areas) and _worst(row + [areas[i]], side) <= _worst(row, side):
            row.append(areas[i])
            i += 1
        row_area = sum(row)
        if i == len(areas):  # the last row fills everything that is left (no rounding error)
            thick = w if w >= h else h
        else:
            thick = row_area / side
        if w >= h:  # vertical row against the left
            pos = y0
            for a in row:
                out.append((x0, pos, x0 + thick, pos + a / row_area * h))
                pos += a / row_area * h
            x0, w = x0 + thick, w - thick
        else:  # horizontal row against the top
            pos = x0
            for a in row:
                out.append((pos, y0, pos + a / row_area * w, y0 + thick))
                pos += a / row_area * w
            y0, h = y0 + thick, h - thick
    return out


def _worst(row: list[float], side: float) -> float:
    """Worst aspect ratio (>= 1) of a row of areas `row` along `side`."""
    s = sum(row)
    return max(max(side * side * a / (s * s), (s * s) / (side * side * a)) for a in row)


def _fits(canvas_w: float, canvas_h: float, gap: float, text_h: float, text_w: str) -> str:
    """
    Vega expression: the rectangle, measured in real px (`width` and `height` signals, which
    Streamlit or the container can change), leaves room for a text `text_h` px high and `text_w` px
    wide (expression). The width of the text is an estimate: if it doesn't fit in the end, it is
    cut with "…".
    """
    w = f"(datum['{_X1}'] - datum['{_X0}']) * width / {max(canvas_w, 1)}"
    h = f"(datum['{_Y1}'] - datum['{_Y0}']) * height / {max(canvas_h, 1)}"
    return f"{h} - {gap + _PAD} >= {text_h} && {w} - {gap + 2 * _PAD} >= {text_w}"


def _merge_tooltip_fields(
    data: pd.DataFrame, df: pd.DataFrame, x: str, series: str | None, fields: list[str],
) -> pd.DataFrame:
    """Adds the extra tooltip columns: the first value of each (series, x)."""
    keys = [series, x] if series else [x]
    extra_cols = [f for f in dict.fromkeys(fields) if f not in data.columns]
    if not extra_cols:
        return data
    extra = df[[*keys, *extra_cols]].dropna(subset=keys).copy()
    for key in keys:
        extra[key] = extra[key].astype(str)
    return data.merge(extra.drop_duplicates(subset=keys), on=keys, how="left")


def _canvas_scale(size: float, reverse: bool = False) -> alt.Scale:
    """Linear scale of the canvas: from 0 to `size` px, without rounding or forcing 0."""
    return alt.Scale(domain=[0, max(size, 1)], nice=False, zero=False, reverse=reverse)


def _tooltip(
    x: str,
    y: str,
    series: str | None,
    x_title: str | None,
    y_title: str | None,
    value_format: str,
    tooltip_fields: list[str] | None,
) -> list[alt.Tooltip]:
    """Series, category, value and its share of the total (and of its group, with series)."""
    tooltip = [alt.Tooltip(f"{escape_field(series)}:N", title=series)] if series else []
    tooltip += [
        alt.Tooltip(f"{escape_field(x)}:N", title=x_title or x),
        alt.Tooltip(f"{escape_field(y)}:Q", title=y_title or y, format=value_format),
        alt.Tooltip(f"{_SHARE}:Q", title="Share of total", format=".1%"),
    ]
    if series:
        tooltip.append(alt.Tooltip(f"{_GROUP_SHARE}:Q", title="Share of group",
                                   format=".1%"))
    extra = [escape_field(f) for f in tooltip_fields or []]
    return build_tooltip(tooltip, extra)
