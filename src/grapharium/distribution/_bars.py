"""
Shared pieces of the bar charts by series (stacked and grouped).

Both share: long data preparation, tooltip per column (the value of x and of each
series), an invisible strip that receives hover/click/tooltip, legend highlighting and
the same opacity logic. Private module: not re-exported.

Orientation: the code talks about the "category axis" (column x) and the "value axis"
(column y). In vertical charts they are the x and y channels of Vega-Lite; in horizontal
charts, the other way round. bar_encoding, end_corners and end_label do that translation
in a single place.
"""

from collections.abc import Callable, Sequence
from dataclasses import replace

import altair as alt
import pandas as pd

from grapharium.core import (
    Orientation,
    RefLine,
    add_params,
    approx_text_len,
    build_tooltip,
    click_selection,
    hover_selection,
    ref_line_layers,
    ref_text_room,
    value_axis,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition

# Opacities of the visual feedback
DIM_LEGEND = 0.2  # series not chosen in the legend
DIM_CLICK = 0.35  # columns not selected with a click
DIM_HOVER = 0.6  # columns other than the one under the cursor
RADIUS = 4  # radius of the outer corners of the bars
PADDING = 0.2  # gap between categories (fraction of the step of each one)

# Internal columns (prefixed so they don't clash with the user's)
SERIES = "_gph_series"
ORDER = "_gph_order"
TOTAL = "_gph_total"
YMIN, YMAX = "_gph_ymin", "_gph_ymax"  # hover strip on the value axis
SHOW_LABEL = "_gph_show_label"
Y0, Y1 = "_gph_y0", "_gph_y1"  # start and end of each segment (value axis)
CORNER = "_gph_corner"  # "top" | "bottom" | "none": which corners to round

# Approximate sizes of the labels (fontSize 11), to reserve room for them (label_px).
# Slightly generous: the theme's web font is wider than the fallback one.
LABEL_CHAR_PX = 7  # average width of a character
LABEL_MARGIN_PX = 10  # dx of end_label plus a small margin
LEGEND_GAP = 12  # px between the legend and the reference line texts of its side
LABEL_LINE_PX = 16  # height of the label above the bar, with its dy
LABEL_MAX_FRACTION = 0.5  # cap on the data area that labels can reserve (per side)


def value_col(i: int) -> str:
    """Internal column with the value of series i (for the tooltip per column)."""
    return f"_gph_v{i}"


def x_labels(s: pd.Series, date_format: str) -> pd.Series:
    """Dates -> text with date_format; anything else is left as is."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.strftime(date_format)
    return s


def prepare_long(
    df: pd.DataFrame, x: str, y: str, series: str | None, date_format: str,
) -> tuple[pd.DataFrame, list, list]:
    """
    One row per (x, series), sorted by series, plus the order of x and of the series.

    Drops NaN, adds up repeated rows (same x and series) and keeps the order of
    appearance. Without `series`, all the rows form one series named after `y`.
    """
    cols = [x, y] + ([series] if series else [])
    data = df[cols].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna()
    data[x] = x_labels(data[x], date_format)
    data[SERIES] = data[series].astype(str) if series else y

    order = pd.unique(data[x]).tolist()
    series_order = pd.unique(data[SERIES]).tolist()

    data = data.groupby([x, SERIES], sort=False, as_index=False)[y].sum()
    data[ORDER] = data[SERIES].map({s: i for i, s in enumerate(series_order)})
    data = data.sort_values(ORDER, kind="stable").reset_index(drop=True)
    return data, order, series_order


def stack_segments(data: pd.DataFrame, x: str, value: str) -> pd.DataFrame:
    """
    Adds to `data` (output of prepare_long) the start (Y0) and end (Y1) of each segment
    in the stack of its x, stacking `value` in the order of the series.

    Positives and negatives are stacked separately from 0. CORNER marks the top segment
    of the positive stack ("top") and the bottom one of the negative stack ("bottom") to
    round their corners.
    """
    positive = data[value].clip(lower=0)
    negative = data[value].clip(upper=0)
    pos_end = positive.groupby(data[x]).cumsum()
    neg_end = negative.groupby(data[x]).cumsum()
    is_pos = data[value] >= 0
    data[Y1] = pos_end.where(is_pos, neg_end)
    data[Y0] = (pos_end - positive).where(is_pos, neg_end - negative)

    data[CORNER] = "none"
    last_pos = data[is_pos & (data[value] != 0)].groupby(x, sort=False).tail(1).index
    last_neg = data[~is_pos].groupby(x, sort=False).tail(1).index
    data.loc[last_pos, CORNER] = "top"
    data.loc[last_neg, CORNER] = "bottom"
    return data


def segment_layers(
    data: pd.DataFrame,
    encoding: dict,
    legend: alt.Parameter | None,
    orientation: Orientation,
    radius: float,
    size: dict,
) -> list[alt.Chart]:
    """
    Layers of the stacked segments (output of stack_segments), split by corner to round
    only the ends of each stack (with `radius` px): mark properties can't depend on
    datum. The legend parameter goes only on the first layer. `size`: mark arguments with the
    thickness of the bars (gap_and_size).
    """
    base = alt.Chart(data).encode(**encoding)
    inner = base.transform_filter(alt.datum[CORNER] == "none").mark_bar(**size)
    top = base.transform_filter(alt.datum[CORNER] == "top").mark_bar(
        **end_corners(orientation, positive=True, radius=radius), **size,
    )
    bottom = base.transform_filter(alt.datum[CORNER] == "bottom").mark_bar(
        **end_corners(orientation, positive=False, radius=radius), **size,
    )
    return [add_params(inner, legend), top, bottom]


def prepare_columns(
    data: pd.DataFrame,
    df: pd.DataFrame,
    x: str,
    y: str,
    order: list,
    series_order: list,
    date_format: str,
    tooltip_fields: list[str] | None,
    extent: tuple[float, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    One row per x for the hover layer: the value of each series (_gph_v0, _gph_v1...), the
    total and the vertical strip [extent] that covers the full height of the chart.

    Also returns the wide table (x × series, missing = 0) for the calculations specific
    to each chart.
    """
    wide = data.pivot(index=x, columns=SERIES, values=y)
    wide = wide.reindex(index=order, columns=series_order).fillna(0)
    columns = pd.DataFrame({x: order})
    for i, s in enumerate(series_order):
        columns[value_col(i)] = wide[s].to_numpy()
    columns[TOTAL] = wide.sum(axis=1).to_numpy()
    columns[YMIN], columns[YMAX] = min(extent[0], 0), max(extent[1], 0)

    if tooltip_fields:
        extra = df[[x, *tooltip_fields]].copy()
        extra[x] = x_labels(extra[x], date_format)
        extra = extra.drop_duplicates(subset=x)
        columns = columns.merge(extra, on=x, how="left")
    return columns, wide


def label_px(
    values, value_format: str, orientation: Orientation, gap: float = 0,
) -> float:
    """
    Room (px, along the value axis) taken by the longest label of `values` written next
    to the end of its bar (end_label). 0 = no labels.

    In vertical charts it is the height of one line plus the dy; in horizontal charts,
    the estimated width of the text (characters × LABEL_CHAR_PX) plus the dx. `gap` =
    extra separation between the bar and the label (e.g. the radius of a lollipop's dot).
    """
    values = [float(v) for v in values if pd.notna(v)]
    if not values:
        return 0.0
    if orientation == "vertical":
        return LABEL_LINE_PX + gap
    chars = max(approx_text_len(v, value_format) for v in values)
    return chars * LABEL_CHAR_PX + LABEL_MARGIN_PX + gap


def label_scale(
    orientation: Orientation, high_px: float = 0, low_px: float = 0,
) -> alt.Scale | None:
    """
    Value axis scale that leaves `high_px` px free after the positive end and `low_px`
    before the negative one, for the labels of the longest bars.

    Text takes a fixed number of pixels: a margin in data units (a % of the range) is too
    much in a wide chart and not enough in a narrow one. So the range is shortened (the
    domain is not extended) with an expression on Vega's `width` / `height` signal, the
    real size of the data area (with width="container" or in Streamlit it isn't known when
    the spec is built). The domain still comes from the data, so it also works when the
    legend filters series (legend_zoom). Labels never take more than LABEL_MAX_FRACTION of
    the area. None = no room needed.
    """
    if not high_px and not low_px:
        return None
    size = "height" if orientation == "vertical" else "width"
    cap = f"{size} * {LABEL_MAX_FRACTION}"
    high = f"min({high_px:g}, {cap})"
    low = f"min({low_px:g}, {cap})"
    if orientation == "vertical":
        # Range of y: from bottom (height) to top (0)
        kwargs = {"rangeMax": alt.ExprRef(high)} if high_px else {}
        if low_px:
            kwargs["rangeMin"] = alt.ExprRef(f"height - {low}")
    else:
        kwargs = {"rangeMax": alt.ExprRef(f"width - {high}")} if high_px else {}
        if low_px:
            kwargs["rangeMin"] = alt.ExprRef(low)
    return alt.Scale(**kwargs)


def category_encoding(
    x: str, order: list, title: str | None, orientation: Orientation, gap: float = PADDING,
) -> alt.X | alt.Y:
    """
    Category axis in input order, shared by all the layers. In horizontal charts the
    first category is at the top. `gap`: between categories (fraction of the step of each
    one); hover_layer needs the same one.
    """
    kwargs = {"sort": order, "title": title, "scale": alt.Scale(paddingInner=gap)}
    # With hardly any gap, the first and last bands touch the ends of the axis and Streamlit's
    # theme (labelFlush) would move their labels off the center of the bar
    flush = {} if gap == PADDING else {"labelFlush": False}
    if orientation == "vertical":
        axis = alt.Axis(labelAngle=0, labelLimit=120, labelOverlap=True, **flush)
        return alt.X(f"{x}:N", axis=axis, **kwargs)
    return alt.Y(f"{x}:N", axis=alt.Axis(labelLimit=160, **flush), **kwargs)


def full_band(orientation: Orientation) -> dict:
    """
    Mark argument so that each bar fills its whole band and the gap is only that of the
    scale: Streamlit's theme (bar.discreteBandSize = 0.85) narrows the bars otherwise.
    """
    return {"width" if orientation == "vertical" else "height": alt.RelativeBandSize(1)}


def value_encoding(
    field: str,
    title: str | None,
    axis_format: str | None,
    orientation: Orientation,
    scale: alt.Scale | None = None,
    show_axis: bool = True,
    show_grid: bool = True,
) -> alt.X | alt.Y:
    """
    Value axis with its own format (or Vega's automatic one), an optional scale and
    visible or hidden tick labels / grid (core.value_axis).

    With the range shortened for the labels (label_scale), the axis ends before the edge
    of the data area: the tick labels at the ends are centered (labelFlush=False);
    aligned inwards they would overlap their neighbor.
    """
    axis = value_axis(axis_format, show_axis, show_grid)
    kwargs = {"title": title, "axis": axis}
    if scale is not None:
        kwargs["scale"] = scale
        if scale.rangeMin is not alt.Undefined or scale.rangeMax is not alt.Undefined:
            axis.labelFlush = False
    channel = alt.Y if orientation == "vertical" else alt.X
    return channel(f"{field}:Q", **kwargs)


def bar_encoding(
    orientation: Orientation,
    *,
    category: alt.X | alt.Y,
    value: alt.X | alt.Y | str,
    value2: str | None = None,
    offset: str | None = None,
    offset_order: list | None = None,
    offset_padding: float = 0.1,
) -> dict:
    """
    Bar encoding with the channels of the orientation: category, value, end of the range
    (value2, stacked bars) and offset within the group (offset, grouped bars: spreads the
    bars of each category within its band).
    """
    cat, val = ("x", "y") if orientation == "vertical" else ("y", "x")
    encoding = {cat: category, val: value}
    if value2:
        encoding[f"{val}2"] = value2
    if offset:
        offset_cls = alt.XOffset if orientation == "vertical" else alt.YOffset
        encoding[f"{cat}Offset"] = offset_cls(
            f"{offset}:N", sort=offset_order, scale=alt.Scale(paddingInner=offset_padding),
        )
    return encoding


def check_radius(chart: str, radius: float) -> None:
    """ValueError if corner_radius is not a number >= 0 (px)."""
    if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not radius >= 0:
        raise ValueError(f"{chart}: corner_radius must be >= 0 (px); got {radius!r}.")


def check_gap(chart: str, name: str, gap: float) -> None:
    """ValueError if a gap parameter (`name`) is not a number from 0 to less than 1."""
    if isinstance(gap, bool) or not isinstance(gap, (int, float)) or not 0 <= gap < 1:
        raise ValueError(f"{chart}: {name} must be from 0 to less than 1; got {gap!r}.")


def gap_and_size(
    chart: str, category_gap: float | None, orientation: Orientation,
) -> tuple[float, dict]:
    """
    Validates `category_gap` and returns the gap of the scale and the mark arguments with the
    thickness of the bars: with None, the usual ones (PADDING, and the thickness of the theme);
    with a value, that gap exactly (full_band).
    """
    if category_gap is None:
        return PADDING, {}
    check_gap(chart, "category_gap", category_gap)
    return category_gap, full_band(orientation)


def end_corners(orientation: Orientation, positive: bool, radius: float = RADIUS) -> dict:
    """
    Radius (`radius` px) of the corners at the end away from 0: top/bottom in vertical
    charts, right/left in horizontal ones. Vega limits it to half the thickness of the
    bar.
    """
    if orientation == "vertical":
        corners = ("TopLeft", "TopRight") if positive else ("BottomLeft", "BottomRight")
    else:
        corners = ("TopRight", "BottomRight") if positive else ("TopLeft", "BottomLeft")
    return {f"cornerRadius{c}": radius for c in corners}


def end_label(orientation: Orientation, positive: bool) -> dict:
    """Position of a label next to the end of the bar, on the outside."""
    if orientation == "vertical":
        return {"dy": -8 if positive else 8}
    return {"dx": 6, "align": "left"} if positive else {"dx": -6, "align": "right"}


def color_encoding(
    series_order: list, legend: bool = True, fixed_domain: bool = False,
    palette: dict | None = None, legend_position: LegendPosition = "top",
    legend_offset: float | None = None,
) -> alt.Color:
    """
    One color per series (the theme's categorical palette), with its legend. Series i
    gets color i of the palette: the domain follows the order of series_order.

    fixed_domain : explicit domain (series_order). Needed when the legend filters the
        data (legend_zoom): otherwise the legend would keep only the chosen series and no
        other could be picked.
    palette : alt.Scale arguments of a custom palette (core.theme.palette_scale).
        None or {} = the theme's palette.
    legend_offset : px from the data area to the legend (ref_legend_offset). None = Vega's.
    """
    offset = {} if legend_offset is None else {"offset": legend_offset}
    scale = dict(palette or {})
    if fixed_domain:
        scale["domain"] = series_order
    return alt.Color(
        f"{SERIES}:N", sort=series_order, title=None,
        legend=(alt.Legend(orient=legend_position, symbolType="circle", **offset)
                if legend else None),
        scale=alt.Scale(**scale) if scale else alt.Undefined,
    )


def ref_layers(
    chart: str,
    ref_lines: Sequence[RefLine | dict] | None,
    value_enc: Callable[[str], alt.X | alt.Y],
    orientation: Orientation,
    values: pd.Series,
    value_format: str,
    *,
    groups: pd.Series | None = None,
    series_colors: dict | None = None,
    clip: bool = False,
    text_outside: bool = True,
) -> tuple[list[alt.Chart], list[alt.Chart]]:
    """
    Reference lines of a chart with a category axis: (rules, texts), always on the value axis
    (vertical in horizontal charts), whatever RefLine.axis is.

    chart : name of the function, for the errors.
    value_enc : encoding of a field on the value axis, with the axis and scale of the bars.
    values : values for the statistics. groups : series of each one; None = the chart doesn't
        accept RefLine.series (ValueError).
    series_colors : color of each series (theme.scale_color). None = gray.
    """
    channel = "x" if orientation == "horizontal" else "y"
    lines = []
    for line in ref_lines or []:
        line = RefLine(**line) if isinstance(line, dict) else line
        if groups is None and line.series is not None:
            raise ValueError(f"{chart}: RefLine.series is not available here; got "
                             f"{line.series!r}. Statistics use the value of the whole bar.")
        lines.append(replace(line, axis=channel))
    return ref_line_layers(
        lines, x_channel=value_enc, y_channel=value_enc, x_kind="Q",
        values=values, x_values=values, groups=groups, series_colors=series_colors,
        value_format=value_format, x_format=value_format, clip=clip, text_outside=text_outside,
    )


def series_colors(series_order: list) -> dict:
    """Color of each series, read from the color scale of the chart (for ref_layers)."""
    return {s: theme.scale_color(s) for s in series_order}


def ref_legend_offset(
    texts: list[alt.Chart], orientation: Orientation, position: LegendPosition,
) -> float | None:
    """
    Offset of the legend (px) so it doesn't cover the texts of the reference lines, which go
    above the data area in horizontal charts and to its right in vertical ones. None = Vega's.
    """
    axis, side = ("x", "top") if orientation == "horizontal" else ("y", "right")
    return ref_text_room(texts, axis) + LEGEND_GAP if texts and position == side else None


def selections(
    x: str, series: str | None, selection_name: str | None, legend_highlight: bool,
) -> tuple[alt.Parameter, alt.Parameter | None, alt.Parameter | None]:
    """Hover and click per column (field x) and legend highlighting (per series)."""
    hover = hover_selection(x, nearest=False)  # nearest doesn't apply to bars
    click = click_selection(selection_name, x)
    legend = (
        alt.selection_point(fields=[SERIES], bind="legend")
        if series and legend_highlight else None
    )
    return hover, click, legend


def bar_opacity(
    hover: alt.Parameter,
    click: alt.Parameter | None,
    legend: alt.Parameter | None,
    full: float = 1.0,
):
    """
    Opacity of the bars: legend > click > hover. For the hover, empty=True makes all the
    columns fully visible when the cursor is not over the chart.

    full : opacity when not dimmed (1 = opaque). Dimmed values scale with it, for marks
        that are already translucent (e.g. the background bar of target_bar_chart).
    """
    opacity = None
    if legend is not None:
        opacity = alt.when(~legend).then(alt.value(DIM_LEGEND * full))
    if click is not None:
        opacity = (opacity.when if opacity else alt.when)(~click).then(
            alt.value(DIM_CLICK * full),
        )
    not_hovered = alt.LogicalNotPredicate(
        **{"not": alt.ParameterPredicate(param=hover.name, empty=True)}
    )
    opacity = (opacity.when if opacity else alt.when)(not_hovered).then(
        alt.value(DIM_HOVER * full),
    )
    return opacity.otherwise(alt.value(full))


def merge_tooltip_fields(
    data: pd.DataFrame, df: pd.DataFrame, x: str, fields: list[str], date_format: str,
) -> pd.DataFrame:
    """
    Adds to `data` (one row per value of `x`, already as text) the extra tooltip columns,
    taking the first value of each x in `df`.
    """
    extra = df[[x, *[f for f in fields if f != x]]].dropna(subset=[x]).copy()
    extra[x] = x_labels(extra[x], date_format).astype(str)
    return data.merge(extra.drop_duplicates(subset=x), on=x, how="left")


def column_tooltip(
    x: str,
    x_title: str | None,
    series: str | None,
    series_order: list,
    value_name: str,
    value_format: str,
    show_total: bool,
    tooltip_fields: list[str] | None,
) -> list[alt.Tooltip]:
    """Tooltip per column: x, the value of each series and optionally the total."""
    tooltip = [alt.Tooltip(f"{x}:N", title=x_title or x)]
    if series:
        tooltip += [
            alt.Tooltip(f"{value_col(i)}:Q", title=str(s), format=value_format)
            for i, s in enumerate(series_order)
        ]
        if show_total and len(series_order) > 1:
            tooltip.append(alt.Tooltip(f"{TOTAL}:Q", title="Total", format=value_format))
    else:
        tooltip.append(alt.Tooltip(f"{TOTAL}:Q", title=value_name, format=value_format))
    return build_tooltip(tooltip, tooltip_fields)


def hover_layer(
    columns: pd.DataFrame,
    category: alt.X | alt.Y,
    tooltip: list[alt.Tooltip],
    hover: alt.Parameter,
    click: alt.Parameter | None,
    orientation: Orientation,
    clip: bool = False,
    full_span: bool = False,
    gap: float = PADDING,
) -> alt.Chart:
    """
    Invisible layer: a strip across the whole chart for each category that carries the
    hover, the click and the tooltip, so the tooltip shows anywhere in the column (or row,
    in horizontal charts). Its thickness is the full step (bar + gap) so it doesn't flicker
    between bars. It must be the last one in the layer, to stay on top and receive the
    cursor.

    clip=True clips the strip to the data area: for charts with zoom/pan, whose strip
    extends far beyond the data to cover the row even when zoomed out.

    full_span=True covers the height (or width) in px, without the YMIN / YMAX columns:
    the strip is not part of the domain of the value axis. For legend_zoom, where the
    domain must follow only the visible series, and to also cover the room for the labels
    (label_scale), which is outside the domain.

    gap : that of category_encoding, to work out the full step.
    """
    size = "width" if orientation == "vertical" else "height"
    if full_span:
        cat, val = ("x", "y") if orientation == "vertical" else ("y", "x")
        end = "height" if orientation == "vertical" else "width"
        encoding = {cat: category, val: alt.value(0), f"{val}2": alt.value(end)}
    else:
        encoding = bar_encoding(orientation, category=category, value=f"{YMIN}:Q",
                                value2=f"{YMAX}:Q")
    layer = alt.Chart(columns).mark_bar(
        opacity=0, clip=clip, **{size: {"band": 1 / (1 - gap)}},
    )
    return add_params(layer.encode(tooltip=tooltip, **encoding), hover, click)
