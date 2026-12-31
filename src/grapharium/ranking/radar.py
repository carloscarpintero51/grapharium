"""
Radar (spider): the profile of one or several series over three or more variables, each on
an axis that starts from the same center.

All the geometry is computed in pandas in unit coordinates (the center is (0, 0) and the
edge is at distance 1) and drawn with two linear scales with domain [-1, 1] whose *range in
px* is a Vega expression: both use the same radius, min(width, height) / 2 minus the room
for the labels. This way the radar comes out round (symmetric) at any container size, which
a normal scale can't achieve: with width="container" the width and the height differ and
the polygon would come out oval.

Layers, from bottom to top: grid rings, spokes, fill of each series, line of each series,
markers, value axis tick labels (above the polygons, which would otherwise cover them),
axis names and, at the very top, an invisible layer of points that receives the hover, the
click, the tooltip and the legend.

Exception to the base contract: no layer uses core.value_axis or a Vega axis (they all have
axis=None on x and y, consistently, so there are no axes to merge). The "value axis" of the
radar is the tick labels written along the top spoke, which are drawn by hand and respond to
axis_format, show_value_axis and show_grid.
"""

import math
from typing import Literal

import altair as alt
import pandas as pd

from grapharium.core import (
    ChartWidth,
    Palette,
    PointShape,
    ValueFormat,
    add_params,
    build_tooltip,
    click_selection,
    escape_field,
    finalize,
    format_value,
    hover_selection,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.core.theme import palette_scale
from grapharium.distribution import _bars as b

# Geometry (px)
_LABEL_GAP = 8  # separation between the edge and the axis name
_LABEL_CHAR_PX = 7  # average width of a character at 12 px
_LABEL_MAX_PX = 80  # maximum room reserved for the names (longer ones are cut with "…")
_LABEL_LINE_PX = 14  # height of a line of text (what the names take at the top and bottom)
_LABEL_MAX_SHARE = 0.22  # share of the width that the names can take, at most
_LABEL_MIN_PX = 24  # minimum width of a name (below it, nothing would be readable)
_MARGIN = 6  # minimum margin between the drawing and the edge of the chart
_TICK_DX = 5  # separation of the axis tick labels from the top spoke
_HOVER_POINT_MIN = 80  # area (px²) of the marker under the cursor
_HIT_SIZE = 400  # area (px²) sensitive to the cursor around each vertex (about 20 px)

# Opacities
_GRID_OPACITY = 0.35  # grid rings and spokes
_TICK_OPACITY = 0.7  # value axis tick labels

# Internal columns (prefixed so they don't clash with the user's)
_I = "_gph_i"  # position of the axis around the circle (order of the polygon)
_UX, _UY = "_gph_ux", "_gph_uy"  # unit coordinates of the vertex
_ZERO = "_gph_zero"  # constant 0 (the center, for the spokes)
_RING = "_gph_ring"  # number of the grid ring
_TEXT = "_gph_text"  # text of a value axis tick label
_ALIGN, _BASELINE = "_gph_align", "_gph_baseline"  # anchor of the name of each axis
_DX, _DY = "_gph_dx", "_gph_dy"  # offset (px) of the name of each axis


def radar_chart(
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
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    min_value: float = 0.0,
    max_value: float | None = None,
    rings: int = 5,
    show_labels: bool = True,
    show_markers: bool = True,
    marker_shape: PointShape = "circle",
    marker_size: int = 60,
    line_width: float = 2,
    fill: bool = True,
    fill_opacity: float = 0.15,
    show_legend: bool = True,
    legend_position: LegendPosition | Literal["top-left"] = "top-left",
    legend_highlight: bool = True,
    palette: Palette | None = None,
    reverse_palette: bool = False,
) -> alt.LayerChart:
    """
    Radar: one polygon per series over three or more axes that start from the same center, one
    per variable.

    It answers "what shape does this profile have and how does it differ from the others?":
    comparing several magnitudes of a series with each other (strengths and weaknesses) and
    comparing the profile of a few series. Designed for 3-10 axes and 1-4 series: with more,
    the polygons cover each other and grouped bars work better.

    All the axes share the same scale (from `min_value` to `max_value`), so the variables must
    be in the same units or normalized beforehand (in pandas). The radar stays round at any
    container width.

    Sample data (long format; for wide data, core.to_long)::

        | metric       | species    | value |
        | sepalLength  | setosa     | 5.01  |
        | sepalWidth   | setosa     | 3.42  |
        | petalLength  | setosa     | 1.46  |
        | sepalLength  | versicolor | 5.94  |

    Parameters
    ----------
    df : DataFrame in long format (one row per axis and series). It is not modified.
    x : column with the axes (one variable per value). They are placed in order of appearance
        in `df`, starting at the top and going clockwise. It is shown and returned as text.
    y : numeric column with the value of each vertex. NaN and rows without `x` are dropped:
        the polygon of that series closes skipping that axis. Repeated rows (same axis and
        series) are averaged.
    series : column that defines the polygons (one color per value). The order of the colors
        and of the legend is the order of appearance in `df`. None = a single series, without
        a legend.
    width : "container" fits the container; an int sets the width in px. The radar is centered
        and symmetric in any case: the radius is min(width, height) / 2 minus the room for the
        labels.
    height : height in px.
    title : chart title (None = no title).
    x_title : name of the axis in the tooltip. None = the name of the column.
    y_title : name of the value in the tooltip. None = the name of the column.
    value_format : d3 format of the values in the tooltip.
    axis_format : d3 format of the value axis tick labels (the numbers written along the top
        spoke). None = the same as `value_format`.
    show_value_axis : shows the value axis tick labels (one number per ring, written along the
        spoke that goes up from the center).
    show_grid : shows the grid: the rings (including the outer edge) and the spokes that go
        from the center to each axis.
    tooltip_fields : extra columns in the tooltip (the first value of each axis and series).
    selection_name : name of the click selection on a vertex (clicking an empty part of the
        chart, away from the vertices, clears it). With `series` it selects the whole series:
        its polygon stays at full opacity and the others are dimmed. Without `series` it
        selects the axis `x` and marks its vertex (the polygon doesn't change: a line takes the
        opacity of its first vertex). Use it with st.altair_chart(on_select="rerun"); the event
        arrives as event.selection[selection_name] -> [{series: value}] (or [{x: value}]).
        None = no selection.
    min_value : value at the center. 0 by default, which is almost always the right choice:
        with another one, the area of the polygon exaggerates the differences.
    max_value : value at the outer edge. None = the maximum of the data rounded up to a "round"
        figure (1, 2, 2.5, 5 x 10^n). Values outside the range are clipped (the tooltip still
        shows the real value).
    rings : number of grid rings, which is also the number of value axis tick labels (>= 1).
    show_labels : writes the name of each axis outside the edge. Very long names are cut with
        "…" (the full one is in the tooltip). This chart doesn't write the value at each
        vertex: with several series they would overlap.
    show_markers : draws a marker at each vertex. Even when False, the vertex closest to the
        cursor is marked on hover.
    marker_shape : shape of the marker ("circle", "square", "diamond", "cross", "triangle-up",
        "triangle-down", "stroke" or an SVG path).
    marker_size : area of the marker in px².
    line_width : thickness of the line of the polygon (0 = no line, only fill).
    fill : fills each polygon with its color, semi-transparent.
    fill_opacity : opacity of the fill (0-1). With several series, keep it low so they can be
        seen through each other.
    show_legend : shows the legend of the series (only with `series`).
    legend_position : "top-left" (default) = inside the chart, in the corner the polygon leaves
        free. Or a side, outside the chart: "top", "bottom", "left" or "right".
    legend_highlight : clicking the legend highlights that series and dims the others
        (shift+click for several; clicking an empty part of the chart clears). Only with the
        legend.
    palette : custom colors instead of the theme's categorical palette: a Vega scheme by name
        ("tableau10", "set2", "dark2"...) or a list of CSS colors, one per series in the order
        of `series` (cycling if there are more). A custom palette looks the same in Streamlit's
        light and dark modes. None = the theme's (in Streamlit, the one in config.toml).
        A dict {series: color} sets the color of each series, whatever their order (the missing
        ones, in gray).
    reverse_palette : reverses the order of the colors (of the custom palette or the theme's).

    No zoom or pan: the axes are not Cartesian scales you can move along, and the radius
    already goes from `min_value` to `max_value`.
    """
    check_legend_position("radar_chart", legend_position, extra=("top-left",))
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    _validate(rings, marker_size, line_width, fill_opacity)
    data, axes, series_order = _prepare(df, x, y, series)
    palette_kwargs = palette_scale(palette, diverging=False, reverse=reverse_palette,
                                   domain=series_order)
    low, high = _domain(data[y] if len(data) else pd.Series(dtype=float),
                        min_value, max_value)
    angles = _angles(axes)
    _add_coords(data, x, y, angles, low, high)
    if tooltip_fields:
        data = _merge_tooltip_fields(data, df, x, series, tooltip_fields)

    x_enc, y_enc, scales = _position(axes, show_labels)
    tooltip = _tooltip(x, y, series, x_title, y_title, value_format, tooltip_fields)

    # nearest=False (no voronoi): the voronoi covers the whole view and leaves no empty space to
    # click, which is how Vega-Lite clears the legend selection ("if the click doesn't land on a
    # mark, clear"). In exchange, the sensitive area of each vertex is enlarged with the
    # invisible layer (_HIT_SIZE)
    hover = hover_selection([_UX, _UY], nearest=False)
    click = click_selection(selection_name,
                            escape_field(series) if series else escape_field(x))
    legend_param = (
        alt.selection_point(fields=[b.SERIES], bind="legend")
        if series and show_legend and legend_highlight else None
    )
    # The click only dims polygons when it selects a whole series: without `series` it picks an
    # axis, and a line takes the opacity of its first vertex
    opacity = _series_opacity(click if series else None, legend_param)
    legend_def = _legend(series, show_legend, legend_position)
    color = _color(series_order, legend_def, palette_kwargs)

    layers: list[alt.Chart] = []
    if show_grid:
        layers += _grid_layers(angles, rings, x_enc, y_enc, scales)

    shape = _shape(data, x_enc, y_enc)
    if fill:
        layers.append(shape.mark_line(interpolate="linear-closed", strokeWidth=0,
                                      fill=_fill_expr(), fillOpacity=fill_opacity)
                      .encode(opacity=opacity))
    if line_width:
        layers.append(shape.mark_line(interpolate="linear-closed",
                                      strokeWidth=line_width)
                      .encode(color=color, opacity=opacity))

    # Visible markers: with show_markers=False only the one under the cursor appears
    base_opacity = 1 if show_markers else 0
    markers = (
        alt.Chart(data).mark_point(shape=marker_shape, filled=True)
        .encode(
            x=x_enc, y=y_enc, color=color,
            size=alt.when(hover).then(alt.value(max(marker_size * 2, _HOVER_POINT_MIN)))
            .otherwise(alt.value(marker_size)),
            opacity=_marker_opacity(hover, click, legend_param, base_opacity),
        )
    )
    layers.append(markers)

    # The axis tick labels go above the polygons: below, the fill would cover them
    if show_value_axis:
        layers.append(_tick_layer(rings, low, high, axis_format or value_format,
                                  x_enc, y_enc))
    if show_labels:
        layers.append(_label_layer(axes, angles, x, x_enc, y_enc))

    # Invisible interaction layer: hover (by proximity), click, tooltip and legend. It goes on top
    # of everything so the cursor always finds it; each parameter is added to this layer only (the
    # others just use it inside conditions).
    interaction = (
        alt.Chart(data)
        .mark_point(filled=True, size=max(marker_size, _HIT_SIZE), opacity=0)
        .encode(x=x_enc, y=y_enc, color=color, tooltip=tooltip)
    )
    layers.append(add_params(interaction, hover, click, legend_param))

    return finalize(alt.layer(*layers), width=width, height=height, title=title)


def _validate(rings: int, marker_size: float, line_width: float,
              fill_opacity: float) -> None:
    if rings < 1:
        raise ValueError(f"rings must be >= 1, got {rings!r}")
    if marker_size < 0:
        raise ValueError(f"marker_size must be >= 0, got {marker_size!r}")
    if line_width < 0:
        raise ValueError(f"line_width must be >= 0, got {line_width!r}")
    if not 0 <= fill_opacity <= 1:
        raise ValueError(f"fill_opacity must be between 0 and 1, got {fill_opacity!r}")


def _prepare(
    df: pd.DataFrame, x: str, y: str, series: str | None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """
    One row per (series, axis) sorted by series and by the position of the axis, plus the order
    of the axes and of the series (both, of appearance in `df`).
    """
    cols = list(dict.fromkeys([x, y] + ([series] if series else [])))
    data = df[cols].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna(subset=cols)
    data[x] = data[x].astype(str)
    data[b.SERIES] = data[series].astype(str) if series else str(y)

    axes = pd.unique(data[x]).tolist()
    series_order = pd.unique(data[b.SERIES]).tolist()
    data = data.groupby([b.SERIES, x], sort=False, as_index=False)[y].mean()
    # The groupby leaves only _gph_series; the original column comes back because it is the one the
    # click names (the Streamlit event arrives as [{<series>: value}])
    if series and series not in data.columns:
        data[series] = data[b.SERIES]
    data[_I] = data[x].map({a: i for i, a in enumerate(axes)})
    data["_s"] = data[b.SERIES].map({s: i for i, s in enumerate(series_order)})
    data = data.sort_values(["_s", _I], kind="stable").drop(columns="_s")
    return data.reset_index(drop=True), axes, series_order


def _merge_tooltip_fields(
    data: pd.DataFrame,
    df: pd.DataFrame,
    x: str,
    series: str | None,
    fields: list[str],
) -> pd.DataFrame:
    """Extra tooltip columns: the first value of each (axis, series)."""
    keys = [x] + ([series] if series else [])
    extra_cols = [f for f in dict.fromkeys(fields) if f not in data.columns]
    if not extra_cols:
        return data
    extra = df[[*keys, *extra_cols]].dropna(subset=keys).copy()
    extra[x] = extra[x].astype(str)
    if series:
        extra[series] = extra[series].astype(str)
        extra = extra.rename(columns={series: b.SERIES})
        keys = [x, b.SERIES]
    return data.merge(extra.drop_duplicates(subset=keys), on=keys, how="left")


def _domain(values: pd.Series, min_value: float, max_value: float | None) -> tuple[float, float]:
    """Values of the center and the outer edge, with the automatic maximum rounded."""
    low = float(min_value)
    if max_value is None:
        top = float(values.max()) if len(values) and values.notna().any() else low + 1.0
        high = _nice(top - low) + low
    else:
        high = float(max_value)
    if not high > low:  # all the values are equal (or an inverted range): minimum range
        high = low + 1.0
    return low, high


def _nice(span: float) -> float:
    """Rounds `span` up to 1, 2, 2.5 or 5 times a power of 10."""
    if not span > 0 or not math.isfinite(span):
        return 1.0
    power = 10 ** math.floor(math.log10(span))
    for step in (1, 2, 2.5, 5, 10):
        if span <= step * power * (1 + 1e-9):
            return step * power
    return 10 * power  # pragma: no cover (the loop always finds one)


def _angles(axes: list[str]) -> list[float]:
    """Angle of each axis, from the top and clockwise."""
    n = len(axes)
    return [2 * math.pi * i / n for i in range(n)] if n else []


def _unit(angle: float, radius: float) -> tuple[float, float]:
    """
    Unit coordinates of a point at distance `radius` from the center at `angle`.

    The y axis grows downwards (like the screen's), so the top is -cos.
    """
    return radius * math.sin(angle), -radius * math.cos(angle)


def _add_coords(
    data: pd.DataFrame,
    x: str,
    y: str,
    angles: list[float],
    low: float,
    high: float,
) -> None:
    """Adds to `data` the vertex of each row in unit coordinates."""
    if data.empty:
        data[_UX] = data[_UY] = pd.Series(dtype=float)
        return
    radius = ((data[y] - low) / (high - low)).clip(0, 1)
    coords = [_unit(angles[i], r) for i, r in zip(data[_I], radius)]
    data[_UX] = [ux for ux, _ in coords]
    data[_UY] = [uy for _, uy in coords]


def _position(
    axes: list[str], show_labels: bool,
) -> tuple[alt.X, alt.Y, tuple[alt.Scale, alt.Scale]]:
    """
    x and y channels, the same in all the layers: domain [-1, 1] and range in px centered in the
    view, with the same radius on both (which is why the radar comes out round).

    The radius subtracts the room for the axis names, estimated from the longest one.
    """
    side = _side_reserve(axes) if show_labels else "0"
    top = _LABEL_LINE_PX + _LABEL_GAP if show_labels else 0  # one line fits at the top
    # A single radius (the radar comes out round), but the room needed at the sides and at the top
    # is different: the one that leaves less wins.
    radius = (f"max(1, min(width / 2 - {_MARGIN} - ({side}), "
              f"height / 2 - {_MARGIN + top}))")
    x_scale = alt.Scale(
        domain=[-1, 1], nice=False, zero=False,
        range=[alt.ExprRef(f"width / 2 - {radius}"),
               alt.ExprRef(f"width / 2 + {radius}")],
    )
    y_scale = alt.Scale(
        domain=[-1, 1], nice=False, zero=False,
        range=[alt.ExprRef(f"height / 2 - {radius}"),
               alt.ExprRef(f"height / 2 + {radius}")],
    )
    return (alt.X(f"{_UX}:Q", axis=None, scale=x_scale),
            alt.Y(f"{_UY}:Q", axis=None, scale=y_scale),
            (x_scale, y_scale))


def _side_reserve(axes: list[str]) -> str:
    """
    Vega expression with the room (px) reserved at the sides for the axis names: the size of the
    longest one, with an absolute cap and another one relative to the width.

    The relative cap is for narrow containers: rather than leaving the radar tiny, the names are
    cut with "…" (the full one is still in the tooltip).
    """
    chars = max((len(a) for a in axes), default=0)
    longest = min(chars * _LABEL_CHAR_PX, _LABEL_MAX_PX) + _LABEL_GAP
    return f"min({longest}, width * {_LABEL_MAX_SHARE})"


def _label_limit(axes: list[str]) -> alt.ExprRef:
    """Maximum width (px) of the name of an axis: the reserved room minus the separation."""
    return alt.ExprRef(f"max({_LABEL_MIN_PX}, ({_side_reserve(axes)}) - {_LABEL_GAP})")


def _shape(data: pd.DataFrame, x_enc: alt.X, y_enc: alt.Y) -> alt.Chart:
    """Base of the polygon layers: position and order of the vertices."""
    return alt.Chart(data).encode(
        x=x_enc, y=y_enc, order=alt.Order(f"{_I}:Q"),
        detail=alt.Detail(f"{b.SERIES}:N"),
    )


def _color(series_order: list[str], legend: alt.Legend | None,
           palette: dict) -> alt.Color:
    """
    Color of the series. All the layers encode the SAME channel (`color`) with the same legend:
    this way there is a single scale (the theme's), the colors of the stroke, the markers and
    the fill match, and the legend appears only once when they are merged.

    The fill of the polygons can't go through here: Vega-Lite drops `color` on a mark that
    defines `fill`, so it is written with scale('color', ...) over this same scale (_fill_expr).
    `palette`: alt.Scale arguments of a custom palette.
    """
    return alt.Color(f"{b.SERIES}:N", sort=series_order, title=None, legend=legend,
                     scale=alt.Scale(**palette) if palette else alt.Undefined)


def _fill_expr() -> alt.ExprRef:
    """Fill color of the polygon: that of its series on the color scale."""
    return alt.ExprRef(f"scale('color', datum['{b.SERIES}'])")


def _legend(series: str | None, show_legend: bool, position: str) -> alt.Legend | None:
    """Legend of the series: "top-left" (inside the chart) or on a side (outside)."""
    if not series or not show_legend:
        return None
    # symbolOpacity: the layer that creates it is invisible and the legend would inherit its opacity
    return alt.Legend(orient=position, symbolType="circle", symbolOpacity=1)


def _series_opacity(click: alt.Parameter | None, legend: alt.Parameter | None,
                    full: float = 1.0):
    """
    Opacity of the polygons: the legend and the click dim the series that are not chosen. With
    nothing chosen, they are all fully visible.
    """
    condition = None
    if legend is not None:
        condition = alt.when(~legend).then(alt.value(b.DIM_LEGEND * full))
    if click is not None:
        condition = (condition.when if condition else alt.when)(~click).then(
            alt.value(b.DIM_CLICK * full),
        )
    if condition is None:
        return alt.value(full)
    return condition.otherwise(alt.value(full))


def _marker_opacity(
    hover: alt.Parameter,
    click: alt.Parameter | None,
    legend: alt.Parameter | None,
    base: float,
):
    """
    Opacity of the markers: the vertex under the cursor is always fully visible (so there is a
    marker even if show_markers is False); the rest follow the legend and the click over the
    base opacity.
    """
    condition = alt.when(hover).then(alt.value(1))
    if base:
        if legend is not None:
            condition = condition.when(~legend).then(alt.value(b.DIM_LEGEND * base))
        if click is not None:
            condition = condition.when(~click).then(alt.value(b.DIM_CLICK * base))
    return condition.otherwise(alt.value(base))


def _grid_layers(
    angles: list[float],
    rings: int,
    x_enc: alt.X,
    y_enc: alt.Y,
    scales: tuple[alt.Scale, alt.Scale],
) -> list[alt.Chart]:
    """Rings (concentric polygons) and spokes from the center to each axis."""
    ring_rows = [
        {_RING: k, _I: i, **dict(zip((_UX, _UY), _unit(angle, k / rings)))}
        for k in range(1, rings + 1)
        for i, angle in enumerate(angles)
    ]
    spoke_rows = [
        {_I: i, _ZERO: 0.0, **dict(zip((_UX, _UY), _unit(angle, 1.0)))}
        for i, angle in enumerate(angles)
    ]
    # astype: without rows (an empty df) the columns would be of type object and Altair couldn't
    # infer the type of the channels that don't state it (x2 and y2 don't)
    ring_data = pd.DataFrame(ring_rows, columns=[_RING, _I, _UX, _UY]).astype(float)
    spoke_data = pd.DataFrame(spoke_rows, columns=[_I, _ZERO, _UX, _UY]).astype(float)
    stroke = {"color": theme.NEUTRAL, "opacity": _GRID_OPACITY, "strokeWidth": 1}
    return [
        alt.Chart(ring_data).mark_line(interpolate="linear-closed", **stroke).encode(
            x=x_enc, y=y_enc, order=alt.Order(f"{_I}:Q"),
            detail=alt.Detail(f"{_RING}:N"),
        ),
        alt.Chart(spoke_data).mark_rule(**stroke).encode(
            x=alt.X(f"{_ZERO}:Q", axis=None, scale=scales[0]),
            y=alt.Y(f"{_ZERO}:Q", axis=None, scale=scales[1]),
            x2=alt.X2(_UX), y2=alt.Y2(_UY),
        ),
    ]


def _tick_layer(
    rings: int,
    low: float,
    high: float,
    axis_format: str,
    x_enc: alt.X,
    y_enc: alt.Y,
) -> alt.Chart:
    """Value axis tick labels: one number per ring, along the spoke that goes up."""
    rows = []
    for k in range(1, rings + 1):
        value = low + (high - low) * k / rings
        ux, uy = _unit(0.0, k / rings)
        rows.append({_UX: ux, _UY: uy, _TEXT: format_value(value, axis_format)})
    data = pd.DataFrame(rows, columns=[_UX, _UY, _TEXT])
    return alt.Chart(data).mark_text(
        align="left", baseline="middle", dx=_TICK_DX, fontSize=11,
        color=theme.NEUTRAL, opacity=_TICK_OPACITY,
    ).encode(x=x_enc, y=y_enc, text=alt.Text(f"{_TEXT}:N"))


def _label_layer(
    axes: list[str], angles: list[float], x: str, x_enc: alt.X, y_enc: alt.Y,
) -> alt.Chart:
    """
    Name of each axis, outside the edge: anchored outwards (to the right of the ring the text
    starts there, to the left it ends there) so it doesn't run into it.
    """
    rows = []
    for name, angle in zip(axes, angles):
        ux, uy = _unit(angle, 1.0)
        sin, cos = math.sin(angle), math.cos(angle)
        rows.append({
            _UX: ux, _UY: uy, x: name,
            _DX: sin * _LABEL_GAP, _DY: -cos * _LABEL_GAP,
            _ALIGN: "left" if sin > 0.05 else "right" if sin < -0.05 else "center",
            _BASELINE: "bottom" if cos > 0.05 else "top" if cos < -0.05 else "middle",
        })
    data = pd.DataFrame(rows, columns=[_UX, _UY, x, _DX, _DY, _ALIGN, _BASELINE])
    return alt.Chart(data).mark_text(
        fontSize=12, color=theme.NEUTRAL, limit=_label_limit(axes),
        align=alt.ExprRef(f"datum['{_ALIGN}']"),
        baseline=alt.ExprRef(f"datum['{_BASELINE}']"),
        dx=alt.ExprRef(f"datum['{_DX}']"), dy=alt.ExprRef(f"datum['{_DY}']"),
    ).encode(x=x_enc, y=y_enc, text=alt.Text(f"{escape_field(x)}:N"))


def _tooltip(
    x: str,
    y: str,
    series: str | None,
    x_title: str | None,
    y_title: str | None,
    value_format: str,
    tooltip_fields: list[str] | None,
) -> list[alt.Tooltip]:
    """Axis, series (if any) and value of the vertex."""
    tips = [alt.Tooltip(f"{escape_field(x)}:N", title=x_title or x)]
    if series:
        tips.append(alt.Tooltip(f"{b.SERIES}:N", title=series))
    tips.append(alt.Tooltip(f"{escape_field(y)}:Q", title=y_title or y,
                            format=value_format))
    return build_tooltip(tips, [escape_field(f) for f in tooltip_fields or []])
