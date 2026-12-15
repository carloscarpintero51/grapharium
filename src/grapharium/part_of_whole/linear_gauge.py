"""
Linear gauge: a horizontal bar with its value axis that shows the progress towards a goal
or a limit. It is the bar version of gauge_chart, with the same styles and the same traffic
light:
- "progress": a progress bar over a gray track, with a dot at its end.
- "zones": the whole track painted by zones and a needle at the value.

Like gauge_chart, it doesn't take a DataFrame: the input is a single number.

Unlike the half ring, here there is a real x scale (from `min_value` to `max_value`), so
the bars and the needle are placed with normal encodings. Layers, from bottom to top: track
or zones (and the value axis), marker (dot or needle) and value.
"""

from collections.abc import Sequence

import altair as alt
import pandas as pd

from grapharium.core import ChartWidth, ValueFormat, finalize, value_axis
from grapharium.core.labels import approx_text_len
from grapharium.core import theme
from grapharium.part_of_whole._gauge import (
    LABEL_GAP,
    LINE_PX,
    NEEDLE_OVERSHOOT,
    NEEDLE_WIDTH,
    RING,
    TRACK_OPACITY,
    VALUE,
    GaugeReading,
    GaugeStyle,
    read_gauge,
    tooltip,
)

_LABEL_SIZE = 13  # the value is the only text of the chart: slightly larger than the tick labels
_LABEL_CHAR_PX = 8.5  # average width of a character at fontSize 13 in bold

# Internal columns of the stretches of the bar
_START = "_gph_start"
_END = "_gph_end"
_FILL = "_gph_fill"
_OPACITY = "_gph_opacity"
_RADIUS_LEFT = "_gph_radius_left"  # radius of the left corners (px)
_RADIUS_RIGHT = "_gph_radius_right"
_POS = "_gph_pos"  # value clipped to the range: where the needle goes


def linear_gauge_chart(
    value: float | None,
    max_value: float = 1.0,
    *,
    min_value: float = 0.0,
    width: ChartWidth = "container",
    height: int | None = None,
    title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = False,
    style: GaugeStyle = "progress",
    show_label: bool = True,
    show_marker: bool = True,
    color: str | None = None,
    thresholds: Sequence[float] | None = None,
    zone_colors: Sequence[str] | None = None,
    higher_is_better: bool = False,
    bar_size: int = 16,
    rounded: bool = True,
) -> alt.LayerChart:
    """
    Linear gauge: a horizontal bar from `min_value` to `max_value` (a goal or a limit) with its
    value axis below, which fills up to the value or marks it with a needle, and the value
    written above the marker.

    Exceptions to the base contract: it takes a number and not a DataFrame (there are no
    columns, `tooltip_fields` or `series`); it has no hover or click selection, because there
    is a single element; and no zoom/pan, because the range of the scale is fixed (from
    `min_value` to `max_value`) and there is nothing to explore outside it.

    Parameters
    ----------
    value : current value (e.g. the spending of the month). The bar is limited to the range
        `min_value`-`max_value` (full above, empty below), but the label and the tooltip show
        the real value. None or NaN = no progress, marker or label.
    max_value : end of the bar: the goal or the limit. 1 by default, for values that are
        already proportions (with value_format=".0%" and axis_format=".0%").
    min_value : start of the bar (it doesn't have to be 0, e.g. from 5 to 20). It must be lower
        than `max_value`.
    width : "container" fits the container; an int sets the width in px.
    height : height in px of the drawing area (without the axis or the title, which are
        added). None = just enough for the bar, the marker and the label. If there is room to
        spare (or if Streamlit enlarges it, in full screen), the bar stays at the bottom, next
        to the axis.
    title : chart title (None = no title).
    y_title : title of the value axis (None = no title) and name of the value in the tooltip
        (None = "Value").
    value_format : d3 format of the value in the label and of the value and the maximum in the
        tooltip (e.g. "$,.2f" -> $1,052.98).
    axis_format : d3 format of the axis tick labels (e.g. "$,.0f"). None = Vega's automatic
        format.
    show_value_axis : shows the tick labels (numbers) and the title of the value axis.
    show_grid : shows the axis grid lines (they go behind the bar). Hidden by default.
    style : how it is drawn:
        "progress" (default): gray track and a progress bar up to the value, with a dot at its
        end;
        "zones": the whole track painted with the colors of the zones (`thresholds`) and a
        needle at the value. Without `thresholds`, the whole track is in `color`.
    show_label : writes the value above the marker, in the color of its zone (or of `color`).
        Near the ends it shifts just enough to stay inside.
    show_marker : draws the value marker: the dot at the end of the progress ("progress") or
        the needle ("zones").
    color : color of the progress and of the value when there are no `thresholds`. None = the
        first of the theme's categorical palette (in Streamlit, the one in config.toml for the
        light or dark mode). For a custom color, a mid tone works best, readable on light and
        dark backgrounds: the Streamlit theme doesn't change it.
    thresholds : limits of the zones, in the units of the value and from lowest to highest
        (e.g. (7.7, 9) with min_value=5, max_value=20). n limits = n + 1 zones; each limit is
        the start of the next zone. With "progress", the progress and the value take the color
        of the zone the value falls in (traffic light); with "zones", each zone paints its
        stretch of the track. Limits outside the range are clipped. None = no zones (all in
        `color`).
    zone_colors : one color per zone, from the lowest to the highest. None = the theme's
        traffic light (with 2 limits green, amber and red; with 1, green and red), in the order
        set by `higher_is_better`. With more than 2 limits it is required.
    higher_is_better : order of the default traffic light. False (default, a limit): green at
        the bottom and red at the top. True (a goal): red at the bottom and green at the top.
        No effect if `zone_colors` is passed.
    bar_size : thickness of the bar in px.
    rounded : rounds the ends of the bar (in "zones", only the two ends of the track, not the
        joints between zones).
    """
    if bar_size <= 0:
        raise ValueError(f"bar_size must be positive, got {bar_size!r}")
    reading = read_gauge(value, min_value, max_value, style, thresholds, zone_colors,
                         higher_is_better, color)
    marker = show_marker and not reading.missing
    label = show_label and not reading.missing

    # Height: room for what sticks out of the bar (the needle with its outline, of which Vega
    # counts the whole stroke beyond each tip, or the ring of the dot) and, above, for the label.
    # It is reserved even if there is no value, so the height doesn't change with the data (e.g.
    # cards in a row)
    reach = NEEDLE_OVERSHOOT + NEEDLE_WIDTH + 2 * RING if style == "zones" else 2 * RING
    label_room = LINE_PX + LABEL_GAP if show_label else 0
    if height is None:
        height = reach + label_room + bar_size + reach
    # Positions in px from the bottom of a view of height `height`. Streamlit can enlarge the
    # view (e.g. in full screen): everything is anchored to the top, where it would be with
    # `height`, and the axis moves up with a negative offset to stay next to the bar; this way the
    # chart doesn't sink to the bottom
    bar_y = (reach + bar_size, reach)  # (top edge, bottom edge) in px

    tips = tooltip(reading.missing, y_title, value_format)
    position = reading.value if reading.missing else min(max(reading.value, min_value),
                                                         max_value)
    x_scale = alt.Scale(domain=[min_value, max_value], nice=False, zero=False)
    radius = bar_size / 2 if rounded else 0
    axis = value_axis(axis_format, show_value_axis, show_grid)
    axis.offset = alt.ExprRef(f"{height} - height")
    layers = _bars(reading, style, min_value, max_value, position, radius, bar_y,
                   height, x_scale, y_title, axis, tips)

    # x of the marker (and of the label), in px. The dot, with rounded ends, goes at the center
    # of the semicircle of the end, and never so close to the edges that its ring leaves the
    # chart
    dot_size = max(bar_size + RING, 6)
    if style == "zones":
        marker_x = f"scale('x', {position!r})"
    else:
        inset = f" - {bar_size / 2}" if rounded else ""
        edge = dot_size / 2 + RING  # Vega measures the whole ring (not half) and rounds
        marker_x = f"clamp(scale('x', {position!r}){inset}, {edge}, width - {edge})"

    if marker and style == "zones":
        layers += _needle(reading, position, bar_y, height, x_scale, tips)
    elif marker:
        layers.append(_dot(reading, marker_x, bar_y, height, dot_size, tips))

    if label:
        text_px = approx_text_len(reading.value, value_format) * _LABEL_CHAR_PX
        above = bar_y[0] + (reach if marker else 0) + LABEL_GAP
        layers.append(_label(reading, marker_x, height - above, text_px, value_format,
                             tips))

    chart = finalize(alt.layer(*layers), width=width, height=height, title=title)
    # Without an autosize of its own, Streamlit sets "fit": the axis and the title fit inside
    # `height` and overlap the bar. With "fit-x" the width adapts to the container and the height
    # is that of the bar, plus the axis and the title
    return chart.properties(autosize=alt.AutoSizeParams(type="fit-x", contains="padding"))


def _bars(reading: GaugeReading, style, lo, hi, position, radius, bar_y, height,
          x_scale, y_title, axis, tips) -> list[alt.Chart]:
    """
    Stretches of the bar: the track and the progress ("progress") or the track by zones
    ("zones"). Each stretch brings its color, its opacity and the radius of its corners.

    The zones are not separate bars but a single pill painted with a gradient of hard cuts (two
    stops at each limit): an end zone shorter than the radius can't have the full rounding (Vega
    caps it at half its width) and the track would lose its pill shape; making it longer isn't
    enough either, because the neighboring zone, with square corners, would leave the outline.
    The progress, as in the Gantt, is drawn at least as wide as its two corners: any shorter,
    Vega cuts its radius and it doesn't match the track.

    The stretches with a color of their own go in one layer (the color comes from a column,
    without a scale) and those with the theme's color (color None) in another one, on top, with
    theme_color: a column without a scale can't give the theme's color. The zones only have the
    theme's color if there is a single one (without `thresholds`). All the layers have the same
    value axis, so Vega-Lite merges them into one.

    The bar doesn't support y/y2 with expressions (Vega-Lite drops them): its thickness goes in
    `height`, and its center, which by default is at half the height of the view (the one
    Streamlit sets, which can be larger than `height`), is moved to its place with yOffset.
    """
    top, bottom = bar_y
    center_offset = f"{height - (top + bottom) / 2} - height / 2"
    columns = [_START, _END, _FILL, _OPACITY, _RADIUS_LEFT, _RADIUS_RIGHT]
    if style == "zones":
        color = reading.zones[0][2] if len(reading.zones) == 1 else None
        rows = [(lo, hi, color, 1.0, radius, radius)]
    else:
        rows = [(lo, hi, theme.NEUTRAL, TRACK_OPACITY, radius, radius)]
        if reading.progress > 0:
            rows.append((lo, position, reading.color, 1.0, radius, radius))
    data = pd.DataFrame(rows, columns=columns).merge(reading.data, how="cross")
    # Width in px of the stretch and the one drawn: never less than its two corners
    drawn_px = f"(scale('x', datum.{_END}) - scale('x', datum.{_START}))"
    min_px = f"(datum.{_RADIUS_LEFT} + datum.{_RADIUS_RIGHT})"
    mark = {
        "height": top - bottom, "yOffset": alt.ExprRef(center_offset),
        "x2Offset": alt.ExprRef(f"max({drawn_px}, {min_px}) - {drawn_px}"),
        **{f"cornerRadius{corner}{side}": alt.ExprRef(f"datum.{column}")
           for side, column in [("Left", _RADIUS_LEFT), ("Right", _RADIUS_RIGHT)]
           for corner in ("Top", "Bottom")},
    }
    encoding = {
        "x": alt.X(f"{_START}:Q", scale=x_scale, title=y_title, axis=axis),
        "x2": f"{_END}:Q",
        "opacity": alt.Opacity(f"{_OPACITY}:Q", scale=None),
        "tooltip": tips,
    }
    if style == "zones" and len(reading.zones) > 1:
        return [alt.Chart(data).mark_bar(color=_zone_gradient(reading.zones, lo, hi),
                                         **mark).encode(**encoding)]
    themed = data[_FILL].isna()
    groups = [(data[~themed], alt.Color(f"{_FILL}:N", scale=None)),
              (data[themed], theme.theme_color())]
    return [
        alt.Chart(rows).mark_bar(**mark).encode(color=color, **encoding)
        for rows, color in groups if len(rows)
    ]


def _zone_gradient(zones, lo: float, hi: float) -> alt.Gradient:
    """Horizontal gradient of the track with a solid color stretch per zone: at each limit, two
    stops at the same point (the end of a zone and the start of the next one) give a hard cut.
    It goes from one end of the bar to the other (from `lo` to `hi`), so each limit falls in its
    place on the axis."""
    stops = []
    for start, end, color in zones:
        for edge in (start, end):
            stops.append(alt.GradientStop(color=color, offset=(edge - lo) / (hi - lo)))
    return alt.Gradient(gradient="linear", x1=0, x2=1, y1=0, y2=0, stops=stops)


def _needle(reading: GaugeReading, position: float, bar_y, height: float, x_scale,
            tips) -> list[alt.Chart]:
    """Needle that crosses the bar at the value: a dark stroke over a white outline, visible on any
    zone and on a light or dark background."""
    data = reading.data.assign(**{_POS: position})
    # At the ends of the range, the needle (with its outline) would leave the chart and Vega would
    # enlarge it: it is shifted inwards just enough. With rounded ends, Vega counts the whole
    # thickness of the stroke on each side, not half
    half = NEEDLE_WIDTH + 2 * RING
    at = f"scale('x', {position!r})"
    shift = alt.ExprRef(f"clamp({at}, {half}, width - {half}) - {at}")
    ends = {"y": height - (bar_y[0] + NEEDLE_OVERSHOOT),
            "y2": height - (bar_y[1] - NEEDLE_OVERSHOOT)}
    return [
        alt.Chart(data).mark_rule(color=fill, strokeWidth=width, strokeCap="round",
                                  xOffset=shift, **ends)
        .encode(x=alt.X(f"{_POS}:Q", scale=x_scale), tooltip=tips)
        for fill, width in [(theme.HALO, NEEDLE_WIDTH + 2 * RING),
                            (theme.TEXT_ON_LIGHT_FILL, NEEDLE_WIDTH)]
    ]


def _dot(reading: GaugeReading, marker_x: str, bar_y, height: float, dot_size: float,
         tips) -> alt.Chart:
    """Dot at the end of the progress (`dot_size` px in diameter), in the color of the progress and
    with a white ring."""
    return alt.Chart(reading.data).mark_point(
        x=alt.ExprRef(marker_x), y=height - (bar_y[0] + bar_y[1]) / 2,
        shape="circle", filled=True, opacity=1, stroke=theme.HALO, strokeWidth=RING,
        size=dot_size ** 2,
    ).encode(color=theme.color_channel(reading.color), tooltip=tips)


def _label(reading: GaugeReading, marker_x: str, base: float, text_px: float,
           value_format: str, tips) -> alt.Chart:
    """The value above the marker (its base at `base` px from the top), shifted just enough to stay
    inside at the sides. With an explicit tooltip: otherwise, Streamlit would show that of the
    color encoding."""
    half = text_px / 2
    return alt.Chart(reading.data).mark_text(
        x=alt.ExprRef(f"clamp({marker_x}, {half}, width - {half})"),
        y=base,
        baseline="bottom", fontSize=_LABEL_SIZE, fontWeight="bold",
    ).encode(text=alt.Text(f"{VALUE}:Q", format=value_format),
             color=theme.color_channel(reading.color), tooltip=tips)
