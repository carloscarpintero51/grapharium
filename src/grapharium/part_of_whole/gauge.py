"""
Gauge: a half ring that shows the progress towards a goal or a limit ("$1,052.98 of
$1,200"), designed for KPI cards.

Two styles with the same geometry:
- "progress": a progress arc over a gray track, with a dot at its end.
- "zones": the whole track painted by zones (e.g. a traffic light) and a needle at the
  value.

Like kpi_donut_chart, it doesn't take a DataFrame: the input is a single number.

All the geometry (radius, center, text sizes) is written as Vega expressions over the real
size of the view, so the half ring fits even if Streamlit changes the width. Layers, from
bottom to top: track or zones, progress, marker (dot or needle), marker label and center
texts.
"""

import math
from collections.abc import Sequence
from typing import Literal

import altair as alt
import pandas as pd

from grapharium.core import NO_PADDING, ValueFormat, finalize, format_value
from grapharium.core.labels import approx_text_len
from grapharium.core import theme
from grapharium.part_of_whole._gauge import (
    CHAR_PX,
    LABEL_GAP,
    LABEL_SIZE,
    LINE_PX,
    NEEDLE_OVERSHOOT,
    NEEDLE_WIDTH,
    RING,
    TRACK_OPACITY,
    VALUE,
    GaugeStyle,
    read_gauge,
    tooltip,
)

# From 9 to 3 o'clock, clockwise (Vega's theta: 0 = 12 o'clock). Vega-Lite doesn't support
# negative angles, so 9 o'clock is 3π/2 and 3 o'clock is 5π/2 (one more turn)
_START, _END = 1.5 * math.pi, 2.5 * math.pi
_MARGIN = 4  # px between the drawing and the edge
_MAX_THICKNESS = 0.5  # any thicker leaves no room for the center text
_MISSING = "–"  # center text when there is no value

_SUB = "_gph_sub"  # text below the value: "of $1,200"


def gauge_chart(
    value: float | None,
    max_value: float = 1.0,
    *,
    min_value: float = 0.0,
    width: int = 240,
    height: int | None = None,
    title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    style: GaugeStyle = "progress",
    show_label: bool = True,
    label_type: Literal["value", "icon"] = "value",
    icon: str | None = None,
    show_max: bool = True,
    show_marker: bool = True,
    show_marker_label: bool = False,
    color: str | None = None,
    thresholds: Sequence[float] | None = None,
    zone_colors: Sequence[str] | None = None,
    higher_is_better: bool = False,
    thickness: float = 0.12,
    rounded: bool = True,
) -> alt.LayerChart:
    """
    Gauge: a half ring from left to right that fills up with the progress from `min_value` to
    `max_value` (a goal or a limit), with the value at the center and "of <maximum>" below.

    Exceptions to the base contract: it takes a number and not a DataFrame (there are no
    columns, `tooltip_fields` or `series`); it has a fixed width in px and the height comes
    from it; it has no axes, hover, click selection or zoom/pan, because there is a single
    element.

    In Streamlit, render it with st.altair_chart(chart, width="content"): the default
    width="stretch" replaces the width of the spec with that of the container (the gauge still
    fits and is centered, but with gaps at the sides).

    Parameters
    ----------
    value : current value (e.g. the spending of the month). The arc is limited to the range
        `min_value`-`max_value` (full above, empty below), but the text and the tooltip show
        the real value. None or NaN = no progress or marker and "–" at the center.
    max_value : end of the arc: the goal or the limit (e.g. the budget). 1 by default, for
        values that are already proportions (with value_format=".0%").
    min_value : start of the arc. It must be lower than `max_value`.
    width : width in px. The radius is half the width (minus the room for the labels).
    height : height in px. None = just enough for the half ring and its labels (a bit more
        than half the width). If there is height or width to spare, the gauge is centered.
    title : chart title (None = no title). It usually works better in an st.metric or an
        st.subheader next to it.
    y_title : name of the value in the tooltip. None = "Value".
    value_format : d3 format of the value and the maximum at the center, in the marker label
        and in the tooltip (e.g. "$,.2f" -> $1,052.98).
    style : how it is drawn:
        "progress" (default): gray track and a progress arc up to the value, with a dot at
        its end;
        "zones": the whole track painted with the colors of the zones (`thresholds`) and a
        needle at the value. Without `thresholds`, the whole track is in `color`.
    show_label : shows something at the center (value or icon, plus the maximum with
        show_max).
    label_type : what goes at the center: "value" (the value with `value_format`) or "icon"
        (the icon in `icon`; with show_max, "<value> of <maximum>" goes below).
    icon : Material Symbols icon for label_type="icon", as in Streamlit (":material/savings:")
        or just the name ("savings"). It is drawn with the "Material Symbols Rounded" font
        that comes with Streamlit; where it isn't loaded (e.g. in a notebook) the name is
        shown.
    show_max : writes "of <maximum>" below the value (e.g. "of $1,200").
    show_marker : draws the value marker: the dot at the end of the progress ("progress") or
        the needle ("zones").
    show_marker_label : writes the value next to the marker, outside the ring (room is
        reserved around it, so the ring shrinks a little).
    color : color of the progress and of the center value when there are no `thresholds`. None
        = the first of the theme's categorical palette (in Streamlit, the one in config.toml
        for the light or dark mode). For a custom color, a mid tone works best, readable on
        light and dark backgrounds: the Streamlit theme doesn't change it.
    thresholds : limits of the zones, in the units of the value and from lowest to highest
        (e.g. (800, 1000) with max_value=1200). n limits = n + 1 zones; each limit is the start
        of the next zone. With "progress", the progress and the center value take the color of
        the zone the value falls in (traffic light); with "zones", each zone paints its stretch
        of the track. Limits outside the range are clipped. None = no zones (all in `color`).
    zone_colors : one color per zone, from the lowest to the highest. None = the theme's
        traffic light (with 2 limits green, amber and red; with 1, green and red), in the order
        set by `higher_is_better`. With more than 2 limits it is required.
    higher_is_better : order of the default traffic light. False (default, a spending limit):
        green at the bottom and red at the top. True (a sales goal): red at the bottom and
        green at the top. No effect if `zone_colors` is passed.
    thickness : thickness of the ring as a fraction of the radius (0 < thickness <= 0.5).
    rounded : rounds the ends of the track, the progress and the zones.
    """
    _validate(label_type, icon, show_label, thickness)
    reading = read_gauge(value, min_value, max_value, style, thresholds, zone_colors,
                         higher_is_better, color)
    value, missing, zones = reading.value, reading.missing, reading.zones
    span = max_value - min_value
    progress = reading.progress
    angle = _START + math.pi * progress
    value_color = reading.color
    marker = show_marker and not missing
    marker_label = marker and show_marker_label

    value_text = _MISSING if missing else format_value(value, value_format)
    max_text = format_value(max_value, value_format)
    if label_type == "icon" and not missing:
        subtitle = f"{value_text} of {max_text}"
    else:
        subtitle = f"of {max_text}"
    data = reading.data.assign(**{_SUB: subtitle})

    # Margins in px: the outline of the needle sticks out of the ring, and the marker label
    # needs room outside it. The radius comes from the room that is left
    reach = NEEDLE_OVERSHOOT + NEEDLE_WIDTH if style == "zones" else 0
    base = _MARGIN + reach
    side, top, bottom = base, base, base
    label_radius_extra = reach + RING + LABEL_GAP
    if marker_label:
        text_px = approx_text_len(value, value_format) * CHAR_PX
        side, top, bottom = _label_margins(angle, text_px, width / 2 - base,
                                           label_radius_extra, base)
    if height is None:
        height = math.ceil(top + max(1.0, width / 2 - side) + bottom)

    g = _Geometry(side, top, bottom, thickness)
    tips = tooltip(missing, y_title, value_format)
    layers = []

    if style == "zones":
        layers += _zone_arcs(data, g, zones, min_value, span, rounded, tips)
    else:
        layers.append(g.arc(data, _START, _END, color=theme.NEUTRAL, opacity=TRACK_OPACITY,
                            rounded=rounded, tooltip=tips))
        if progress > 0:
            layers.append(g.arc(data, _START, angle, color=value_color, rounded=rounded,
                                tooltip=tips))

    if marker and style == "zones":
        layers += _needle(data, g, angle, tips)
    elif marker:
        layers.append(_dot(data, g, angle, value_color, rounded, tips))

    if marker_label:
        layers.append(_marker_label(data, g, angle, label_radius_extra, value_format))

    if show_label:
        layers += _center_labels(data, g, missing, label_type, icon, show_max,
                                 value_format, value_color, len(value_text), len(subtitle),
                                 tips)

    return finalize(alt.layer(*layers), width=width, height=height, title=title,
                    padding=NO_PADDING)


class _Geometry:
    """
    Vega expressions of the half ring: radius, center and points in polar coordinates. The
    angle is in radians like Vega's theta: 0 = 12 o'clock, clockwise.
    """

    def __init__(self, side: float, top: float, bottom: float, thickness: float):
        self.thickness = thickness
        self.r = f"(max(1, min(width / 2 - {side}, height - {top} - {bottom})))"
        self.inner = f"({self.r} * {1 - thickness})"
        self.mid = f"({self.r} * {1 - thickness / 2})"  # central line of the ring
        self.cx = "(width / 2)"
        # Vertical center: the block (margin + radius + margin) centered in the height
        self.cy = f"((height + {top} - {bottom} + {self.r}) / 2)"

    def point(self, radius: str, angle: float) -> dict:
        """x, y properties of the point at `radius` (expression) and `angle` from the center."""
        return {
            "x": alt.ExprRef(f"{self.cx} + {radius} * {math.sin(angle)!r}"),
            "y": alt.ExprRef(f"{self.cy} - {radius} * {math.cos(angle)!r}"),
        }

    def arc(self, data: pd.DataFrame, start: float, end: float, *, color: str | None,
            rounded: bool, tooltip: list, opacity: float = 1.0) -> alt.Chart:
        """Stretch of the ring from `start` to `end`, in `color` (None = the theme's). d3 limits
        the radius of the corners to half the thickness: a large value gives semicircular
        ends."""
        # A stretch entirely past the turn (both angles > 2π) is drawn correctly, but Vega
        # miscalculates its bounds and the chart grows downwards: one turn less
        if start >= 2 * math.pi:
            start, end = start - 2 * math.pi, end - 2 * math.pi
        return alt.Chart(data).mark_arc(
            x=alt.ExprRef(self.cx), y=alt.ExprRef(self.cy),
            outerRadius=alt.ExprRef(self.r), innerRadius=alt.ExprRef(self.inner),
            theta=start, theta2=end, opacity=opacity,
            cornerRadius=999 if rounded else 0,
        ).encode(color=theme.color_channel(color), tooltip=tooltip)

    @property
    def cap_angle(self) -> float:
        """
        Angle taken by a rounded end: the center of the semicircle of the end is at this angle
        from the edge of the stretch (it doesn't depend on the radius).
        """
        t = self.thickness
        return math.asin((t / 2) / (1 - t / 2))


def _validate(label_type, icon, show_label, thickness):
    if label_type not in ("value", "icon"):
        raise ValueError(f"label_type must be 'value' or 'icon', got {label_type!r}")
    if show_label and label_type == "icon" and not icon:
        raise ValueError('label_type="icon" requires the icon parameter')
    if not 0 < thickness <= _MAX_THICKNESS:
        raise ValueError(f"thickness must be in (0, {_MAX_THICKNESS}], got {thickness!r}")


def _zone_arcs(data, g: _Geometry, zones, lo: float, span: float, rounded: bool,
               tooltip: list) -> list[alt.Chart]:
    """
    Stretches of the zones. Rounding each one would leave notches between zones, so only the
    two ends of the ring are rounded: below, a rounded "cap" at each end (in the color of its
    zone) and above it the straight stretches, which start and end where the curve of the cap
    finishes.
    """
    def angle(v: float) -> float:
        return _START + math.pi * (v - lo) / span

    arcs = [(angle(a), angle(b), c) for a, b, c in zones]
    if not rounded:
        return [g.arc(data, a, b, color=c, rounded=False, tooltip=tooltip)
                for a, b, c in arcs]
    cap = g.cap_angle
    # The cap measures 3 curves and not 2: with 2 its two semicircles touch and Vega
    # miscalculates the bounds (the chart grows). The excess stays below the straight stretch
    first, last = arcs[0], arcs[-1]
    layers = [
        g.arc(data, _START, min(_START + 3 * cap, first[1]), color=first[2],
              rounded=True, tooltip=tooltip),
        g.arc(data, max(_END - 3 * cap, last[0]), _END, color=last[2],
              rounded=True, tooltip=tooltip),
    ]
    for i, (a, b, c) in enumerate(arcs):
        a = max(a, _START + cap) if i == 0 else a
        b = min(b, _END - cap) if i == len(arcs) - 1 else b
        if b > a:
            layers.append(g.arc(data, a, b, color=c, rounded=False, tooltip=tooltip))
    return layers


def _dot(data, g: _Geometry, angle: float, color: str | None, rounded: bool,
         tooltip: list) -> alt.Chart:
    """Dot at the end of the progress, in the color of the progress and with a white ring. With
    rounded ends it goes at the center of the semicircle of the end, not at its tip. Never
    closer to the ends of the ring than that center: on the bottom line it would stick out
    below the chart."""
    cap = g.cap_angle
    angle = min(max(angle - cap if rounded else angle, _START + cap), _END - cap)
    diameter = f"max({g.r} * {g.thickness} + {RING}, 6)"
    return alt.Chart(data).mark_point(
        **g.point(g.mid, angle), shape="circle", filled=True, opacity=1,
        stroke=theme.HALO, strokeWidth=RING, size=alt.ExprRef(f"pow({diameter}, 2)"),
    ).encode(color=theme.color_channel(color), tooltip=tooltip)


def _needle(data, g: _Geometry, angle: float, tooltip: list) -> list[alt.Chart]:
    """Needle that crosses the ring at the value: a dark stroke over a white outline, visible on
    any zone and on a light or dark background."""
    # It is a very narrow arc and not a rule: Vega-Lite doesn't support expressions in the
    # position of a rule. Its angular width comes from the thickness in px over the central
    # line of the ring; the outline is the same needle, slightly larger, below
    if angle >= 2 * math.pi + 0.5:  # see _Geometry.arc: the bounds fail past the turn
        angle -= 2 * math.pi
    layers = []
    for color, width, grow in [(theme.HALO, NEEDLE_WIDTH + 2 * RING, RING),
                               (theme.TEXT_ON_LIGHT_FILL, NEEDLE_WIDTH, 0)]:
        half = f"{width / 2} / {g.mid}"
        layers.append(alt.Chart(data).mark_arc(
            x=alt.ExprRef(g.cx), y=alt.ExprRef(g.cy), color=color, cornerRadius=999,
            innerRadius=alt.ExprRef(f"max(0, {g.inner} - {NEEDLE_OVERSHOOT + grow})"),
            outerRadius=alt.ExprRef(f"{g.r} + {NEEDLE_OVERSHOOT + grow}"),
            theta=alt.ExprRef(f"{angle!r} - {half}"),
            theta2=alt.ExprRef(f"{angle!r} + {half}"),
        ).encode(tooltip=tooltip))
    return layers


def _label_align(angle: float) -> tuple[str, str]:
    """(align, baseline) of the marker label so it faces outwards."""
    dx, dy = math.sin(angle), math.cos(angle)  # dy > 0 = upwards
    align = "left" if dx > 0.25 else "right" if dx < -0.25 else "center"
    baseline = "bottom" if dy > 0.25 else "middle"
    return align, baseline


def _label_margins(angle: float, text_px: float, radius: float, extra: float,
                   base: float) -> tuple[float, float, float]:
    """
    Margins (side, top, bottom) in px so the marker label fits, with the estimated radius
    `radius`. When they are reserved the real radius shrinks and the label, which goes at a
    proportional distance, gets closer: the estimate is on the safe side.
    """
    align, baseline = _label_align(angle)
    r = radius + extra
    x, y = r * math.sin(angle), r * math.cos(angle)
    x_lo = {"left": x, "right": x - text_px, "center": x - text_px / 2}[align]
    y_lo = y if baseline == "bottom" else y - LINE_PX / 2
    over_side = max(abs(x_lo), abs(x_lo + text_px)) - radius
    over_top = y_lo + LINE_PX - radius
    return (base + max(0.0, over_side), base + max(0.0, over_top),
            base + max(0.0, -y_lo))


def _marker_label(data, g: _Geometry, angle: float, extra: float,
                  value_format: str) -> alt.Chart:
    """The value next to the marker, outside the ring."""
    align, baseline = _label_align(angle)
    return alt.Chart(data).mark_text(
        **g.point(f"({g.r} + {extra})", angle), align=align, baseline=baseline,
        fontSize=LABEL_SIZE, color=theme.NEUTRAL,
    ).encode(text=alt.Text(f"{VALUE}:Q", format=value_format))


def _center_labels(data, g: _Geometry, missing: bool, label_type: str, icon: str | None,
                   show_max: bool, value_format: str, color: str | None,
                   value_len: int, sub_len: int, tooltip: list) -> list[alt.Chart]:
    """
    Center texts: the value (or the icon) and the maximum below. The font size comes from the
    inner radius and shrinks if the text is long, so it fits inside the half ring. The value
    has an explicit tooltip: otherwise, Streamlit would show that of the color encoding.
    """
    inner = g.inner
    layers = []
    # Baseline of the bottom text, just above the line of the ends
    sub_size = f"max(min({inner} * 0.14, {inner} * 1.5 / {max(sub_len, 1) * 0.55}), 9)"
    if show_max:
        layers.append(alt.Chart(data).mark_text(
            x=alt.ExprRef(g.cx), y=alt.ExprRef(f"{g.cy} - {inner} * 0.06"),
            baseline="alphabetic", fontSize=alt.ExprRef(sub_size), color=theme.NEUTRAL,
        ).encode(text=f"{_SUB}:N"))
    # Bottom of the main block (value or icon): above the bottom text
    above = f"({g.cy} - {inner} * 0.06 - {sub_size} * 1.5)" if show_max \
        else f"({g.cy} - {inner} * 0.08)"

    base = alt.Chart(data).encode(color=theme.color_channel(color), tooltip=tooltip)
    if label_type == "icon":
        name = icon.removeprefix(":material/").removesuffix(":")
        size = f"max({inner} * 0.5, 12)"
        # As in kpi_donut_chart: the "middle" baseline is designed for letters and the glyph sits
        # ~25% of the size higher; dy lowers it
        layers.append(base.mark_text(
            text=name, font="Material Symbols Rounded",
            x=alt.ExprRef(g.cx), y=alt.ExprRef(f"{above} - {size} / 2"),
            fontSize=alt.ExprRef(size), dy=alt.ExprRef(f"{size} * 0.25"),
        ))
        return layers

    size = f"max(min({inner} * 0.4, {inner} * 1.6 / {max(value_len, 1) * 0.6}), 10)"
    style = {"x": alt.ExprRef(g.cx), "y": alt.ExprRef(above), "baseline": "alphabetic",
             "fontSize": alt.ExprRef(size), "fontWeight": "bold"}
    if missing:
        layers.append(base.mark_text(text=_MISSING, **style))
    else:
        layers.append(base.mark_text(**style).encode(
            text=alt.Text(f"{VALUE}:Q", format=value_format)))
    return layers
