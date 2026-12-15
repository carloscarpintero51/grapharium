"""
Shared pieces of the gauges (gauge_chart and linear_gauge_chart): the reading of the value
within the range, the zones (traffic light), the tooltip and the marker sizes. The only
thing that changes between them is how they are drawn: half ring or bar.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import altair as alt
import pandas as pd

from grapharium.core import theme

GaugeStyle = Literal["progress", "zones"]

TRACK_OPACITY = 0.25  # translucent gray track, as in kpi_donut_chart
RING = 2  # white ring of the end dot and outline of the needle (px)
NEEDLE_WIDTH = 3  # thickness of the needle (px)
NEEDLE_OVERSHOOT = 4  # px the needle sticks out of the track on each side
LABEL_GAP = 4  # px between the marker and its label
LABEL_SIZE = 12
CHAR_PX = 7.0  # average width of a character at fontSize 12 (to reserve room)
LINE_PX = 15  # height of a line at fontSize 12

# Internal columns (prefixed so they don't clash with anything)
VALUE = "_gph_value"
MAX = "_gph_max"
PCT = "_gph_pct"

# (start, end, color) in the units of the value; color None = the theme's
# (core.theme.color_channel)
Zone = tuple[float, float, str | None]


@dataclass(frozen=True)
class GaugeReading:
    """The value, already validated and placed in the range, with its zones and its color."""

    value: float | None  # None if there is no value (None or NaN)
    progress: float  # position in the range, from 0 to 1 (clipped)
    zones: list[Zone]  # stretches of the track; without thresholds, a single one in `color`
    # Color of the progress and of the value: that of its zone (gray without a value). None =
    # the theme's
    color: str | None
    # One row with VALUE, MAX and PCT, for the tooltip and labels, and the column read by
    # core.theme.theme_color
    data: pd.DataFrame

    @property
    def missing(self) -> bool:
        return self.value is None


def read_gauge(
    value: float | None,
    min_value: float,
    max_value: float,
    style: str,
    thresholds: Sequence[float] | None,
    zone_colors: Sequence[str] | None,
    higher_is_better: bool,
    color: str | None,
) -> GaugeReading:
    """Validates the common parameters and places `value` between `min_value` and `max_value`.
    `color` None = the first of the theme's categorical palette."""
    finite = math.isfinite(min_value) and math.isfinite(max_value)
    if not finite or max_value <= min_value:
        raise ValueError(f"max_value must be greater than min_value, got "
                         f"min_value={min_value!r}, max_value={max_value!r}")
    if style not in ("progress", "zones"):
        raise ValueError(f"style must be 'progress' or 'zones', got {style!r}")
    # To a Python float: with NumPy 2, the repr of np.float64 (which pandas gives) is
    # "np.float64(0.5)", and written in a Vega expression it breaks the chart
    min_value, max_value = float(min_value), float(max_value)
    zones = _zones(thresholds, zone_colors, higher_is_better, min_value, max_value, color)

    missing = value is None or pd.isna(value)
    value = None if missing else float(value)
    span = max_value - min_value
    pct = None if missing else (value - min_value) / span
    return GaugeReading(
        value=value,
        progress=0.0 if missing else min(max(pct, 0.0), 1.0),
        zones=zones,
        color=theme.NEUTRAL if missing else _zone_color(value, bool(thresholds), zones, color),
        data=theme.with_theme_color(
            pd.DataFrame({VALUE: [value], MAX: [float(max_value)], PCT: [pct]}),
        ),
    )


def _zones(
    thresholds: Sequence[float] | None,
    zone_colors: Sequence[str] | None,
    higher_is_better: bool,
    lo: float,
    hi: float,
    color: str | None,
) -> list[Zone]:
    """Zones (start, end, color) clipped to the range; no empty stretch. Validates the
    limits and the colors."""
    if not thresholds:
        if zone_colors is not None:
            raise ValueError("zone_colors requires thresholds")
        return [(lo, hi, color)]
    limits = [float(t) for t in thresholds]
    if any(not math.isfinite(t) for t in limits) or any(
        b <= a for a, b in zip(limits, limits[1:])
    ):
        raise ValueError(f"thresholds must be finite and strictly increasing, got "
                         f"{list(thresholds)!r}")
    if zone_colors is None:
        if len(limits) > 2:
            raise ValueError("more than 2 thresholds require zone_colors "
                             f"({len(limits) + 1} colors)")
        colors = ([theme.POSITIVE, theme.WARNING, theme.NEGATIVE] if len(limits) == 2
                  else [theme.POSITIVE, theme.NEGATIVE])
        if higher_is_better:
            colors.reverse()
    else:
        colors = list(zone_colors)
        if len(colors) != len(limits) + 1:
            raise ValueError(f"zone_colors needs one color per zone: {len(limits) + 1} "
                             f"for {len(limits)} thresholds, got {len(colors)}")
    edges = [lo] + [min(max(t, lo), hi) for t in limits] + [hi]
    return [(a, b, c) for a, b, c in zip(edges, edges[1:], colors) if b > a]


def _zone_color(value: float, has_thresholds: bool, zones: list[Zone],
                color: str | None) -> str | None:
    """Color of the zone `value` falls in (outside the range, that of the end). Each limit is
    the start of the next zone."""
    if not has_thresholds:
        return color
    for _start, end, zone_color in zones:
        if value < end:
            return zone_color
    return zones[-1][2]


def tooltip(missing: bool, y_title: str | None, value_format: str) -> list:
    """Tooltip shared by all the layers with data: value, maximum and progress."""
    max_field = alt.Tooltip(f"{MAX}:Q", title="Max", format=value_format)
    if missing:
        return [max_field]
    return [
        alt.Tooltip(f"{VALUE}:Q", title=y_title or "Value", format=value_format),
        max_field,
        alt.Tooltip(f"{PCT}:Q", title="Progress", format=".0%"),
    ]
