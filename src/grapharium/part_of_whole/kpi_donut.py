"""
KPI donut: a single ring that shows the progress of an indicator (0.75 -> 75%), designed
for KPI cards next to st.metric.

Unlike donut_chart, it doesn't take a DataFrame: the input is a single number.
"""

import math
from typing import Literal

import altair as alt
import pandas as pd

from grapharium.core import NO_PADDING, ValueFormat, finalize
from grapharium.core import theme

_VALUE = "_gph_value"  # internal column with the value
_TRACK_OPACITY = 0.25  # the ring background: translucent gray, visible in light and dark
_MARGIN = 4  # px between the ring and the edge (no padding, to align in Streamlit)
_MISSING = "–"  # center text when there is no value


def kpi_donut_chart(
    value: float | None,
    *,
    size: int = 100,
    title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ".0%",
    show_label: bool = True,
    label_type: Literal["value", "icon"] = "value",
    icon: str | None = None,
    thickness: float = 0.25,
    color: str | None = None,
    rounded: bool = True,
) -> alt.LayerChart:
    """
    KPI donut: a ring that fills up with the progress of an indicator, from 12 o'clock and
    clockwise, with the value or an icon at the center.

    Exceptions to the base contract: it takes a number and not a DataFrame (there are no
    columns, `tooltip_fields` or `series`); it is square (`size` instead of
    `width`/`height`); it has no axes, hover, click selection or zoom/pan, because there is a
    single element.

    In Streamlit, render it with st.altair_chart(chart, width="content"): the default
    width="stretch" replaces the width of the spec with that of the container. No padding, so
    it is centered when aligned with st.container(horizontal=True).

    Parameters
    ----------
    value : progress as a proportion (0.75 -> 75%), integer or decimal. The ring is limited to
        0-1 (full above 100%, empty below 0), but the tooltip and the center text show the real
        value. None or NaN = empty ring and "–" at the center.
    size : width and height in px (always square).
    title : chart title (None = no title). It usually works better in an st.metric next to
        it.
    y_title : name of the value in the tooltip. None = "Progress".
    value_format : d3 format of the value at the center and in the tooltip. Percentage ones
        (".0%", ".1%") multiply by 100: 0.75 -> 75%.
    show_label : shows something at the center of the ring (value or icon).
    label_type : what is shown at the center: "value" (the value with `value_format`) or
        "icon" (the icon in `icon`).
    icon : Material Symbols icon for label_type="icon", as in Streamlit (":material/savings:")
        or just the name ("savings"). It is drawn with the "Material Symbols Rounded" font
        that comes with Streamlit; the name is a ligature, so where the font isn't loaded
        (e.g. in a notebook) the name is shown.
    thickness : thickness of the ring as a fraction of the radius (0 < thickness <= 1).
    color : color of the progress and of the center text. None = the first of the theme's
        categorical palette (in Streamlit, the one in config.toml for the light or dark mode).
        For a custom color, a mid tone works best, readable on light and dark backgrounds: the
        Streamlit theme doesn't change it.
    rounded : rounds the ends of the progress.
    """
    if not 0 < thickness <= 1:
        raise ValueError(f"thickness must be in (0, 1], got {thickness!r}")
    if show_label and label_type == "icon" and not icon:
        raise ValueError('label_type="icon" requires the icon parameter')

    missing = value is None or pd.isna(value)
    value = None if missing else float(value)
    progress = 0.0 if missing else min(max(value, 0.0), 1.0)
    data = theme.with_theme_color(pd.DataFrame({_VALUE: [value]}))

    # Radii as Vega expressions over the real size of the view: the ring fits even if the view
    # isn't square (a title takes some height, or it is rendered with width="stretch")
    outer = f"(max(1, min(width, height) / 2 - {_MARGIN}))"
    inner = f"({outer} * {1 - thickness})"
    ring = {"outerRadius": alt.ExprRef(outer), "innerRadius": alt.ExprRef(inner)}
    tooltip = (
        [] if missing
        else [alt.Tooltip(f"{_VALUE}:Q", title=y_title or "Progress", format=value_format)]
    )

    # Background: the full ring in translucent gray
    track = alt.Chart(data).mark_arc(
        **ring, theta=0, theta2=2 * math.pi, color=theme.NEUTRAL, opacity=_TRACK_OPACITY,
    ).encode(tooltip=tooltip)
    layers = [track]

    # Progress above it, in its own layer to round only its ends. d3 limits the radius of the
    # corners to half the thickness: a large value gives semicircular ends
    if progress > 0:
        layers.append(
            alt.Chart(data).mark_arc(
                **ring, theta=0, theta2=2 * math.pi * progress,
                cornerRadius=999 if rounded else 0,
            ).encode(color=theme.color_channel(color), tooltip=tooltip)
        )

    if show_label:
        layers.append(_center_label(data, missing, label_type, icon, inner,
                                    value_format, color, tooltip))

    return finalize(alt.layer(*layers), width=size, height=size, title=title,
                    padding=NO_PADDING)


def _center_label(
    data: pd.DataFrame,
    missing: bool,
    label_type: Literal["value", "icon"],
    icon: str | None,
    inner: str,
    value_format: str,
    color: str | None,
    tooltip: list,
) -> alt.Chart:
    """Center text: the icon, the formatted value or "–" if there is no value. The tooltip is
    explicit: otherwise, Streamlit would show that of the color encoding."""
    base = alt.Chart(data).encode(color=theme.color_channel(color), tooltip=tooltip)
    if label_type == "icon":
        # ":material/savings:" -> "savings" (the font turns the name into the glyph)
        name = icon.removeprefix(":material/").removesuffix(":")
        size = f"max({inner}, 12)"
        # Vega's "middle" baseline is designed for letters; the glyph sits ~25% of the size higher,
        # so dy lowers it to the center of the ring
        return base.mark_text(
            text=name, font="Material Symbols Rounded",
            fontSize=alt.ExprRef(size), dy=alt.ExprRef(f"{size} * 0.25"),
        )
    style = {"fontSize": alt.ExprRef(f"max({inner} * 0.45, 10)"), "fontWeight": "bold"}
    if missing:
        return base.mark_text(text=_MISSING, **style)
    return base.mark_text(**style).encode(text=alt.Text(f"{_VALUE}:Q", format=value_format))
