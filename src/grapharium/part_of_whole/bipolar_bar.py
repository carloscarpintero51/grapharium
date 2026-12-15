"""
Bipolar scale bar: where each value falls between two opposite poles.

Each row is a scale with a pole on each side (Extraverted / Introverted, Cheap /
Expensive...) and a value between them. It is drawn as a horizontal track colored with the
palette (by default the diverging one: one color per pole), a marker at the position of
the value and, above it, how much it leans towards the dominant pole ("67% Introverted").
The poles go at the sides as axis labels; the dominant one, in bold.

It is the typical profile of a personality test or of a semantic differential (surveys
with pairs of opposite adjectives).

Layers, from bottom to top: track, marker, label (number + pole) and an invisible hover
strip, which carries the right axis and defines the color scale.
"""

import json
from typing import Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    ChartWidth,
    ValueFormat,
    build_tooltip,
    click_selection,
    escape_field,
    finalize,
    format_value,
    hover_selection,
    value_axis,
)
from grapharium.core.formatting import Palette
from grapharium.core import theme
from grapharium.core.theme import palette_scale

# Hover / click opacity and hover strip: the same as in the other bars
from grapharium.distribution import _bars as b

BipolarColorScheme = Literal["diverging", "sequential", "categorical"]
LabelMode = Literal["percent", "value"]

_COLOR_SCHEMES = ("diverging", "sequential", "categorical")
_LABEL_MODES = ("percent", "value")

_ROW_PX = 64  # height per scale with height=None
_MIN_HEIGHT = 80  # minimum height with height=None (a single scale)
_LABEL_GAP = 6  # px between the marker and the label above it
_LABEL_SIZE = 13
_AXIS_LABEL_SIZE = 13
_AXIS_GAP = 10  # px between the edge of the marker (at one end) and the name of the pole
_RING = 3  # thickness of the marker ring (px)
_HOVER_GROW = 1.3  # the marker under the cursor grows by this factor
_DIM_POLE = 0.6  # opacity of the name of the non-dominant pole
_GRADIENT_STOPS = 32  # colors Vega takes from the scale for the gradient of the track
# Margin (fraction of the range) that separates the label from the ends of the track, so a
# label at 0% or 100% doesn't leave the chart
_LABEL_MARGIN = 0.12
# Lightness (CIELAB L*, 0-100) of the text and the ring taken from the palette. Between 50
# and 60 a color is readable on a light (#ffffff) and a dark (#201c1d) background with a
# contrast >= 3:1; palette colors outside that range (the light center of the diverging one,
# its very dark ends) are lightened or darkened without changing their hue.
_TEXT_LIGHTNESS = (50, 60)

# Internal columns (prefixed so they don't clash with the user's)
_VALUE = "_gph_value"
_POS = "_gph_pos"  # value clipped to the domain: where the marker goes
_SHARE = "_gph_share"  # position from 0 (left pole) to 1 (right pole)
_LEAN = "_gph_lean"  # how much it leans towards the dominant pole (0.5 to 1)
_LEFT = "_gph_left"
_RIGHT = "_gph_right"
_POLE = "_gph_pole"  # dominant pole ("" at the exact center)
_LEANING = "_gph_leaning"  # tooltip text, e.g. "67% Introverted"
_LABEL_AT = "_gph_label_at"  # position of the label (away from the ends)
_COLOR = "_gph_color"  # what the color scale looks at: position, or scale if categorical


def bipolar_bar_chart(
    df: pd.DataFrame,
    x: str = "scale",
    y: str = "value",
    left: str = "left",
    right: str = "right",
    *,
    width: ChartWidth = "container",
    height: int | None = None,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = False,
    show_grid: bool = False,
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    domain: tuple[float, float] = (0.0, 1.0),
    color_scheme: BipolarColorScheme = "diverging",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    show_labels: bool = True,
    label_mode: LabelMode = "percent",
    percent_format: str = ".0%",
    track_size: int = 10,
    marker_size: int = 14,
) -> alt.LayerChart:
    """
    Bipolar scale bars: for each scale, where its value falls between two opposite poles and
    which one it leans towards.

    One row per scale: a horizontal track from the left pole (start of `domain`) to the right
    one (end of `domain`), colored with the palette; a marker at the value and above it the
    lean, e.g. "67% Introverted": the value is 67% of the way to the right pole. The names of
    the poles go at the sides (left and right axes), the dominant one in bold and the other
    dimmed. Hovering over a scale makes its marker grow, dims the others, and the tooltip
    gives the scale, the value and the lean. No zoom/pan: the track is a fixed scale between
    two poles, and there is nothing to explore outside it.

    Sample data (personality profile)::

        | scale  | left        | right       | value |
        | Energy | Extraverted | Introverted | 0.67  |  -> "67% Introverted"
        | Mind   | Intuitive   | Observant   | 0.30  |  -> "70% Intuitive"

    Parameters
    ----------
    df : DataFrame with one row per scale (or several: they are averaged). It is not
        modified.
    x : column that identifies each scale (e.g. "Energy"). It is not drawn: it appears in the
        tooltip and is what the click returns. The order is the order of appearance in `df`,
        from top to bottom. Rows without a scale (NaN) are dropped.
    y : numeric column with the value of each scale, within `domain`. Rows with NaN are
        dropped. Repeated rows (same scale, e.g. one per respondent) are averaged. A value
        outside `domain` is drawn at the end of the track; the tooltip gives the real value.
    left : column with the name of the left pole (the one at the start of `domain`).
    right : column with the name of the right pole (the one at the end of `domain`). With
        repeated rows, the first name of each pole is used.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. None = 64 px per scale (minimum 80), so the scales aren't too far
        apart with few rows or too tight with many.
    title : chart title (None = no title).
    x_title : name of the scale in the tooltip. None = the name of the `x` column. The scales
        have no axis of their own: the poles go at the sides.
    y_title : title of the value axis (if shown) and name of the value in the tooltip. None =
        axis without a title and, in the tooltip, the name of the `y` column.
    value_format : d3 format of the value in the tooltip and in the label with
        label_mode="value" (e.g. ",.1f" -> 5.3).
    axis_format : d3 format of the value axis tick labels (e.g. ".0%"). None = Vega's
        automatic format. Only with show_value_axis.
    show_value_axis : shows the tick labels (numbers) of the value axis below the tracks.
        Hidden by default: the label already gives the position.
    show_grid : shows the vertical grid lines (they go behind the tracks). Hidden by default.
    tooltip_fields : extra columns in the tooltip (first value of each scale).
    selection_name : name of the click selection (per scale, field `x`); the other scales are
        dimmed. Use it with st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. None = no selection.
    domain : (start, end) of the scale: the start is the left pole and the end the right one.
        (0, 1) by default (proportions); e.g. (1, 7) for a 7-point Likert scale or (-1, 1) for
        a score with 0 as neutral. The center is the neutral point: the central color of the
        diverging palette and 50%.
    color_scheme : how the track is colored:
        "diverging" (default): one color per pole, moving apart from the center (soft at the
        center, more intense towards each pole);
        "sequential": from light to dark, from the left pole to the right one (when the scale
        goes from "less" to "more" of something);
        "categorical": each scale in a solid color.
        The marker ring and the number of the label take the color of their position (or of
        their scale, in the categorical one), lightened or darkened just enough to be readable
        in light and dark themes. Without `palette`, the colors come from the theme (in
        Streamlit, from config.toml; the sequential one is reversed in dark mode).
    palette : custom colors instead of the theme's. `color_scheme` still decides how they are
        spread:
        the name of a Vega scheme: diverging ones such as "redblue", "blueorange",
        "purplegreen"; sequential ones such as "blues", "viridis"; categorical ones such as
        "tableau10", "set2" (the editor suggests them all; list at
        https://vega.github.io/vega/docs/schemes/);
        a list of CSS colors: from the left pole to the right one, and Vega interpolates
        between them (in the diverging one, the one at the center is the neutral point) or, in
        the categorical one, one per scale in their order (cycling if there are more scales
        than colors).
        A custom palette looks the same in Streamlit's light and dark modes.
        None = the theme's palette.
    reverse_palette : reverses the order of the colors (of the custom palette or the
        theme's), e.g. so the left pole takes the color of the right one.
    show_labels : writes above each marker how much it leans towards the dominant pole.
    label_mode : which number the label has, followed by the dominant pole:
        "percent" (default): the percentage of the way to that pole ("67% Introverted"), with
        `percent_format`;
        "value": the value itself with `value_format` ("5.3 Expensive"), for scales whose
        number is already meaningful (Likert, scores).
        At the exact center there is no dominant pole: only the number.
    percent_format : d3 format of the percentage in the label and the tooltip
        (e.g. ".1%" -> 66.7%).
    track_size : thickness of the track in px.
    marker_size : diameter of the marker in px.
    """
    _validate(domain, color_scheme, label_mode)
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    lo, hi = float(domain[0]), float(domain[1])
    categorical = color_scheme == "categorical"

    data = _prepare(df, x, y, left, right, lo, hi, percent_format)
    order = data[x].tolist()
    data[_COLOR] = data[x] if categorical else data[_POS]
    data[b.YMIN], data[b.YMAX] = lo, hi  # the track and the hover strip go from lo to hi
    if tooltip_fields:
        data = b.merge_tooltip_fields(data, df, x, tooltip_fields, "%Y-%m-%d")

    hover = hover_selection(x, nearest=False)  # nearest doesn't apply to bars
    click = click_selection(selection_name, x)
    opacity = b.bar_opacity(hover, click, None)
    rows = _rows(x, order, _pole_axis(data, x, _LEFT, "left", marker_size))
    # Color of the ring and the number: that of the color scale, readable in both themes
    tone = alt.expr(_readable_color_expr(f"datum.{_COLOR}"))

    # 1. Track: one bar per scale, from lo to hi. It carries the value axis.
    track = alt.Chart(data).mark_bar(
        height=track_size, cornerRadius=track_size / 2, fill=alt.expr(_track_fill(categorical)),
    ).encode(
        x=alt.X(f"{b.YMIN}:Q", title=y_title, scale=alt.Scale(domain=[lo, hi], nice=False),
                axis=value_axis(axis_format, show_value_axis, show_grid)),
        x2=f"{b.YMAX}:Q", y=rows, opacity=opacity,
    )
    # 2. Marker: light disc with a ring in the color of its position
    marker = alt.Chart(data).mark_point(
        filled=True, fill=theme.HALO, stroke=tone, strokeWidth=_RING,
    ).encode(
        x=f"{_POS}:Q", y=rows, opacity=opacity,
        size=alt.when(hover).then(alt.value((marker_size * _HOVER_GROW) ** 2))
        .otherwise(alt.value(marker_size**2)),
    )
    layers = [track, marker]

    if show_labels:
        # Two texts that meet at the marker: the number (in the color of the position) on its
        # left and the pole (gray) on its right. This way the whole is more or less centered over
        # the marker without having to measure the text.
        above = {"baseline": "bottom", "fontSize": _LABEL_SIZE, "fontWeight": 600,
                 "dy": -(max(marker_size, track_size) / 2 + _LABEL_GAP)}
        number = (alt.Text(f"{_LEAN}:Q", format=percent_format) if label_mode == "percent"
                  else alt.Text(f"{_VALUE}:Q", format=value_format))
        label = alt.Chart(data).encode(x=f"{_LABEL_AT}:Q", y=rows, opacity=opacity)
        layers += [
            label.mark_text(align="right", dx=-2, fill=tone, **above).encode(text=number),
            label.mark_text(align="left", dx=2, color=theme.NEUTRAL, **above)
            .encode(text=f"{_POLE}:N"),
        ]

    tooltip = build_tooltip([
        alt.Tooltip(f"{x}:N", title=x_title or x),
        alt.Tooltip(f"{_VALUE}:Q", title=y_title or y, format=value_format),
        alt.Tooltip(f"{_LEANING}:N", title="Leaning"),
    ], tooltip_fields)
    # 3. Hover strip (on top of everything). It carries the right axis (right pole) and the
    # color channel, which creates the scale read by the gradient, the ring and the number.
    right_rows = _rows(x, order, _pole_axis(data, x, _RIGHT, "right", marker_size))
    hover_layer = b.hover_layer(data, right_rows, tooltip, hover, click, "horizontal").encode(
        color=alt.Color(
            f"{_COLOR}:{'N' if categorical else 'Q'}", legend=None,
            sort=order if categorical else None,
            scale=_color_scale(color_scheme, palette, reverse_palette, lo, hi),
        ),
    )

    # Two groups with their own scale axis (left and right poles) over the same scale: the
    # rows match.
    chart = alt.layer(alt.layer(*layers), hover_layer).resolve_axis(y="independent")
    if height is None:
        height = max(_MIN_HEIGHT, _ROW_PX * len(order))
    return finalize(chart, width=width, height=height, title=title)


def _validate(domain: tuple[float, float], color_scheme: str, label_mode: str) -> None:
    """Clear errors for options not in their list or a meaningless domain."""
    if color_scheme not in _COLOR_SCHEMES:
        raise ValueError(f"bipolar_bar_chart: color_scheme must be one of "
                         f"{list(_COLOR_SCHEMES)}; got {color_scheme!r}.")
    if label_mode not in _LABEL_MODES:
        raise ValueError(f"bipolar_bar_chart: label_mode must be one of "
                         f"{list(_LABEL_MODES)}; got {label_mode!r}.")
    try:
        lo, hi = (float(v) for v in domain)
    except (TypeError, ValueError):
        raise ValueError(f"bipolar_bar_chart: domain must be (start, end) numbers; "
                         f"got {domain!r}.") from None
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise ValueError(f"bipolar_bar_chart: domain must go from a lower to a higher "
                         f"number; got {domain!r}.")


def _prepare(
    df: pd.DataFrame,
    x: str,
    y: str,
    left: str,
    right: str,
    lo: float,
    hi: float,
    percent_format: str,
) -> pd.DataFrame:
    """
    One row per scale (in order of appearance): mean value, position on the track, lean,
    dominant pole and where the label goes.
    """
    data = pd.DataFrame({
        x: df[x],
        _VALUE: pd.to_numeric(df[y], errors="coerce"),
        _LEFT: df[left],
        _RIGHT: df[right],
    }).dropna(subset=[x, _VALUE])
    data[x] = data[x].astype(str)
    data[_LEFT] = data[_LEFT].fillna("").astype(str)
    data[_RIGHT] = data[_RIGHT].fillna("").astype(str)
    data = data.groupby(x, sort=False, as_index=False).agg(
        **{_VALUE: (_VALUE, "mean"), _LEFT: (_LEFT, "first"), _RIGHT: (_RIGHT, "first")},
    )

    data[_POS] = data[_VALUE].clip(lo, hi)
    share = (data[_POS] - lo) / (hi - lo)
    data[_SHARE] = share
    data[_LEAN] = np.maximum(share, 1 - share)
    data[_POLE] = np.select([share > 0.5, share < 0.5], [data[_RIGHT], data[_LEFT]], "")
    data[_LEANING] = [
        f"{format_value(lean, percent_format)} {pole}".strip()
        for lean, pole in zip(data[_LEAN], data[_POLE])
    ]
    margin = _LABEL_MARGIN * (hi - lo)
    data[_LABEL_AT] = data[_POS].clip(lo + margin, hi - margin)
    return data


def _rows(x: str, order: list, axis: alt.Axis) -> alt.Y:
    """One row per scale, in input order (the first one at the top)."""
    return alt.Y(
        field=escape_field(x), type="nominal", sort=order, title=None, axis=axis,
        scale=alt.Scale(paddingInner=b.PADDING),
    )


def _color_scale(
    scheme: BipolarColorScheme,
    palette: Palette | None,
    reverse: bool,
    lo: float,
    hi: float,
) -> alt.Scale:
    """
    Color scale: the custom palette or the theme's (core.theme.palette_scale). In the
    continuous ones, the domain is that of the track, so its ends always take the colors at
    the ends of the palette; in the diverging one, with the central color at the center of the
    track (the neutral point).
    """
    diverging = scheme == "diverging"
    kwargs = palette_scale(palette, diverging=diverging, reverse=reverse)
    if scheme != "categorical":
        kwargs["domain"] = [lo, hi]
    if diverging:
        kwargs["domainMid"] = (lo + hi) / 2
    return alt.Scale(**kwargs)


def _track_fill(categorical: bool) -> str:
    """
    Fill of the track (Vega expression): in the categorical one, the color of its scale;
    otherwise, a gradient from left to right with the colors of the color scale (Vega's
    gradient function). As the track covers the whole domain of the scale, each point of the
    track has the color of its value. It is done in Vega because with a Vega scheme by name
    the colors aren't known in Python.
    """
    if categorical:
        return f"scale('color', datum.{_COLOR})"
    return f"gradient('color', [0, 0], [1, 0], {_GRADIENT_STOPS})"


def _readable_color_expr(key: str) -> str:
    """
    Vega expression with the color of the scale for `key` (expression of the value the scale
    looks at), with its L* lightness brought to _TEXT_LIGHTNESS: the same hue, readable on
    light and dark backgrounds (theme rule: text in mid tones).
    """
    low, high = _TEXT_LIGHTNESS
    color = f"hcl(scale('color', {key}))"
    return f"'' + hcl({color}.h, {color}.c, clamp({color}.l, {low}, {high}))"


def _pole_axis(
    data: pd.DataFrame, x: str, pole: str, orient: str, marker_size: int,
) -> alt.Axis:
    """
    Axis of the scales that, instead of the name of each scale, writes its left
    (orient="left") or right ("right") pole. The dominant pole is in bold and the other one
    dimmed. The scale -> pole mapping is written in the label expression.
    """
    scales = json.dumps(data[x].tolist(), ensure_ascii=False)
    poles = json.dumps(data[pole].tolist(), ensure_ascii=False)
    leans = data[_SHARE] < 0.5 if pole == _LEFT else data[_SHARE] > 0.5
    dominant = json.dumps(data.loc[leans, x].tolist(), ensure_ascii=False)
    is_dominant = f"indexof({dominant}, datum.value) >= 0"
    return alt.Axis(
        orient=orient, labelExpr=f"{poles}[indexof({scales}, datum.value)]",
        domain=False, ticks=False, grid=False, labelFontSize=_AXIS_LABEL_SIZE,
        labelPadding=marker_size / 2 + _AXIS_GAP, labelLimit=160,
        labelFontWeight={"condition": {"test": is_dominant, "value": "bold"},
                         "value": "normal"},
        labelOpacity={"condition": {"test": is_dominant, "value": 1},
                      "value": _DIM_POLE},
    )
