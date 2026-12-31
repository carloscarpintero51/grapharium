"""
Packed bubble: how a total is split, as circles packed together, one per category, with an
area proportional to their value and the percentage (or the value) written inside. The
position means nothing: the circles are only grouped to take little room.

The position of each circle is computed in Python (Vega-Lite can't pack circles), in its own
units: radius = square root of the value. Vega converts units to px with the SAME scale on x
and y (the one that makes the group fit the real width and height) and centers it, so the
circles keep touching at any container width: if there is room to spare they stay centered,
if there isn't everything shrinks in proportion. That's why no Vega-Lite scales are used for
x/y but expressions (position and size in px).

Layers, from bottom to top: color key (invisible: it provides the color scale and the
legend), circles (tooltip, hover, click) and text.
"""

from typing import Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    NO_PADDING,
    ChartWidth,
    Palette,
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

BubbleLabel = Literal["share", "value", "name", "name_share", "name_value"]
BubbleStyle = Literal["soft", "solid"]
_LABELS = ("share", "value", "name", "name_share", "name_value")
_STYLES = ("soft", "solid")

# Assumed width (px) with width="container" to choose the shape of the group (wider than tall
# if the chart is). If the real one differs, the group just has more room around it.
_CONTAINER_WIDTH = 700
_MARGIN = 2  # free px between the circles and the edge of the chart

# "soft" style: fill = palette color mixed with white (pastel) and text = the same color with
# its CIELAB lightness capped (contrast with the pastel). It doesn't depend on the app's
# background: it is equally readable in light and dark themes.
_TINT = 0.2  # share of the color in the fill
_TEXT_LIGHTNESS = 40  # maximum lightness (0-100) of the text

# Text (px)
_MAX_FONT = 40  # maximum size of the number
_MIN_FONT = 9  # below this size it isn't written
_TEXT_SPAN = 1.5  # maximum width of the text, in radii (leaves a margin to the edge)
_CHAR_EM = 0.6  # average width of a character, in font sizes
_NUMBER_EM = 0.8  # maximum size of the number, in radii (so it doesn't fill the circle)
_NAME_MIN_RADIUS = 30  # minimum radius (px) to write the name above the number
_NAME_FONT = (10, 13)  # size of the name (min., max.)
_NAME_SCALE = 0.45  # size of the name relative to that of the number
_TWO_LINE_SHRINK = 0.75  # the number shrinks to leave room for the name
_LINE_GAP = 2  # px between the name and the number
_NAME_CHARS = 10  # with label="name", the size is computed for at most 10 letters

# Internal columns (prefixed so they don't clash with the user's)
_ID = "_gph_id"
_CX, _CY, _R = "_gph_cx", "_gph_cy", "_gph_r"  # center and radius (layout units)
_SHARE = "_gph_share"  # share of the total
_TEXT = "_gph_text"  # number written (value or percentage), already formatted
_FIT = "_gph_fit"  # maximum font size of the number, in radii


def packed_bubble_chart(
    df: pd.DataFrame,
    x: str = "category",
    y: str = "value",
    *,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    share_format: str = ".0%",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    label: BubbleLabel | None = "share",
    style: BubbleStyle = "soft",
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    legend_highlight: bool = True,
    gap: int = 4,
    palette: Palette | None = None,
    reverse_palette: bool = False,
) -> alt.LayerChart:
    """
    Packed bubble: one circle per category with an area proportional to its value, packed
    together without overlapping, with the percentage of the total inside.

    It answers "what part of the total is each category?" in an eye-catching way, for few
    categories (3-15) in cards or summaries. It is less precise than bars (the eye compares
    areas worse than lengths). Hovering highlights the circle and the tooltip gives its value
    and its share. No axes or zoom/pan: the position is not data.

    Parameters
    ----------
    df : DataFrame with one row per category. It is not modified.
    x : column with the categories (one circle per value). The color and the order of the
        legend follow the order of appearance in `df`; the circles are placed from largest to
        smallest (the largest at the center). It is shown and returned as text.
    y : numeric column with the value (the area of the circle). Repeated rows are added up;
        values <= 0 and NaN are dropped (they have no area).
    width : "container" fits the container; an int sets the width in px. The circles stay
        round and together at any width.
    height : height in px (of the circle area; the legend goes separately, above).
    title : chart title (None = no title).
    x_title : name of the categories in the tooltip. None = the name of the column.
    y_title : name of the value in the tooltip. None = the name of the column.
    value_format : d3 format of the value in the tooltip and in the value labels.
    share_format : d3 format of the percentage in the tooltip and in the labels
        (".0%" -> 48%, ".1%" -> 48.3%).
    tooltip_fields : extra columns in the tooltip (the first value of each category).
    selection_name : name of the click selection (per circle, field `x`). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. None = no selection.
    label : text inside each circle, as large as it fits:
        "share" (percentage, the default), "value" (the value with value_format), "name" (the
        category), "name_share" / "name_value" (the category in small text above the number, if
        the circle is large enough). None = no text.
        Circles that are too small get no text (it is in the tooltip).
    style : "soft" (pastel fill and text of the same color, darker) or "solid" (fill in the
        palette color and white or dark text depending on the contrast).
    show_legend : shows the color legend. Useful when the text is not the name.
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right".
    legend_highlight : clicking the legend highlights that category and dims the others
        (shift+click for several; double click clears). Only with the legend.
    gap : separation between circles (px).
    palette : custom colors instead of the theme's categorical palette: a Vega scheme by name
        ("tableau10", "set2", "dark2"...) or a list of CSS colors, one per bubble in the order
        of `x` (cycling if there are more). A custom palette looks the same in Streamlit's light
        and dark modes. None = the theme's (in Streamlit, the one in config.toml).
        A dict {category: color} sets the color of each category, whatever their order (the
        missing ones, in gray; only with a categorical scale).
    reverse_palette : reverses the order of the colors (of the custom palette or the theme's).
    """
    check_legend_position("packed_bubble_chart", legend_position)
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    _validate(label, style, gap)
    canvas_w = width if isinstance(width, int) else _CONTAINER_WIDTH
    data, order = _prepare(df, x, y)
    palette_kwargs = palette_scale(palette, diverging=False, reverse=reverse_palette,
                                   domain=order)
    _pack(data, aspect=canvas_w / max(height, 1))
    _label_text(data, y, label, value_format, share_format)
    if tooltip_fields:
        data = _merge_tooltip_fields(data, df, x, tooltip_fields)
    geo = _Geometry(data, gap)

    hover = hover_selection(_ID, nearest=False)
    click = click_selection(selection_name, escape_field(x))
    legend = (
        alt.selection_point(fields=[b.SERIES], bind="legend")
        if show_legend and legend_highlight else None
    )
    opacity = b.bar_opacity(hover, click, legend)
    tooltip = _tooltip(x, y, x_title, y_title, value_format, share_format,
                       tooltip_fields)
    position = {"x": geo.x, "y": geo.y}
    color = f"scale('color', datum['{b.SERIES}'])"

    # 1. Invisible color key: it creates the "color" scale (the theme's palette) and the
    #    legend. The circles can't use the color channel because their fill is computed from it
    #    (a `fill` makes Vega-Lite drop `color`).
    key = alt.Chart(data).mark_circle(size=0, opacity=0, **position).encode(
        color=alt.Color(
            f"{b.SERIES}:N", sort=order, title=None,
            # symbolOpacity: otherwise, the legend inherits the layer's opacity of 0
            legend=alt.Legend(orient=legend_position, symbolType="circle", symbolOpacity=1)
            if show_legend else None,
            scale=alt.Scale(**palette_kwargs) if palette_kwargs else alt.Undefined,
        ),
    )
    layers = [add_params(key, legend)]

    # 2. Circles
    fill = _tint(color) if style == "soft" else color
    circles = alt.Chart(data).mark_circle(size=geo.size, opacity=1, **position).encode(
        fill=alt.value(alt.ExprRef(fill)), opacity=opacity, tooltip=tooltip,
    )
    layers.append(add_params(circles, hover, click))

    # 3. Text: number (or name) centered and, in "name_*", the name above
    if label is not None:
        text_color = _text_color(color, style)
        text = alt.Chart(data).encode(color=text_color, opacity=opacity, tooltip=tooltip)
        two_lines = label.startswith("name_")
        main_field = escape_field(x) if label == "name" else _TEXT
        layers.append(
            text.mark_text(fontSize=geo.number_size, fontWeight=600,
                           limit=geo.text_limit, dy=geo.number_dy(two_lines),
                           **position)
            .encode(text=alt.Text(f"{main_field}:N"))
        )
        if two_lines:
            layers.append(
                text.mark_text(fontSize=geo.name_size, limit=geo.text_limit,
                               dy=geo.name_dy, **position)
                .encode(text=alt.Text(f"{escape_field(x)}:N"))
            )

    return finalize(alt.layer(*layers), width=width, height=height, title=title,
                    padding=NO_PADDING)


def _validate(label: str | None, style: str, gap: float) -> None:
    if label is not None and label not in _LABELS:
        raise ValueError(f"label must be one of {list(_LABELS)} or None, got {label!r}")
    if style not in _STYLES:
        raise ValueError(f"style must be one of {list(_STYLES)}, got {style!r}")
    if gap < 0:
        raise ValueError(f"gap must be >= 0, got {gap!r}")


def _prepare(df: pd.DataFrame, x: str, y: str) -> tuple[pd.DataFrame, list]:
    """
    One row per category with a value > 0, from largest to smallest (the placement order), and
    the order of appearance of the categories (that of the colors and the legend).
    """
    data = df[[x, y]].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna()
    data = data[data[y] > 0]
    data[x] = data[x].astype(str)
    data = data.groupby(x, sort=False, as_index=False)[y].sum()
    order = data[x].tolist()
    data[b.SERIES] = data[x]
    total = data[y].sum()
    data[_SHARE] = data[y] / total if total else 0.0
    data = data.sort_values(y, ascending=False, kind="stable").reset_index(drop=True)
    data[_ID] = range(len(data))
    return data, order


def _merge_tooltip_fields(
    data: pd.DataFrame, df: pd.DataFrame, x: str, fields: list[str],
) -> pd.DataFrame:
    """Adds the extra tooltip columns: the first value of each category."""
    extra_cols = [f for f in dict.fromkeys(fields) if f not in data.columns]
    if not extra_cols:
        return data
    extra = df[[x, *extra_cols]].dropna(subset=[x]).copy()
    extra[x] = extra[x].astype(str)
    return data.merge(extra.drop_duplicates(subset=x), on=x, how="left")


def _pack(data: pd.DataFrame, aspect: float) -> None:
    """
    Adds to `data` (from largest to smallest) the center and the radius of each circle, with
    radius = square root of the value (proportional area) and the group centered at (0, 0).
    """
    radii = np.sqrt(data[_SHARE].to_numpy(dtype=float))
    centers = _place_circles(radii, aspect)
    if len(radii):
        low = (centers - radii[:, None]).min(axis=0)
        high = (centers + radii[:, None]).max(axis=0)
        centers -= (low + high) / 2
    data[_CX], data[_CY], data[_R] = centers[:, 0], centers[:, 1], radii


def _place_circles(radii: np.ndarray, aspect: float) -> np.ndarray:
    """
    Places circles of radii `radii` (from largest to smallest) without overlapping: each one at
    the free spot closest to the center among those that leave it tangent to two already placed
    ones (or, if there is none, to one). The distance to the center counts x divided by
    `aspect`, so the group comes out as wide as the chart. Returns the centers (n, 2).
    """
    n = len(radii)
    centers = np.zeros((n, 2))
    if n > 1:
        centers[1] = (radii[0] + radii[1], 0.0)
    stretch = np.array([1 / max(aspect, 1e-9), 1.0])
    for k in range(2, n):
        placed, r_placed, r = centers[:k], radii[:k], radii[k]
        candidates = np.vstack([
            _pair_tangents(placed, r_placed, r),
            _ring_points(placed, r_placed, r),
        ])
        dist = np.linalg.norm(candidates[:, None, :] - placed[None, :, :], axis=2)
        free = (dist >= r_placed[None, :] + r - 1e-9 * (1 + r)).all(axis=1)
        if not free.any():  # never happens with the rings, but just in case: outside
            far = (np.linalg.norm(placed, axis=1) + r_placed).max() + r
            centers[k] = (far, 0.0)
            continue
        options = candidates[free]
        best = np.argmin(np.linalg.norm(options * stretch, axis=1))
        centers[k] = options[best]
    return centers


def _pair_tangents(placed: np.ndarray, r_placed: np.ndarray, r: float) -> np.ndarray:
    """Centers of a circle of radius r tangent to each pair of placed ones at once."""
    i, j = np.triu_indices(len(placed), 1)
    a, c = r_placed[i] + r, r_placed[j] + r  # distances to the two centers
    delta = placed[j] - placed[i]
    d = np.linalg.norm(delta, axis=1)
    ok = (d > 0) & (d <= a + c) & (d >= np.abs(a - c))
    a, c, d, delta, base = a[ok], c[ok], d[ok], delta[ok], placed[i][ok]
    along = (a**2 - c**2 + d**2) / (2 * d)
    across = np.sqrt(np.maximum(a**2 - along**2, 0))
    unit = delta / d[:, None]
    normal = np.column_stack([-unit[:, 1], unit[:, 0]])
    mid = base + unit * along[:, None]
    return np.vstack([mid + normal * across[:, None], mid - normal * across[:, None]])


def _ring_points(
    placed: np.ndarray, r_placed: np.ndarray, r: float, steps: int = 16,
) -> np.ndarray:
    """Centers tangent to each placed one in `steps` directions (fallback)."""
    angles = np.linspace(0, 2 * np.pi, steps, endpoint=False)
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    points = placed[:, None, :] + (r_placed + r)[:, None, None] * ring[None, :, :]
    return points.reshape(-1, 2)


def _label_text(
    data: pd.DataFrame,
    y: str,
    label: str | None,
    value_format: str,
    share_format: str,
) -> None:
    """
    Writes the number of each circle (_TEXT) and the maximum font size that fits, in radii
    (_FIT): the text takes at most _TEXT_SPAN radii of width.
    """
    if data.empty:  # without rows, .str doesn't work (the empty column isn't text)
        data[_TEXT], data[_FIT] = "", 0.0
        return
    if label in ("value", "name_value"):
        data[_TEXT] = [format_value(v, value_format) for v in data[y]]
    else:
        data[_TEXT] = [format_value(v, share_format) for v in data[_SHARE]]
    if label == "name":
        chars = data[b.SERIES].str.len().clip(upper=_NAME_CHARS)
    else:
        chars = data[_TEXT].str.len()
    fit = (_TEXT_SPAN / (_CHAR_EM * chars.clip(lower=1))).clip(upper=_NUMBER_EM)
    if label is not None and label.startswith("name_"):
        fit *= _TWO_LINE_SHRINK
    data[_FIT] = fit.astype(float)


class _Geometry:
    """
    Vega expressions with the position and the size in px of each circle and its text.

    k = px per unit, the same on x and y: the largest one that makes the group (of
    span_w × span_h units) fit the width and height of the chart, minus the margin.
    """

    def __init__(self, data: pd.DataFrame, gap: float) -> None:
        if len(data):
            span_w = float(((data[_CX] + data[_R]).max() - (data[_CX] - data[_R]).min()))
            span_h = float(((data[_CY] + data[_R]).max() - (data[_CY] - data[_R]).min()))
        else:
            span_w = span_h = 1.0
        k = (f"max(0, min((width - {2 * _MARGIN}) / {span_w}, "
             f"(height - {2 * _MARGIN}) / {span_h}))")
        self.radius = f"max(0, datum['{_R}'] * {k} - {gap / 2})"
        number = f"min({_MAX_FONT}, {self.radius} * datum['{_FIT}'])"
        self._number = f"({number} >= {_MIN_FONT} ? {number} : 0)"
        self._has_name = f"({self.radius} >= {_NAME_MIN_RADIUS} && {self._number} > 0)"
        self._name = f"clamp({self._number} * {_NAME_SCALE}, {_NAME_FONT[0]}, {_NAME_FONT[1]})"

        self.x = alt.ExprRef(f"width / 2 + datum['{_CX}'] * {k}")
        self.y = alt.ExprRef(f"height / 2 + datum['{_CY}'] * {k}")
        # Vega's size = area of the box that contains the symbol: (2r)², not πr²
        self.size = alt.ExprRef(f"pow(2 * {self.radius}, 2)")
        self.number_size = alt.ExprRef(self._number)
        self.name_size = alt.ExprRef(f"{self._has_name} ? {self._name} : 0")
        self.text_limit = alt.ExprRef(f"{self.radius} * {_TEXT_SPAN + 0.2}")
        # Name + number block centered in the circle
        self.name_dy = alt.ExprRef(f"-({self._number} + {_LINE_GAP}) / 2")

    def number_dy(self, two_lines: bool) -> alt.ExprRef | float:
        """Offset of the number: downwards if it has the name above."""
        if not two_lines:
            return 0
        return alt.ExprRef(f"{self._has_name} ? ({self._name} + {_LINE_GAP}) / 2 : 0")


def _tint(color: str) -> str:
    """Vega expression: `color` mixed with white (a share of _TINT of color)."""
    mix = [f"255 - (255 - rgb({color}).{c}) * {_TINT}" for c in "rgb"]
    return f"'' + rgb({', '.join(mix)})"


def _text_color(color: str, style: str):
    """
    Color of the text. "soft": that of the circle with its lightness capped (readable on the
    pastel). "solid": light or dark depending on the luminance of the fill, as in
    heatmap_chart.
    """
    if style == "soft":
        hcl = f"hcl({color})"
        dark = f"'' + hcl({hcl}.h, {hcl}.c, min({hcl}.l, {_TEXT_LIGHTNESS}))"
        return alt.value(alt.ExprRef(dark))
    return (
        alt.when(f"luminance({color}) > {theme.DARK_TEXT_LUMINANCE}")
        .then(alt.value(theme.TEXT_ON_LIGHT_FILL))
        .otherwise(alt.value(theme.TEXT_ON_DARK_FILL))
    )


def _tooltip(
    x: str,
    y: str,
    x_title: str | None,
    y_title: str | None,
    value_format: str,
    share_format: str,
    tooltip_fields: list[str] | None,
) -> list[alt.Tooltip]:
    """Category, value and its share of the total."""
    tooltip = [
        alt.Tooltip(f"{escape_field(x)}:N", title=x_title or x),
        alt.Tooltip(f"{escape_field(y)}:Q", title=y_title or y, format=value_format),
        alt.Tooltip(f"{_SHARE}:Q", title="Share", format=share_format),
    ]
    extra = [escape_field(f) for f in tooltip_fields or []]
    return build_tooltip(tooltip, extra)
