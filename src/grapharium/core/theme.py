"""
Altair colors and theme shared by every chart.

The colors come from the active theme: the files of grapharium/themes/, one per theme, light by
default, or a JSON file of the user. The constants of this module (CATEGORICAL, NEUTRAL,
GRID...) hold the values in use: the charts read them from here when they are built and
set_theme() changes them. The light and dark themes are a copy of
gallery/.streamlit/config.toml (the gallery's Streamlit theme).

- In Streamlit: without set_theme(), the charts don't carry the package theme and
  st.altair_chart (theme="streamlit" by default) gives them the app's palettes
  (chartCategoricalColors, chartSequentialColors, ...) according to its light/dark mode. It
  only sets the color *scales* and the default color of the marks (the first of
  chartCategoricalColors): a color written on the mark stays as is. That is why:
  - Whatever has to follow the app's theme doesn't write colors on the mark: it uses a
    scale (`color=alt.Color(...)`), the mark's default color or, if the color is needed in
    another layer (reference lines, fills, text), a Vega expression that reads it from the
    scale when drawing (scale_color, scale_gradient, theme_color).
  - The semantic colors below are written on the mark, so they are mid tones: they read
    well on light and dark backgrounds.
  Note: Streamlit doesn't pass its primaryColor to the charts. A chart's "main" color is
  the first of chartCategoricalColors (blue in the default theme).
- In notebooks: call set_theme() once so they look as in Streamlit in light mode, or
  set_theme("dark") for another theme. The charts carry the theme's background, so they read
  the same with the notebook in light or dark mode (set_theme(background=None) makes it
  transparent). They also load Streamlit's Vega-Lite (NOTEBOOK_VEGALITE_VERSION).
- At run time: set_palette() changes colors and palettes of the active theme for the charts
  built afterwards (in Streamlit only the semantic ones show, see its docstring) and
  reset_palette() goes back to those of the theme.
"""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from os import PathLike
from typing import Any, Literal, get_args

import altair as alt

from grapharium.themes import DEFAULT_THEME, load_theme
from grapharium.themes._base import Theme, as_color, as_palette

# Theme in use (set_theme). The colors below are its values, and set_palette can change them.
_active: Theme = load_theme(DEFAULT_THEME)

# ---------- Semantic colors ----------
POSITIVE = _active.positive
NEGATIVE = _active.negative
WARNING = _active.warning  # amber of the traffic light (gauge_chart)
NEUTRAL = _active.neutral

# ---------- Palettes ----------
CATEGORICAL = list(_active.categorical)
SEQUENTIAL = list(_active.sequential)
DIVERGING = list(_active.diverging)

# Text ON bars (not on the app's background, so they don't need to be mid tones).
# text_color_on picks one or the other depending on the color of the bar.
TEXT_ON_LIGHT_FILL = "#0B2026"  # dark ink, almost black but with the theme's hue
TEXT_ON_DARK_FILL = "#FFFFFF"
# DARK_TEXT_LUMINANCE (the luminance threshold for text on fills that come from a scale) is
# computed from the palettes further down, once text_color_on exists.

# Fill of markers drawn ON a colored mark (e.g. the marker of bipolar_bar_chart on its
# track): white, like the text on dark bars.
HALO = "#FFFFFF"

GRID = _active.grid  # only in the package theme: in Streamlit, the app's
TEXT = _active.text  # title, axes and legend; None = NEUTRAL
FONT = _active.font

# Background the theme applies right now (set_theme); None = transparent
_background: str | None = _active.background

# ---------- Style of the value axis grid lines ----------
# Applied in core.value_axis (on the axis itself, not in the theme's config) so that it also
# works in Streamlit, whose theme overrides Altair's config.
GridStyle = Literal["solid", "dashed", "dotted"]
GRID_DASHES: dict[str, list[int]] = {
    "solid": [],  # solid line
    "dashed": [6, 4],  # dashes: 6 px of stroke, 4 px of gap
    "dotted": [1, 3],  # dots: 1 px of stroke, 3 px of gap
}
# Default style. Changing it here affects every chart; it can also be changed at run time
# with set_grid_style("dashed").
GRID_STYLE: GridStyle = "solid"

# ---------- Hover (core.hover_selection) ----------
# Highlight of the element under the cursor. When off, the charts highlight nothing on
# hover, but the tooltip still shows. Changed with set_hover(False).
HOVER_ENABLED: bool = True

# ---------- Strokes of reference lines (core.reference) ----------
# Longer than the grid's so the two aren't confused.
LINE_DASHES: dict[str, list[int]] = {
    "solid": [],
    "dashed": [6, 4],
    "dotted": [1, 3],
    "dashdot": [6, 3, 1, 3],
}

THEME_NAME = "grapharium"


def _apca_luminance(color: str) -> float:
    """Luminance of a "#rrggbb" color according to APCA (with its compensation for blacks)."""
    r, g, b = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    y = 0.2126729 * r**2.4 + 0.7151522 * g**2.4 + 0.0721750 * b**2.4
    return y + (0.022 - y) ** 1.414 if y < 0.022 else y


def apca_contrast(text: str, background: str) -> float:
    """
    APCA contrast (Lc) of a text on a background, both "#rrggbb" colors.

    APCA is the contrast method proposed for WCAG 3. Unlike WCAG 2's, it takes into account
    polarity (dark on light isn't the same as light on dark) and how light text is perceived
    on saturated mid-tone colors. Result: from 0 to ~106 for dark text on light and from 0 to
    ~-108 for light on dark; what matters is the absolute value (≈60 = small text reads well,
    ≈45 = large or bold text). Version 0.0.98G-4g.
    """
    y_text, y_bg = _apca_luminance(text), _apca_luminance(background)
    if y_bg > y_text:  # dark on light
        s = (y_bg**0.56 - y_text**0.57) * 1.14
        return 0.0 if s < 0.1 else (s - 0.027) * 100
    s = (y_bg**0.65 - y_text**0.62) * 1.14  # light on dark
    return 0.0 if s > -0.1 else (s + 0.027) * 100


# Lead (in APCA Lc points) that dark text needs over light text to be picked. In ties, light
# text reads better on colored bars (e.g. lilac #9D9CFF: 53.8 dark vs 52.8 light). 5
# separates those ties from the cases where dark really wins (the closest one known,
# #78b7c2: 57.4 vs 49.0).
_DARK_TEXT_MARGIN = 5


def text_color_on(fill: str) -> str:
    """
    Readable text color on a bar of color `fill`: light on dark and dark on light, according
    to APCA contrast.

    APCA is used instead of WCAG 2 contrast because the latter overrates dark text on
    saturated mid-tone colors (e.g. orange #FF5E00: WCAG 2 gives 5.5 to dark and 3.1 to white;
    APCA gives 45 to dark and 62 to white, which is what the eye sees). Dark is only picked if
    it beats light by _DARK_TEXT_MARGIN points; in ties, light wins.
    """
    on_dark = abs(apca_contrast(TEXT_ON_DARK_FILL, fill))
    on_light = abs(apca_contrast(TEXT_ON_LIGHT_FILL, fill))
    return TEXT_ON_LIGHT_FILL if on_light >= on_dark + _DARK_TEXT_MARGIN else TEXT_ON_DARK_FILL


def wcag_luminance(color: str) -> float:
    """
    Relative luminance (WCAG 2) of a "#rrggbb" color, from 0 (black) to 1 (white).

    It is what Vega's luminance() function computes, so it can be used to decide in Vega the
    same thing text_color_on decides in Python.
    """
    def channel(value: int) -> float:
        c = value / 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def dark_text_threshold(*palettes: Sequence[str]) -> float:
    """
    Luminance threshold (WCAG) above which the text on a fill is dark.

    It is needed because in heatmap, treemap and packed_bubble the fill comes from a color
    scale and its actual value isn't known in Python (in Streamlit the app's theme decides
    it), so the text color is picked in Vega with luminance() > threshold. This threshold is
    the point where text_color_on (APCA, the good criterion) switches from light to dark text:
    it looks for the luminance cut that reproduces those decisions on the colors of
    `palettes`, and returns the center of the gap, so that an in-between color that isn't in
    the palettes falls on the sensible side.

    If no cut reproduces them all (a palette where APCA and luminance don't follow the same
    order), the one that gets the fewest decisions wrong is returned: it always gives a usable
    number, and tests/test_theme.py checks that with the theme's palettes none is wrong.
    """
    points = sorted(
        (wcag_luminance(color), text_color_on(color) == TEXT_ON_LIGHT_FILL)
        for palette in palettes for color in palette
    )

    def errors(cut: float) -> int:
        """Colors for which the cut doesn't match the decision of text_color_on."""
        return sum((luminance > cut) is not dark for luminance, dark in points)

    best, best_score = 0.5, None
    for (low, _), (high, _) in zip(points, points[1:]):
        if high - low < 1e-9:  # same color repeated in two palettes
            continue
        cut = (low + high) / 2
        score = (errors(cut), -(high - low))  # fewer misses and, if tied, the widest gap
        if best_score is None or score < best_score:
            best, best_score = cut, score
    # Rounded: the threshold is written as is in the Vega expression (luminance(...) > 0.3961),
    # which keeps the spec readable. The exact value is returned only if rounding would spoil a
    # decision.
    rounded = round(best, 4)
    return rounded if errors(rounded) <= errors(best) else best


# Threshold of the theme's palettes. set_palette() recomputes it (if you change a palette).
DARK_TEXT_LUMINANCE = dark_text_threshold(SEQUENTIAL, DIVERGING, CATEGORICAL)


def set_palette(
    *,
    categorical: Sequence[str] | None = None,
    sequential: Sequence[str] | None = None,
    diverging: Sequence[str] | None = None,
    positive: str | None = None,
    negative: str | None = None,
    warning: str | None = None,
    neutral: str | None = None,
) -> None:
    """
    Changes the colors of the active theme for the charts built from now on.

    Only what is passed changes; the rest stays as it is. Colors are written as "#rrggbb" and
    palettes are lists of at least 2. If any value is invalid nothing changes (everything is
    validated before applying). There is no need to call set_theme() again (it would
    undo the changes): new charts already come out with the new colors.

    Important in Streamlit: the app's theme (gallery/.streamlit/config.toml) sets the color
    *scales*, so `categorical`, `sequential` and `diverging` only show in notebooks; to change
    them in the app, edit chartCategoricalColors, chartSequentialColors and
    chartDivergingColors in that file. The semantic colors (`positive`, `negative`, `warning`,
    `neutral`) are written on the mark by the chart, so those do change in both places.

    categorical : palette of the series (one series, one color, cycling if there are more
        series than colors). Its first color is also that of single-color charts (bar, gauge,
        kpi_donut...).
    sequential : palette of the continuous scales from low to high (heatmap, treemap).
    diverging : palette of the scales with a center (negative and positive values).
    positive : semantic green (increases in waterfall, the high end of extremes_line, the good
        zone of the traffic light).
    negative : semantic red (decreases, the low end, the bad zone).
    warning : semantic amber (the middle zone of the traffic light).
    neutral : gray of the tracks, the reference lines and the bars without emphasis (and of the
        title, the axes and the legend, if the theme has no `text` color of its own).

    Semantic colors should be mid tones: Streamlit's theme doesn't replace them, so the same
    color has to read well on the light and the dark background.
    """
    palettes = {"categorical": (categorical, CATEGORICAL),
                "sequential": (sequential, SEQUENTIAL),
                "diverging": (diverging, DIVERGING)}
    colors = {"positive": positive, "negative": negative, "warning": warning,
              "neutral": neutral}
    # Validate before touching anything, so that a call with a mistyped color doesn't leave the
    # theme half changed
    checked_palettes = {name: as_palette(value, name)
                        for name, (value, _) in palettes.items() if value is not None}
    checked_colors = {name: as_color(value, name)
                      for name, value in colors.items() if value is not None}

    for name, colors_ in checked_palettes.items():
        # In place (list[:] = ...) instead of reassigning: the charts that imported the list hold
        # their own reference to the same object
        palettes[name][1][:] = colors_

    global POSITIVE, NEGATIVE, WARNING, NEUTRAL, DARK_TEXT_LUMINANCE
    for name, color in checked_colors.items():
        globals()[name.upper()] = color
    # Derived from the palettes: recomputed so it doesn't get out of step
    DARK_TEXT_LUMINANCE = dark_text_threshold(SEQUENTIAL, DIVERGING, CATEGORICAL)


def reset_palette() -> None:
    """Goes back to the colors of the active theme (undoes set_palette)."""
    set_palette(categorical=_active.categorical, sequential=_active.sequential,
                diverging=_active.diverging, positive=_active.positive,
                negative=_active.negative, warning=_active.warning, neutral=_active.neutral)


def set_grid_style(style: GridStyle) -> None:
    """
    Changes the style of the value axis grid lines for the charts built from now on.

    style : "solid", "dashed" or "dotted".
    """
    if style not in GRID_DASHES:
        raise ValueError(f"style must be one of {list(GRID_DASHES)}, got {style!r}")
    global GRID_STYLE
    GRID_STYLE = style


def set_hover(enabled: bool) -> None:
    """
    Turns hover (highlighting the element under the cursor) on or off in the charts built from
    now on.

    enabled : True (the default) highlights what is under the cursor: it dims the rest, draws
        its outline or its point, the crosshair... False highlights nothing. The tooltip
        doesn't depend on hover and still shows (also on the point closest to the cursor), and
        so do click and zoom/pan.

    The value applies to the whole process: in a Streamlit app with several users, what one
    changes is seen by all. A chart already built (or stored with st.cache_data) doesn't
    change: it has to be built again.
    """
    if not isinstance(enabled, bool):
        raise TypeError(f"enabled must be a bool, got {enabled!r}")
    global HOVER_ENABLED
    HOVER_ENABLED = enabled


def grid_dash() -> list[int]:
    """Vega strokeDash pattern for the current grid style ([] = solid)."""
    return GRID_DASHES[GRID_STYLE]


def categorical_color(i: int) -> str:
    """Color of series i in the categorical palette (Vega cycles through it)."""
    return CATEGORICAL[i % len(CATEGORICAL)]


def with_alpha(color: str, alpha: float) -> str:
    """"#rrggbb" color with transparency, as "rgba(r, g, b, alpha)" (e.g. for gradients)."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r}, {g}, {b}, {alpha})"


# ---------- Colors Vega resolves when drawing (they follow Streamlit's theme) ----------
# Constant column for theme_color: a color scale with a single value gives the first color
# of the active theme's categorical palette.
THEME_COLOR = "_gph_theme_color"
_THEME_COLOR_VALUE = "theme"


def _vega_literal(value: object) -> str:
    """`value` written as a literal of a Vega expression (numbers as is, the rest as quoted
    text)."""
    if hasattr(value, "item"):  # NumPy scalars -> Python (json doesn't know them)
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return json.dumps(str(value))
    return json.dumps(value)


def scale_color_expr(value: object) -> str:
    """
    Vega expression with the color that the chart's `color` scale gives to `value`.

    Used to paint another layer (a reference line, a fill) in the color of a series without
    writing the color in Python, so it also matches when Streamlit's theme changes the palette.
    The chart must have a nominal color encoding whose domain contains `value` with the same
    type (Vega names that scale `color`, also when combining charts with | or &; not with
    resolve_scale(color="independent")).
    """
    return f"scale('color', {_vega_literal(value)})"


def scale_color(value: object) -> alt.ExprRef:
    """Color of `value` in the chart's `color` scale, for a mark property (e.g.
    mark_rule(color=scale_color("AAPL"))). See scale_color_expr."""
    return alt.ExprRef(scale_color_expr(value))


def scale_gradient(value: object, top_alpha: float) -> alt.ExprRef:
    """
    Vertical gradient of the color of `value` in the `color` scale: with opacity `top_alpha`
    at the top and transparent at the bottom, for the color of a mark_area.

    Vega-Lite doesn't accept a gradient whose stops read a scale, so the expression builds the
    whole gradient object (the same one Vega-Lite generates with alt.Gradient), with the color
    split into r, g, b to add the transparency.
    """
    rgb = f"rgb({scale_color_expr(value)})"
    channels = f"{rgb}.r + ',' + {rgb}.g + ',' + {rgb}.b"

    def stop(offset: float, alpha: float) -> str:
        return f"{{offset: {offset}, color: 'rgba(' + {channels} + ',{alpha})'}}"

    return alt.ExprRef(
        "{gradient: 'linear', x1: 1, x2: 1, y1: 1, y2: 0, "  # from bottom (0) to top (1)
        f"stops: [{stop(0, 0)}, {stop(1, top_alpha)}]}}"
    )


def theme_color() -> alt.Color:
    """
    Color encoding with the first color of the active theme's categorical palette (in
    Streamlit, the first of chartCategoricalColors according to the light/dark mode).

    For marks that don't inherit the mark's default color (text, which Vega-Lite paints black)
    or that have to match the ones that do. It reads the constant column THEME_COLOR, which has
    to be added to the layer's data (with_theme_color). Don't use it in charts with another
    nominal color scale: they would share the scale.
    """
    return alt.Color(f"{THEME_COLOR}:N", legend=None)


def with_theme_color(data):
    """Copy of the DataFrame `data` with the constant column that theme_color() reads."""
    return data.assign(**{THEME_COLOR: _THEME_COLOR_VALUE})


def color_channel(color: str | None):
    """Color encoding of a mark: `color` fixed, or with None the theme's (theme_color; the
    layer's data need with_theme_color)."""
    return theme_color() if color is None else alt.value(color)


def _vega_scheme_names() -> frozenset[str]:
    """Names of Vega's color schemes (empty if Altair doesn't expose them)."""
    try:
        from altair.vegalite.v6.schema._typing import ColorScheme_T
    except ImportError:  # pragma: no cover
        return frozenset()
    return frozenset(get_args(ColorScheme_T))


VEGA_SCHEMES = _vega_scheme_names()


def palette_scale(
    palette: str | Sequence[str] | Mapping[object, str] | None,
    diverging: bool,
    reverse: bool = False,
    domain: Sequence | None = None,
) -> dict:
    """
    alt.Scale arguments for the colors of a color scale: categorical, sequential or diverging.

    palette : None = the theme's palette: the diverging one ("diverging") or the one Vega-Lite
        picks on its own ("category", "heatmap" or "ramp"). Streamlit takes them from
        config.toml, and it is the only case where they change with the light/dark mode.
        A text = a Vega scheme by name ("tableau10", "blues", "redblue"...).
        A list = CSS colors (at least 2): on a categorical scale, one per category, cycling;
        on a continuous one, from lowest to highest value, with Vega interpolating between
        them (on a diverging one, the middle color is that of `domainMid`).
        A dict {category: CSS color} = the color of each category (see `domain`).
        Custom palettes look the same in light and dark mode.
    diverging : the scale is diverging (without palette, it uses the theme's).
    reverse : reverses the order of the colors. Doesn't apply to a dict: each category already
        has its color.
    domain : the categories of the scale, in the order the chart draws them. Only used with a
        dict: explicit domain and colors, and categories that aren't in the dict are gray
        (NEUTRAL). Keys are compared as text (the key "2024" works for the year 2024). Without
        `domain` (e.g. when validating the palette before preparing the data) the dict is used
        as a list of colors in its order.
    """
    if palette is None:
        kwargs = {"range": "diverging"} if diverging else {}
    elif isinstance(palette, str):
        if VEGA_SCHEMES and palette not in VEGA_SCHEMES:
            raise ValueError(f"palette {palette!r} is not a Vega color scheme (e.g. "
                             "'blues', 'viridis', 'redblue'); or pass a list of colors.")
        kwargs = {"scheme": palette}
    elif isinstance(palette, Mapping):
        mapped = {str(k): v for k, v in palette.items()}
        if not mapped or not all(isinstance(v, str) and v for v in mapped.values()):
            raise ValueError("palette dict must map each category to a CSS color "
                             f"(e.g. {{'North': '#1f77b4'}}); got {palette!r}.")
        if domain is None:
            colors = list(mapped.values())
            return {"range": colors * 2 if len(colors) == 1 else colors}
        domain = list(domain)
        return {"domain": domain,
                "range": [mapped.get(str(d), NEUTRAL) for d in domain]} if domain else {}
    else:
        colors = list(palette) if isinstance(palette, Sequence) else []
        if len(colors) < 2 or not all(isinstance(c, str) for c in colors):
            raise ValueError("palette must be a Vega scheme name, a list of at least "
                             f"2 colors or a dict {{category: color}}; got {palette!r}.")
        kwargs = {"range": colors}
    if reverse:
        kwargs["reverse"] = True
    return kwargs


def own_color(value: str | None, default: str, name: str) -> str:
    """
    Custom color of a `<role>_color` parameter (`increase_color`, `today_color`...) or, with
    None, the theme's semantic one (`default`). An empty text or a non-text value gives a
    ValueError with the name of the parameter.
    """
    if value is None:
        return default
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a CSS color (e.g. '#1f77b4' or 'teal'); "
                         f"got {value!r}.")
    return value


@alt.theme.register(THEME_NAME, enable=False)
def _theme() -> alt.theme.ThemeConfig:
    """Altair theme with the values of the package theme in use."""
    text = TEXT or NEUTRAL
    return {
        "config": {
            "font": FONT,
            "background": _background or "transparent",
            "view": {"stroke": None},
            # Color of marks without a color of their own: the first of the palette, as in Streamlit
            # (Vega-Lite uses a blue of its own)
            "mark": {"color": CATEGORICAL[0]},
            "range": {
                "category": CATEGORICAL,
                "ramp": SEQUENTIAL,
                "heatmap": SEQUENTIAL,
                "diverging": DIVERGING,
            },
            "axis": {
                "domain": False,
                "ticks": False,
                "labelColor": text,
                "titleColor": text,
                "titleFontWeight": "normal",
                "gridColor": GRID,
                "labelFontSize": 12,
                "titleFontSize": 12,
            },
            "legend": {"labelColor": text, "titleColor": text, "labelFontSize": 12},
            "title": {"anchor": "start", "fontSize": 16, "fontWeight": 600, "color": text},
        }
    }


# Vega-Lite that notebooks load: the same one Streamlit ships. Altair 6.3 pins
# vega-lite@6.4.1 in its HTML, which in the voronoi layer of the nearest hover only reads
# from the original point (datum.datum) the tooltip fields with a `format`: nominal ones
# without a format (the values already formatted as text in line, dual_axis, forecast...)
# come out as "undefined". VL 6.5 fixes it.
NOTEBOOK_VEGALITE_VERSION = "6.5.0"
# Altair renderers that draw with vega-embed's HTML (they accept vegalite_version)
_HTML_RENDERERS = ("default", "html", "colab", "kaggle", "zeppelin")


def _version(text: str) -> tuple[int, ...]:
    """'v6.4.1' -> (6, 4, 1), to compare versions."""
    return tuple(int(n) for n in re.findall(r"\d+", text))


# CSS color that can be written in a rule without breaking out of it (no ; { } < >)
_CSS_COLOR = re.compile(r"[#\w(),.%\s-]+")


def _spec_background(spec: Mapping[str, Any]) -> str | None:
    """Opaque background of the spec (its own or its config's); None if it is transparent."""
    background = spec.get("background", (spec.get("config") or {}).get("background"))
    if (not isinstance(background, str) or background.strip().lower() == "transparent"
            or not _CSS_COLOR.fullmatch(background)):
        return None  # no background, transparent or a Vega expression ({"expr": ...})
    return background.strip()


class _CanvasBackgroundRenderer:
    """
    Wraps an Altair HTML renderer to paint with CSS, behind the canvas, the same background as
    the chart.

    Why: with the canvas renderer, on each hover Vega redraws only a rectangle around what
    changes (it clips it, clears it and paints it again). With a fractional screen zoom (125%,
    150%...) the edge of that clip falls halfway through a pixel (Vega rounds it without
    counting the offset of the drawing area), and those pixels end up semitransparent even if
    the chart has an opaque background: on a dark-mode notebook, every point the cursor passes
    over leaves a gray frame. With the same color behind the canvas, the edge blends with that
    color and can't be seen. Without an opaque background (transparent) it adds nothing.
    """

    def __init__(self, base: Callable[..., Any]) -> None:
        self.base = base

    def __call__(self, spec: dict[str, Any], **metadata: Any) -> Any:
        bundle = self.base(spec, **metadata)
        mimebundle = bundle[0] if isinstance(bundle, tuple) else bundle
        background = _spec_background(spec)
        html = mimebundle.get("text/html") if isinstance(mimebundle, dict) else None
        match = re.search(r'<div id="([^"]+)"', html) if isinstance(html, str) else None
        if background and match:
            mimebundle["text/html"] = (f"<style>#{match.group(1)} canvas "
                                       f"{{ background-color: {background}; }}</style>"
                                       + html)
        return bundle


def _setup_notebook_renderer() -> None:
    """
    Prepares the active HTML renderer for notebooks; does nothing if the renderer is another
    one (jupyterlab, jupyter, png...). Keeps its options (embed_options...).

    - Wraps it in _CanvasBackgroundRenderer (only once): CSS background behind the canvas, so
      that hover doesn't leave frames.
    - Makes it load NOTEBOOK_VEGALITE_VERSION, unless a version was already pinned with
      alt.renderers.enable(..., vegalite_version=...) or Altair's is already the same or
      newer.
    """
    name = alt.renderers.active
    if name not in _HTML_RENDERERS:
        return
    options = dict(alt.renderers.options)
    current = alt.renderers.get()
    base = current.func if isinstance(current, partial) else current
    if not isinstance(base, _CanvasBackgroundRenderer):
        alt.renderers.register(name, _CanvasBackgroundRenderer(base))
    if ("vegalite_version" not in options
            and _version(alt.VEGALITE_VERSION) < _version(NOTEBOOK_VEGALITE_VERSION)):
        options["vegalite_version"] = NOTEBOOK_VEGALITE_VERSION
    alt.renderers.enable(name, **options)


def active_background() -> str:
    """Background of the active theme (not the one passed to set_theme)."""
    return _active.background


# What set_theme changes in this module, besides the palettes (lists, changed in place)
_THEME_VARIABLES = ("_active", "_background", "POSITIVE", "NEGATIVE", "WARNING", "NEUTRAL",
                    "GRID", "TEXT", "FONT", "DARK_TEXT_LUMINANCE")


class _ThemeContext:
    """What set_theme returns: used in a `with`, on exit it goes back to what there was before
    the call (theme, set_palette changes, background and Altair theme)."""

    def __init__(self, name: str | PathLike[str]) -> None:
        self._name = name
        self._variables = {name: globals()[name] for name in _THEME_VARIABLES}
        self._palettes = [(palette, list(palette))
                          for palette in (CATEGORICAL, SEQUENTIAL, DIVERGING)]
        self._altair = alt.theme.active, dict(alt.theme.options)

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        globals().update(self._variables)
        for palette, colors in self._palettes:
            palette[:] = colors
        name, options = self._altair
        alt.theme.enable(name, **options)

    def __repr__(self) -> str:
        return f"set_theme({self._name!r})"

    def _ipython_display_(self) -> None:
        """Nothing: set_theme as the last line of a cell shows no output."""


def set_theme(name: str | PathLike[str] = DEFAULT_THEME, *,
              background: str | None = "theme") -> _ThemeContext:
    """
    Applies a theme (palettes, semantic colors, grid, background, text and font) in notebooks
    and in the exported images. In a notebook, call it once at the top.

        gph.set_theme()                 # the default one, "light"
        gph.set_theme("dark")           # another one, from now on
        gph.set_theme("dark", background=None)  # transparent: the notebook's background
        gph.set_theme("brand.json")     # a theme of your own, in a file

        with gph.set_theme("dark"):     # only inside the block
            gph.save_image(gph.bar_chart(df), "sales.png")

    name : "light" (default), "dark", "nord", "solarized_light", "colorblind"... (all of them:
        available_themes()). Or the path of a JSON file with a theme of your own: a Path, or a
        text ending in ".json". Its keys are those of a theme ("background", "grid",
        "categorical", "font"...), and what it doesn't set comes from its "base", the name of a
        theme of the package ("light" by default). The file is read on each call.
    background : CSS background color of the charts ("white", "#f7f7f7"...). "theme" (default)
        = that of the theme (white in the light one), so they read the same with the notebook
        in light or dark mode. None = transparent (takes the notebook's background). The
        exported images don't use it: they have their own `background` (save_image, to_image).

    Each call starts from the theme as it is: it undoes the changes of set_palette() (to adjust
    a color of the theme, call set_palette() afterwards) and the background of an earlier call.

    It also makes Altair's HTML renderer (Jupyter's) load Vega-Lite NOTEBOOK_VEGALITE_VERSION,
    the same as Streamlit: with the one Altair pins, the tooltips of the nearest hover come out
    as "undefined" (see NOTEBOOK_VEGALITE_VERSION). And it paints the chart's background behind
    the canvas too, with CSS: without it, with a fractional screen zoom hover leaves gray
    frames (see _CanvasBackgroundRenderer).

    Build the charts after choosing the theme (in the `with`, inside the block): the palettes,
    the grid and the background are applied when the chart is drawn, but the semantic colors are
    written when it is built. In a notebook, a chart is drawn at the end of the cell: inside a
    `with`, show it with display(chart).

    In Streamlit it isn't needed: the charts already follow the light/dark mode of the app. If
    it is called there, the charts take this theme and stop following it. The value applies to
    the whole process, so what one session changes is seen by all.
    """
    # Validate before touching anything, so that a mistake doesn't leave the theme half changed
    theme = load_theme(name)
    if background is not None and (not isinstance(background, str)
                                   or not background.strip()):
        raise ValueError("background must be a CSS color (e.g. '#ffffff' or 'white'), 'theme' "
                         f"or None for transparent; got {background!r}.")
    previous = _ThemeContext(name)
    global _active, _background, GRID, TEXT, FONT
    _active, GRID, TEXT, FONT = theme, theme.grid, theme.text, theme.font
    _background = theme.background if background == "theme" else background
    reset_palette()
    alt.theme.enable(THEME_NAME)
    _setup_notebook_renderer()
    return previous
