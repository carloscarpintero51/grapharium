"""
Progress bar: the progress of one or several goals or KPIs (0.74 -> 74%), one row per
indicator, designed for Streamlit cards and panels. Each row has a header (optional icon,
name, and value on the right) and the bar below, in two styles:
- "bar": a rounded bar over a gray track.
- "segments": a row of vertical ticks; those of the progress are in color and the rest in
  gray.

Unlike linear_gauge_chart it has no axis or zones: it is the compact version, to read the
percentage at a glance.

The rows are placed in px from the top (scale y=None), computed in pandas: this way the
header and the bar of each row are at fixed distances whatever the number of rows. The x
axis is the proportion from 0 to 1, with the axis hidden.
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
    finalize,
    format_value,
    hover_selection,
    value_axis,
)
from grapharium.core import theme
from grapharium.core.theme import palette_scale
from grapharium.distribution import _bars as b

ProgressStyle = Literal["bar", "segments"]

_TRACK_OPACITY = 0.25  # translucent gray track, as in the gauges and kpi_donut_chart
_TILE_OPACITY = 0.15  # icon background: the color of the row, very soft

# Sizes of each row (px)
_TILE = 28  # side of the icon square
_TILE_RADIUS = 6
_ICON_SIZE = 18
_TEXT_LINE = 18  # height of the header without an icon
_TEXT_GAP = 10  # between the icon and the name, and between the name and the value
_HEADER_GAP = 10  # between the header and the bar
_ROW_GAP = 24  # between rows
_FONT_SIZE = 13
_CHAR_PX = 8.0  # average width of a character at fontSize 13 in bold
_BAR_SIZE = {"bar": 10, "segments": 28}  # default thickness of each style
_MISSING = "–"  # text of the value when there is none

# Internal columns (prefixed so they don't clash with the user's)
_LABEL = "_gph_label"
_VALUE = "_gph_value"
_MAX = "_gph_max"
_PCT = "_gph_pct"  # real progress (it can go over 1 or be negative)
_FILL = "_gph_fill"  # progress clipped to 0-1: what is painted
_TEXT = "_gph_text"  # value already formatted, on the right of the header
_ICON = "_gph_icon"
_ZERO = "_gph_zero"
_ONE = "_gph_one"
_POS = "_gph_pos"  # position of each tick of "segments" (0-1)
_HEAD = "_gph_head"  # center of the header (px from the top)
_TILE_TOP = "_gph_tile_top"  # icon square
_TILE_BOTTOM = "_gph_tile_bottom"
_TOP = "_gph_top"  # top edge of the bar
_BOTTOM = "_gph_bottom"
_HIT_TOP = "_gph_hit_top"  # invisible hover/click strip
_HIT_BOTTOM = "_gph_hit_bottom"


def progress_bar_chart(
    df: pd.DataFrame,
    x: str = "category",
    y: str = "value",
    *,
    max_value: float | str = 1.0,
    width: ChartWidth = "container",
    height: int | None = None,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    style: ProgressStyle = "bar",
    show_label: bool = True,
    show_value: bool = True,
    value_type: Literal["progress", "value"] = "progress",
    progress_format: str = ".0%",
    icon: str | None = None,
    color: str | None = None,
    palette: Palette | None = None,
    reverse_palette: bool = False,
    bar_size: int | None = None,
    rounded: bool = True,
    segments: int = 40,
    segment_width: float = 3,
) -> alt.LayerChart:
    """
    Progress bar: one row per indicator with its name, its progress written on the right and a
    bar that fills from 0 to `max_value` (the goal). Each row takes a color from the
    categorical palette (the theme's or `palette`), or they all take `color`.

    Exceptions to the base contract: it has no axes (there is no `axis_format`,
    `show_value_axis` or `show_grid`) because the progress is written in each row; no zoom or
    pan, because the scale is fixed (from 0 to the goal); and no `series`: each row is an
    indicator.

    In Streamlit, with a fixed width (int), render it with st.altair_chart(chart,
    width="content").

    Parameters
    ----------
    df : one row per indicator, in the order in which they are drawn (from top to bottom).
    x : column with the name of each indicator (e.g. "Adoption"). Repeated names share color,
        hover and selection.
    y : column with the current value. The bar is limited to the range 0-goal (full above, empty
        below 0), but the text and the tooltip show the real value. NaN = empty bar and "–" as
        the value.
    max_value : the goal: a number common to all the rows or the name of a column with the goal
        of each one. 1 by default, for values that are already proportions (0.74 -> 74%). A goal
        <= 0 or NaN leaves the row without progress.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. None = just enough for the rows (it grows with their number).
    title : chart title (None = no title).
    x_title : name of the indicator in the tooltip (None = "Indicator").
    y_title : name of the value in the tooltip (None = "Value").
    value_format : d3 format of the value and the goal (tooltip, and the header text with
        value_type="value"), e.g. "$,.0f".
    tooltip_fields : extra columns of `df` for the tooltip.
    selection_name : name of the click selection (per indicator, field `x`). Use it with
        st.altair_chart(on_select="rerun", selection_mode=selection_name). The rows that are not
        selected are dimmed.
    style : how the bar is drawn:
        "bar" (default): a continuous bar over a gray track;
        "segments": `segments` vertical ticks; each tick is painted if its center falls within
        the progress and the rest are gray.
    show_label : writes the name of the indicator (column `x`) in the header.
    show_value : writes the progress (or the value) on the right of the header.
    value_type : what is written on the right: "progress" (value / goal, with
        `progress_format`) or "value" (the value, with `value_format`).
    progress_format : d3 format of the progress in the header and in the tooltip. Percentage
        ones (".0%", ".1%") multiply by 100: 0.74 -> 74%.
    icon : column with the icon of each row, from Material Symbols as in Streamlit
        (":material/favorite:") or just the name ("favorite"); it goes in a square in the color
        of the row. It is drawn with the "Material Symbols Rounded" font that comes with
        Streamlit; where it isn't loaded (e.g. in a notebook) the name is shown. None = no
        icon. Rows with NaN in the column get no icon.
    color : one CSS color for all the rows; if it is passed, `palette` and `reverse_palette` are
        not used. None = one color per indicator from the categorical palette (`palette`). The
        text is always mid gray, readable in light and dark themes.
    palette : custom colors instead of the theme's categorical palette: a Vega scheme by name
        ("tableau10", "set2", "dark2"...) or a list of CSS colors, one per indicator in the order
        of `x` (cycling if there are more). A custom palette looks the same in Streamlit's light
        and dark modes. None = the theme's (in Streamlit, the one in config.toml).
        A dict {indicator: color} sets the color of each indicator, whatever their order (the
        missing ones, in gray).
    reverse_palette : reverses the order of the colors (of the custom palette or the theme's).
    bar_size : thickness of the bar in px ("bar") or height of the ticks ("segments"). None = 10
        for "bar" and 28 for "segments".
    rounded : rounds the ends of the bar ("bar") or of each tick ("segments").
    segments : number of ticks with style="segments". Make sure they fit: with less than ~2 px of
        gap between ticks they look like a bar.
    segment_width : width of each tick in px.
    """
    if style not in _BAR_SIZE:
        raise ValueError(f"style must be 'bar' or 'segments', got {style!r}")
    if value_type not in ("progress", "value"):
        raise ValueError(f"value_type must be 'progress' or 'value', got {value_type!r}")
    if segments < 1 or segment_width <= 0:
        raise ValueError(f"segments and segment_width must be positive, got "
                         f"segments={segments!r}, segment_width={segment_width!r}")
    if not isinstance(max_value, str) and not (np.isfinite(max_value) and max_value > 0):
        raise ValueError(f"max_value must be a positive number or a column, got "
                         f"{max_value!r}")
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    bar_size = _BAR_SIZE[style] if bar_size is None else bar_size
    if bar_size <= 0:
        raise ValueError(f"bar_size must be positive, got {bar_size!r}")

    has_header = bool(icon) or show_label or show_value
    data = _prepare(df, x, y, max_value, value_format, value_type, progress_format,
                    icon, has_header, bar_size)
    order = data[x].drop_duplicates().tolist()
    n_rows = max(len(data), 1)  # without rows, the height of one: it doesn't change with the data
    row = _row_height(bool(icon), has_header, bar_size)
    if height is None:
        height = n_rows * row + (n_rows - 1) * _ROW_GAP

    hover = hover_selection(x, nearest=False)  # nearest only applies to points
    click = click_selection(selection_name, x)
    # Fixed domain in the order of the rows: each indicator keeps its color in all the layers
    # (those of "segments" and icons don't have all the rows)
    scale = {"domain": order, **palette_scale(palette, diverging=False,
                                              reverse=reverse_palette, domain=order)}
    fill = (alt.value(color) if color else
            alt.Color(f"{x}:N", scale=alt.Scale(**scale), legend=None))
    x_scale = alt.Scale(domain=[0, 1], nice=False, zero=False)
    common = {"hover": hover, "click": click, "fill": fill, "x_scale": x_scale}

    if style == "bar":
        layers = _bar_layers(data, bar_size, rounded, **common)
    else:
        layers = _segment_layers(data, x, segments, segment_width, rounded, **common)
    if icon:
        layers += _icon_layers(data, hover, click, fill)
    if show_label:
        layers.append(_label_layer(data, bool(icon), show_value))
    if show_value:
        layers.append(_value_layer(data))
    tooltip = build_tooltip([
        alt.Tooltip(f"{x}:N", title=x_title or "Indicator"),
        alt.Tooltip(f"{_VALUE}:Q", title=y_title or "Value", format=value_format),
        alt.Tooltip(f"{_MAX}:Q", title="Goal", format=value_format),
        alt.Tooltip(f"{_PCT}:Q", title="Progress", format=progress_format),
    ], tooltip_fields)
    layers.append(_hit_layer(data, tooltip, hover, click, x_scale))

    chart = finalize(alt.layer(*layers), width=width, height=height, title=title,
                     padding=NO_PADDING if title is None else {**NO_PADDING, "top": 5})
    # Height = that of the rows: without Streamlit's "fit", which would shrink it with the padding
    return chart.properties(autosize=alt.AutoSizeParams(type="fit-x", contains="padding"))


def _row_height(has_icon: bool, has_header: bool, bar_size: float) -> float:
    """Height of a row: header (if any), gap and bar."""
    if not has_header:
        return bar_size
    return (_TILE if has_icon else _TEXT_LINE) + _HEADER_GAP + bar_size


def _prepare(df, x, y, max_value, value_format, value_type, progress_format, icon,
             has_header, bar_size) -> pd.DataFrame:
    """One row per indicator with the progress, the text and its position in px."""
    data = df.dropna(subset=[x]).reset_index(drop=True)  # copy: doesn't modify df
    value = pd.to_numeric(data[y], errors="coerce").astype(float)
    goal = (pd.to_numeric(data[max_value], errors="coerce").astype(float)
            if isinstance(max_value, str) else pd.Series(float(max_value), index=data.index))
    pct = (value / goal).where(goal > 0).replace([np.inf, -np.inf], np.nan)

    data[_LABEL] = data[x].astype(str)
    data[_VALUE] = value
    data[_MAX] = goal
    data[_PCT] = pct
    data[_FILL] = pct.clip(0, 1).fillna(0)
    shown = (pct, progress_format) if value_type == "progress" else (value, value_format)
    data[_TEXT] = [format_value(v, shown[1]) or _MISSING for v in shown[0]]
    if icon:
        # ":material/savings:" -> "savings" (the font turns the name into the glyph)
        data[_ICON] = [
            str(name).removeprefix(":material/").removesuffix(":") if pd.notna(name)
            else None
            for name in data[icon]
        ]
    data[_ZERO], data[_ONE] = 0.0, 1.0

    # Positions in px from the top
    header = (_TILE if icon else _TEXT_LINE) if has_header else 0
    row = _row_height(bool(icon), has_header, bar_size)
    tops = data.index.to_numpy() * (row + _ROW_GAP)
    data[_HEAD] = tops + header / 2
    data[_TILE_TOP] = tops
    data[_TILE_BOTTOM] = tops + _TILE
    data[_TOP] = tops + row - bar_size
    data[_BOTTOM] = tops + row
    total = len(data) * row + (len(data) - 1) * _ROW_GAP
    data[_HIT_TOP] = np.maximum(tops - _ROW_GAP / 2, 0)
    data[_HIT_BOTTOM] = np.minimum(tops + row + _ROW_GAP / 2, total)
    return data


def _y(field: str) -> alt.Y:
    """Vertical position in px from the top, without a scale."""
    return alt.Y(f"{field}:Q", scale=None)


def _bar_layers(data, bar_size, rounded, *, hover, click, fill, x_scale) -> list[alt.Chart]:
    """Full gray track and, above it, the progress. The track carries the x axis (hidden)."""
    radius = bar_size / 2 if rounded else 0
    rows = {"y": _y(_TOP), "y2": f"{_BOTTOM}:Q"}
    track = alt.Chart(data).mark_rect(color=theme.NEUTRAL, cornerRadius=radius).encode(
        x=alt.X(f"{_ZERO}:Q", scale=x_scale, title=None,
                axis=value_axis(show_axis=False, show_grid=False)),
        x2=f"{_ONE}:Q",
        opacity=b.bar_opacity(hover, click, None, full=_TRACK_OPACITY),
        **rows,
    )
    progress = alt.Chart(data[data[_FILL] > 0]).mark_rect(cornerRadius=radius).encode(
        x=alt.X(f"{_ZERO}:Q", scale=x_scale),
        x2=f"{_FILL}:Q",
        color=fill,
        opacity=b.bar_opacity(hover, click, None),
        **rows,
    )
    return [track, progress]


def _segment_layers(data, x, segments, segment_width, rounded, *, hover, click, fill,
                    x_scale) -> list[alt.Chart]:
    """Vertical ticks centered in each stretch (k + 0.5) / segments: those within the progress in
    color and the rest in gray. One row per tick and indicator."""
    pos = pd.DataFrame({_POS: (np.arange(segments) + 0.5) / segments})
    ticks = data[[x, _FILL, _TOP, _BOTTOM]].merge(pos, how="cross")
    done = ticks[_POS] <= ticks[_FILL]
    mark = {"strokeWidth": segment_width, "strokeCap": "round" if rounded else "butt"}
    rows = {"y": _y(_TOP), "y2": f"{_BOTTOM}:Q"}
    # With rounded ends, the stroke sticks out half its width at the top and bottom: it is cut by
    # the same amount so the total height is `bar_size`
    if rounded:
        half = segment_width / 2
        ticks = ticks.assign(**{_TOP: ticks[_TOP] + half, _BOTTOM: ticks[_BOTTOM] - half})
    rest = alt.Chart(ticks[~done]).mark_rule(color=theme.NEUTRAL, **mark).encode(
        x=alt.X(f"{_POS}:Q", scale=x_scale, title=None,
                axis=value_axis(show_axis=False, show_grid=False)),
        opacity=b.bar_opacity(hover, click, None, full=_TRACK_OPACITY),
        **rows,
    )
    filled = alt.Chart(ticks[done]).mark_rule(**mark).encode(
        x=alt.X(f"{_POS}:Q", scale=x_scale),
        color=fill,
        opacity=b.bar_opacity(hover, click, None),
        **rows,
    )
    return [rest, filled]


def _icon_layers(data, hover, click, fill) -> list[alt.Chart]:
    """Rounded square in the color of the row (very soft) with the icon on top."""
    icons = data[data[_ICON].notna()]
    tile = alt.Chart(icons).mark_rect(
        x=0, x2=_TILE, cornerRadius=_TILE_RADIUS,
    ).encode(
        y=_y(_TILE_TOP), y2=f"{_TILE_BOTTOM}:Q", color=fill,
        opacity=b.bar_opacity(hover, click, None, full=_TILE_OPACITY),
    )
    # Vega's "middle" baseline is designed for letters; the glyph sits ~25% of the size higher, so
    # dy lowers it to the center of the square. Without the font the name is shown: `limit` cuts it
    # to the width of the square so it doesn't stick out
    glyph = alt.Chart(icons).mark_text(
        x=_TILE / 2, font="Material Symbols Rounded", fontSize=_ICON_SIZE,
        dy=_ICON_SIZE * 0.25, baseline="middle", limit=_TILE,
    ).encode(
        y=_y(_HEAD), text=f"{_ICON}:N", color=fill,
        opacity=b.bar_opacity(hover, click, None),
    )
    return [tile, glyph]


def _label_layer(data, has_icon: bool, show_value: bool) -> alt.Chart:
    """Name of the indicator on the left (after the icon), cut with "…" if it doesn't fit next to
    the value."""
    left = _TILE + _TEXT_GAP if has_icon else 0
    value_px = data[_TEXT].str.len().max() * _CHAR_PX if show_value and len(data) else 0
    limit = f"max(width - {left + value_px + _TEXT_GAP}, 0)"
    return alt.Chart(data).mark_text(
        x=left, align="left", baseline="middle", fontSize=_FONT_SIZE, color=theme.NEUTRAL,
        limit=alt.ExprRef(limit),
    ).encode(y=_y(_HEAD), text=f"{_LABEL}:N")


def _value_layer(data) -> alt.Chart:
    """Progress (or value) already formatted, aligned to the right."""
    return alt.Chart(data).mark_text(
        x=alt.ExprRef("width"), align="right", baseline="middle", fontSize=_FONT_SIZE,
        fontWeight="bold", color=theme.NEUTRAL,
    ).encode(y=_y(_HEAD), text=f"{_TEXT}:N")


def _hit_layer(data, tooltip, hover, click, x_scale) -> alt.Chart:
    """Invisible strip per row (header, bar and half a gap on each side) with the hover, the click
    and the tooltip. It goes last to stay on top and receive the cursor."""
    layer = alt.Chart(data).mark_rect(opacity=0).encode(
        x=alt.X(f"{_ZERO}:Q", scale=x_scale), x2=f"{_ONE}:Q",
        y=_y(_HIT_TOP), y2=f"{_HIT_BOTTOM}:Q",
        tooltip=tooltip,
    )
    return add_params(layer, hover, click)
