"""
Isotype: each value as a row of repeated icons, where each icon is worth a fixed amount
(`unit`). It is a bar chart made of pictograms: you compare the length of the rows and
count ("9 cows = 9 million").

Layout (the one in the Altair example): one row per category `x` with its name on the
axis; with `series`, each category is a block with one row per series, and the color and
the icon tell the series apart (with their legend). The icons are Material
Symbols SVG paths (core.icons): they look the same in Streamlit and in notebooks.

The icons are counted in Python (value / unit, rounded). The position and the size in px
are computed in Vega with expressions: the icon is the largest one that fits the height of
its row and the width of the chart (all the columns plus the value label), so the icons
stay square and `gap` px apart at any container width.

Layers, from bottom to top: track (dimmed icons up to `max_value`, optional), icons, value
label and an invisible strip per row (tooltip, hover and click).
"""

import math
from collections.abc import Mapping, Sequence
from typing import Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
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
from grapharium.core.icons import IconName, icon_path
from grapharium.core import theme
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.core.theme import palette_scale
from grapharium.distribution import _bars as b

Rounding = Literal["round", "ceil", "floor"]
_ROUNDINGS = ("round", "ceil", "floor")

_MAX_MARKS = 5000  # more icons than this: ask for a larger unit (the chart would be unreadable)
_NICE_STEPS = (1, 2, 2.5, 5, 10)  # automatic unit: 1, 2, 2.5 or 5 × 10^k
_DEFAULT_ICON = "circle"  # categories without an icon in an `icons` dict
_TRACK_OPACITY = 0.18  # track icons
_ROW_PADDING = 0.3  # gap between rows (or between blocks with series), fraction of the row
_SERIES_PADDING = 0.12  # gap between the rows of a block (with series)
_LABEL_GAP = 6  # px between the last icon and the value label
_LABEL_FONT = (10, 13)  # label size: min., max. (it follows that of the icon)
_LABEL_SCALE = 0.45  # label size relative to the icon
_CHAR_PX = 7.5  # average width of a label character (to reserve its room)

# Internal columns (prefixed so they don't clash with the user's)
_ID = "_gph_id"  # row (category and series)
_COL = "_gph_col"  # position of the icon in its row (0, 1, ...)
_FILLED = "_gph_filled"  # icon of the value (True) or of the track (False)
_ICONS = "_gph_icons"  # icons of the value in the row
_END = "_gph_end"  # columns taken in the row (icons or track): the label goes after them
_TEXT = "_gph_text"  # value label, already formatted


def isotype_chart(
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
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    icons: IconName | str | list[str] | dict[str, str] = "person",
    unit: float | None = None,
    max_icons: int = 20,
    rounding: Rounding = "round",
    max_value: float | None = None,
    show_track: bool = False,
    show_labels: bool = True,
    palette: Palette | None = None,
    reverse_palette: bool = False,
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    legend_highlight: bool = True,
    gap: int = 4,
) -> alt.LayerChart:
    """
    Isotype (pictogram chart): each value as a row of Material Design icons, where each icon
    stands for a fixed amount (`unit`).

    It answers "how much is there of each thing?" in an eye-catching way that is easy to
    count, for few categories and values that can be rounded to whole icons (infographics,
    summaries, presentations). The exact value goes in the label and in the tooltip. Hovering
    highlights the row. No value axes or zoom/pan: the axis is the number of icons itself.

    Parameters
    ----------
    df : DataFrame in long format: one row per category (and series). It is not modified.
    x : column with the categories: one row of icons per value (with `series`, a block of
        rows), with its name on the axis, in order of appearance in `df`. It is shown and
        returned as text.
    y : numeric column with the value. Repeated rows (same x and series) are added up; NaN
        and negative values are dropped (they can't be counted in icons).
    series : column with the series (optional). Each category becomes a block with one row per
        series, like the Altair example (countries and animals); the color and the icon tell
        the series apart, with their legend. None = one row per category, and the
        color and the icon tell the categories apart.
    width : "container" fits the container; an int sets the width in px. The icons stay square
        and `gap` px apart at any width.
    height : height in px. The icons are the largest ones that fit the height of their row and
        the width of the chart: with many rows or many columns, smaller.
    title : chart title (None = no title).
    x_title : title of the category axis and its name in the tooltip. None = axis without a
        title and the name of the column in the tooltip.
    y_title : name of the value in the tooltip. None = the name of the column.
    value_format : d3 format of the value in the tooltip and the labels.
    tooltip_fields : extra columns in the tooltip (the first value of each row).
    selection_name : name of the click selection (per row, fields `x` and, with series,
        `series`). Use it with st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value, series: value}].
        None = no selection.
    icons : icon of each row, from Material Symbols (Rounded, filled):
        one name for all of them ("person", also ":material/person:" as in Streamlit; the
        editor suggests the bundled ones, list in grapharium.core.icons.ICON_NAMES);
        a list, one per category (or series, if any) in their order, cycling;
        a dict {category: icon} (the missing ones get "circle").
        For an icon that is not bundled, pass its SVG downloaded from
        https://fonts.google.com/icons (the text of the file) or just its path.
    unit : amount that each icon is worth (e.g. 1_000_000 = one icon per million). Each row
        has value / unit icons, rounded according to `rounding`. None = a round unit (1, 2,
        2.5 or 5 × 10^k) so the longest row has at most `max_icons` icons. More than 5000
        icons in total raise an error: increase `unit`.
    max_icons : icons of the longest row with unit=None (more = more detail, smaller icons).
    rounding : how value / unit is rounded to whole icons: "round" (to the nearest), "ceil"
        (up: every value > 0 has at least one icon) or "floor" (down: only complete icons).
    max_value : value of the total of each row (e.g. 10 for "7 out of 10"): it sets the length
        of the rows, and with show_track the icons missing up to it are drawn dimmed. None =
        the highest value in the data.
    show_track : draws in dimmed gray the icons missing up to `max_value` (or up to the
        longest row), to read each row as part of a total.
    show_labels : writes the value (with `value_format`) at the end of each row.
    palette : colors of the categories (or series) instead of the theme's categorical palette:
        a categorical Vega scheme ("tableau10", "set2", "dark2"... the editor suggests them
        all) or a list of CSS colors, one per category in their order (cycling). A custom
        palette looks the same in Streamlit's light and dark modes. None = the theme's.
        A dict {series: color} sets the color of each series, whatever their order (the
        missing ones, in gray).
    reverse_palette : reverses the order of the colors.
    show_legend : with `series`, the legend of colors and icons. Without `series` there is no
        legend (the name of each row is already on the axis).
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right".
    legend_highlight : clicking the legend highlights that series and dims the others
        (shift+click for several; double click clears). Only with the legend.
    gap : separation between icons (px). 0 = icons touching (each Material icon has its own
        inner margin, so they never quite touch).
    """
    check_legend_position("isotype_chart", legend_position)
    _validate(max_icons, rounding, gap, unit, max_value)
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    rows, order, series_order = _prepare(df, x, y, series)
    unit = unit or _auto_unit(rows[y], max_value, max_icons)
    columns = _count_icons(rows, y, unit, rounding, max_value, show_track)
    rows[_TEXT] = [format_value(v, value_format) for v in rows[y]]
    if tooltip_fields:
        rows = _merge_tooltip_fields(rows, df, x, series, tooltip_fields)
    icon_data = _expand(rows, show_track)

    color_order = series_order if series else order
    paths = _icon_paths(icons, color_order)
    legend_on = bool(series) and show_legend
    geo = _Geometry(columns, gap, _label_space(rows) if show_labels else 0, bool(series))

    hover = hover_selection(_ID, nearest=False)
    click_fields = [escape_field(x)] + ([escape_field(series)] if series else [])
    click = click_selection(selection_name, click_fields)
    legend = (alt.selection_point(fields=[b.SERIES], bind="legend")
              if legend_on and legend_highlight else None)
    opacity = b.bar_opacity(hover, click, legend)
    tooltip = _tooltip(x, y, series, x_title, y_title, value_format, unit,
                       tooltip_fields)

    position = {"y": _y_encoding(x, order, x_title)}
    if series:
        position["yOffset"] = alt.YOffset(
            f"{b.SERIES}:N", sort=series_order,
            scale=alt.Scale(domain=series_order, paddingInner=_SERIES_PADDING),
        )
    shape_scale = alt.Scale(domain=color_order, range=paths)
    color_scale = alt.Scale(**{**palette_scale(palette, False, reverse_palette,
                                               domain=color_order),
                               "domain": color_order})
    icon_mark = {"filled": True, "strokeWidth": 0, "x": geo.icon_x, "size": geo.size}

    layers = []
    # 1. Track: the icons missing up to max_value, in dimmed gray
    if show_track:
        track = alt.Chart(icon_data).transform_filter(f"!datum['{_FILLED}']")
        layers.append(
            track.mark_point(color=theme.NEUTRAL, opacity=_TRACK_OPACITY, **icon_mark).encode(
                shape=alt.Shape(f"{b.SERIES}:N", scale=shape_scale, legend=None),
                **position,
            )
        )

    # 2. Icons of the value: color and icon per category (or series); legend with both
    symbol_legend = (
        alt.Legend(orient=legend_position, title=None, symbolOpacity=1,
                   symbolStrokeWidth=0, symbolSize=180)
        if legend_on else None
    )
    filled = alt.Chart(icon_data).transform_filter(f"datum['{_FILLED}']")
    icons_layer = filled.mark_point(**icon_mark).encode(
        color=alt.Color(f"{b.SERIES}:N", scale=color_scale, legend=symbol_legend),
        shape=alt.Shape(f"{b.SERIES}:N", scale=shape_scale, legend=symbol_legend),
        opacity=opacity,
        **position,
    )
    layers.append(add_params(icons_layer, legend))

    # 3. Value label, after the last icon (or the track)
    if show_labels:
        layers.append(
            alt.Chart(rows).mark_text(
                align="left", baseline="middle", color=theme.NEUTRAL, x=geo.label_x,
                fontSize=geo.label_size,
            ).encode(text=alt.Text(f"{_TEXT}:N"), opacity=opacity, **position)
        )

    # 4. Invisible strip per row: it receives the tooltip, hover and click (the icons have
    #    gaps between them, and this way the cursor doesn't lose them when moving along the row)
    strip = alt.Chart(rows).mark_rect(opacity=0, x=0, x2=alt.ExprRef("width")).encode(
        tooltip=tooltip, **position,
    )
    layers.append(add_params(strip, hover, click))

    return finalize(alt.layer(*layers), width=width, height=height, title=title)


def _validate(max_icons, rounding, gap, unit, max_value) -> None:
    if not isinstance(max_icons, int) or max_icons < 1:
        raise ValueError(f"max_icons must be an int >= 1, got {max_icons!r}")
    if rounding not in _ROUNDINGS:
        raise ValueError(f"rounding must be one of {list(_ROUNDINGS)}, got {rounding!r}")
    if gap < 0:
        raise ValueError(f"gap must be >= 0, got {gap!r}")
    if unit is not None and not (unit > 0 and math.isfinite(unit)):
        raise ValueError(f"unit must be a number > 0, got {unit!r}")
    if max_value is not None and not (max_value > 0 and math.isfinite(max_value)):
        raise ValueError(f"max_value must be a number > 0, got {max_value!r}")


def _prepare(
    df: pd.DataFrame, x: str, y: str, series: str | None,
) -> tuple[pd.DataFrame, list, list]:
    """
    One row per (category, series) with a value >= 0 (repeated ones, added up), in order of
    appearance, plus the order of the categories and of the series. Without `series`, the
    series of each row is its category (the one that gives color and icon).
    """
    cols = [x, y] + ([series] if series else [])
    data = df[cols].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna()
    data = data[data[y] >= 0]
    data[x] = data[x].astype(str)
    data[b.SERIES] = data[series].astype(str) if series else data[x]
    keys = [x, b.SERIES] if series else [x]
    data = data.groupby(keys, sort=False, as_index=False)[y].sum()
    if series:  # the original column, as text, for the tooltip and the click
        data[series] = data[b.SERIES]
    else:
        data[b.SERIES] = data[x]
    order = pd.unique(data[x]).tolist()
    series_order = pd.unique(data[b.SERIES]).tolist() if series else []
    data[_ID] = range(len(data))
    return data.reset_index(drop=True), order, series_order


def _auto_unit(values: pd.Series, max_value: float | None, max_icons: int) -> float:
    """
    Round unit (1, 2, 2.5 or 5 × 10^k) with which the longest row (or max_value) has at most
    max_icons icons. Without values > 0: 1.
    """
    top = max(float(values.max()) if len(values) else 0.0, max_value or 0.0)
    if top <= 0:
        return 1.0
    raw = top / max_icons
    power = 10.0 ** math.floor(math.log10(raw))
    for step in _NICE_STEPS:
        if step * power >= raw * (1 - 1e-9):
            return float(step * power)
    return float(10 * power)  # pragma: no cover (the 10 in _NICE_STEPS already covers it)


def _count_icons(
    rows: pd.DataFrame,
    y: str,
    unit: float,
    rounding: str,
    max_value: float | None,
    show_track: bool,
) -> int:
    """
    Adds to `rows` the icons of each row (_ICONS) and the columns it takes (_END: up to the
    track, if it is drawn). Returns the number of columns of the chart.
    """
    ratio = rows[y].to_numpy(dtype=float) / unit
    rounder = {"round": np.round, "ceil": np.ceil, "floor": np.floor}[rounding]
    # 1e-9: so 2.9999999 / 1 doesn't stay at 2 with "floor" and 3.0000001 doesn't go up with "ceil"
    nudge = {"round": 0.0, "ceil": -1e-9, "floor": 1e-9}[rounding]
    counts = rounder(ratio + nudge).astype(int) if len(ratio) else np.array([], int)
    rows[_ICONS] = counts
    total = math.ceil(max_value / unit - 1e-9) if max_value else 0
    columns = max([total, *counts.tolist(), 1])
    marks = len(rows) * columns if show_track else int(counts.sum())
    if marks > _MAX_MARKS:
        raise ValueError(
            f"{marks} icons is too many to draw (max {_MAX_MARKS}); pass a larger unit "
            f"(now {unit:g} per icon) or a smaller max_icons."
        )
    rows[_END] = columns if show_track else counts
    return columns


def _expand(rows: pd.DataFrame, show_track: bool) -> pd.DataFrame:
    """One row per icon (of the value and, with show_track, of the track up to _END)."""
    slots = (rows[_END] if show_track else rows[_ICONS]).to_numpy(dtype=int)
    data = rows.loc[rows.index.repeat(slots)].copy()
    data[_COL] = np.concatenate([np.arange(n) for n in slots]) if len(slots) else []
    data[_COL] = data[_COL].astype(int)
    data[_FILLED] = data[_COL] < data[_ICONS]
    return data.reset_index(drop=True)


def _icon_paths(icons, order: list) -> list[str]:
    """Normalized path of the icon of each category (or series), in the order of `order`."""
    if isinstance(icons, str):
        path = icon_path(icons)
        return [path] * len(order)
    if isinstance(icons, Mapping):
        for icon in icons.values():  # also validates the unused ones
            icon_path(icon)
        return [icon_path(icons.get(c, _DEFAULT_ICON)) for c in order]
    if isinstance(icons, Sequence) and icons:
        cycle = [icon_path(i) for i in icons]
        return [cycle[i % len(cycle)] for i in range(len(order))]
    raise ValueError(
        f"icons must be an icon name, a list of icons or a dict, got {icons!r}"
    )


def _merge_tooltip_fields(
    rows: pd.DataFrame, df: pd.DataFrame, x: str, series: str | None, fields: list[str],
) -> pd.DataFrame:
    """Adds the extra tooltip columns: the first value of each row."""
    keys = [x] + ([series] if series else [])
    extra_cols = [f for f in dict.fromkeys(fields) if f not in rows.columns]
    if not extra_cols:
        return rows
    extra = df[[*keys, *extra_cols]].dropna(subset=keys).copy()
    for key in keys:
        extra[key] = extra[key].astype(str)
    return rows.merge(extra.drop_duplicates(subset=keys), on=keys, how="left")


def _label_space(rows: pd.DataFrame) -> float:
    """Px reserved to the right of the longest row for its label."""
    chars = rows[_TEXT].str.len().max() if len(rows) else 0
    return _LABEL_GAP + _CHAR_PX * float(chars or 0)


class _Geometry:
    """
    Vega expressions with the size and the position in px of the icons and labels.

    icon = side of the icon: the largest one that fits the height of the row (the bandwidth of
    its scale) and the width of the chart (`columns` icons with `gap` between them, plus the
    label). pitch = icon + gap: distance between the centers of two icons.
    """

    def __init__(self, columns: int, gap: float, label_space: float, has_series: bool):
        row = "bandwidth('yOffset')" if has_series else "bandwidth('y')"
        fit_width = f"(width - {label_space:.1f} + {gap}) / {columns} - {gap}"
        icon = f"max(0, min({row}, {fit_width}))"
        pitch = f"({icon} + {gap})"
        self.icon_x = alt.ExprRef(f"datum['{_COL}'] * {pitch} + {icon} / 2")
        self.size = alt.ExprRef(f"pow({icon}, 2)")  # area of the box of the path: side²
        self.label_x = alt.ExprRef(
            f"max(0, datum['{_END}'] * {pitch} - {gap}) + {_LABEL_GAP}"
        )
        self.label_size = alt.ExprRef(
            f"clamp({icon} * {_LABEL_SCALE}, {_LABEL_FONT[0]}, {_LABEL_FONT[1]})"
        )


def _y_encoding(x: str, order: list, x_title: str | None) -> alt.Y:
    """Category axis: one band per category, in input order."""
    return alt.Y(
        f"{escape_field(x)}:N", sort=order, title=x_title,
        scale=alt.Scale(type="band", domain=order, paddingInner=_ROW_PADDING,
                        paddingOuter=_ROW_PADDING / 4),
        axis=alt.Axis(domain=False, ticks=False, labelPadding=8),
    )


def _tooltip(
    x: str,
    y: str,
    series: str | None,
    x_title: str | None,
    y_title: str | None,
    value_format: str,
    unit: float,
    tooltip_fields: list[str] | None,
) -> list[alt.Tooltip]:
    """Category, series, value and icons (with what each one is worth)."""
    tooltip = [alt.Tooltip(f"{escape_field(x)}:N", title=x_title or x)]
    if series:
        tooltip.append(alt.Tooltip(f"{escape_field(series)}:N", title=series))
    tooltip += [
        alt.Tooltip(f"{escape_field(y)}:Q", title=y_title or y, format=value_format),
        alt.Tooltip(f"{_ICONS}:Q", title=f"Icons (1 = {format_value(unit, ',~f')})"),
    ]
    extra = [escape_field(f) for f in tooltip_fields or []]
    return build_tooltip(tooltip, extra)
