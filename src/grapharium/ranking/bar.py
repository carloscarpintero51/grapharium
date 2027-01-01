"""
Simple bars: one value per category, as bars or as a lollipop.

It is the basic ranking chart: one bar per category, in the order it comes or sorted by
value, with the first n (`max_bars`). It adds what grouped bars don't have: error bars
(± a column, or an interval with its minimum and maximum), color by sign (positives and
negatives in different colors) and the lollipop style (a thin line with a dot at the end,
less ink than a bar). It is the base of feature_importance_chart.

For several series per category, there are grouped_bar_chart and stacked_bar_chart.

Layers, from bottom to top: bands, bars (or lollipop stems, which carry the value axis),
lollipop dots, zero line (only with negatives), error bars, reference lines, labels, notes and
an invisible hover strip, which carries the hover, the click and the tooltip.
"""

from collections.abc import Sequence
from typing import Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    ChartWidth,
    Note,
    Orientation,
    RefBand,
    RefLine,
    ValueFormat,
    build_tooltip,
    finalize,
    top_n_mask,
)
from grapharium.core import theme

# Pieces shared with the bars by series (category axis, opacity, rounded corners, label
# position, hover strip). They live in distribution because they were born there.
from grapharium.distribution import _bars as b

BarSort = Literal["input", "descending", "ascending", "absolute"]
BarStyle = Literal["bar", "lollipop"]
SignColors = Literal["diverging", "semantic"]

_SORTS = ("input", "descending", "ascending", "absolute")
_STYLES = ("bar", "lollipop")
_SIGN_COLORS = ("diverging", "semantic")

_STEM_WIDTH = 2  # thickness of the lollipop stem (px)
_ERROR_WIDTH = 1.5  # thickness of the error bar (px)
_CAP_SIZE = 8  # length (px) of the error bar caps

# Internal columns (prefixed so they don't clash with the user's)
_POSITIVE = "_gph_positive"  # True if the value is >= 0 (color, rounding and label)
_SIGN = "_gph_sign"  # 1 or -1: the color with sign_colors="diverging"
_LO, _HI = "_gph_lo", "_gph_hi"  # ends of the error bar (NaN = no error)
_LABEL_AT = "_gph_label_at"  # where the label is written (end of the bar or of the error)
_ZERO = "_gph_zero"  # 0: start of the lollipop stem and zero line


def bar_chart(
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
    axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = True,
    date_format: str = "%b %Y",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    sort: BarSort = "input",
    max_bars: int | None = None,
    error: str | tuple[str, str] | None = None,
    sign_colors: SignColors | None = None,
    style: BarStyle = "bar",
    point_size: int = 80,
    show_labels: bool = False,
    max_labels: int | None = None,
    corner_radius: float = 4,
    category_gap: float | None = None,
    orientation: Orientation = "horizontal",
    positive_color: str | None = None,
    negative_color: str | None = None,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Simple bars: compares one value across categories, e.g. the life expectancy by country
    or the importance of each feature of a model.

    Hovering over a category highlights it and the tooltip gives its value (and its error,
    if there is one). Negatives go to the opposite side of 0, with a line at 0. No
    zoom/pan: the bars start at 0, and zooming or panning would cut them.

    Sample data (one row per category)::

        | country | life_expect | std |
        | Japan   | 82.6        | 0.4 |
        | Sweden  | 80.9        | 0.3 |

    Parameters
    ----------
    df : DataFrame with one row per category. It is not modified.
    x : column with the categories (one bar per value; vertical axis in horizontal charts,
        horizontal axis in vertical ones). If it holds dates, it is converted to text with
        `date_format`.
    y : numeric column with the value of each bar. Rows with NaN in `x` or `y` are dropped.
        Repeated rows (same category) are added up; with `error` they are not allowed
        (there is no correct way to add up errors) and raise ValueError.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. In horizontal charts, ~25 px per bar is comfortable.
    title : chart title (None = no title).
    x_title : title of the category axis (column `x`), wherever the orientation places it.
        None = no title.
    y_title : title of the value axis. None = no title. It also titles the value in the
        tooltip (otherwise, the name of the `y` column is used).
    value_format : d3 format of the values in the tooltip and the labels.
    axis_format : d3 format of the value axis tick labels (e.g. "$.2s" -> $1.5k).
        None = Vega's automatic format.
    show_value_axis : shows the tick labels (numbers) of the value axis: the x axis in
        horizontal charts, the y axis in vertical ones. False hides them along with the axis
        title; useful with show_labels, which already give each value.
    show_grid : shows the grid lines of the value axis.
    date_format : strftime format used to show `x` when it holds dates. The selection event
        returns that text (e.g. "Oct 2026").
    tooltip_fields : extra columns in the tooltip (first value of each category).
    selection_name : name of the click selection (per bar, field `x`). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. None = no selection.
    sort : order of the bars.
        "input": the order of appearance in `df`.
        "descending" / "ascending": by value, from highest to lowest / lowest to highest.
        "absolute": by absolute value, from highest to lowest (e.g. coefficients of a model,
        where the size matters and not the sign).
        "First" is at the top in horizontal charts and on the left in vertical ones.
    max_bars : shows only the first n bars after sorting (with sort="descending", the top
        n). None = all of them.
    error : error bars. The name of a column draws the value ± that column (e.g. a standard
        deviation; its absolute value is taken). A tuple of two columns (minimum, maximum)
        draws that interval as is (e.g. a confidence interval, which may not be symmetric).
        Rows with NaN in the error are drawn without it. None = no error bars.
    sign_colors : colors positives and negatives differently.
        "diverging": the ends of the theme's diverging palette (in Streamlit, the one in
        config.toml); it only shows the direction, without judging (e.g. coefficients of a
        model).
        "semantic": the theme's green (positive) and red (negative); for when positive is
        good and negative bad (e.g. profits and losses).
        None = all in the first color of the theme's categorical palette (in Streamlit, the
        one in config.toml for the light or dark mode).
    style : "bar" (bars) or "lollipop" (a thin line from 0 to the value with a dot at the
        end: less ink, better with many categories).
    point_size : with style="lollipop", area of the dot in px² (80 ≈ 10 px in diameter).
    show_labels : writes the value at the end of each bar, on the outside (to the right or
        above; on the other side if it is negative). With `error`, after the error bar.
    max_labels : with show_labels, labels only the n bars with the highest |value|.
        None = all of them.
    corner_radius : radius in px of the corners at the end of each bar away from 0 (Vega
        caps it at half the thickness of the bar). 0 = square corners. Only with
        style="bar".
    category_gap : gap between bars, as a fraction of the space of each category: 0 = touching,
        0.5 = as wide as the bar; it must be less than 1. None = 0.2 (in Streamlit it looks
        like 0.3, because its theme narrows the bars; with a value, the gap is the same
        everywhere). Only with style="bar".
    orientation : "horizontal" (default, the usual choice for a ranking: categories on the
        vertical axis, better with long names or many categories) or "vertical".
    positive_color : with sign_colors="semantic", custom CSS color of the positives (and 0).
        None = the theme's green. It looks the same in light and dark modes: a mid tone
        works best. Without "semantic" it has no effect.
    negative_color : same for the negatives. None = the theme's red.
    ref_lines : reference lines on the value axis (list of core.RefLine or dicts with its
        fields): a fixed value (a target) or a statistic ("mean", "median", "min", "max") of
        the bars shown (with `max_bars`, only those: for the mean of all of them, pass the
        number). They always go on the value axis (vertical in horizontal charts), whatever
        RefLine.axis is, over the bars and with their text outside the data area.
        RefLine.series is not available: there are no series. See core.RefLine.
    ref_bands : shaded ranges behind the bars (list of core.RefBand or dicts with its fields):
        of values (axis="y", the default: a target range) or of categories (axis="x"), whatever the
        orientation. A band on a category that isn't in the chart isn't drawn.
        Their text goes outside the data area. See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with the
        category in `x` and the value in `y`, whatever the orientation. A note on a category that
        isn't in the chart (e.g. left out by `max_bars`) isn't drawn.
        See core.Note.
    """
    _validate(sort, style, sign_colors, orientation, max_bars, error)
    semantic = (theme.own_color(positive_color, theme.POSITIVE, "positive_color"),
                theme.own_color(negative_color, theme.NEGATIVE, "negative_color"))
    b.check_radius("bar_chart", corner_radius)
    band_gap, size = b.gap_and_size("bar_chart", category_gap, orientation)
    if style != "bar":
        band_gap = b.PADDING  # the lollipop has no bars to separate
    data = _prepare(df, x, y, error, date_format, sort, max_bars)
    data[b.SHOW_LABEL] = top_n_mask(data[y], max_labels)
    order = data[x].tolist()

    # Range of the value axis: 0, the bars and the errors. It is applied to the hover strip,
    # which is part of the axis domain. The room for the labels is left by the scale, in px
    # (b.label_scale).
    values = pd.concat([data[y], data[_LO], data[_HI]]).dropna()
    low, high = (float(values.min()), float(values.max())) if len(values) else (0.0, 0.0)
    data[b.YMIN], data[b.YMAX] = min(low, 0.0), max(high, 0.0)
    label_px, bar_labels = {}, {}
    if show_labels:
        gap = int(np.sqrt(point_size) / 2) if style == "lollipop" else 0
        shown = data[data[b.SHOW_LABEL]]
        label_px = {
            "high_px": b.label_px(shown.loc[shown[_POSITIVE], y], value_format, orientation, gap),
            "low_px": b.label_px(shown.loc[~shown[_POSITIVE], y], value_format, orientation, gap),
        }
        bar_labels = b.bar_labels(shown[x], shown[_LABEL_AT], shown[y], value_format, orientation,
                                  gap)
    bar_notes = b.bar_notes(notes, df, x, order, orientation, date_format, (low, high), bar_labels)
    scale = b.label_scale(orientation, **label_px, notes=bar_notes)

    if tooltip_fields:
        extra = [f for f in tooltip_fields if f not in data.columns]
        if extra:
            data = b.merge_tooltip_fields(data, df, x, extra, date_format)

    hover, click, _ = b.selections(x, None, selection_name, legend_highlight=False)
    opacity = b.bar_opacity(hover, click, None)
    color = _color(sign_colors, semantic)

    def value_enc(field: str) -> alt.X | alt.Y:
        return b.value_encoding(field, y_title, axis_format, orientation, scale=scale,
                                show_axis=show_value_axis, show_grid=show_grid)

    marks = b.annotations(
        "bar_chart", df, x, order,
        lambda field: b.category_encoding(field, order, x_title, orientation, band_gap, True),
        value_enc, orientation, ref_lines=ref_lines, ref_bands=ref_bands, notes=bar_notes,
        values=data[y], value_format=value_format, extent=(low, high),
        date_format=date_format,
        gap=band_gap,
    )
    category = b.category_encoding(x, order, x_title, orientation, band_gap, marks.fix_order)

    def encode(value, value2: str | None = None) -> dict:
        return b.bar_encoding(orientation, category=category, value=value, value2=value2)

    value = value_enc(y)
    base = alt.Chart(data).encode(color=color, opacity=opacity)

    # 1. Bars or lollipop
    if style == "bar":
        # Positive and negative bars in separate layers to round the end away from 0 (mark
        # properties can't depend on datum)
        bars = base.encode(**encode(value))
        layers = [
            bars.transform_filter(alt.datum[_POSITIVE]).mark_bar(
                **b.end_corners(orientation, positive=True, radius=corner_radius), **size,
            ),
            bars.transform_filter(~alt.datum[_POSITIVE]).mark_bar(
                **b.end_corners(orientation, positive=False, radius=corner_radius), **size,
            ),
        ]
    else:
        layers = [
            base.mark_rule(strokeWidth=_STEM_WIDTH).encode(**encode(value, f"{_ZERO}:Q")),
            base.mark_point(filled=True, size=point_size).encode(
                **encode(f"{y}:Q"),
            ),
        ]

    # 2. Zero line, only if there are negatives (if all are positive, 0 is the edge)
    if (data[y] < 0).any():
        layers.append(
            alt.Chart(pd.DataFrame({_ZERO: [0.0]}))
            .mark_rule(color=theme.NEUTRAL, strokeWidth=1)
            .encode(**{"x" if orientation == "horizontal" else "y": f"{_ZERO}:Q"})
        )

    # 3. Error bars: a line from the minimum to the maximum and a cap at each end
    if error is not None:
        errors = alt.Chart(data).transform_filter(
            f"isValid(datum['{_LO}']) && isValid(datum['{_HI}'])",
        ).encode(opacity=opacity)
        layers.append(
            errors.mark_rule(color=theme.NEUTRAL, strokeWidth=_ERROR_WIDTH)
            .encode(**encode(f"{_LO}:Q", f"{_HI}:Q"))
        )
        for end in (_LO, _HI):
            layers.append(
                errors.mark_tick(color=theme.NEUTRAL, thickness=_ERROR_WIDTH,
                                 size=_CAP_SIZE)
                .encode(**encode(f"{end}:Q"))
            )

    # 4. Bands, behind everything, and reference lines, over the bars (which would cover them) and
    #    below the labels
    layers = [*marks.bands, *layers, *marks.rules]

    # 5. Labels, outside the end (two layers: the position can't depend on datum). In the
    #    lollipop they also move away by the radius of the dot.
    if show_labels:
        labels = alt.Chart(data).transform_filter(alt.datum[b.SHOW_LABEL]).encode(
            text=alt.Text(f"{y}:Q", format=value_format), opacity=opacity,
            **encode(f"{_LABEL_AT}:Q"),
        )
        for positive in (True, False):
            sign = alt.datum[_POSITIVE] if positive else ~alt.datum[_POSITIVE]
            layers.append(
                labels.transform_filter(sign).mark_text(
                    fontSize=11, color=theme.NEUTRAL,
                    **_label_position(orientation, positive, gap),
                )
            )

    layers += marks.texts + marks.notes

    # 6. Hover strip: the last one, to stay on top and receive the cursor. With annotations it takes
    #    the full height in px: they can be beyond the bars.
    tooltip = [
        alt.Tooltip(f"{x}:N", title=x_title or x),
        alt.Tooltip(f"{y}:Q", title=y_title or y, format=value_format),
    ]
    if isinstance(error, str):
        tooltip.append(alt.Tooltip(f"{error}:Q", title="± Error", format=value_format))
    elif error is not None:
        tooltip += [
            alt.Tooltip(f"{_LO}:Q", title="Low", format=value_format),
            alt.Tooltip(f"{_HI}:Q", title="High", format=value_format),
        ]
    layers.append(
        b.hover_layer(data, category, build_tooltip(tooltip, tooltip_fields), hover, click,
                      orientation, full_span=show_labels or bool(marks), gap=band_gap)
    )

    return finalize(alt.layer(*layers), width=width, height=height, title=title)


def _validate(
    sort: str,
    style: str,
    sign_colors: str | None,
    orientation: str,
    max_bars: int | None,
    error: str | tuple[str, str] | None,
) -> None:
    """Clear errors for options Vega wouldn't warn about (or would do so cryptically)."""
    if sort not in _SORTS:
        raise ValueError(f"bar_chart: sort must be one of {_SORTS}; got {sort!r}.")
    if style not in _STYLES:
        raise ValueError(f"bar_chart: style must be one of {_STYLES}; got {style!r}.")
    if sign_colors is not None and sign_colors not in _SIGN_COLORS:
        raise ValueError(f"bar_chart: sign_colors must be one of {_SIGN_COLORS} or None; "
                         f"got {sign_colors!r}.")
    if orientation not in ("vertical", "horizontal"):
        raise ValueError(f"bar_chart: orientation must be 'vertical' or 'horizontal'; "
                         f"got {orientation!r}.")
    if max_bars is not None and max_bars < 0:
        raise ValueError(f"bar_chart: max_bars must be >= 0 or None; got {max_bars!r}.")
    if error is not None and not isinstance(error, str) and len(error) != 2:
        raise ValueError("bar_chart: error must be a column name or a (low, high) tuple "
                         f"of two columns; got {error!r}.")


def _prepare(
    df: pd.DataFrame,
    x: str,
    y: str,
    error: str | tuple[str, str] | None,
    date_format: str,
    sort: BarSort,
    max_bars: int | None,
) -> pd.DataFrame:
    """
    One row per category (x as text), sorted by `sort` and cut to `max_bars`, with the ends
    of the error bar, the sign, the label position and the 0 of the stem.
    """
    error_cols = [] if error is None else [error] if isinstance(error, str) else list(error)
    cols = list(dict.fromkeys([x, y, *error_cols]))  # without repeats (e.g. error=(y, hi))
    data = df[cols].copy()
    for col in cols[1:]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=[x, y])
    data[x] = b.x_labels(data[x], date_format).astype(str)

    if data[x].duplicated().any():
        if error is not None:
            raise ValueError(f"bar_chart: with `error`, each value of {x!r} must appear "
                             "once (errors cannot be summed).")
        data = data.groupby(x, sort=False, as_index=False)[y].sum()
    data = data.reset_index(drop=True)

    if sort != "input":
        key = data[y].abs() if sort == "absolute" else data[y]
        data = data.loc[key.sort_values(ascending=sort == "ascending", kind="stable").index]
    if max_bars is not None:
        data = data.head(max_bars)
    data = data.reset_index(drop=True)

    if isinstance(error, str):
        spread = data[error].abs()
        data[_LO], data[_HI] = data[y] - spread, data[y] + spread
    elif error is not None:
        data[_LO], data[_HI] = data[error[0]], data[error[1]]
    else:
        data[_LO] = data[_HI] = np.nan

    data[_POSITIVE] = data[y] >= 0
    data[_SIGN] = np.where(data[_POSITIVE], 1.0, -1.0)
    data = theme.with_theme_color(data)
    # Outside the farthest from 0: the bar or the end of its error
    data[_LABEL_AT] = np.where(
        data[_POSITIVE],
        data[[y, _HI]].max(axis=1, skipna=True),
        data[[y, _LO]].min(axis=1, skipna=True),
    )
    data[_ZERO] = 0.0
    return data


def _color(sign_colors: SignColors | None, semantic: tuple[str, str]):
    """
    Color of the bars: a single one or one per sign. The single-series one and the diverging
    one come from theme scales, so in Streamlit they follow config.toml: the first of the
    categorical palette (theme_color) and the ends of the diverging one (a continuous scale
    from -1 to 1 over the sign). The semantic ones are fixed (read from the theme when
    building, not when importing, so set_palette() shows in new charts) or the custom ones:
    `semantic` = (positive, negative).
    """
    if sign_colors is None:
        return theme.theme_color()
    if sign_colors == "diverging":
        return alt.Color(f"{_SIGN}:Q", legend=None,
                         scale=alt.Scale(domain=[-1, 1], range="diverging"))
    positive, negative = semantic
    return alt.when(alt.datum[_POSITIVE]).then(alt.value(positive)).otherwise(
        alt.value(negative),
    )


def _label_position(orientation: Orientation, positive: bool, gap: int) -> dict:
    """Position of the label outside the end, `gap` px farther away (lollipop)."""
    position = b.end_label(orientation, positive)
    key = "dy" if orientation == "vertical" else "dx"
    position[key] += gap if position[key] > 0 else -gap
    return position
