"""
Box and whiskers (boxplot): the five-number summary of a numeric variable, one box per
category (and per series), to compare distributions side by side.

The statistics are computed in pandas (no transform_aggregate and no Vega-Lite
mark_boxplot, which aggregates on its own): this way the tooltip, the labels and the
outliers come from the same figures.

Layers, from bottom to top: bands, reference lines, whiskers (rule and cap), box, median, mean,
observations, outliers, Q1 / median / Q3 labels, the texts of the lines and the bands, and the
notes.

Placement: the boxes are spread within the band of each category with a continuous
offset (xOffset / yOffset with domain [-1, 1], where -1 is the start of the band and 1
the end). Unlike the discrete offset of grouped bars, this one leaves room for the noise
(jitter) of the observations and for placing them beside their box. The width of the
boxes is written as a Vega expression (bandwidth('x')), so it follows the width of the
chart even when it is "container".

The box is NOT a mark_bar: since Vega-Lite 6.5 (the one in Streamlit 1.67), a bar with a
continuous offset ignores its `size` and stretches from the center of the band to its
offset (with a single series it measures 0 px; with several it is shifted). That's why
the fill is a rule as thick as the box, and the border is two rules (the sides) and two
ticks (top and bottom): rules and ticks are placed the same way in every version.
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
    add_params,
    build_tooltip,
    click_selection,
    escape_field,
    finalize,
    format_value,
    hover_selection,
    legend_selection,
    scale_selection,
    value_axis,
)
from grapharium.core import theme
from grapharium.core.formatting import Palette
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.core.theme import palette_scale
from grapharium.distribution import _bars as b

# How the whiskers are computed
WhiskerRange = Literal["tukey", "min-max"]
# Where the observations are drawn: over their box or in a column beside it
PointsPosition = Literal["over", "beside"]
# Type of color scale
ColorScheme = Literal["categorical", "sequential", "diverging"]

_WHISKER_RANGES = ("tukey", "min-max")
_POINTS_POSITIONS = ("over", "beside")
_COLOR_SCHEMES = ("categorical", "sequential", "diverging")

# Internal columns (prefixed so they don't clash with the user's)
_SERIES = "_gph_series"
_LEGEND_PARAM = "gph_boxplot_legend"  # fixed name of the legend selection (see
# core.legend_selection)
_BOX = "_gph_box"  # identifier of each box (category + series): hover and click
_OFFSET = "_gph_offset"  # position within the band, from -1 (start) to 1 (end)
_COUNT = "_gph_count"
_MIN, _MAX = "_gph_min", "_gph_max"
_Q1, _MEDIAN, _Q3 = "_gph_q1", "_gph_median", "_gph_q3"
_MEAN = "_gph_mean"
_LO, _HI = "_gph_lo", "_gph_hi"  # ends of the whiskers
_FROM, _TO = "_gph_from", "_gph_to"  # stretch of a whisker (from the box outwards)
_VALUE = "_gph_value"  # value of a label
_TEXT = "_gph_text"  # text of a label

_CAP = 0.5  # the whisker cap is half as wide as the box
_MEDIAN_THICKNESS = 2  # thickness of the median line (px)
_WHISKER_THICKNESS = 1.5
_BOX_STROKE = 1.5  # thickness of the box border
_LABEL_GAP = 4  # gap between the box and its labels (px)
_LABEL_SIZE = 11
_MEAN_SIZE = 55  # area of the mean diamond (px²)
_OUTLIER_OPACITY = 0.9
_JITTER_SEED = 0  # the noise is always the same: the chart doesn't change on each rerun


def boxplot_chart(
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
    axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = True,
    date_format: str = "%b %Y",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    orientation: Orientation = "vertical",
    whisker_range: WhiskerRange = "tukey",
    iqr_factor: float = 1.5,
    show_outliers: bool = True,
    show_points: bool = False,
    points_position: PointsPosition = "over",
    jitter: float = 0.6,
    point_size: int = 18,
    point_opacity: float = 0.45,
    box_width: float = 0.6,
    box_opacity: float = 0.45,
    show_mean: bool = False,
    show_labels: bool = False,
    show_legend: bool = True,
    legend_position: LegendPosition = "right",
    legend_highlight: bool = True,
    legend_zoom: bool = False,
    color_scheme: ColorScheme = "categorical",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    color_midpoint: float = 0,
    color_title: str | None = None,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Box and whiskers: the five-number summary (minimum, Q1, median, Q3, maximum) of a
    numeric variable, one box per category. It shows at a glance where the bulk of the
    data is (the box is the central 50%), how spread out it is and which values stand
    out, and lets you compare several categories or samples side by side.

    Each row of `df` is an observation, not a summary: the chart groups by `x` (and by
    `series`) and computes the statistics in pandas.

    Sample data (one row per observation)::

        | species | body_mass |
        | Adelie  | 3750      |
        | Adelie  | 3800      |
        | Gentoo  | 4500      |
        | Gentoo  | 5700      |

    Parameters
    ----------
    df : DataFrame with one row per observation. It is not modified.
    x : column with the categories: one box per value (horizontal axis in vertical
        charts, vertical axis in horizontal ones). The order is the order of appearance
        in `df`. If it holds dates, it is converted to text with `date_format`.
    y : numeric column with the value of each observation. Rows without a value (NaN or
        text that is not a number) are dropped.
    series : column that splits each category into several boxes (one color per value),
        e.g. the year, or the control and test groups. The order within the group and in
        the legend is the order of appearance in `df`. None = one box per category.
    width : "container" fits the container; an int sets the width in px. The boxes widen
        with the chart (see `box_width`).
    height : height in px. In horizontal charts with many categories, increase it.
    title : chart title (None = no title).
    x_title : title of the category axis (column `x`), wherever the orientation places
        it. None = no title.
    y_title : title of the value axis (column `y`). None = no title.
    value_format : d3 format of the values in the tooltip, the labels and the continuous
        color legend.
    axis_format : d3 format of the value axis tick labels (e.g. "$.2s" -> $1.5k).
        None = Vega's automatic format.
    show_value_axis : shows the tick labels (numbers) of the value axis: the y axis in
        vertical charts, the x axis in horizontal ones. False hides them along with the
        axis title.
    show_grid : shows the grid lines of the value axis.
    date_format : strftime format used to show `x` when it holds dates. The selection
        event returns that text (e.g. "Oct 2026").
    tooltip_fields : extra columns in the box tooltip. As the tooltip is per box, the
        first value of each group is taken.
    selection_name : name of the click selection on a box (the others are dimmed). Use it
        with st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}], or [{x: value, series: value}]
        if there is a `series`. None = no selection.
    zoom : mouse wheel zoom on the value axis (double click resets it). The category axis
        is discrete and doesn't move.
    pan : drag to move along the value axis (double click resets it).
    orientation : "vertical" (upright boxes, categories at the bottom) or "horizontal"
        (boxes lying down; better with long category names or many categories).
    whisker_range : how far the whiskers reach.
        "tukey" (default): to the farthest observation that falls within
        Q1 - `iqr_factor` x IQR and Q3 + `iqr_factor` x IQR; anything beyond is an
        outlier (`show_outliers`).
        "min-max": to the minimum and the maximum, so there are no outliers.
    iqr_factor : how many interquartile ranges (IQR = Q3 - Q1) the whiskers cover with
        whisker_range="tukey". 1.5 is the classic value; 3 leaves out only the extremes.
    show_outliers : draws the observations outside the whiskers as dots. Only with
        whisker_range="tukey".
    show_points : draws all the observations as dots with a little noise (jitter) so they
        don't cover each other: it shows the sample size and the real shape of the
        distribution (bimodal, with gaps...), which the box hides. With `show_outliers`,
        the outliers are not repeated here: they go in their own layer.
    points_position : where those observations go. "over": over their box (good for small
        samples). "beside": in a column next to it, with the box narrowed to the other
        half (good for many observations, which would cover the box).
    jitter : how much the observations spread sideways, from 0 (all on the same line) to
        1 (they fill all their room). The noise is always the same, so the chart doesn't
        change from one rerun to the next.
    point_size : area of the dots (observations and outliers) in px².
    point_opacity : opacity of the observations (0-1). When low, it shows where they pile
        up.
    box_width : width of the box as a fraction of the room it gets (0-1).
    box_opacity : opacity of the box fill (0-1). The border, the median and the whiskers
        are always opaque.
    show_mean : marks the mean with a diamond. The mean and the median together show the
        skew: if the mean shifts to one side, the tail is on that side.
    show_labels : writes the three statistics of the interquartile range (Q3, median and
        Q1) next to each box. With many boxes they overlap: better leave them in the
        tooltip.
    show_legend : shows the legend, outside the data area (it doesn't cover any box). With
        color_scheme="categorical" there is a legend only if there is a `series`.
    legend_position : side of the chart for the legend: "right" (default), "top", "bottom" or
        "left".
    legend_highlight : clicking a series in the legend highlights it and dims the others;
        clicking another one highlights only that one, and a second click on the same one
        releases it (shift+click for several). A click on an empty space (the background,
        next to the legend) clears the selection; a click on a box doesn't. Only with
        `series` and categorical colors.
    legend_zoom : clicking a series in the legend leaves only its boxes (the others are
        hidden, not dimmed) and the value axis adjusts to them, like a zoom: useful when
        one series has much smaller or more concentrated values than the others. The boxes
        stay in their place within the category. Same clicks as legend_highlight (a second
        click on the same series, a click on an empty space or a double click show them
        all again; shift+click adds several). The legend keeps all the series. If the axis
        was moved with zoom/pan, it stays where it is until the double click. Only with
        `series`, a legend and categorical colors; it replaces legend_highlight.
    color_scheme : the color of each box.
        "categorical" (default): one color per series (or a single one without `series`).
        "sequential": from light to dark by the median of the box, to rank the categories
        from lowest to highest at a glance.
        "diverging": two colors that move apart from `color_midpoint`, for medians with a
        meaningful center (positive and negative, above and below a target).
        Without `palette`, the three palettes come from the theme (in Streamlit, from
        config.toml). With the two continuous ones the dots (observations and outliers)
        are gray: their color would be that of the median of their box, which would say
        nothing new, and in the light tones of the palette they wouldn't be visible.
    palette : custom colors instead of the theme's: the name of a Vega scheme
        ("tableau10", "blues", "viridis", "redblue"...) or a list of CSS colors (one per
        series in categorical palettes; from lowest to highest median in continuous
        ones). A custom palette looks the same in Streamlit's light and dark modes.
        A dict {category: color} sets the color of each category, whatever their order
        (the missing ones, in gray; only with a categorical scale).
    reverse_palette : reverses the order of the palette colors.
    color_midpoint : median that gets the central color of the diverging palette. Only
        with color_scheme="diverging".
    color_title : legend title. None = no title with categorical colors and "Median" with
        continuous ones; "" = no title.
    ref_lines : reference lines on the value axis (list of core.RefLine or dicts with its
        fields): a fixed value (a limit) or a statistic ("mean", "median", "min", "max") of all
        the observations or of one series (RefLine.series, which takes its color with
        categorical colors). They always go on the value axis (vertical in horizontal charts),
        whatever RefLine.axis is, below the boxes and with their text outside the data area
        (inside with zoom/pan, which clips it). legend_zoom doesn't filter them (they keep
        their value within the axis). See core.RefLine.
    ref_bands : shaded ranges behind the boxes (list of core.RefBand or dicts with its fields):
        of values (axis="y", the default: a normal range) or of categories (axis="x"), whatever the
        orientation. A band on a category that isn't in the chart isn't drawn. Their text goes
        outside the data area (inside with zoom/pan). See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with the
        category in `x` and the value in `y`, whatever the orientation. With Note.series, on the
        box of that series and in its color (gray with continuous colors); otherwise, at the center
        of the category. Without Note.position, a note beyond the whiskers goes away from the box
        and one within them goes to its side: to clear the box, increase Note.distance. A note on a
        category that isn't in the chart isn't drawn. With legend_zoom, the notes of a hidden
        series are hidden too. See core.Note.

    Out of scope: sorting the boxes by their median (they come in the order of `df`), the
    notches of the confidence interval and the logarithmic scale.
    """
    check_legend_position("boxplot_chart", legend_position)
    _validate(whisker_range, points_position, color_scheme, iqr_factor, box_width,
              jitter, box_opacity, point_opacity)
    palette_scale(palette, diverging=color_scheme == "diverging")  # validates the palette

    values, order, series_order = _prepare(df, x, y, series, date_format)
    stats = _box_stats(values, x, y, series, whisker_range, iqr_factor)
    stats = _with_tooltip_fields(stats, df, x, series, tooltip_fields, date_format)

    # Layout within the band of each category, in units of [-1, 1]
    slot = 2 / max(len(series_order), 1)  # room for each series
    beside = show_points and points_position == "beside"
    centers = {s: -1 + slot * (i + 0.5) for i, s in enumerate(series_order)}
    box_shift = -slot / 4 if beside else 0.0  # with the observations beside, the box
    points_shift = slot / 4 if beside else 0.0  # goes to one side and they go to the other
    box_slot = slot / 2 if beside else slot
    box_frac = box_width * box_slot / 2  # width of the box as a fraction of the band

    stats[_OFFSET] = _offsets(stats[_SERIES], centers, box_shift)
    observations, outliers = _observations(
        values, stats, y, show_points, show_outliers and whisker_range == "tukey",
    )
    outliers[_OFFSET] = _offsets(outliers[_SERIES], centers, box_shift)
    spread = jitter * (slot / 4 if beside else slot / 2)
    rng = np.random.default_rng(_JITTER_SEED)
    observations[_OFFSET] = _offsets(observations[_SERIES], centers, points_shift) + (
        rng.uniform(-spread, spread, len(observations))
    )

    numeric_color = color_scheme != "categorical"
    clip = zoom or pan  # with zoom/pan the marks must not leave the data area
    axis = value_axis(axis_format, show_value_axis, show_grid)
    value_key = "y" if orientation == "vertical" else "x"
    band = f"bandwidth('{_cat_key(orientation)}')"
    extent = (float(values[y].min()), float(values[y].max())) if len(values) else (0.0, 0.0)
    box_notes = b.bar_notes(notes, df, x, order, orientation, date_format, extent,
                            spans=_whisker_spans(stats, x))
    # zero=False: the axis fits the data. The boxes are bars and Vega-Lite includes 0 in the scale
    # of bars, which would flatten boxes far from 0 (e.g. weights between 3 and 6 kg)
    scale = b.label_scale(orientation, notes=box_notes)
    if scale is None:
        scale = alt.Scale(zero=False)
    else:  # the axis ends before the data area: see value_encoding
        scale.zero, axis.labelFlush = False, False

    def note_shift(name: str | None) -> str | None:
        """Px from the center of the category to the box of a note (see note_layers)."""
        if name is None and (series or not box_shift):
            return None
        # Read from the scale of the offset: in horizontal charts its direction depends on the
        # version of Vega-Lite (up in that of Streamlit, down when exporting)
        place = centers.get(name, 0) + box_shift
        return f"(scale('{_off_key(orientation)}', {place:.6g}) - {band} / 2)"

    marks = b.annotations(
        "boxplot_chart", df, x, order,
        lambda field: _category(field, order, x_title, orientation, fix_order=True),
        lambda field: _value(field, None, y_title, axis, orientation, scale)[value_key],
        orientation, ref_lines=ref_lines, ref_bands=ref_bands, notes=box_notes,
        values=values[y], value_format=value_format, date_format=date_format, gap=b.PADDING,
        groups=values[_SERIES] if series else None,
        # With a continuous scale the series have no color: what is theirs is gray
        colors=(None if not series else dict.fromkeys(series_order, theme.NEUTRAL)
                if numeric_color else b.series_colors(series_order)),
        series_shift=note_shift, clip=clip,
    )
    legend = _legend(show_legend, legend_position, numeric_color, series, value_format,
                     marks.legend_offset(legend_position))
    legend_zoom = bool(legend_zoom and series and legend is not None and not numeric_color)
    color = _color(color_scheme, series_order, palette, reverse_palette, color_midpoint,
                   color_title, legend, fixed_domain=legend_zoom)
    # The same color in the other layers, without asking for a legend (alt.Undefined):
    # Vega-Lite merges the legends of all the layers, and a legend=None in any of them would
    # remove the one of the box layer.
    plain = _color(color_scheme, series_order, palette, reverse_palette, color_midpoint,
                   color_title, alt.Undefined if legend is not None else None,
                   fixed_domain=legend_zoom)

    # Selections: hover, click and zoom/pan on the box layer; the legend one, on the first
    # layer with color (the whiskers), which is the one that provides the legend (see
    # core.legend_selection)
    hover = hover_selection(_BOX, nearest=False)
    click = click_selection(selection_name, [x, series] if series else x)
    legend_param = (
        legend_selection(_SERIES, _LEGEND_PARAM)
        if legend_zoom
        or (series and legend_highlight and legend is not None and not numeric_color)
        else None
    )
    # With legend_zoom the legend doesn't dim: it hides (filters the data of each layer)
    dim_legend = None if legend_zoom else legend_param

    def by_legend(chart: alt.Chart) -> alt.Chart:
        """
        With legend_zoom, keeps in the layer only the series chosen in the legend (all of them
        if there is none): Vega-Lite computes the axis domain with what is left.
        """
        return chart.transform_filter(legend_param) if legend_zoom else chart

    def source(data: pd.DataFrame) -> alt.Chart:
        """Layer over `data`, filtered by the legend."""
        return by_legend(alt.Chart(data))
    scales = scale_selection(zoom, pan,
                             encodings=[value_key])

    category = _category(x, order, x_title, orientation, marks.fix_order)
    offset = _offset_channel(orientation)
    box_size = alt.expr(f"{band} * {box_frac:.6f}")
    cap_size = alt.expr(f"{band} * {box_frac * _CAP:.6f}")
    dim = b.bar_opacity(hover, click, dim_legend)

    def place(field: str, field2: str | None = None) -> dict:
        """Position channels of a layer: category, offset and value(s)."""
        return {**_value(field, field2, y_title, axis, orientation, scale),
                _cat_key(orientation): category, _off_key(orientation): offset}

    whiskers = _whisker_frame(stats, x)
    layers = [
        # Below everything: the boxes are translucent and don't hide them
        *marks.bands, *marks.rules,
        # 1. Whiskers: the rule from the box outwards and its cap. The rule is the first layer
        #    with color: it carries the legend selection.
        add_params(
            source(whiskers).mark_rule(strokeWidth=_WHISKER_THICKNESS, clip=clip)
            .encode(color=plain, opacity=dim, **place(_FROM, _TO)),
            legend_param,
        ),
        source(whiskers)
        .mark_tick(size=cap_size, thickness=_WHISKER_THICKNESS, clip=clip)
        .encode(color=plain, opacity=dim, **place(_TO)),
        # 2. Box: from Q1 to Q3. The fill is a translucent rule as thick as the box (with
        #    straight ends); it carries the tooltip and the selections. The opaque border goes
        #    separately: the sides are thin rules and the top / bottom, ticks.
        add_params(
            source(stats)
            .mark_rule(strokeWidth=box_size, strokeOpacity=box_opacity, strokeCap="butt",
                       clip=clip)
            .encode(color=color, opacity=dim,
                    tooltip=_tooltip(x, series, x_title, value_format, show_mean,
                                     tooltip_fields),
                    **place(_Q1, _Q3)),
            hover, click, scales,
        ),
        source(_side_frame(stats, x, box_frac))
        .mark_rule(strokeWidth=_BOX_STROKE, strokeCap="square", clip=clip)
        .encode(color=plain, opacity=dim, **place(_Q1, _Q3)),
        source(_edge_frame(stats, x))
        .mark_tick(size=box_size, thickness=_BOX_STROKE, clip=clip)
        .encode(color=plain, opacity=dim, **place(_VALUE)),
        # 3. Median: the thick line inside the box
        source(stats).mark_tick(size=box_size, thickness=_MEDIAN_THICKNESS, clip=clip)
        .encode(color=plain, opacity=dim, **place(_MEDIAN)),
    ]

    if show_mean:
        layers.append(
            source(stats)
            .mark_point(shape="diamond", filled=True, size=_MEAN_SIZE,
                        stroke=theme.HALO, strokeWidth=1, clip=clip)
            .encode(color=plain, opacity=dim, **place(_MEAN))
        )
    point_tooltip = _point_tooltip(x, y, series, x_title, y_title, value_format)
    # With a continuous scale all the dots of a box would have its same color (that of the
    # median), which can also be almost white: they say nothing and wouldn't be visible, so
    # they are gray. With categorical colors they do tell the series apart.
    point_color = plain if color_scheme == "categorical" else alt.value(theme.NEUTRAL)
    if show_points:
        layers.append(
            source(observations).mark_point(filled=True, size=point_size, clip=clip)
            .encode(color=point_color, tooltip=point_tooltip,
                    opacity=b.bar_opacity(hover, click, dim_legend,
                                          full=point_opacity),
                    **place(y))
        )
    if show_outliers and whisker_range == "tukey":
        layers.append(
            source(outliers).mark_point(filled=True, size=point_size, clip=clip)
            .encode(color=point_color, tooltip=point_tooltip,
                    opacity=b.bar_opacity(hover, click, dim_legend,
                                          full=_OUTLIER_OPACITY),
                    **place(y))
        )
    if show_labels:
        layers.append(
            source(_label_frame(stats, x, value_format))
            .mark_text(fontSize=_LABEL_SIZE, color=theme.NEUTRAL, clip=clip,
                       **_label_place(orientation, band, box_frac))
            .encode(text=f"{_TEXT}:N", opacity=dim, **place(_VALUE))
        )
    layers += marks.texts + marks.notes + [by_legend(note) for note in marks.series_notes]

    return finalize(alt.layer(*layers), width=width, height=height, title=title)


def _validate(
    whisker_range: str,
    points_position: str,
    color_scheme: str,
    iqr_factor: float,
    box_width: float,
    jitter: float,
    box_opacity: float,
    point_opacity: float,
) -> None:
    """Parameter errors with a clear message (before Vega fails)."""
    for name, value, options in (("whisker_range", whisker_range, _WHISKER_RANGES),
                                 ("points_position", points_position, _POINTS_POSITIONS),
                                 ("color_scheme", color_scheme, _COLOR_SCHEMES)):
        if value not in options:
            raise ValueError(f"boxplot_chart: {name} must be one of {list(options)}; "
                             f"got {value!r}.")
    if iqr_factor < 0:
        raise ValueError(f"boxplot_chart: iqr_factor must be >= 0; got {iqr_factor!r}.")
    for name, value in (("box_width", box_width), ("jitter", jitter),
                        ("box_opacity", box_opacity), ("point_opacity", point_opacity)):
        if not 0 <= value <= 1:
            raise ValueError(f"boxplot_chart: {name} must be between 0 and 1; "
                             f"got {value!r}.")


def _prepare(
    df: pd.DataFrame, x: str, y: str, series: str | None, date_format: str,
) -> tuple[pd.DataFrame, list, list]:
    """
    One row per drawable observation (numeric values, no NaN), with its series and the
    identifier of its box, plus the order of the categories and of the series.
    """
    cols = [x, y] + ([series] if series else [])
    data = df[cols].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna(subset=cols)
    data[x] = b.x_labels(data[x], date_format)
    data[_SERIES] = data[series].astype(str) if series else y
    data[_BOX] = data[x].astype(str) + "|" + data[_SERIES].astype(str)

    order = pd.unique(data[x]).tolist()
    series_order = pd.unique(data[_SERIES]).tolist()
    return data.reset_index(drop=True), order, series_order


def _box_stats(
    values: pd.DataFrame,
    x: str,
    y: str,
    series: str | None,
    whisker_range: str,
    iqr_factor: float,
) -> pd.DataFrame:
    """
    One row per box with its statistics: number of observations, minimum, Q1, median, Q3,
    maximum, mean and the ends of the whiskers (_LO, _HI).

    The original `series` column is kept next to _SERIES (its text version) because it is
    the one returned by the click selection event.

    The quartiles are interpolated as in Vega-Lite and numpy ("linear" method). With
    whisker_range="tukey" the whiskers reach the farthest observation within the fences
    Q1 - k x IQR and Q3 + k x IQR; with "min-max", the minimum and the maximum.
    """
    keys = [x] + ([series] if series and series != x else []) + [_SERIES, _BOX]
    grouped = values.groupby(keys, sort=False)[y]
    stats = grouped.agg(**{
        _COUNT: "count", _MIN: "min", _MAX: "max", _MEAN: "mean", _MEDIAN: "median",
        _Q1: lambda s: s.quantile(0.25), _Q3: lambda s: s.quantile(0.75),
    }).reset_index()

    if whisker_range == "min-max" or stats.empty:
        stats[_LO], stats[_HI] = stats[_MIN], stats[_MAX]
        return stats

    iqr = stats[_Q3] - stats[_Q1]
    fences = pd.DataFrame({
        _BOX: stats[_BOX],
        "_gph_low_fence": stats[_Q1] - iqr_factor * iqr,
        "_gph_high_fence": stats[_Q3] + iqr_factor * iqr,
    })
    inside = values[[_BOX, y]].merge(fences, on=_BOX, how="left")
    inside = inside[(inside[y] >= inside["_gph_low_fence"])
                    & (inside[y] <= inside["_gph_high_fence"])]
    ends = inside.groupby(_BOX, sort=False)[y].agg(["min", "max"])
    # Every box has at least one observation within its fences, so `ends` leaves no gaps;
    # the fillna covers the rare case of a NaN fence
    stats[_LO] = stats[_BOX].map(ends["min"]).fillna(stats[_MIN])
    stats[_HI] = stats[_BOX].map(ends["max"]).fillna(stats[_MAX])
    return stats


def _with_tooltip_fields(
    stats: pd.DataFrame,
    df: pd.DataFrame,
    x: str,
    series: str | None,
    tooltip_fields: list[str] | None,
    date_format: str,
) -> pd.DataFrame:
    """Adds to each box the first value of the extra tooltip columns."""
    extra = [f for f in (tooltip_fields or []) if f not in stats.columns]
    if not extra:
        return stats
    keys = [x] + ([series] if series else [])
    source = df[keys + extra].copy()
    source[x] = b.x_labels(source[x], date_format)
    first = source.groupby(keys, sort=False, as_index=False).first()
    if series:
        first[_SERIES] = first[series].astype(str)
        first = first.drop(columns=[series])
    return stats.merge(first, on=[x, _SERIES] if series else [x], how="left")


def _observations(
    values: pd.DataFrame,
    stats: pd.DataFrame,
    y: str,
    show_points: bool,
    show_outliers: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The observations of each dot layer: those of the cloud (without the outliers when
    they have their own layer, so nothing is drawn twice) and the outliers (outside the
    whiskers of their box).
    """
    empty = values.iloc[:0].copy()
    if not (show_points or show_outliers):
        return empty, empty.copy()
    data = values.copy()
    ends = stats.set_index(_BOX)
    data[_LO] = data[_BOX].map(ends[_LO]) if len(stats) else np.nan
    data[_HI] = data[_BOX].map(ends[_HI]) if len(stats) else np.nan
    out = (data[y] < data[_LO]) | (data[y] > data[_HI])
    outliers = data[out].reset_index(drop=True) if show_outliers else empty.copy()
    if not show_points:
        return empty, outliers
    cloud = data[~out] if show_outliers else data
    return cloud.reset_index(drop=True), outliers


def _offsets(series_values: pd.Series, centers: dict, shift: float) -> pd.Series:
    """Position within the band of each row, from its series and the offset."""
    if series_values.empty:
        return pd.Series(dtype="float64", index=series_values.index)
    return series_values.map(centers).astype("float64") + shift


def _whisker_spans(stats: pd.DataFrame, x: str) -> dict:
    """Ends of the whiskers of each category and of each (category, series), for bar_notes."""
    spans = {}
    for category, name, low, high in zip(stats[x], stats[_SERIES], stats[_LO], stats[_HI]):
        spans[category, name] = (low, high)
        first = spans.get(category, (low, high))
        spans[category] = (min(first[0], low), max(first[1], high))
    return spans


def _whisker_frame(stats: pd.DataFrame, x: str) -> pd.DataFrame:
    """Two rows per box (lower and upper whisker): from the box (_FROM) to its end (_TO),
    which is where the cap goes."""
    cols = [x, _SERIES, _BOX, _OFFSET, _MEDIAN]
    low = stats[[*cols, _Q1, _LO]].rename(columns={_Q1: _FROM, _LO: _TO})
    high = stats[[*cols, _Q3, _HI]].rename(columns={_Q3: _FROM, _HI: _TO})
    return pd.concat([low, high], ignore_index=True)


def _side_frame(stats: pd.DataFrame, x: str, box_frac: float) -> pd.DataFrame:
    """
    Two rows per box, one per side, each shifted half a box width from the center. In
    offset units the band measures 2 (from -1 to 1) and the box 2 * box_frac, so half a
    width is box_frac.
    """
    cols = [x, _SERIES, _BOX, _MEDIAN, _Q1, _Q3]
    left, right = stats[[*cols, _OFFSET]].copy(), stats[[*cols, _OFFSET]].copy()
    left[_OFFSET] -= box_frac
    right[_OFFSET] += box_frac
    return pd.concat([left, right], ignore_index=True)


def _edge_frame(stats: pd.DataFrame, x: str) -> pd.DataFrame:
    """Two rows per box: the Q1 edge and the Q3 edge (in _VALUE)."""
    cols = [x, _SERIES, _BOX, _OFFSET, _MEDIAN]
    parts = []
    for stat in (_Q1, _Q3):
        part = stats[cols].copy()
        part[_VALUE] = stats[stat].to_numpy()
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _label_frame(stats: pd.DataFrame, x: str, value_format: str) -> pd.DataFrame:
    """Three rows per box (Q3, median and Q1) with their value and their formatted text."""
    cols = [x, _SERIES, _BOX, _OFFSET, _MEDIAN]
    parts = []
    for stat in (_Q3, _MEDIAN, _Q1):
        part = stats[[*cols, stat]].copy() if stat != _MEDIAN else stats[cols].copy()
        part[_VALUE] = stats[stat].to_numpy()
        part[_TEXT] = [format_value(v, value_format) for v in stats[stat]]
        parts.append(part[[*cols, _VALUE, _TEXT]])
    return pd.concat(parts, ignore_index=True)


def _label_place(orientation: Orientation, band: str, box_frac: float) -> dict:
    """
    Where the labels are written: to the right of the box in vertical charts and above it
    in horizontal ones, always just outside it (the width of the box is a Vega expression,
    so the gap is one too).
    """
    gap = f"{band} * {box_frac / 2:.6f} + {_LABEL_GAP}"
    if orientation == "vertical":
        return {"align": "left", "baseline": "middle", "dx": alt.expr(gap)}
    return {"align": "center", "baseline": "bottom", "dy": alt.expr(f"-({gap})")}


def _cat_key(orientation: Orientation) -> str:
    """Channel of the category axis."""
    return "x" if orientation == "vertical" else "y"


def _off_key(orientation: Orientation) -> str:
    """Channel of the offset within the band."""
    return "xOffset" if orientation == "vertical" else "yOffset"


def _category(
    x: str, order: list, title: str | None, orientation: Orientation, fix_order: bool = False,
) -> alt.X | alt.Y:
    """Category axis in input order, shared by all the layers. fix_order: see category_encoding."""
    domain = {"domain": order} if fix_order else {}
    kwargs = {"field": escape_field(x), "type": "nominal", "sort": order, "title": title,
              "scale": alt.Scale(paddingInner=b.PADDING, **domain)}
    if orientation == "vertical":
        return alt.X(axis=alt.Axis(labelAngle=0, labelLimit=120, labelOverlap=True),
                     **kwargs)
    return alt.Y(axis=alt.Axis(labelLimit=160), **kwargs)


def _offset_channel(orientation: Orientation) -> alt.XOffset | alt.YOffset:
    """
    Offset within the band, with the fixed domain [-1, 1]: -1 is the start of the band, 0
    its center and 1 the end. As it is fixed, the positions computed in pandas always land
    where they should, however many boxes there are.
    """
    channel = alt.XOffset if orientation == "vertical" else alt.YOffset
    return channel(field=_OFFSET, type="quantitative", scale=alt.Scale(domain=[-1, 1]))


def _value(
    field: str,
    field2: str | None,
    title: str | None,
    axis: alt.Axis,
    orientation: Orientation,
    scale: alt.Scale,
) -> dict:
    """
    Channel (or channels) of the value axis. The title is always written, even when it is
    None: each layer draws a different column and, without an explicit title, Vega-Lite
    would join the names of all of them ("q1, q3, median...") when merging the axes.
    """
    key = "y" if orientation == "vertical" else "x"
    channel = alt.Y if orientation == "vertical" else alt.X
    channel2 = alt.Y2 if orientation == "vertical" else alt.X2
    encoding = {key: channel(field=escape_field(field), type="quantitative", title=title,
                             axis=axis, scale=scale)}
    if field2:
        encoding[f"{key}2"] = channel2(field=escape_field(field2))
    return encoding


def _legend(
    show_legend: bool, position: LegendPosition, numeric: bool, series: str | None,
    value_format: str, offset: float | None = None,
) -> alt.Legend | None:
    """
    Legend outside the data area, on the side given by `position` (at the sides, aligned with
    the top edge), so it never covers a box. None = no legend, also when there is
    nothing to show (categorical colors without `series`).

    offset : px from the data area (Annotations.legend_offset). None = Vega's.
    """
    if not show_legend or not (numeric or series):
        return None
    extra = {} if offset is None else {"offset": offset}
    if numeric:
        # It is drawn with symbols and not with a gradient: the legend joins several channels
        # (the stroke of the fill and of the border, the fill of the ticks) and Vega-Lite only
        # draws gradients for single-channel ones
        return alt.Legend(orient=position, format=value_format, **extra)
    return alt.Legend(orient=position, symbolType="circle", **extra)


def _color(
    color_scheme: ColorScheme,
    series_order: list,
    palette: Palette | None,
    reverse: bool,
    midpoint: float,
    color_title: str | None,
    legend: alt.Legend | None | alt.utils.schemapi.UndefinedType,
    fixed_domain: bool = False,
) -> alt.Color:
    """
    Color of each box: one per series (categorical) or by its median (sequential or
    diverging), with the colors of `palette` or the theme's.

    fixed_domain : explicit categorical domain (series_order). With legend_zoom, the
        legend filter would leave only the chosen series in it.
    """
    diverging = color_scheme == "diverging"
    categorical = color_scheme == "categorical"
    scale = palette_scale(palette, diverging=diverging, reverse=reverse,
                          domain=series_order if categorical else None)
    if diverging:
        scale["domainMid"] = midpoint  # the color at the center of the palette
    if fixed_domain and categorical:
        scale["domain"] = series_order
    kwargs = {"scale": alt.Scale(**scale)} if scale else {}
    if color_scheme == "categorical":
        return alt.Color(field=_SERIES, type="nominal", sort=series_order,
                         title=color_title, legend=legend, **kwargs)
    return alt.Color(field=_MEDIAN, type="quantitative",
                     title="Median" if color_title is None else color_title,
                     legend=legend, **kwargs)


def _tooltip(
    x: str,
    series: str | None,
    x_title: str | None,
    value_format: str,
    show_mean: bool,
    tooltip_fields: list[str] | None,
) -> list[alt.Tooltip]:
    """
    Box tooltip: the five-number summary, from highest to lowest as seen in the chart,
    with the number of observations, and the mean if it is drawn.
    """
    entries = [(escape_field(x), "nominal", x_title or x, None)]
    if series:
        entries.append((_SERIES, "nominal", series, None))
    entries += [
        (_COUNT, "quantitative", "Count", ",.0f"),
        (_MAX, "quantitative", "Max", value_format),
        (_Q3, "quantitative", "Q3", value_format),
        (_MEDIAN, "quantitative", "Median", value_format),
        (_Q1, "quantitative", "Q1", value_format),
        (_MIN, "quantitative", "Min", value_format),
    ]
    if show_mean:
        entries.append((_MEAN, "quantitative", "Mean", value_format))
    base = [
        alt.Tooltip(field=field, type=kind, title=str(title),
                    **({"format": fmt} if fmt else {}))
        for field, kind, title, fmt in entries
    ]
    extra = [f for f in (tooltip_fields or []) if f not in (x, series)]
    return build_tooltip(base, extra)


def _point_tooltip(
    x: str,
    y: str,
    series: str | None,
    x_title: str | None,
    y_title: str | None,
    value_format: str,
) -> list[alt.Tooltip]:
    """Tooltip of a single observation: its category, its series and its value."""
    tooltip = [alt.Tooltip(field=escape_field(x), type="nominal",
                           title=str(x_title or x))]
    if series:
        tooltip.append(alt.Tooltip(field=_SERIES, type="nominal", title=str(series)))
    tooltip.append(alt.Tooltip(field=escape_field(y), type="quantitative",
                               title=str(y_title or y), format=value_format))
    return tooltip
