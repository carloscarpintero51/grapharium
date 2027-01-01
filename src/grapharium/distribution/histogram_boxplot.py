"""
Histogram with a boxplot: the same numeric variable seen in two ways in a single chart.
At the top, a horizontal box with the five-number summary (where the central 50% is, how
far the whiskers reach, which values stand out); at the bottom, the vertical histogram
with the full shape of the distribution. The two zones share the x axis, so the box sits
right above the bars it summarizes.

It is a basic version that brings together the best of histogram_chart and boxplot_chart,
not all their options: a single series, no density curve and no gradient palettes.

A single layered view, not a vconcat: Streamlit doesn't fit a vconcat to the width of the
container, and with layers there is only one x axis (aligned and with common zoom/pan).
Each zone has its own y scale (independent resolve):
- the histogram's goes from the bottom to `box_height` + a gap (its `range` is
  [height, box_height + gap], a Vega expression, so it follows the real height of the
  data area);
- the box's goes from -1 (bottom) to 1 (top) in the `box_height` px at the top, without
  an axis: the box, the whiskers and the dots are placed in those units.

The bins, counts, labels and reference lines are computed with the same functions as
histogram_chart (the bars come out identical); the quartiles, as in boxplot_chart (linear
interpolation, Tukey whiskers).

Layers, from bottom to top. Histogram: bands, bars (tooltip, hover, click and zoom/pan), labels,
reference lines, the texts of the lines and the bands, and the notes. The vertical lines and bands
cross both zones. Box: whiskers and caps, box (with the summary tooltip), median, mean,
observations, outliers and Q1 / median / Q3 labels.
"""

from collections.abc import Sequence
from typing import Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    ChartWidth,
    Note,
    RefBand,
    RefLine,
    ValueFormat,
    add_params,
    as_list,
    band_label_room,
    build_tooltip,
    click_selection,
    escape_field,
    finalize,
    format_value,
    grid_kwargs,
    hover_selection,
    note_layers,
    ref_band_layers,
    scale_selection,
    value_axis,
)
from grapharium.core import theme
from grapharium.core.bins import bin_format
from grapharium.distribution import _bars as b
from grapharium.distribution import histogram as h

# Height of each bar: number of rows or share of the total
Stat = Literal["count", "percent"]
# How far the whiskers reach
WhiskerRange = Literal["tukey", "min-max"]

_STATS = ("count", "percent")
_WHISKER_RANGES = ("tukey", "min-max")
_VALUE_FORMATS = {"count": ",.0f", "percent": ".1%"}
_AXIS_FORMATS = {"count": None, "percent": ".0%"}

_GAP = 12  # gap between the box zone and the histogram zone (px)
_BOX_HALF = 0.4  # half the height of the box, in units of its zone (which goes from -1 to 1)
_CAP_HALF = 0.2  # half the height of the whisker caps
_BOX_OPACITY = 0.45  # box fill (the border is opaque)
_BOX_STROKE = 1.5
_MEDIAN_WIDTH = 2.5
_WHISKER_WIDTH = 1.5
_MEAN_SIZE = 60  # area of the mean diamond (px²)
_OUTLIER_OPACITY = 0.9
_LABEL_SIZE = 11
_LABEL_GAP = 3  # gap between the box and its labels (px)
_LABEL_SEPARATION = 6  # minimum gap between x axis labels (px)
_JITTER_SEED = 0  # the noise of the observations is always the same

# Columns of the box
_COUNT = "_gph_count"
_MIN, _MAX = "_gph_min", "_gph_max"
_Q1, _MEDIAN, _Q3 = "_gph_q1", "_gph_median", "_gph_q3"
_MEAN, _IQR = "_gph_mean", "_gph_iqr"
_LO, _HI = "_gph_lo", "_gph_hi"  # ends of the whiskers
_FROM, _TO = "_gph_from", "_gph_to"  # stretch of a whisker (from the box outwards)
_BY = "_gph_by"  # vertical position in the box zone (-1 bottom, 1 top)
_BY2 = "_gph_by2"
_CAP0, _CAP1 = "_gph_cap0", "_gph_cap1"  # height of a whisker cap
_VALUE = "_gph_value"
_TEXT = "_gph_text"


def histogram_boxplot_chart(
    df: pd.DataFrame,
    x: str = "value",
    *,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str | None = None,
    x_value_format: ValueFormat | str | None = None,
    axis_format: ValueFormat | str | None = None,
    x_axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = True,
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    bins: int | None = None,
    bin_width: float | None = None,
    bin_spacing: float = 1,
    corner_radius: float = 0,
    stat: Stat = "count",
    show_labels: bool = False,
    max_labels: int | None = None,
    box_height: int = 70,
    whisker_range: WhiskerRange = "tukey",
    iqr_factor: float = 1.5,
    show_outliers: bool = True,
    show_points: bool = False,
    jitter: float = 0.8,
    point_size: int = 18,
    point_opacity: float = 0.45,
    show_mean: bool = False,
    show_box_labels: bool = False,
    color: str | None = None,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Histogram with a boxplot above: the shape of the distribution of a numeric variable
    (the bars) and its summary (the box), aligned on the same x axis. The histogram shows
    where the data is concentrated and whether there are several peaks or a tail; the box
    marks precisely the median, the interquartile range (the central 50%) and which values
    stand out, which get lost in the bars.

    Each row of `df` is an observation, not a summary: the bars count the rows of each bin
    and the box computes the quartiles, all in pandas.

    Sample data (one row per observation)::

        | Name           | Acceleration |
        | chevrolet      | 12.0         |
        | buick skylark  | 11.5         |
        | peugeot 504    | 24.8         |

    Parameters
    ----------
    df : DataFrame with one row per observation. It is not modified.
    x : numeric column with the variable. Rows without a value (NaN, infinite or text that
        is not a number) are dropped.
    width : "container" fits the container; an int sets the width in px.
    height : total height in px, box included (the box takes `box_height` px at the top).
    title : chart title (None = no title).
    x_title : title of the x axis (the variable). None = no title. It also titles the value
        in the tooltips (otherwise, it gets the name of the column).
    y_title : title of the y axis (the height of the bars). None = no title.
    value_format : d3 format of the height of the bars in the tooltip, the labels and the
        horizontal reference lines. None = ",.0f" (count) or ".1%" (percent).
    x_value_format : d3 format of the values of the variable: the bin limits in the bar
        tooltip, the statistics of the box (tooltip and labels), the dots and the vertical
        reference lines. None = the decimals of the width of the bin (one more in the box
        and in the lines, which fall in between).
    axis_format : d3 format of the y axis tick labels. None = Vega's automatic format, or
        ".0%" with stat="percent".
    x_axis_format : d3 format of the x axis tick labels. None = Vega's automatic format.
    show_value_axis : shows the tick labels (numbers) of the y axis. False hides them along
        with its title.
    show_grid : shows the y axis grid (only in the histogram zone).
    tooltip_fields : extra columns in the tooltip of the dots (outliers and, with
        `show_points`, all the observations), e.g. the name of each row to know which one
        the outlier is. The bars and the box summarize many rows and don't have them.
    selection_name : name of the click selection on a bar (the others are dimmed;
        shift+click for several, double click clears). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{"bin_start": 6.0, "bin_end": 7.0}]. Use it to
        filter the rows of the bar: start <= x < end (the last bin includes its end).
        None = no selection.
    zoom : mouse wheel zoom on the x axis, which moves the box and the bars together
        (double click resets it). The y axis doesn't move.
    pan : drag to move along the x axis (double click resets it).
    bins : approximate number of bins (the width is rounded to 1, 2 or 5 times a power of
        10). It can't be combined with `bin_width`. None (and no bin_width) = automatic, as
        in histogram_chart.
    bin_width : exact width of each bin, e.g. 5 for ages in groups of 5. None = automatic
        (see `bins`).
    bin_spacing : gap between neighboring bars, in px. 0 leaves them touching; 1 (default)
        separates them with a thin line.
    corner_radius : radius of the top corners of the bars, in px (Vega caps it at half the
        width or height of the bar). 0 (default) = square corners.
    stat : what the height of each bar measures. "count" (default): number of rows in the
        bin; "percent": share of the total.
    show_labels : writes the height above each bar (with `value_format`). Empty bins get no
        label.
    max_labels : with show_labels, writes only the n tallest bars. None = all of them.
    box_height : height in px of the box zone (at the top). The bars take the rest, with a
        gap of 12 px between the two. The box measures 40% of this zone; with
        `show_box_labels`, don't go below ~60 px so the texts fit.
    whisker_range : how far the whiskers reach.
        "tukey" (default): to the farthest observation within Q1 - `iqr_factor` x IQR and
        Q3 + `iqr_factor` x IQR; anything beyond is an outlier (`show_outliers`).
        "min-max": to the minimum and the maximum, so there are no outliers.
    iqr_factor : how many interquartile ranges (IQR = Q3 - Q1) the whiskers cover with
        whisker_range="tukey". 1.5 is the classic value; 3 leaves out only the extremes.
    show_outliers : draws the observations outside the whiskers as dots. Only with
        whisker_range="tukey".
    show_points : draws all the observations as dots over the box, spread vertically with a
        little noise (jitter) so they don't cover each other. With `show_outliers` the
        outliers are not repeated: they go in their own layer, more opaque.
    jitter : how much the observations spread vertically, from 0 (all on the central line)
        to 1 (the full height of the box). The noise is always the same, so the chart
        doesn't change from one rerun to the next.
    point_size : area of the dots (observations and outliers) in px².
    point_opacity : opacity of the observations of `show_points` (0-1).
    show_mean : marks the mean in the box with a diamond. Next to the median it shows the
        skew: the mean shifts towards the side of the tail.
    show_box_labels : writes the three statistics of the interquartile range next to the
        box: the median above, Q1 below to the left and Q3 below to the right (outwards, so
        they don't overlap even if the box is narrow).
    color : CSS color of the bars and the box. None = the first color of the theme's
        categorical palette (in Streamlit, from config.toml). Texts and reference lines
        without a color of their own are neutral gray.
    ref_lines : reference lines (list of core.RefLine or dicts with its fields). Vertical
        (axis="x"): at a value of the variable (a target, a limit) or at a statistic of the
        data ("mean", "median", "min", "max"); they cross the box and the bars, and their
        text goes at the top of the histogram zone so it doesn't cover the box. Horizontal
        (axis="y"): at a bar height (fixed, or a statistic of the heights), only in the
        histogram zone. See core.RefLine.
    ref_bands : shaded ranges behind the bars and the box (list of core.RefBand or dicts with its
        fields). Vertical (axis="x"): over a range of the variable (a normal range); they cross the
        box and the bars, and their text goes below the box. Horizontal (axis="y", the default):
        over a range of heights, only in the histogram zone. Their limits count for the domain of
        the axis. See core.RefBand.
    notes : short texts anchored to a point of the histogram (list of core.Note or dicts with its
        fields), to explain a peak or a tail: `x` is a value of the variable and `y` a height, in
        the units of `stat` (0.25 with "percent" is 25%). See core.Note.

    No `series` (a single variable), no density curve, no gradient palettes and no
    logarithmic scale: for that, use histogram_chart and boxplot_chart separately. The
    histogram is always vertical and the box horizontal.
    """
    _validate(stat, whisker_range, bins, bin_width, bin_spacing, corner_radius, iqr_factor,
              jitter, point_opacity, box_height, max_labels)
    extra = [f for f in (tooltip_fields or []) if f != x]
    values = _prepare(df, x, extra)
    step, start, count = h._layout(values[x], bins, bin_width)
    x_fmt = x_value_format or bin_format(step)
    stat_fmt = x_value_format or bin_format(step / 10)
    value_format = value_format or _VALUE_FORMATS[stat]
    axis_format = axis_format or _AXIS_FORMATS[stat]

    bars = h._bar_frame(values, x, None, [x], step, start, count, stat, False, x_fmt)
    labels = h._label_frame(bars, False, max_labels, value_format) if show_labels else None
    stats = _box_stats(values[x], whisker_range, iqr_factor)
    tukey = whisker_range == "tukey"
    observations, outliers = _points(values, x, stats, show_points,
                                     show_outliers and tukey, jitter)

    clip = zoom or pan
    x_axis = alt.Axis(**grid_kwargs(False), labelOverlap=True,
                      labelSeparation=_LABEL_SEPARATION,
                      **({"format": x_axis_format} if x_axis_format else {}))
    # Histogram zone: from the bottom to the box (plus the gap), with room for the notes and the
    # labels of the bands
    top = box_height + _GAP
    ref_lines, ref_bands = as_list(ref_lines, RefLine), as_list(ref_bands, RefBand)
    notes = as_list(notes, Note)
    heights = h._heights(ref_lines, ref_bands, notes)
    y_scale = h._y_scale(bars, h._empty_curve(), True, labels is not None, heights)
    room, note_rooms = h._note_room(notes, labels, h._tallest(bars, h._empty_curve(), True, heights),
                                    band_label_room(ref_bands), top)
    y_scale.range = [alt.ExprRef("height"), top if room is None else room.rangeMax]
    y_axis = value_axis(axis_format, show_value_axis, show_grid)
    # Box zone: -1 bottom, 1 top, in the box_height px at the top
    box_scale = alt.Scale(domain=[-1, 1], range=[box_height, 0])

    def x_channel(field: str) -> alt.X:
        return alt.X(field=escape_field(field), type="quantitative", title=x_title,
                     axis=x_axis, scale=alt.Scale(zero=False))

    def y_channel(field: str) -> alt.Y:
        return alt.Y(field=escape_field(field), type="quantitative", title=y_title,
                     axis=y_axis, scale=y_scale)

    def box_y(field: str, field2: str | None = None) -> dict:
        # No axis: the scale belongs only to this zone (independent resolve), it doesn't share an
        # axis with the bars
        enc = {"y": alt.Y(field=escape_field(field), type="quantitative", title=None,
                          axis=None, scale=box_scale)}
        if field2:
            enc["y2"] = alt.Y2(field=escape_field(field2))
        return enc

    fill = (
        alt.value(color) if color
        else alt.Color(field=h._SERIES, type="nominal", legend=None)
    )
    stroke = (
        alt.value(color) if color
        else alt.Stroke(field=h._SERIES, type="nominal", legend=None)
    )

    # Histogram (the same bars as histogram_chart)
    hover = hover_selection(h._BAR, nearest=False)
    click = click_selection(selection_name, [h.START, h.END])
    scales = scale_selection(zoom, pan, encodings=["x"])
    bar_x = alt.X(field=h.START, type="quantitative", bin=alt.Bin(binned=True, step=step),
                  title=x_title, axis=x_axis, scale=alt.Scale(zero=False))
    hist = [add_params(
        alt.Chart(bars).mark_bar(clip=clip, binSpacing=bin_spacing,
                                 **h.top_corners(corner_radius, stacked=False)).encode(
            x=bar_x, x2=alt.X2(field=h.END), y=y_channel(h._Y1), y2=alt.Y2(field=h._Y0),
            color=fill, opacity=b.bar_opacity(hover, click, None),
            tooltip=h._bar_tooltip(x, None, x_title, None, stat, value_format),
        ),
        hover, click, scales,
    )]
    if labels is not None:
        hist.append(
            alt.Chart(labels).transform_filter(alt.datum[h._LABEL_ON])
            .mark_text(baseline="bottom", dy=-3, fontSize=_LABEL_SIZE,
                       color=theme.NEUTRAL, clip=clip)
            .encode(x=x_channel(h._MID), y=y_channel(h._Y1),
                    text=alt.Text(f"{h._TEXT}:N"))
        )
    axes = {"x_channel": x_channel, "y_channel": y_channel, "x_kind": "Q", "clip": clip}
    bands, band_texts = ref_band_layers(ref_bands, **axes, top=top)
    rules, texts = h._ref_layers(ref_lines, values[x], None, bars, axes, value_format, stat_fmt,
                                 top + band_label_room(ref_bands))

    # Box
    whiskers = _whisker_frame(stats)
    box = [
        alt.Chart(whiskers).mark_rule(strokeWidth=_WHISKER_WIDTH, clip=clip)
        .encode(x=x_channel(_FROM), x2=alt.X2(field=_TO), color=fill, **box_y(_BY)),
        alt.Chart(whiskers).mark_rule(strokeWidth=_WHISKER_WIDTH, clip=clip)
        .encode(x=x_channel(_TO), color=fill, **box_y(_CAP0, _CAP1)),
        alt.Chart(stats)
        .mark_rect(fillOpacity=_BOX_OPACITY, strokeWidth=_BOX_STROKE, clip=clip)
        .encode(x=x_channel(_Q1), x2=alt.X2(field=_Q3), color=fill, stroke=stroke,
                tooltip=_box_tooltip(stat_fmt), **box_y(_BY, _BY2)),
        alt.Chart(stats).mark_rule(strokeWidth=_MEDIAN_WIDTH, clip=clip)
        .encode(x=x_channel(_MEDIAN), color=fill, **box_y(_BY, _BY2)),
    ]
    point_tooltip = build_tooltip(
        [alt.Tooltip(field=escape_field(x), type="quantitative", title=str(x_title or x),
                     format=stat_fmt)],
        extra,
    )
    if show_points:
        box.append(
            alt.Chart(observations)
            .mark_point(filled=True, size=point_size, opacity=point_opacity, clip=clip)
            .encode(x=x_channel(x), color=fill, tooltip=point_tooltip, **box_y(_BY))
        )
    if show_outliers and tukey:
        box.append(
            alt.Chart(outliers)
            .mark_point(filled=True, size=point_size, opacity=_OUTLIER_OPACITY, clip=clip)
            .encode(x=x_channel(x), color=fill, tooltip=point_tooltip, **box_y(_BY))
        )
    if show_mean:
        box.append(
            alt.Chart(stats)
            .mark_point(shape="diamond", filled=True, size=_MEAN_SIZE, opacity=1,
                        stroke=theme.HALO, strokeWidth=1, clip=clip)
            .encode(x=x_channel(_MEAN), y=box_y(_VALUE)["y"], color=fill,
                    tooltip=build_tooltip([alt.Tooltip(field=_MEAN, type="quantitative",
                                                       title="Mean", format=stat_fmt)]))
        )
    if show_box_labels:
        box += _box_label_layers(stats, stat_fmt, x_channel, box_y, clip)

    # Each zone with its own y scale; the x axis is common. The reference lines, the bands and the
    # notes go with the histogram (the horizontal ones use its scale) and, as they have no y, the
    # vertical lines and bands cross the full height, box included.
    chart = alt.layer(
        alt.layer(*bands, *hist, *rules, *band_texts, *texts,
                  *note_layers(notes, **axes, rooms=note_rooms)),
        alt.layer(*box),
    ).resolve_scale(y="independent")
    return finalize(chart, width=width, height=height, title=title)


def _validate(
    stat: str,
    whisker_range: str,
    bins: int | None,
    bin_width: float | None,
    bin_spacing: float,
    corner_radius: float,
    iqr_factor: float,
    jitter: float,
    point_opacity: float,
    box_height: int,
    max_labels: int | None,
) -> None:
    """Parameter errors with a clear message (before Vega fails)."""
    name = "histogram_boxplot_chart"
    for param, value, options in (("stat", stat, _STATS),
                                  ("whisker_range", whisker_range, _WHISKER_RANGES)):
        if value not in options:
            raise ValueError(f"{name}: {param} must be one of {list(options)}; "
                             f"got {value!r}.")
    if bins is not None and bin_width is not None:
        raise ValueError(f"{name}: pass bins or bin_width, not both.")
    if bins is not None and (isinstance(bins, bool) or not isinstance(bins, int)
                             or bins < 1):
        raise ValueError(f"{name}: bins must be a positive int; got {bins!r}.")
    if bin_width is not None and not bin_width > 0:
        raise ValueError(f"{name}: bin_width must be > 0; got {bin_width!r}.")
    if isinstance(bin_spacing, bool) or not bin_spacing >= 0:
        raise ValueError(f"{name}: bin_spacing must be >= 0 (px); got {bin_spacing!r}.")
    if isinstance(corner_radius, bool) or not corner_radius >= 0:
        raise ValueError(f"{name}: corner_radius must be >= 0 (px); "
                         f"got {corner_radius!r}.")
    if not iqr_factor >= 0:
        raise ValueError(f"{name}: iqr_factor must be >= 0; got {iqr_factor!r}.")
    for param, value in (("jitter", jitter), ("point_opacity", point_opacity)):
        if not 0 <= value <= 1:
            raise ValueError(f"{name}: {param} must be between 0 and 1; got {value!r}.")
    if isinstance(box_height, bool) or not box_height > 0:
        raise ValueError(f"{name}: box_height must be > 0 (px); got {box_height!r}.")
    if max_labels is not None and max_labels < 0:
        raise ValueError(f"{name}: max_labels must be >= 0; got {max_labels!r}.")


def _prepare(df: pd.DataFrame, x: str, extra: list[str]) -> pd.DataFrame:
    """
    One row per drawable observation: numeric `x`, no NaN or infinites, with the extra
    tooltip columns and the ones the histogram functions expect (the single series and the
    weight of 1).
    """
    data = df[list(dict.fromkeys([x, *extra]))].copy()
    data[x] = pd.to_numeric(data[x], errors="coerce").replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=[x]).reset_index(drop=True)
    data[h._SERIES] = x
    data["_gph_weight"] = 1.0
    return data


def _box_stats(values: pd.Series, whisker_range: str, iqr_factor: float) -> pd.DataFrame:
    """
    One row with the box summary: number of observations, minimum, Q1, median, Q3, maximum,
    mean, IQR, the ends of the whiskers and its vertical position (from -height to +height
    of the box). Without data, an empty table with the same columns.

    The quartiles are interpolated as in boxplot_chart ("linear" method). With "tukey" the
    whiskers reach the farthest observation within the fences.
    """
    columns = [_COUNT, _MIN, _Q1, _MEDIAN, _Q3, _MAX, _MEAN, _IQR, _LO, _HI, _BY, _BY2,
               _VALUE, h._SERIES]
    if values.empty:
        return pd.DataFrame(columns=columns)
    q1, median, q3 = (float(v) for v in values.quantile([0.25, 0.5, 0.75]))
    low, high = float(values.min()), float(values.max())
    if whisker_range == "tukey":
        iqr = q3 - q1
        inside = values[values.between(q1 - iqr_factor * iqr, q3 + iqr_factor * iqr)]
        low, high = float(inside.min()), float(inside.max())
    return pd.DataFrame([{
        _COUNT: len(values), _MIN: float(values.min()), _Q1: q1, _MEDIAN: median,
        _Q3: q3, _MAX: float(values.max()), _MEAN: float(values.mean()), _IQR: q3 - q1,
        _LO: low, _HI: high, _BY: -_BOX_HALF, _BY2: _BOX_HALF, _VALUE: 0.0,
        h._SERIES: values.name,
    }], columns=columns)


def _whisker_frame(stats: pd.DataFrame) -> pd.DataFrame:
    """
    Two rows (left and right whisker): the rule goes from the box (_FROM) to its end (_TO)
    along the central line (_BY = 0) and the cap, vertical at _TO, from _CAP0 to _CAP1.
    """
    if stats.empty:
        return pd.DataFrame(columns=[_FROM, _TO, _BY, _CAP0, _CAP1, h._SERIES])
    row = stats.iloc[0]
    return pd.DataFrame({
        _FROM: [row[_Q1], row[_Q3]], _TO: [row[_LO], row[_HI]], _BY: 0.0,
        _CAP0: -_CAP_HALF, _CAP1: _CAP_HALF, h._SERIES: row[h._SERIES],
    })


def _points(
    values: pd.DataFrame,
    x: str,
    stats: pd.DataFrame,
    show_points: bool,
    show_outliers: bool,
    jitter: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The observations of each dot layer: the cloud (without the outliers when they have
    their own layer, so they aren't drawn twice), with fixed vertical noise within the box,
    and the outliers (outside the whiskers), on the central line.
    """
    empty = values.iloc[:0].assign(**{_BY: pd.Series(dtype=float)})
    if stats.empty or not (show_points or show_outliers):
        return empty, empty.copy()
    low, high = stats[_LO].iloc[0], stats[_HI].iloc[0]
    out = (values[x] < low) | (values[x] > high)
    outliers = values[out].assign(**{_BY: 0.0}) if show_outliers else empty.copy()
    if not show_points:
        return empty, outliers.reset_index(drop=True)
    cloud = values[~out] if show_outliers else values
    rng = np.random.default_rng(_JITTER_SEED)
    spread = jitter * _BOX_HALF
    cloud = cloud.assign(**{_BY: rng.uniform(-spread, spread, len(cloud))})
    return cloud.reset_index(drop=True), outliers.reset_index(drop=True)


def _box_tooltip(fmt: str) -> list[alt.Tooltip]:
    """Box tooltip: the five-number summary (from highest to lowest), IQR and mean."""
    entries = [
        (_COUNT, "Count", ",.0f"), (_MAX, "Max", fmt), (_Q3, "Q3", fmt),
        (_MEDIAN, "Median", fmt), (_Q1, "Q1", fmt), (_MIN, "Min", fmt),
        (_IQR, "IQR", fmt), (_MEAN, "Mean", fmt),
    ]
    tooltip = [alt.Tooltip(field=field, type="quantitative", title=name, format=f)
               for field, name, f in entries]
    return build_tooltip(tooltip)


def _box_label_layers(stats, fmt, x_channel, box_y, clip) -> list[alt.Chart]:
    """
    Labels of the interquartile range: the median centered above the box; Q1 below, ending
    at its edge (align="right") and Q3 below, starting at its own (align="left"). Outwards,
    so they don't overlap even if the box is narrow.
    """
    if stats.empty:
        data = pd.DataFrame(columns=[_VALUE, _TEXT, _BY, "_gph_where"])
    else:
        row = stats.iloc[0]
        data = pd.DataFrame({
            _VALUE: [row[_MEDIAN], row[_Q1], row[_Q3]],
            _TEXT: [format_value(v, fmt) for v in (row[_MEDIAN], row[_Q1], row[_Q3])],
            _BY: [_BOX_HALF, -_BOX_HALF, -_BOX_HALF],
            "_gph_where": ["median", "q1", "q3"],
        })
    places = {
        "median": {"align": "center", "baseline": "bottom", "dy": -_LABEL_GAP},
        "q1": {"align": "right", "baseline": "top", "dy": _LABEL_GAP},
        "q3": {"align": "left", "baseline": "top", "dy": _LABEL_GAP},
    }
    return [
        alt.Chart(data).transform_filter(alt.datum["_gph_where"] == where)
        .mark_text(fontSize=_LABEL_SIZE, color=theme.NEUTRAL, clip=clip, **place)
        .encode(x=x_channel(_VALUE), text=alt.Text(f"{_TEXT}:N"), **box_y(_BY))
        for where, place in places.items()
    ]
