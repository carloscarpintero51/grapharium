"""
Histogram: the frequency of a numeric variable, split into intervals (bins) of equal
width drawn as adjacent bars. It supports several series (stacked or overlaid), a
density curve (KDE or fitted normal) over the bars or instead of them, a gradient
palette by the position of the bin, reference lines, bands and notes.

Everything is computed in pandas/numpy: the bins, the counts, the curve and the
statistics of the lines. Altair receives the finished bars (start, end, height) and the
x axis treats them as already computed bins (bin="binned"), which is what leaves a thin
gap between bars and puts the axis ticks on their limits.

Layers, from bottom to top: bands, bars (they carry the tooltip, the hover, the click, the
legend and the zoom/pan), curves, bar labels, reference lines (on top: a histogram covers
everything below its bars), the texts of the lines and the bands, and the notes. Without bars
(display="curve"), the curve carries the interaction with some invisible points.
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
    note_size,
    ref_band_layers,
    ref_line_layers,
    scale_selection,
    top_n_mask,
    value_axis,
)
from grapharium.core import theme
from grapharium.core.bins import bin_format, bin_index, bin_layout, width_layout
from grapharium.core.formatting import Palette
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.core.theme import palette_scale
from grapharium.distribution import _bars as b

# What is drawn: the bars, the density curve or both
Display = Literal["bars", "curve", "both"]
# Curve: kernel estimate (the real shape) or the normal with the mean and the deviation
Curve = Literal["kde", "normal"]
# Height of each bar: number of rows, share of the total or density (total area = 1)
Stat = Literal["count", "percent", "density"]
# Several series: on top of each other, or overlaid and translucent
SeriesMode = Literal["stacked", "overlay"]
# Color of the bars: one per series, or a gradient by the position of the bin
ColorScheme = Literal["categorical", "sequential", "diverging"]
# What going over the threshold means: good (green) or bad (red); anything below, gray
OverThreshold = Literal["good", "bad"]

_DISPLAYS = ("bars", "curve", "both")
_CURVES = ("kde", "normal")
_STATS = ("count", "percent", "density")
_SERIES_MODES = ("stacked", "overlay")
_COLOR_SCHEMES = ("categorical", "sequential", "diverging")
_OVER_THRESHOLD = ("good", "bad")
_THRESHOLD_LABELS = ("Below threshold", "Above threshold")

# Default formats by `stat` (value and axis tick labels)
_VALUE_FORMATS = {"count": ",.0f", "percent": ".1%", "density": ".3~g"}
_AXIS_FORMATS = {"count": None, "percent": ".0%", "density": None}

_AUTO_MAX_BINS = 50  # cap on the number of bins with automatic bins
_CURVE_POINTS = 200  # points of each curve
_CURVE_WIDTH = 2.5  # thickness of the curve (px)
_CURVE_TAIL = 3  # the KDE extends 3 bandwidths on each side of the data
_NORMAL_TAIL = 3.5  # the normal reaches the mean ± 3.5 deviations
_OVERLAY_OPACITY = 0.5  # default opacity of the overlaid bars
_LABEL_SIZE = 11
_LABEL_ROOM = 1.08  # with labels, the axis goes 8% above the tallest bar
_NOTE_NEAR = 0.03  # a note this close to the top of a bar (share of the axis) is on its label
_FOCUS_SIZE = 60  # point of the curve under the cursor (display="curve")
_LABEL_SEPARATION = 6  # minimum gap between x axis labels (px)

# Columns of the bars. bin_start / bin_end have no prefix: they are the ones returned by
# the click event (the table is ours, it has no user columns).
START, END = "bin_start", "bin_end"
_SERIES = "_gph_series"
_RANGE = "_gph_range"  # the bin written out ("6.0 – 7.0")
_COUNT = "_gph_count"  # rows (or sum of `weight`) in the bin
_SHARE = "_gph_share"  # share of the total of its group
_DENSITY = "_gph_density"
_Y0, _Y1 = "_gph_y0", "_gph_y1"  # base and top of the bar (stacked: its stretch of the stack)
_BAR = "_gph_bar"  # identifier of each bar (bin + series): hover
_TOP = "_gph_top"  # the bar is the top one of its stack (the one with the rounded corners)
_LABEL_ON = "_gph_show_label"
_TEXT = "_gph_text"
_MID = "_gph_mid"  # center of the bin: the color of the gradient
_SIDE = "_gph_side"  # with threshold: the text for below or above the threshold
# Columns of the curves
_X = "_gph_x"
_Y = "_gph_y"
_POINT = "_gph_point"


def histogram_chart(
    df: pd.DataFrame,
    x: str = "value",
    *,
    series: str | None = None,
    weight: str | None = None,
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
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    bins: int | None = None,
    bin_width: float | None = None,
    bin_spacing: float = 1,
    corner_radius: float = 0,
    stat: Stat = "count",
    display: Display = "bars",
    curve: Curve = "kde",
    kde_bandwidth: float | None = None,
    curve_color: str | None = None,
    series_mode: SeriesMode = "stacked",
    opacity: float | None = None,
    color_scheme: ColorScheme = "categorical",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    color_midpoint: float | None = None,
    show_legend: bool = True,
    legend_position: LegendPosition | None = None,
    legend_highlight: bool = True,
    show_labels: bool = False,
    max_labels: int | None = None,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
    threshold: float | None = None,
    over_threshold: OverThreshold = "good",
    threshold_labels: tuple[str, str] | None = None,
    threshold_color: str | None = None,
) -> alt.LayerChart:
    """
    Histogram: how the values of a numeric variable are distributed. The range is split
    into bins of equal width and each bar measures how many rows fall in its own, so you
    can see at a glance where the data is concentrated, whether the distribution is
    symmetric or has a tail, and whether there are several peaks or stray values.

    Each row of `df` is an observation, not a summary: the chart counts the rows of each
    bin in pandas. With data that is already counted (a value and how many times it
    appears), pass that column as `weight`.

    Sample data (one row per observation)::

        | Title          | IMDB Rating | Major Genre |
        | The Godfather  | 9.2         | Drama       |
        | Toy Story      | 8.2         | Comedy      |
        | Battlefield    | 2.4         | Action      |

    Parameters
    ----------
    df : DataFrame with one row per observation. It is not modified.
    x : numeric column with the variable to split into bins. Rows without a value (NaN or
        text that is not a number) are dropped.
    series : column that splits the bars into several series (one color per value), e.g.
        the type of weather or the species. They all share the same bins. The order of the
        stack and of the legend is the order of appearance in `df`; rows without a series
        are dropped. None = a single series.
    weight : numeric column with the weight of each row: each bar adds up the weights
        instead of counting rows (e.g. a table of ages with the population of each one).
        Rows without a weight are dropped. None = each row counts as 1.
    width : "container" fits the container; an int sets the width in px.
    height : height in px.
    title : chart title (None = no title).
    x_title : title of the x axis (the variable). None = no title. It also titles the bin
        in the tooltip (otherwise, it gets the name of the column).
    y_title : title of the y axis (the height of the bars). None = no title.
    value_format : d3 format of the height of the bars in the tooltip, the labels and the
        horizontal reference lines. None = by `stat`: ",.0f" (count), ".1%" (percent),
        ".3~g" (density).
    x_value_format : d3 format of the bin limits in the tooltip ("6.0 – 7.0") and of the
        value of the vertical reference lines. None = the decimals required by the width of
        the bin (and one more in the lines, which fall in between).
    axis_format : d3 format of the y axis tick labels. None = Vega's automatic format, or
        ".0%" with stat="percent".
    x_axis_format : d3 format of the x axis tick labels. None = Vega's automatic format.
    show_value_axis : shows the tick labels (numbers) of the y axis. False hides them along
        with its title.
    show_grid : shows the y axis grid (horizontal lines). The x axis has no grid: the bars
        already mark the bins.
    selection_name : name of the click selection on a bar (the others are dimmed;
        shift+click for several, double click clears). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{"bin_start": 6.0, "bin_end": 7.0}], with the
        series if there is a `series` ([{..., "<series>": "rain"}]). Use it to filter the
        rows of the bar: start <= x < end (the last bin includes its end). Not available
        with display="curve" (there are no bars to choose). None = no selection.
    zoom : mouse wheel zoom on the x axis (double click resets it). The y axis doesn't
        move: the height of the bars is read from 0.
    pan : drag to move along the x axis (double click resets it).
    bins : approximate number of bins. The width is rounded to 1, 2 or 5 times a power of
        10 (0.5, 2, 50...) so the limits are round numbers, so there may be a few less. It
        can't be combined with `bin_width`.
        None (and no bin_width) = automatic: the larger of Sturges' rule and
        Freedman-Diaconis' (what numpy does with bins="auto"), rounded the same way, with a
        width of at least 1 if all the values are integers (e.g. ages, grades).
    bin_width : exact width of each bin, e.g. 5 for ages in groups of 5. The first one
        starts at the multiple of bin_width just below the minimum (0-5, 5-10...).
        None = automatic (see `bins`).
    bin_spacing : gap between neighboring bars, in px. 1 (default) separates them with a
        thin line; 0 leaves them touching, as in the classic statistics histogram; a larger
        value (e.g. 4) gives loose bars. It is a fixed gap in px: it doesn't change with the
        width of the chart or the zoom, so with many narrow bins keep it low (otherwise the
        bars end up as thin lines).
    corner_radius : radius of the top corners of the bars, in px. 0 (default) = square
        corners, as in the classic histogram (with bin_spacing=0, the touching bars form a
        continuous block); e.g. 4 rounds them as in the other bar charts. With stacked
        series only the top bar of each stack is rounded. Vega caps it at half the width
        (or height) of the bar, so in narrow or short bars it is smaller.
    stat : what the height of each bar measures.
        "count" (default): number of rows (or sum of `weight`) in the bin;
        "percent": share of the total; with overlaid series, of the total of each series
        (each one adds up to 100% and they can be compared even if their sizes differ);
        "density": density, share / width of the bin; the area of the bars adds up to 1
        and reads in the same units as a probability density function (PDF).
    display : what is drawn. "bars" (default): the bars. "curve": only the density curve
        (better to compare several overlaid series). "both": the bars with the curve on
        top, to see the smoothed shape or compare it with a theoretical distribution
        (curve="normal").
    curve : how the curve is computed (with display="curve" or "both").
        "kde" (default): Gaussian kernel density estimate, the smoothed shape of the data
        (it can have several peaks or a tail);
        "normal": the normal with the mean and the standard deviation of the data (the
        theoretical PDF), to see whether the data looks like a normal distribution.
        The curve uses the same units as the bars (`stat`): with "count" it is the density
        × number of rows × width of the bin. A series with fewer than two distinct values
        has no curve.
    kde_bandwidth : bandwidth of the KDE, in units of `x`: larger = smoother curve, smaller
        = follows the data more closely. None = Silverman's rule (0.9 × min(standard
        deviation, IQR / 1.34) × n^-1/5), the same one for all the series.
    curve_color : CSS color of the curve when it describes all the data: a single series
        with bars, or the total over stacked bars. None = the theme's neutral gray.
        Without bars or with overlaid series each curve has the color of its series and
        this parameter is not used.
    series_mode : how the bars of several series are combined (only with `series`).
        "stacked" (default): on top of each other; the stack is the histogram of all the
        data and each stretch, the contribution of each series. With display="both" the
        curve is that of the total. "overlay": all of them from 0, translucent, to compare
        the shape of each series; each one has its own curve.
    opacity : opacity of the bars (0-1). None = 1, or 0.5 with overlaid series.
    color_scheme : color of the bars.
        "categorical" (default): one color per series (or a single one without `series`);
        "sequential": gradient from light to dark by the position of the bin on the x axis
        (without `series`);
        "diverging": two colors that move apart from `color_midpoint`, for a variable with
        a meaningful center, e.g. grades above and below a pass mark (without `series`).
        With the gradients there is no legend: the x axis itself says which value each
        color is.
        Without `palette`, the palettes come from the theme (in Streamlit, from
        config.toml).
    palette : custom colors instead of the theme's: the name of a Vega scheme ("tableau10",
        "blues", "viridis", "redblue"...) or a list of CSS colors (with series, one per
        series; with a gradient, from the lowest to the highest value of x). A custom
        palette looks the same in Streamlit's light and dark modes.
        A dict {category: color} sets the color of each category, whatever their order
        (the missing ones, in gray; only with a categorical scale).
    reverse_palette : reverses the order of the palette colors.
    color_midpoint : value of x that gets the central color of the diverging palette.
        None = the center of the range of the bins. Only with color_scheme="diverging".
    show_legend : shows the legend of the series (or of the `threshold`). Without them (or
        with a gradient) there is no legend.
    legend_position : side of the chart for the legend: "top", "bottom", "left" or "right".
        None = on the right with `series`, at the top with `threshold`.
    legend_highlight : clicking the legend highlights that series (bars and curve) and dims
        the others (shift+click for several; double click clears). Only with `series`.
    show_labels : writes the height above each bar (with `value_format`): that of the whole
        stack with stacked series, that of each bar with overlaid series. Empty bins get no
        label.
    max_labels : with show_labels, writes only the n tallest bars, so they don't overlap
        when there are many bins. None = all of them.
    ref_lines : reference lines (list of core.RefLine or dicts with its fields). Vertical
        (axis="x"): at a value of the variable (a target, a limit) or at a statistic of the
        data ("mean", "median", "min", "max"), of all the rows or of one series
        (RefLine.series, which takes its color). Horizontal (axis="y"): at a bar height
        (fixed, or a statistic of the heights). They go on top of the bars so these don't
        cover them. See core.RefLine.
    ref_bands : shaded ranges behind the bars (list of core.RefBand or dicts with its fields):
        vertical over a range of `x` (axis="x": the normal range of the variable) or horizontal
        over a range of heights (axis="y", the default). With RefBand.series, in the color of that
        series. Their limits count for the domain of the axis. See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), to explain
        a peak or a tail: `x` is a value of the variable and `y` a height, in the units of `stat`
        (0.25 with "percent" is 25%). With Note.series, in the color of that series. See core.Note.
    threshold : value of x that splits the bars into two colors, e.g. a sales target over a
        simulation: those that reach the threshold (their bin ends above it) in green or red
        according to `over_threshold`, and the others in gray. The bar that contains the
        threshold counts as above. It has a legend with two entries (with
        `legend_highlight`, clicking one highlights its bars) and the tooltip says which
        side each bar is on. It doesn't draw the threshold line: for that, use a reference
        line in `ref_lines` (RefLine(threshold, axis="x", label="Target")).
        Without `series`, without gradients (color_scheme="categorical") and with bars
        (display="bars" or "both"). None = no threshold.
    over_threshold : what reaching the threshold means: "good" (default) paints it green
        (the theme's POSITIVE) and "bad" red (NEGATIVE), e.g. waiting times above a limit.
        Only with `threshold`.
    threshold_labels : texts of the legend and the tooltip (below, above). None =
        ("Below threshold", "Above threshold"). Only with `threshold`.
    threshold_color : custom CSS color of the bars that reach the threshold (e.g. the
        brand's, "#C2410C"); it takes precedence over the one from `over_threshold`. It
        looks the same in Streamlit's light and dark modes: a mid tone works best. None =
        green or red according to `over_threshold`. Only with `threshold`.

    No `tooltip_fields`: each bar summarizes many rows and there is no single value of
    another column to show. No horizontal version and no logarithmic scale. Out of scope:
    cumulative histogram, bars of several series side by side and bins of variable width.
    """
    if legend_position is not None:
        check_legend_position("histogram_chart", legend_position)
    _validate(display, curve, stat, series_mode, color_scheme, bins, bin_width,
              bin_spacing, corner_radius, opacity, series, selection_name, kde_bandwidth, max_labels,
              threshold, over_threshold, threshold_labels, threshold_color)
    gradient = color_scheme != "categorical"
    palette_scale(palette, diverging=color_scheme == "diverging")  # validates the palette
    stacked = bool(series) and series_mode == "stacked"
    show_bars = display != "curve"
    show_curve = display != "bars"

    values, series_order = _prepare(df, x, series, weight)
    step, start, count = _layout(values[x], bins, bin_width)
    x_fmt = x_value_format or bin_format(step)
    line_fmt = x_value_format or bin_format(step / 10)
    value_format = value_format or _VALUE_FORMATS[stat]
    axis_format = axis_format or _AXIS_FORMATS[stat]

    bars = _bar_frame(values, x, series, series_order, step, start, count, stat, stacked,
                      x_fmt)
    curves = (
        _curve_frame(values, x, series_order, step, stat, curve, kde_bandwidth,
                     total=stacked and show_bars)
        if show_curve else _empty_curve()
    )
    sides = None
    if threshold is not None:
        sides = list(threshold_labels or _THRESHOLD_LABELS)
        bars[_SIDE] = np.where(bars[END] > threshold, sides[1], sides[0])
    labels = _label_frame(bars, stacked, max_labels, value_format) if show_labels else None

    clip = zoom or pan
    domain_mid = start + count * step / 2 if color_midpoint is None else color_midpoint
    # labelSeparation: with many bins, the labels that would end up touching are hidden
    # (labelOverlap only removes the ones that overlap)
    x_axis = alt.Axis(**grid_kwargs(False), labelOverlap=True,
                      labelSeparation=_LABEL_SEPARATION,
                      **({"format": x_axis_format} if x_axis_format else {}))
    y_axis = value_axis(axis_format, show_value_axis, show_grid)
    ref_lines, ref_bands = as_list(ref_lines, RefLine), as_list(ref_bands, RefBand)
    notes = as_list(notes, Note)
    heights = _heights(ref_lines, ref_bands, notes)
    y_scale = _y_scale(bars, curves, show_bars, labels is not None, heights)
    room, note_rooms = _note_room(notes, labels, _tallest(bars, curves, show_bars, heights),
                                  band_label_room(ref_bands))
    if room is not None:
        y_scale.rangeMax = room.rangeMax

    def x_channel(field: str) -> alt.X:
        return alt.X(field=escape_field(field), type="quantitative", title=x_title,
                     axis=x_axis, scale=alt.Scale(zero=False))

    def y_channel(field: str) -> alt.Y:
        return alt.Y(field=escape_field(field), type="quantitative", title=y_title,
                     axis=y_axis, scale=y_scale)

    # Bars as already computed bins: Vega-Lite leaves the gap between bars (binSpacing) and
    # puts the axis ticks on the limits of the bins
    bar_x = alt.X(field=START, type="quantitative", bin=alt.Bin(binned=True, step=step),
                  title=x_title, axis=x_axis, scale=alt.Scale(zero=False))

    series_legend = (
        alt.Legend(orient=legend_position or "right",
                   symbolType="square" if show_bars else "stroke")
        if series and show_legend and not gradient else None
    )
    if sides is None:
        color = _color(color_scheme, series_order, palette, reverse_palette, domain_mid,
                       series_legend)
    else:
        color = _threshold_color(sides, over_threshold, threshold_color, show_legend,
                                 legend_position or "top")
    # The same color in the other layers without asking for a legend (alt.Undefined):
    # Vega-Lite merges the legends of the layers and a legend=None would remove the bars' one
    plain_series = alt.Color(
        field=_SERIES, type="nominal", sort=series_order,
        legend=alt.Undefined if series_legend is not None else None,
        **_series_scale(palette, reverse_palette, series_order),
    )

    # Selections (each one on a single layer)
    if sides is not None:
        legend = (alt.selection_point(fields=[_SIDE], bind="legend")
                  if show_legend and legend_highlight else None)
    else:
        legend = (
            alt.selection_point(fields=[_SERIES], bind="legend")
            if series_legend is not None and legend_highlight else None
        )
    scales = scale_selection(zoom, pan, encodings=["x"])
    layers = []

    if show_bars:
        hover = hover_selection(_BAR, nearest=False)
        click = click_selection(selection_name, [START, END, series] if series
                                else [START, END])
        full = opacity if opacity is not None else (
            _OVERLAY_OPACITY if series and not stacked else 1.0
        )
        layers.append(add_params(
            alt.Chart(bars).mark_bar(clip=clip, binSpacing=bin_spacing,
                                     **top_corners(corner_radius, stacked)).encode(
                x=bar_x, x2=alt.X2(field=END), y=y_channel(_Y1), y2=alt.Y2(field=_Y0),
                color=color, opacity=b.bar_opacity(hover, click, legend, full=full),
                tooltip=_bar_tooltip(x, series, x_title, weight, stat, value_format,
                                     threshold=sides is not None),
            ),
            hover, click, legend, scales,
        ))

    if show_curve and not curves.empty:
        per_series = series is not None and not (stacked and show_bars)
        if per_series:  # each curve with the color of its series (without bars, with a legend)
            curve_enc = plain_series if show_bars else color
        elif curve_color or show_bars:  # describes all the data, over the bars
            curve_enc = alt.value(curve_color or theme.NEUTRAL)
        else:  # a single series without bars: its color, the same its bars would have
            curve_enc = plain_series
        layers += _curve_layers(
            curves, x_channel, y_channel, curve_enc,
            legend if per_series else None, scales,
            interactive=not show_bars, series=series, x_title=x_title or x,
            x_format=line_fmt, stat=stat, value_format=value_format, clip=clip,
        )
    elif not show_bars:  # neither bars nor curve (empty data): one layer for the axes
        layers.append(add_params(
            alt.Chart(_empty_curve()).mark_line().encode(x=x_channel(_X), y=y_channel(_Y)),
            legend, scales,
        ))

    if labels is not None:
        layers.append(
            alt.Chart(labels).transform_filter(alt.datum[_LABEL_ON])
            .mark_text(baseline="bottom", dy=-3, fontSize=_LABEL_SIZE,
                       color=theme.NEUTRAL, clip=clip)
            .encode(x=x_channel(_MID), y=y_channel(_Y1), text=alt.Text(f"{_TEXT}:N"))
        )

    # Vega reads the color of each series from the scale: the theme's (in Streamlit, the one
    # in config.toml), the one in `palette` or that of a Vega scheme
    colors = {s: theme.scale_color(s) for s in series_order} if series else None
    axes = {"x_channel": x_channel, "y_channel": y_channel, "x_kind": "Q",
            "series_colors": colors, "clip": clip}
    bands, band_texts = ref_band_layers(ref_bands, **axes)
    rules, texts = _ref_layers(ref_lines, values[x], values[_SERIES] if series else None, bars,
                               axes, value_format, line_fmt, band_label_room(ref_bands))
    layers = [*bands, *layers, *rules, *band_texts, *texts,
              *note_layers(notes, **axes, rooms=note_rooms)]
    return finalize(alt.layer(*layers), width=width, height=height, title=title)


def _validate(
    display: str,
    curve: str,
    stat: str,
    series_mode: str,
    color_scheme: str,
    bins: int | None,
    bin_width: float | None,
    bin_spacing: float,
    corner_radius: float,
    opacity: float | None,
    series: str | None,
    selection_name: str | None,
    kde_bandwidth: float | None,
    max_labels: int | None,
    threshold: float | None = None,
    over_threshold: str = "good",
    threshold_labels: tuple[str, str] | None = None,
    threshold_color: str | None = None,
) -> None:
    """Parameter errors with a clear message (before Vega fails)."""
    for name, value, options in (("display", display, _DISPLAYS),
                                 ("curve", curve, _CURVES),
                                 ("stat", stat, _STATS),
                                 ("series_mode", series_mode, _SERIES_MODES),
                                 ("color_scheme", color_scheme, _COLOR_SCHEMES),
                                 ("over_threshold", over_threshold, _OVER_THRESHOLD)):
        if value not in options:
            raise ValueError(f"histogram_chart: {name} must be one of {list(options)}; "
                             f"got {value!r}.")
    if bins is not None and bin_width is not None:
        raise ValueError("histogram_chart: pass bins or bin_width, not both.")
    if bins is not None and (isinstance(bins, bool) or not isinstance(bins, int)
                             or bins < 1):
        raise ValueError(f"histogram_chart: bins must be a positive int; got {bins!r}.")
    if bin_width is not None and not bin_width > 0:
        raise ValueError(f"histogram_chart: bin_width must be > 0; got {bin_width!r}.")
    if isinstance(bin_spacing, bool) or not bin_spacing >= 0:
        raise ValueError(f"histogram_chart: bin_spacing must be >= 0 (px); "
                         f"got {bin_spacing!r}.")
    if isinstance(corner_radius, bool) or not corner_radius >= 0:
        raise ValueError(f"histogram_chart: corner_radius must be >= 0 (px); "
                         f"got {corner_radius!r}.")
    if kde_bandwidth is not None and not kde_bandwidth > 0:
        raise ValueError(f"histogram_chart: kde_bandwidth must be > 0; "
                         f"got {kde_bandwidth!r}.")
    if opacity is not None and not 0 <= opacity <= 1:
        raise ValueError(f"histogram_chart: opacity must be between 0 and 1; "
                         f"got {opacity!r}.")
    if max_labels is not None and max_labels < 0:
        raise ValueError(f"histogram_chart: max_labels must be >= 0; got {max_labels!r}.")
    if series and color_scheme != "categorical":
        raise ValueError(f"histogram_chart: color_scheme={color_scheme!r} colors the bars "
                         "by their position on x and can't be combined with `series` "
                         "(each series needs its own color); use 'categorical'.")
    if selection_name and display == "curve":
        raise ValueError("histogram_chart: selection_name needs bars; use display='bars' "
                         "or 'both'.")
    if threshold is not None:
        if isinstance(threshold, bool) or not np.isfinite(threshold):
            raise ValueError(f"histogram_chart: threshold must be a finite number; "
                             f"got {threshold!r}.")
        if series:
            raise ValueError("histogram_chart: threshold colors the bars by their side "
                             "of the threshold and can't be combined with `series`.")
        if color_scheme != "categorical":
            raise ValueError("histogram_chart: threshold can't be combined with "
                             f"color_scheme={color_scheme!r}; use 'categorical'.")
        if display == "curve":
            raise ValueError("histogram_chart: threshold needs bars; use display='bars' "
                             "or 'both'.")
    if threshold_labels is not None and (
        len(threshold_labels) != 2 or len(set(map(str, threshold_labels))) != 2
    ):
        raise ValueError("histogram_chart: threshold_labels must be two different texts "
                         f"(below, above); got {threshold_labels!r}.")
    if threshold_color is not None and (not isinstance(threshold_color, str)
                                        or not threshold_color.strip()):
        raise ValueError("histogram_chart: threshold_color must be a CSS color; "
                         f"got {threshold_color!r}.")
    if series in (START, END):
        raise ValueError(f"histogram_chart: a series column can't be called {series!r} "
                         "(the click event uses that name for the bin limits).")


def _prepare(
    df: pd.DataFrame, x: str, series: str | None, weight: str | None,
) -> tuple[pd.DataFrame, list]:
    """
    One row per drawable observation: numeric `x` (and `weight`), no NaN or infinites,
    with its series as text (_SERIES) and its weight (1 without `weight`). Also returns
    the order of the series (of appearance).
    """
    cols = list(dict.fromkeys(c for c in [x, series, weight] if c is not None))
    data = df[cols].copy()
    data[x] = pd.to_numeric(data[x], errors="coerce")
    data["_gph_weight"] = pd.to_numeric(data[weight], errors="coerce") if weight else 1.0
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=cols + ["_gph_weight"])
    data[_SERIES] = data[series].astype(str) if series else x
    return data.reset_index(drop=True), pd.unique(data[_SERIES]).tolist()


def _layout(
    values: pd.Series, bins: int | None, bin_width: float | None,
) -> tuple[float, float, int]:
    """(width, start, number of bins) from bins / bin_width, or automatic."""
    if values.empty:
        return 1.0, 0.0, 1
    low, high = float(values.min()), float(values.max())
    if bin_width is not None:
        return width_layout(low, high, float(bin_width))
    if bins is None:
        if high == low:
            return bin_layout(low, high, 1)
        auto = len(np.histogram_bin_edges(values.to_numpy(dtype=float), bins="auto")) - 1
        step = _nice_step((high - low) / np.clip(auto, 1, _AUTO_MAX_BINS))
        if step < 1 and np.all(np.mod(values, 1) == 0):
            step = 1.0  # integers: no half bins
        return width_layout(low, high, step)
    return bin_layout(low, high, bins)


def _nice_step(raw: float) -> float:
    """
    The round width (1, 2 or 5 times a power of 10) closest to `raw`, comparing on a log
    scale: 4.9 -> 5, 1.4 -> 1, 1.5 -> 2. Unlike bin_layout (which never goes over a number
    of bins), there may be a few more or less than requested.
    """
    base = 10 ** np.floor(np.log10(raw))
    candidates = np.array([1, 2, 5, 10]) * base
    return float(candidates[np.argmin(np.abs(np.log(candidates / raw)))])


def _bar_frame(
    values: pd.DataFrame,
    x: str,
    series: str | None,
    series_order: list,
    step: float,
    start: float,
    count: int,
    stat: str,
    stacked: bool,
    x_fmt: str,
) -> pd.DataFrame:
    """
    One row per (bin, series), including the empty ones (they count 0): start and end of
    the bin, its text, the count, the share, the density, and the base and top of the bar
    (stacked: its stretch of the stack, in the order of the series).

    The share is over the total of its series with overlaid series, and over the total of
    all the rows otherwise (so the stack of shares adds up to 100%).
    """
    index = bin_index(values[x].to_numpy(dtype=float), start, step, count)
    totals = (
        pd.DataFrame({"bin": index, _SERIES: values[_SERIES],
                      "w": values["_gph_weight"].to_numpy()})
        .groupby(["bin", _SERIES], sort=False)["w"].sum()
    )
    grid = pd.MultiIndex.from_product([range(count), series_order], names=["bin", _SERIES])
    data = totals.reindex(grid, fill_value=0.0).rename(_COUNT).reset_index()

    data[START] = (start + data["bin"] * step).round(10)
    data[END] = (start + (data["bin"] + 1) * step).round(10)
    data[_MID] = (data[START] + data[END]) / 2
    data[_RANGE] = [f"{format_value(a, x_fmt)} – {format_value(z, x_fmt)}"
                    for a, z in zip(data[START], data[END])]
    group_total = (
        data.groupby(_SERIES)[_COUNT].transform("sum") if series and not stacked
        else pd.Series(data[_COUNT].sum(), index=data.index)
    )
    data[_SHARE] = (data[_COUNT] / group_total.replace(0, np.nan)).fillna(0.0)
    data[_DENSITY] = data[_SHARE] / step
    height = data[{"count": _COUNT, "percent": _SHARE, "density": _DENSITY}[stat]]
    if stacked:
        data[_Y1] = height.groupby(data["bin"]).cumsum()
        data[_Y0] = data[_Y1] - height
        # The top one of each stack is the last series with height (empty ones don't count)
        tops = data[height > 0].groupby("bin", sort=False).tail(1).index
        data[_TOP] = data.index.isin(tops)
    else:
        data[_Y0], data[_Y1] = 0.0, height
    if series:
        data[series] = data[_SERIES].map(_original_series(values, series))
    data[_BAR] = data[START].astype(str) + "|" + data[_SERIES].astype(str)
    return data.drop(columns="bin")


def top_corners(radius: float, stacked: bool) -> dict:
    """
    Mark properties that round the top corners of the bars. With stacked series, only
    those of the top bar of each stack (column _TOP): the radius comes from datum, so all
    the bars stay in a single layer (the one with the hover and the click). Without a
    radius, no properties: the spec is the same as that of the square bars.
    """
    if not radius:
        return {}
    value = alt.ExprRef(f"datum.{_TOP} ? {radius} : 0") if stacked else radius
    return {"cornerRadiusTopLeft": value, "cornerRadiusTopRight": value}


def _original_series(values: pd.DataFrame, series: str) -> dict:
    """Original value of the series from its text (the click returns it)."""
    pairs = values[[_SERIES, series]].drop_duplicates(_SERIES)
    return {s: _native(v) for s, v in zip(pairs[_SERIES], pairs[series])}


def _native(value):
    """Numpy scalars to Python types (the spec is written in JSON)."""
    return value.item() if isinstance(value, np.generic) else value


def _kde(values: np.ndarray, weights: np.ndarray, grid: np.ndarray,
         bandwidth: float) -> np.ndarray:
    """Gaussian kernel density (weighted) at each point of `grid`."""
    z = (grid[:, None] - values[None, :]) / bandwidth
    kernel = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return (kernel * weights[None, :]).sum(axis=1) / (weights.sum() * bandwidth)


def _silverman(values: np.ndarray, weights: np.ndarray) -> float:
    """
    Bandwidth by Silverman's rule: 0.9 × min(standard deviation, IQR / 1.34) × n^-1/5
    (weighted). 0 if there is no spread (the KDE can't be drawn).
    """
    n = weights.sum()
    if n <= 1 or len(np.unique(values)) < 2:
        return 0.0
    std = _weighted_std(values, weights)
    q1, q3 = _weighted_quantile(values, weights, [0.25, 0.75])
    spread = min(std, (q3 - q1) / 1.34) if q3 > q1 else std
    return float(0.9 * spread * n ** (-1 / 5))


def _weighted_quantile(
    values: np.ndarray, weights: np.ndarray, q: list[float],
) -> np.ndarray:
    """Weighted quantiles (with weights of 1, the same as numpy's linear interpolation)."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w) - w  # accumulated weight before each value
    total = w.sum() - w[-1]
    return np.interp(np.asarray(q) * total, cum, v) if total > 0 else np.full(len(q), v[0])


def _weighted_std(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted (sample) standard deviation."""
    mean = np.average(values, weights=weights)
    n = weights.sum()
    var = np.average((values - mean) ** 2, weights=weights) * n / max(n - 1, 1)
    return float(np.sqrt(var))


def _curve_frame(
    values: pd.DataFrame,
    x: str,
    series_order: list,
    step: float,
    stat: str,
    curve: str,
    bandwidth: float | None,
    total: bool,
) -> pd.DataFrame:
    """
    Points of the curves: one curve per series, or a single one for all the data with
    `total` (over stacked bars). They use the units of the bars: density × number of rows
    × width of the bin with "count", × width with "percent" and as is with "density". With
    overlaid series each curve is scaled with its series, like its bars.

    The KDE uses the same bandwidth in all the series (that of all the data if none is
    given), so they are compared by the same yardstick.
    """
    all_x = values[x].to_numpy(dtype=float)
    all_w = values["_gph_weight"].to_numpy(dtype=float)
    if bandwidth is None and curve == "kde":
        bandwidth = _silverman(all_x, all_w)
    if total:
        groups = [("Total", all_x, all_w)]
    else:
        masks = [(s, (values[_SERIES] == s).to_numpy()) for s in series_order]
        groups = [(s, all_x[m], all_w[m]) for s, m in masks]

    frames = []
    for name, xs, ws in groups:
        density = _density(xs, ws, curve, bandwidth)
        if density is None:
            continue
        grid, y = density
        scale = {"count": ws.sum() * step, "percent": step, "density": 1.0}[stat]
        frames.append(pd.DataFrame({_X: grid, _Y: y * scale, _SERIES: name}))
    if not frames:
        return _empty_curve()
    data = pd.concat(frames, ignore_index=True)
    data[_POINT] = np.arange(len(data))
    return data


def _density(
    xs: np.ndarray, ws: np.ndarray, curve: str, bandwidth: float | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    (x, density) of a curve: the KDE from 3 bandwidths before the minimum to 3 after the
    maximum, or the fitted normal over the mean ± 3.5 deviations (and at least the whole
    range of the data). None = no curve (fewer than two distinct values).
    """
    if len(np.unique(xs)) < 2 or ws.sum() <= 0:
        return None
    if curve == "kde":
        if not bandwidth:
            return None
        tail = _CURVE_TAIL * bandwidth
        grid = np.linspace(xs.min() - tail, xs.max() + tail, _CURVE_POINTS)
        return grid, _kde(xs, ws, grid, bandwidth)
    mean, std = np.average(xs, weights=ws), _weighted_std(xs, ws)
    if not std > 0:
        return None
    grid = np.linspace(min(xs.min(), mean - _NORMAL_TAIL * std),
                       max(xs.max(), mean + _NORMAL_TAIL * std), _CURVE_POINTS)
    return grid, np.exp(-0.5 * ((grid - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))


def _empty_curve() -> pd.DataFrame:
    """Table of curves without rows (with its columns, so the spec is valid)."""
    return pd.DataFrame({_X: pd.Series(dtype=float), _Y: pd.Series(dtype=float),
                         _SERIES: pd.Series(dtype=str), _POINT: pd.Series(dtype=int)})


def _label_frame(
    bars: pd.DataFrame, stacked: bool, max_labels: int | None, value_format: str,
) -> pd.DataFrame:
    """
    One label per bar (or per stack, with stacked series): its center, its height and the
    formatted text. Those of the empty bins and, with max_labels, those not among the n
    tallest are not written.
    """
    if stacked:
        data = bars.groupby([START, END, _MID], as_index=False)[_Y1].max()
    else:
        data = bars[[START, END, _MID, _Y1]].copy()
    data[_TEXT] = [format_value(v, value_format) for v in data[_Y1]]
    data[_LABEL_ON] = top_n_mask(data[_Y1], max_labels) & (data[_Y1] > 0)
    return data.reset_index(drop=True)


def _heights(ref_lines: list[RefLine], ref_bands: list[RefBand], notes: list[Note]) -> list:
    """Heights written in the annotations (a line can also have the name of a statistic)."""
    return [
        *(line.value for line in ref_lines if line.axis != "x"),
        *(limit for band in ref_bands if band.axis != "x" for limit in (band.start, band.end)),
        *(note.y for note in notes),
    ]


def _tallest(
    bars: pd.DataFrame, curves: pd.DataFrame, show_bars: bool, heights: Sequence = (),
) -> float:
    """Highest point of the chart (0 = nothing): bars, curves and the numbers in `heights`."""
    numbers = pd.to_numeric(pd.Series(heights, dtype=object), errors="coerce").dropna()
    return max(float(bars[_Y1].max()) if show_bars and len(bars) else 0.0,
               float(curves[_Y].max()) if len(curves) else 0.0, *numbers.astype(float))


def _y_scale(
    bars: pd.DataFrame, curves: pd.DataFrame, show_bars: bool, labels: bool,
    heights: Sequence = (),
) -> alt.Scale:
    """
    Scale of the y axis, always from 0. With labels, it goes a little above the tallest bar
    (or curve) so the text isn't cut off; Vega rounds it. `heights`: those of the lines, the
    bands and the notes, which that fixed domain has to include.
    """
    if not labels:
        return alt.Scale(zero=True)
    top = _tallest(bars, curves, show_bars, heights)
    return alt.Scale(domain=[0, top * _LABEL_ROOM], nice=True) if top > 0 else alt.Scale()


def _note_room(
    notes: list[Note], labels: pd.DataFrame | None, tallest: float, band_room: float,
    top: float = 0,
) -> tuple[alt.Scale | None, list[float]]:
    """
    Room for the texts at the top of the chart: the scale that leaves it (its range ends below the
    edge, see b.label_scale; None = not needed) and the px that each note leaves for the label of
    its bar (rooms of note_layers).

    tallest : the highest point of the chart (_tallest). band_room : px of the labels of the bands.
    top : px above the zone of the bars (see b.label_scale).
    """
    shown = labels[labels[_LABEL_ON]] if labels is not None else None
    rooms, needs = [], []
    for note in notes:
        x, y = (pd.to_numeric(v, errors="coerce") for v in (note.x, note.y))
        above = (note.position or "top") == "top"
        on_label = above and shown is not None and (
            shown[START].le(x) & shown[END].ge(x)
            & (shown[_Y1] - y).abs().le(_NOTE_NEAR * tallest)).any()
        rooms.append(b.LABEL_LINE_PX if on_label else 0)
        if above and 0 < y <= tallest:
            share = (tallest - y) / tallest
            needs.append((band_room + rooms[-1] + note_size(note, "y"), share))
    return b.label_scale("vertical", high_px=band_room, top=top,
                         notes=b.BarNotes([], [], needs, [], (0.0, tallest))), rooms


def _series_scale(palette: Palette | None, reverse: bool, series_order: list) -> dict:
    """Scale of the series colors (the categorical palette or the custom one)."""
    scale = palette_scale(palette, diverging=False, reverse=reverse, domain=series_order)
    return {"scale": alt.Scale(**scale)} if scale else {}


def _color(
    color_scheme: ColorScheme,
    series_order: list,
    palette: Palette | None,
    reverse: bool,
    midpoint: float,
    legend: alt.Legend | None,
) -> alt.Color:
    """
    Color of the bars: one per series, or a gradient by the center of the bin (sequential,
    or diverging from `midpoint`). The gradients have no legend.
    """
    if color_scheme == "categorical":
        return alt.Color(field=_SERIES, type="nominal", sort=series_order, title=None,
                         legend=legend, **_series_scale(palette, reverse, series_order))
    diverging = color_scheme == "diverging"
    scale = palette_scale(palette, diverging=diverging, reverse=reverse)
    if diverging:
        scale["domainMid"] = midpoint
    return alt.Color(field=_MID, type="quantitative", legend=None,
                     **({"scale": alt.Scale(**scale)} if scale else {}))


def _threshold_color(
    sides: list[str], over: str, custom: str | None, show_legend: bool,
    legend_position: LegendPosition,
) -> alt.Color:
    """
    Color of the bars with a threshold: gray below and, above, the custom color or the
    semantic one (green if reaching it is good, red if it is bad). None of them belongs to
    the palette: they are written in the scale and don't change with the Streamlit theme.
    """
    over_color = custom or (theme.POSITIVE if over == "good" else theme.NEGATIVE)
    return alt.Color(
        field=_SIDE, type="nominal", title=None,
        scale=alt.Scale(domain=sides, range=[theme.NEUTRAL, over_color]),
        legend=(alt.Legend(orient=legend_position, symbolType="square")
                if show_legend else None),
    )


def _bar_tooltip(
    x: str,
    series: str | None,
    x_title: str | None,
    weight: str | None,
    stat: str,
    value_format: str,
    threshold: bool = False,
) -> list[alt.Tooltip]:
    """Bar tooltip: bin, series (or side of the threshold), count, share and (density)
    density."""
    tooltip = [alt.Tooltip(field=_RANGE, type="nominal", title=str(x_title or x))]
    if threshold:
        tooltip.append(alt.Tooltip(field=_SIDE, type="nominal", title="Status"))
    if series:
        tooltip.append(alt.Tooltip(field=_SERIES, type="nominal", title=str(series)))
    count_title = str(weight) if weight else "Count"
    tooltip += [
        alt.Tooltip(field=_COUNT, type="quantitative", title=count_title,
                    format=value_format if stat == "count" else ",.0f"),
        alt.Tooltip(field=_SHARE, type="quantitative", title="Percent",
                    format=value_format if stat == "percent" else ".1%"),
    ]
    if stat == "density":
        tooltip.append(alt.Tooltip(field=_DENSITY, type="quantitative", title="Density",
                                   format=value_format))
    return build_tooltip(tooltip)


def _curve_layers(
    curves: pd.DataFrame,
    x_channel,
    y_channel,
    color: alt.Color | dict,
    legend: alt.Parameter | None,
    scales: alt.Parameter | None,
    *,
    interactive: bool,
    series: str | None,
    x_title: str,
    x_format: str,
    stat: str,
    value_format: str,
    clip: bool,
) -> list[alt.Chart]:
    """
    The curve (or one per series). With bars it has no interaction: the voronoi of a
    "nearest" hover would cover the bars. Without bars (interactive) it carries the legend
    and the zoom/pan, and the tooltip and the hover go on some invisible points, with a
    visible one at the closest to the cursor.
    """
    opacity = (
        alt.when(legend).then(alt.value(1)).otherwise(alt.value(b.DIM_LEGEND))
        if legend is not None else alt.value(1)
    )
    enc = {"x": x_channel(_X), "y": y_channel(_Y), "color": color}
    line = alt.Chart(curves).mark_line(strokeWidth=_CURVE_WIDTH, clip=clip).encode(
        detail=alt.Detail(field=_SERIES, type="nominal"), opacity=opacity, **enc,
    )
    if not interactive:
        return [line]

    hover = hover_selection(_POINT)  # nearest: the curve point closest to the cursor
    tooltip = []
    if series:
        tooltip.append(alt.Tooltip(field=_SERIES, type="nominal", title=str(series)))
    tooltip += [
        alt.Tooltip(field=_X, type="quantitative", title=x_title, format=x_format),
        alt.Tooltip(field=_Y, type="quantitative", title=stat.capitalize(),
                    format=value_format),
    ]
    points = alt.Chart(curves).mark_point(opacity=0, clip=clip).encode(
        tooltip=build_tooltip(tooltip), **enc,
    )
    focus = (
        alt.Chart(curves).transform_filter({"param": hover.name, "empty": False})
        .mark_point(filled=True, size=_FOCUS_SIZE, opacity=1, clip=clip,
                    stroke=theme.HALO, strokeWidth=1)
        .encode(**enc)
    )
    return [add_params(line, legend, scales), add_params(points, hover), focus]


def _ref_layers(
    ref_lines: list[RefLine],
    values: pd.Series,
    groups: pd.Series | None,
    bars: pd.DataFrame,
    axes: dict,
    value_format: str,
    x_format: str,
    text_top: float,
) -> tuple[list[alt.Chart], list[alt.Chart]]:
    """
    Reference lines: the vertical ones compute their statistics on the values of `x` (of
    all the rows or of one series) and the horizontal ones on the heights of the bars.
    That's why they go in two calls to ref_line_layers, each with its own data.

    groups : series of each value (None = no series). axes : arguments shared with the bands.
    text_top : see ref_line_layers.
    """
    shared = {**axes, "value_format": value_format, "x_format": x_format}
    vertical = ref_line_layers(
        [line for line in ref_lines if line.axis == "x"], values=values, x_values=values,
        groups=groups, text_top=text_top, **shared,
    )
    horizontal = ref_line_layers(
        [line for line in ref_lines if line.axis != "x"], values=bars[_Y1] - bars[_Y0],
        groups=None if groups is None else bars[_SERIES], **shared,
    )
    return vertical[0] + horizontal[0], vertical[1] + horizontal[1]
