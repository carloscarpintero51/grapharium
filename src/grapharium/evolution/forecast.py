"""
Forecast: the actual series up to today and the forecast ahead, with its confidence intervals
(one or several levels) as bands or as thin lines.

Layers, from bottom to top: reference bands, intervals (bands or lines of their limits), rules of
the reference lines (including the actual/forecast split), cursor rule, lines (actual, forecast
and comparison), points under the cursor, texts of the bands and of the reference lines, notes
and, on top of everything, an invisible layer with one point per x value that receives the hover,
the click and the tooltip (with the value of each line and of each interval).
"""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import altair as alt
import pandas as pd

from grapharium.core import (
    ChartWidth,
    LineDash,
    Note,
    Palette,
    RefBand,
    RefLine,
    ValueFormat,
    add_params,
    band_label_room,
    build_tooltip,
    click_selection,
    finalize,
    format_value,
    hover_selection,
    note_layers,
    ref_band_layers,
    ref_line_layers,
    scale_selection,
    static_domains,
    value_axis,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.core.theme import palette_scale
from grapharium.evolution import _lines as ln
from grapharium.evolution.line import Interpolate

IntervalStyle = Literal["band", "lines"]

_NAME = "forecast_chart"

# Internal columns (prefixed so they don't clash with the user's)
_Y = "_gph_value"  # value of each line in the long data
_LOW = "_gph_low"  # limits of an interval
_HIGH = "_gph_high"

# Default interval (intervals=None): "lower" and "upper" columns, if they exist
_DEFAULT_INTERVAL = ("Interval", ("lower", "upper"))
# Opacity of the limit lines (interval_style="lines"): from the widest interval to the
# narrowest, to tell the levels apart
_LINE_OPACITY = (0.45, 0.85)
_LINE_WIDTH_RATIO = 0.5  # thickness of the limit lines relative to line_width


def forecast_chart(
    df: pd.DataFrame,
    x: str = "date",
    actual: str | None = "actual",
    forecast: str = "forecast",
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
    date_format: str = "%b %d, %Y",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    show_x_grid: bool = False,
    x_axis_format: str | None = None,
    auto_scale_y: bool = False,
    intervals: Mapping[str, tuple[str, str]] | None = None,
    interval_style: IntervalStyle = "band",
    band_opacity: float = 0.2,
    compare: str | None = None,
    actual_label: str = "Actual",
    forecast_label: str = "Forecast",
    compare_label: str = "Last year",
    connect: bool = True,
    forecast_start: Any = "auto",
    split_label: str | None = "Today",
    forecast_dash: LineDash | list[float] | None = None,
    compare_dash: LineDash | list[float] = "dashed",
    interpolate: Interpolate = "linear",
    line_width: float = 2,
    palette: Palette | None = None,
    reverse_palette: bool = False,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
) -> alt.LayerChart:
    """
    Forecast: the actual series, the forecast and its confidence intervals, e.g. the sales of the
    last months and those expected for the next year.

    One line for the actual values, another for the forecast (in the next color of the palette)
    and, below, one band per interval level, in the color of the forecast: with several nested
    levels (80% and 50%) the center is darker. A vertical line marks the split between actual and
    forecast values ("Today"). Optionally, a third, dashed comparison line (the previous year, the
    budget...). On hover a vertical rule appears at the closest x and the tooltip gives the value
    of each line and the limits of each interval.

    Sample data (one row per date; actual and forecast in different columns, each one empty where
    it doesn't apply)::

        | date       | actual | forecast | lower_80 | upper_80 | last_year |
        | 2026-10-19 | 1380   |          |          |          | 1290      |
        | 2026-10-26 | 1450   |          |          |          | 1350      |
        | 2026-11-02 |        | 2150     | 1850     | 2480     | 1980      |

    It is the format returned by forecasting libraries (Prophet: yhat, yhat_lower, yhat_upper;
    statsforecast: AutoETS, AutoETS-lo-80, AutoETS-hi-80...), after joining the actual series to
    it.

    Parameters
    ----------
    df : DataFrame with one row per x value. It is not modified.
    x : column of the horizontal axis. Depending on its type:
        dates (datetime) -> time axis (supports zoom/pan);
        numbers -> numeric axis (supports zoom/pan);
        text -> categories in order of appearance in `df` (no zoom/pan).
        Dates as text are treated as categories: convert them first with pd.to_datetime. Rows with
        an empty `x` are dropped; repeated ones are averaged.
    actual : numeric column with the actual series (empty in the future). None = only the forecast,
        without an actual line or an automatic split.
    forecast : numeric column with the central forecast (the mean or the median; empty in the
        past). If actual and forecast share some x values (a backtest), both lines are drawn.
    width : "container" fits the container; an int sets the width in px.
    height : height in px.
    title : chart title (None = no title).
    x_title : title of the x axis. None = no title. It also titles `x` in the tooltip.
    y_title : title of the y axis. None = no title.
    value_format : d3 format of the values in the tooltip.
    axis_format : d3 format of the y axis tick labels (e.g. "$.2s" -> $1.5k).
        None = Vega's automatic format.
    show_value_axis : shows the tick labels (numbers) of the y axis. False hides them along with
        its title.
    show_grid : shows the y axis grid (horizontal lines).
    date_format : format of the dates in the tooltip and in the text of the vertical lines
        (strftime / d3-time-format directives, e.g. "%b %Y").
    tooltip_fields : extra columns in the tooltip (the first value of each x).
    selection_name : name of the click selection: it picks the closest value of `x` (it leaves the
        rule marked; another click on the same x releases it, shift+click adds several). Use it
        with st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. With dates, the value arrives as ISO text
        ("2026-01-01T00:00:00"). None = no selection.
    zoom : mouse wheel zoom on the x axis (double click resets it). Only with an `x` of dates or
        numbers.
    pan : drag to move along the x axis (double click resets it). Same as zoom.
    show_x_grid : shows the x axis grid (vertical lines).
    x_axis_format : format of the x axis tick labels (d3-time-format with dates, e.g. "%b %y";
        d3-format with numbers). None = automatic (with dates over 2 years or more and no zoom/pan,
        one tick per year).
    auto_scale_y : the y axis fits the range of the data (and of the intervals) instead of starting
        at 0.
    intervals : confidence intervals, as {name: (lower column, upper column)}; e.g.
        {"80%": ("lower_80", "upper_80"), "50%": ("lower_50", "upper_50")}. The name titles the
        interval in the tooltip ("80%: 1,850 – 2,480"). The order doesn't matter: nested levels
        overlap. An x without one of the two limits has no interval. None = the "lower" and "upper"
        columns if they exist (named "Interval"); otherwise, no intervals. {} = no intervals.
    interval_style : how each interval is drawn: "band" (translucent area between the limits) or
        "lines" (one thin line per limit, in the color of the forecast, fainter the wider the
        interval).
    band_opacity : opacity of each band (0 to 1). Nested bands add up: the center is darker.
    compare : numeric column of a context line, dashed (the previous year, the budget...). None =
        without it.
    actual_label / forecast_label / compare_label : names of the lines in the legend and the
        tooltip (they must be different). They are also the keys of `palette` as a dict.
    connect : joins the forecast to the last actual value: if the forecast starts after the last
        actual one, that point is added to it (and the intervals start there, with a width of 0),
        so there is no gap between the two lines. The tooltip still gives the forecast only where
        there is one.
    forecast_start : where the vertical line of the split between actual and forecast goes. "auto"
        = at the last x with an actual value, if there is a forecast after it. A value of the x
        axis (a date such as "2026-11-02" or pd.Timestamp, a number, a category) sets it. None = no
        line.
    split_label : text next to the split line. None = no text.
    forecast_dash : dash of the forecast: "solid", "dashed", "dotted", "dashdot" or a list of px
        [dash, gap, ...]. None = solid.
    compare_dash : dash of the comparison line ("dashed" by default).
    interpolate : shape of the lines and the intervals between points: "linear", "monotone" (smooth
        curve), "step", "step-before" or "step-after".
    line_width : thickness of the lines in px (the limits of interval_style="lines", half of it).
    palette : custom colors instead of the theme's categorical palette, in the order actual,
        forecast, comparison: a Vega scheme by name ("tableau10", "set2"...), a list of CSS colors
        or a dict {line name: color} (e.g. {"Actual": "#333333", "Forecast": "#E4572E"}; the
        missing ones, in gray). The intervals take the color of the forecast. None = the theme's.
    reverse_palette : reverses the order of the colors.
    ref_lines : reference lines (list of core.RefLine or dicts with its fields): horizontal at a
        value of y (a target, a capacity) or a statistic ("mean"... of all the lines or of one with
        `series`, e.g. RefLine("max", series="Actual")), or vertical at a value of x.
    ref_bands : shaded ranges below the data and the intervals (list of core.RefBand or dicts with
        its fields): vertical over a range of x (a campaign, a holiday season) or horizontal over a
        range of y (a target range). Their limits count for the domain of the axis. See
        core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), to explain
        a peak or a turn of the forecast. See core.Note.
    show_legend : shows the legend, with the dash of each line. Only with more than one line.
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right".
    """
    check_legend_position(_NAME, legend_position)
    if interval_style not in ("band", "lines"):
        raise ValueError(f"{_NAME}: interval_style must be 'band' or 'lines'; "
                         f"got {interval_style!r}.")
    if not 0 <= band_opacity <= 1:
        raise ValueError(f"{_NAME}: band_opacity must be between 0 and 1; "
                         f"got {band_opacity!r}.")
    roles = [(actual_label, actual), (forecast_label, forecast), (compare_label, compare)]
    roles = [(str(label), col) for label, col in roles if col is not None]
    labels = [label for label, _ in roles]
    if len(set(labels)) != len(labels) or not all(labels):
        raise ValueError(f"{_NAME}: actual_label, forecast_label and compare_label must "
                         f"be distinct and non-empty; got {labels}.")
    bounds = _intervals(df, intervals)
    missing = [c for c in [x, *(c for _, c in roles), *(c for _, p in bounds for c in p)]
               if c not in df.columns]
    if missing:
        raise ValueError(f"{_NAME}: columns not found in df: {missing}.")
    palette_scale(palette, diverging=False)  # validates the palette before preparing data

    # 1. Long data (one row per line and x) in the order actual, forecast, comparison
    long = pd.concat(
        [pd.DataFrame({x: df[x], _Y: df[col], ln.SERIES: label}) for label, col in roles],
        ignore_index=True,
    )
    data, x_kind, order, series_order = ln.prepare(long, x, _Y, ln.SERIES)
    rank = {v: i for i, v in enumerate(order)}

    # 2. Actual-forecast join: the last actual value as the first point of the forecast
    joint = _joint(data, rank, actual_label, forecast_label) if actual and connect else None
    tooltip_data = data
    if joint is not None:
        joint_x, joint_y = joint
        extra = pd.DataFrame({x: [joint_x], _Y: [joint_y], ln.SERIES: [forecast_label]})
        data, *_ = ln.prepare(pd.concat([long, extra], ignore_index=True), x, _Y,
                              ln.SERIES)

    # 3. Intervals: one DataFrame per level (x, lower, upper), from the widest to the
    #    narrowest
    bands = [(name, _band_frame(df, x, low, high, rank, joint)) for name, (low, high) in bounds]
    bands.sort(key=lambda item: -_mean_width(item[1]))

    # 4. Tooltip: one row per x with the value of each line (without the join point, which
    #    isn't a forecast) and of each interval
    palette_kwargs = palette_scale(palette, diverging=False, reverse=reverse_palette,
                                   domain=series_order)
    columns = ln.columns(tooltip_data, df, x, _Y, order, series_order,
                         [value_format] * len(series_order), tooltip_fields)
    for i, (name, (low, high)) in enumerate(bounds):
        columns[_interval_col(i)] = _interval_text(df, x, low, high, columns[x],
                                                   value_format)
    if x_kind == "T":
        # Only the click reads the original column: dates as ISO text (see line_chart)
        data[x], columns[x] = ln.iso(data[x]), ln.iso(columns[x])

    continuous = x_kind in ("T", "Q")
    clip = continuous and (zoom or pan)
    x_channel = ln.x_encoder(x_kind, order, title=x_title, show_grid=show_x_grid,
                             axis_format=x_axis_format, clip=clip)

    def y_channel(field: str) -> alt.Y:
        axis = value_axis(axis_format, show_value_axis, show_grid)
        scale = alt.Scale(zero=False) if auto_scale_y else alt.Undefined
        return alt.Y(f"{field}:Q", title=y_title, axis=axis, scale=scale, stack=None)

    hover = hover_selection(ln.X)
    click = click_selection(selection_name, x, nearest=True)
    scales = scale_selection(zoom, pan, encodings=["x"]) if continuous else None

    # Scale colors (palette or the theme's); the intervals read the forecast's from it
    # (core.theme.scale_color). Explicit domain, the same in color and strokeDash: otherwise,
    # Vega-Lite doesn't merge their legends
    line_dash = {forecast_label: forecast_dash or "solid"}
    if compare is not None:
        line_dash[compare_label] = compare_dash
    domain = {"domain": series_order} if series_order else {}
    legend = ln.series_legend(show_legend and len(series_order) > 1, line_dash, line_width,
                              legend_position)
    color = alt.Color(f"{ln.SERIES}:N", sort=series_order, title=None, legend=legend,
                      scale=alt.Scale(**{**palette_kwargs, **domain}))
    dash = (
        alt.StrokeDash(f"{ln.SERIES}:N", sort=series_order, title=None, legend=legend,
                       scale=alt.Scale(domain=series_order,
                                       range=ln.dash_range(line_dash, series_order,
                                                           line_width)))
        if series_order else alt.Undefined
    )
    x_enc, y_enc = x_channel(ln.X), y_channel(_Y)
    fill = theme.scale_color(forecast_label)
    series_colors = {s: theme.scale_color(s) for s in series_order}

    # 0. Reference bands: below everything; their texts, at the end
    layers, band_texts = ref_band_layers(ref_bands, x_channel=x_channel, y_channel=y_channel,
                                         x_kind=x_kind, series_colors=series_colors, clip=clip)

    # 1. Intervals, below the lines. Without a color channel: the legend is that of the lines
    for level, (_, frame) in enumerate(bands):
        if frame.empty:
            continue
        base = alt.Chart(frame)
        if interval_style == "band":
            layers.append(base.mark_area(
                fill=fill, fillOpacity=band_opacity, interpolate=interpolate, clip=clip,
            ).encode(x=x_enc, y=y_channel(_LOW), y2=alt.Y2(f"{_HIGH}:Q")))
        else:
            opacity = _level_opacity(level, len(bands))
            for field in (_LOW, _HIGH):
                layers.append(base.mark_line(
                    stroke=fill, strokeWidth=line_width * _LINE_WIDTH_RATIO,
                    strokeOpacity=opacity, interpolate=interpolate, clip=clip,
                ).encode(x=x_enc, y=y_channel(field)))

    # 2. Reference lines (the split one first: its text goes at the very top)
    split = _split_value(forecast_start, data, rank, actual, actual_label, forecast_label)
    splits = [RefLine(split, axis="x", label=split_label, width=1)] if split is not None else []
    ref_rules, ref_texts = ref_line_layers(
        [*splits, *(ref_lines or [])], x_channel=x_channel, y_channel=y_channel,
        x_kind=x_kind, values=data[_Y], groups=data[ln.SERIES],
        series_colors=series_colors,
        value_format=value_format, date_format=date_format, clip=clip,
        text_top=band_label_room(ref_bands),
    )
    layers += ref_rules

    # 3. Vertical rule at the x of the cursor (and at the one selected with a click)
    layers.append(ln.cursor_rule(columns, x_enc, hover, click, clip))

    # 4. Lines: actual, forecast and comparison. They carry the legend and the zoom/pan; a NaN
    #    breaks the line
    lines = alt.Chart(data).mark_line(
        strokeWidth=line_width, interpolate=interpolate, clip=clip,
        invalid="break-paths-show-domains",
    ).encode(x=x_enc, y=y_enc, color=color, strokeDash=dash)
    layers.append(add_params(lines, scales))

    # 5. Points under the cursor (and those isolated between gaps)
    layers += ln.point_layers(
        data.dropna(subset=[_Y]), {"x": x_enc, "y": y_enc, "color": color}, hover, click,
        None, False, 30, {"filled": True, "clip": clip},
    )
    layers += band_texts + ref_texts
    layers += note_layers(notes, x_channel=x_channel, y_channel=y_channel, x_kind=x_kind,
                          series_colors=series_colors, clip=clip)

    # 6. Invisible layer (one point per x, on top of everything): hover, click and tooltip
    selectors = alt.Chart(columns).mark_point(opacity=0, clip=clip).encode(
        x=x_enc, tooltip=_tooltip(x, x_kind, x_title, series_order, forecast_label,
                                  [name for name, _ in bounds], date_format,
                                  tooltip_fields),
    )
    layers.append(add_params(selectors, hover, click))

    # Fixed domains (also with the intervals): the layers filtered by the hover don't force the
    # scales to be recomputed (core.static_domains)
    chart = static_domains(alt.layer(*layers), copy=False)
    return finalize(chart, width=width, height=height, title=title)


def _intervals(
    df: pd.DataFrame, intervals: Mapping[str, tuple[str, str]] | None,
) -> list[tuple[str, tuple[str, str]]]:
    """Intervals as [(name, (lower, upper))], with the default resolved."""
    if intervals is None:
        name, pair = _DEFAULT_INTERVAL
        return [(name, pair)] if all(c in df.columns for c in pair) else []
    if not isinstance(intervals, Mapping):
        raise ValueError(f"{_NAME}: intervals must be a dict {{name: (lower, upper)}}, "
                         f"e.g. {{'80%': ('lower_80', 'upper_80')}}; got {intervals!r}.")
    out = []
    for name, pair in intervals.items():
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or not all(isinstance(c, str) for c in pair)):
            raise ValueError(f"{_NAME}: each interval must be a pair of column names "
                             f"(lower, upper); got {name!r}: {pair!r}.")
        out.append((str(name), (pair[0], pair[1])))
    return out


def _joint(
    data: pd.DataFrame, rank: dict, actual_label: str, forecast_label: str,
) -> tuple[Any, float] | None:
    """
    (x, value) of the last actual one if the forecast starts after it (they must be joined); None
    if there are no actual values, no forecast, or they overlap.
    """
    valid = data.dropna(subset=[_Y])
    real = valid[valid[ln.SERIES] == actual_label]
    pred = valid[valid[ln.SERIES] == forecast_label]
    if real.empty or pred.empty:
        return None
    last = real.loc[real[ln.X].map(rank).idxmax()]
    if pred[ln.X].map(rank).min() <= rank[last[ln.X]]:
        return None
    return last[ln.X], float(last[_Y])


def _band_frame(
    df: pd.DataFrame, x: str, low: str, high: str, rank: dict,
    joint: tuple[Any, float] | None,
) -> pd.DataFrame:
    """
    Limits of an interval per x (repeated ones averaged, without the x that lack one of them), in
    the order of the axis, with the join point (width 0) if there is one.
    """
    frame = pd.DataFrame({
        x: df[x],
        _LOW: pd.to_numeric(df[low], errors="coerce"),
        _HIGH: pd.to_numeric(df[high], errors="coerce"),
    }).dropna()
    frame = frame[frame[x].isin(list(rank))]
    frame = frame.groupby(x, sort=False, as_index=False)[[_LOW, _HIGH]].mean()
    if joint is not None and not frame.empty and joint[0] not in set(frame[x]):
        point = pd.DataFrame({x: [joint[0]], _LOW: [joint[1]], _HIGH: [joint[1]]})
        frame = pd.concat([point, frame], ignore_index=True)
    frame = frame.iloc[frame[x].map(rank).argsort(kind="stable")].reset_index(drop=True)
    frame[ln.X] = frame[x]
    return frame[[ln.X, _LOW, _HIGH]]


def _mean_width(frame: pd.DataFrame) -> float:
    """Average width of an interval (to draw the widest first)."""
    return float((frame[_HIGH] - frame[_LOW]).abs().mean()) if len(frame) else 0.0


def _level_opacity(level: int, count: int) -> float:
    """Opacity of the lines of a level: faint for the widest, opaque for the narrowest."""
    low, high = _LINE_OPACITY
    return high if count < 2 else low + (high - low) * level / (count - 1)


def _interval_col(i: int) -> str:
    """Internal column with interval i as text (tooltip per x value)."""
    return f"_gph_iv{i}"


def _interval_text(
    df: pd.DataFrame, x: str, low: str, high: str, xs: pd.Series, value_format: str,
) -> list[str]:
    """Text of the interval at each x ("1,850 – 2,480"; "-" if it lacks a limit)."""
    frame = pd.DataFrame({
        x: df[x],
        _LOW: pd.to_numeric(df[low], errors="coerce"),
        _HIGH: pd.to_numeric(df[high], errors="coerce"),
    }).dropna()
    by_x = frame.groupby(x, sort=False)[[_LOW, _HIGH]].mean()
    texts = {
        k: f"{format_value(lo, value_format)} – {format_value(hi, value_format)}"
        for k, lo, hi in zip(by_x.index, by_x[_LOW], by_x[_HIGH])
    }
    return [texts.get(v, ln.MISSING) for v in xs]


def _split_value(
    forecast_start: Any, data: pd.DataFrame, rank: dict, actual: str | None,
    actual_label: str, forecast_label: str,
) -> Any:
    """Position of the split line (None = no line). See forecast_start."""
    if forecast_start is None:
        return None
    if not (isinstance(forecast_start, str) and forecast_start == "auto"):
        return forecast_start
    if actual is None:
        return None
    valid = data.dropna(subset=[_Y])
    real = valid.loc[valid[ln.SERIES] == actual_label, ln.X].map(rank)
    pred = valid.loc[valid[ln.SERIES] == forecast_label, ln.X].map(rank)
    if real.empty or pred.empty or pred.max() <= real.max():
        return None
    return valid.loc[real.idxmax(), ln.X]


def _tooltip(
    x: str,
    kind: str,
    x_title: str | None,
    series_order: list,
    forecast_label: str,
    interval_names: list[str],
    date_format: str,
    tooltip_fields: list[str] | None,
) -> list[alt.Tooltip]:
    """Tooltip per x: x, each line and, after the forecast, each interval."""
    x_kwargs = {"format": date_format} if kind == "T" else {}
    tips = [alt.Tooltip(f"{ln.X}:{kind}", title=x_title or x, **x_kwargs)]
    for i, s in enumerate(series_order):
        tips.append(alt.Tooltip(f"{ln.value_col(i)}:N", title=str(s)))
        if s == forecast_label:
            tips += [alt.Tooltip(f"{_interval_col(k)}:N", title=name)
                     for k, name in enumerate(interval_names)]
    return build_tooltip(tips, tooltip_fields)
