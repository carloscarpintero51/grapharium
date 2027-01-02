"""
Bump chart: how the position (the rank) of each series changes over time. One line per
series that goes up or down the ranking in each period; rank 1 at the top.

The ranking is computed in pandas (or comes ready-made in `y`), and so are the curves:
the "bump" shape (an S with flat stretches at each point, the one in the classic
references) doesn't exist in Vega, so each stretch between two periods is filled with
intermediate points of a smooth curve (smoothstep) and Vega joins them with straight
lines.

The x axis is always continuous inside: with dates or numbers, their value; with
categories ("Q1", "2024/25"...), their position (0, 1, 2...), and the label of each one is
written on the axis. This way zoom/pan works with any type of period.

Layers, from bottom to top: bands, reference lines, lines and markers of the gray series
(those not highlighted, with highlight/highlight_top), lines and markers of the highlighted
ones (in color, they carry the legend), icons, labels with the name of each series, texts of
the bands and the reference lines, notes and, on top of everything, an invisible layer with
one point per series and period that receives the hover, the click and the tooltip.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    ChartWidth,
    Note,
    Palette,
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
    legend_selection,
    note_layers,
    on_categories,
    ref_band_layers,
    ref_line_layers,
    ref_line_text,
    scale_selection,
    value_axis,
)
from grapharium.core import theme
from grapharium.core.icons import parse_icons
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.core.reference import REF_STATS
from grapharium.core.theme import palette_scale
from grapharium.evolution import _lines as ln

Interpolate = Literal["bump", "linear", "monotone", "step"]
Ranking = Literal["descending", "ascending"]
EndLabels = Literal["right", "left", "both"]
IconSide = Literal["right", "left", "both", "all"]

# "Bump" curve: points per stretch (both ends included). With 16 the curve looks smooth
# without multiplying the data too much.
_BUMP_SAMPLES = 16
_MAX_TICKS = 30  # up to here, one x axis tick per period (more: Vega picks them)
_MIN_RANK_PX = 16  # minimum height per rank to write all the y axis tick labels

# Opacities: (normal, highlighted, dimmed) of each type of layer
_FOCUS_LINE = (1.0, 1.0, 0.15)
_CONTEXT_LINE = (0.35, 0.9, 0.12)  # gray series
_FOCUS_TEXT = (1.0, 1.0, 0.25)
_CONTEXT_TEXT = (1.0, 1.0, 0.3)
_ICON = (1.0, 1.0, 0.3)

_TOP_LEGEND_MAX = 6  # more series in color: legend on the right
_LEGEND_OFFSET = 18  # minimum px between the data area and the legend (Vega's default)
_LABEL_GAP = 5  # px between the marker (or the icon) and the label
_LABEL_FONT = 12
_CHAR_PX = 7  # average width of a character of the names (to reserve their room)
_HOVER_POINT_MIN = 90  # minimum area (px²) of the point under the cursor
_RING = 7  # diameter (px) of the ring of a note without a marker
_RING_GAP = 2  # px between a marker and its ring

_EPOCH = pd.Timestamp("1970-01-01")

# Internal columns (prefixed so they don't clash with the user's)
_SERIES = "_gph_series"
_X = "_gph_x"  # position on the x axis: the date, the number or the index of the category
_T = "_gph_t"  # index of the period (0, 1, 2...): two consecutive periods differ by 1
_RANK = "_gph_rank"
_KEY = "_gph_key"  # a point (series and period): the hover enlarges it
_PERIOD = "_gph_period"  # the period as text, for the tooltip
_CHANGE = "_gph_change"  # change of rank from the previous period, as text
_VALUE = "_gph_value"  # formatted value (only with `ranking`)
_FOCUS = "_gph_focus"  # series in color (True) or in gray (False)
_MARKER = "_gph_marker"  # the point has a marker (show_points or isolated point)
_HAS_ICON = "_gph_has_icon"
_ICON_KEY = "_gph_icon"  # series whose icon is a path (point shape)
_ICON_URL = "_gph_icon_url"  # url / data URI of an image icon
_LABEL = "_gph_label"

# Fixed names of the selections named in hand-written predicates (Streamlit renames the
# automatic ones "param_<hash>", see core.hover_selection)
_HOVER_SERIES = "gph_bump_hover"
_HOVER_POINT = "gph_bump_point"
_LEGEND_PARAM = "gph_bump_legend"

_SVG_PATH = re.compile(r"^[Mm]\s*[-+.\d]")  # an SVG path ("M440-246 ...")


def bump_chart(
    df: pd.DataFrame,
    x: str = "date",
    y: str = "rank",
    *,
    series: str = "series",
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = True,
    date_format: str | None = None,
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    ranking: Ranking | None = None,
    max_rank: int | None = None,
    x_axis_format: str | None = None,
    show_x_grid: bool = False,
    interpolate: Interpolate = "bump",
    line_width: float = 2.5,
    show_points: bool = True,
    point_size: int = 70,
    highlight: Sequence[str] | None = None,
    highlight_top: int | None = None,
    palette: Palette | None = None,
    reverse_palette: bool = False,
    end_labels: EndLabels | None = "right",
    icons: Mapping[str, str] | None = None,
    icon_side: IconSide = "both",
    icon_size: int = 22,
    show_legend: bool = False,
    legend_position: LegendPosition | None = None,
    legend_highlight: bool = True,
    hover_highlight: bool = True,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Bump chart: how the rank of each series changes over time, e.g. the standings of teams
    by matchday or the best-selling products by year. It shows trends, winners and losers,
    and who overtakes whom.

    One line per series; rank 1 at the top. The ranks can come already computed in `y` or be
    computed here from a value (`ranking`). Hovering near a line highlights its series (the
    others are dimmed) and the tooltip gives its rank, the change from the previous period
    and the value. With highlight / highlight_top only some series are in color and the rest
    in gray, to tell a story.

    Sample data (long format: one row per series and period)::

        | year | team    | rank |        | year | country | life_expect |
        | 2022 | Lions   | 1    |        | 1955 | Spain   | 66.7        |
        | 2022 | Tigers  | 2    |   or   | 1955 | France  | 67.4        |
        | 2023 | Lions   | 2    |        | 1960 | Spain   | 69.1        |
        | 2023 | Tigers  | 1    |        (with ranking="descending")

    Parameters
    ----------
    df : DataFrame in long format (one row per series and period). It is not modified.
    x : column with the periods. Depending on its type:
        dates (datetime) or numbers (e.g. years) -> continuous axis, with one tick per
        period if there are up to 30;
        text -> categories in order of appearance in `df` ("Q1", "Season 2023/24"...).
        Dates as text ("2020-01-31") are treated as categories: convert them first with
        pd.to_datetime. Rows with an empty `x` are dropped.
    y : numeric column: the rank (1 = the first) or, with `ranking`, the value used to sort
        each period. Rows without a value are dropped: the series is not in that period and
        its line breaks (it doesn't join the periods on either side).
    series : column that defines the lines (teams, countries, products...). Required. The
        order of the colors and of the legend is the order of appearance in `df`.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. With many series, make it taller (about 25 px per rank).
    title : chart title (None = no title).
    x_title : title of the x axis. None = no title. It also titles the period in the tooltip
        (None: the name of the column).
    y_title : title of the rank axis. None = no title.
    value_format : d3 format of the value in the tooltip (only with `ranking`).
    axis_format : d3 format of the rank axis tick labels. None = integers ("d").
    show_value_axis : shows the tick labels (rank numbers) of the y axis and its title. It is
        useful to hide them with end_labels="both".
    show_grid : shows the y axis grid (one horizontal line per rank).
    date_format : format of the dates in the tooltip and on the x axis (strftime /
        d3-time-format directives, e.g. "%b %Y" -> "Oct 2026"). None = automatic: "%Y" if all
        the periods are January 1st, "%b %Y" if they are the first of a month and
        "%b %d, %Y" otherwise.
    tooltip_fields : extra columns in the tooltip (the first value of each series and
        period).
    selection_name : name of the click selection: it picks the series of the closest line
        (it stays highlighted and the others dimmed; another click on the same series
        releases it, shift+click adds several). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{series: value}]. None = no selection.
    zoom : mouse wheel zoom on both axes (double click resets it): useful with many series to
        get closer to the top ranks.
    pan : drag to move along the axes (double click resets it).
    ranking : how to compute the ranks from `y` in each period:
        "descending": the highest value is rank 1 (sales, points...);
        "ascending": the lowest is rank 1 (times, prices...);
        None (default): `y` is already the rank.
        Ties are broken by order of appearance in `df` (each series has its own rank, so the
        lines don't overlap). Repeated rows (same series and period) are averaged before
        sorting; with None, the first one is taken.
    max_rank : shows only the ranks up to this one (e.g. 10 for a top 10). A series that
        leaves the top is no longer drawn and its line breaks; if it comes back, the line
        continues from there. None = all of them.
    x_axis_format : format of the x axis tick labels: d3-time-format with dates, d3-format
        with numbers (e.g. "d" for years without a comma). It doesn't apply to categories.
        None = automatic (date_format with dates; "d" with integers).
    show_x_grid : shows the x axis grid (one vertical line per period).
    interpolate : shape of the line between two periods: "bump" (a smooth S with flat
        stretches at each point, the classic one), "linear" (straight lines), "monotone" (a
        curve that goes through the points without overshooting) or "step" (a step halfway).
    line_width : thickness of the lines in px.
    show_points : draws a marker at each point (series and period). Without markers, only the
        point under the cursor is visible (and the isolated ones, of series without
        neighboring periods).
    point_size : area of the markers in px² (70 ≈ 9 px in diameter).
    highlight : series shown in color (the others, in gray), e.g. ["Spain", "Ireland"]. Names
        that are not series are ignored.
    highlight_top : also highlights the N series with the best rank in the last period (e.g.
        3 = the final podium). It adds to `highlight`. Without highlight or highlight_top,
        all the series are in color.
    palette : custom colors for the series instead of the theme's categorical palette: a Vega
        scheme by name ("tableau10", "set2", "dark2"...) or a list of CSS colors, one per
        series in color (cycling if there are more). A custom palette looks the same in
        Streamlit's light and dark modes. None = the theme's (in Streamlit, the one in
        config.toml).
        A dict {series: color} sets the color of each series, whatever their order (the
        missing ones, in gray).
    reverse_palette : reverses the order of the colors (of the custom palette or the
        theme's).
    end_labels : name of each series next to its line: "right" (to the right of the last
        period), "left" (to the left of the first one) or "both". Only the series present in
        that period get a name (those that leave earlier or join later are identified by the
        tooltip). In the color of their line (gray if not highlighted). They replace the
        legend. None = no names. With many series in little height, the names overlap:
        increase `height`.
    icons : one icon per series, as {series: icon}, e.g. flags or crests. Each icon can be:
        an image, drawn with its own colors: a URL ("https://..."), a data URI, the path of a
        .svg/.png/.jpg/.webp file, or the text of an SVG ("<svg ...>");
        a Material Symbols icon by name ("flag", ":material/sports_soccer:", see
        core.icons.ICON_NAMES) or an SVG path ("M..."), drawn as a silhouette in the color of
        its series (gray if not highlighted).
        Images from a URL are downloaded by the browser: without a connection they don't show
        (and when exporting with save_image, vl-convert must be able to download them); a
        file or an SVG is embedded in the spec. Series without an icon keep their marker.
    icon_side : where the icons go: at the first point of each series ("left"), at the last
        one ("right"), at both ("both") or at all of them ("all"). They replace the marker.
    icon_size : side of the icons in px (images keep their aspect ratio).
    show_legend : shows the legend of the series in color. Off by default: the names at the
        end of the lines (end_labels) do that job.
    legend_position : side of the chart for the legend: "top", "bottom", "left" or "right".
        None = at the top if there are up to 6 series in color, on the right if there are more
        (at the top and bottom the legend doesn't wrap).
    legend_highlight : with a legend, clicking a series highlights it and dims the others
        (shift+click for several; a second click or a click on an empty space clears).
    hover_highlight : when the cursor gets close to a line, highlights its series and dims the
        others (as when choosing it in the legend). False = the hover only enlarges the point
        and shows the tooltip.
    ref_lines : reference lines (list of core.RefLine or dicts with its fields): horizontal at
        a rank (RefLine(4.5) separates the top 4 from the rest) or vertical at a period (an
        event). Statistics ("mean", "median", "min", "max") are of the ranks, usually those of
        one series (RefLine("mean", series="Spain"), in its color). See core.RefLine.
    ref_bands : shaded ranges below the lines (list of core.RefBand or dicts with its fields).
        With axis="y" (the default), ranks, both included whole: RefBand(1, 3) = the top 3,
        RefBand(start=18) = from 18 down. With axis="x", periods: with dates or numbers, from
        one to the other; with categories, both included whole. See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with
        the period in `x` and the rank in `y`. At a point with an icon, without the ring. See
        core.Note.

    The lines, bands and notes on a rank that isn't in the chart (see max_rank) aren't drawn.
    Neither are those on a category of `x` that isn't there.
    """
    if legend_position is not None:
        check_legend_position("bump_chart", legend_position)
    _check_choice("ranking", ranking, (None, "descending", "ascending"))
    _check_choice("interpolate", interpolate, ("bump", "linear", "monotone", "step"))
    _check_choice("end_labels", end_labels, (None, "right", "left", "both"))
    _check_choice("icon_side", icon_side, ("right", "left", "both", "all"))
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    icon_specs = _parse_icons(icons)

    data, kind, periods = _prepare(df, x, y, series, ranking, max_rank, tooltip_fields)
    series_order = pd.unique(data[_SERIES]).tolist()
    focus = _focus_series(data, series_order, highlight, highlight_top)
    data[_FOCUS] = data[_SERIES].isin(focus)
    date_fmt = (date_format or _auto_date_format(periods)) if kind == "T" else None
    data[_PERIOD] = _period_text(data, x, kind, date_fmt)
    data[_VALUE] = (
        [format_value(v, value_format) for v in data[y]] if ranking else ""
    )
    _add_icons(data, icon_specs, icon_side)
    data[_MARKER] = (show_points or _isolated(data)) & ~data[_HAS_ICON]
    lines = _line_data(data, series, interpolate)

    n_ranks = int(np.ceil(data[_RANK].max())) if len(data) else 1
    radius = (point_size ** 0.5) / 2 if show_points else line_width
    pad = max(radius, icon_size / 2 if icon_specs else 0) + 4
    clip = zoom or pan  # with zoom/pan the marks leave the data area
    # With zoom/pan Vega-Lite clips all the marks to the data area: the names go inside, in a
    # margin reserved on each side (without zoom they go outside, like the axes)
    names_room = _label_room(series_order, end_labels, radius,
                             icon_size if icon_specs else 0, pad)
    room = names_room if clip else None

    def x_channel(field: str) -> alt.X:
        return _x_channel(field, kind, periods, x_title, show_x_grid, x_axis_format or date_fmt,
                          pad, room)

    def y_channel(field: str) -> alt.Y:
        return _y_channel(field, n_ranks, height, y_title, axis_format, show_value_axis,
                          show_grid)

    x_enc, y_enc = x_channel(_X), y_channel(_RANK)
    bands, rules, texts = _annotations(
        ref_lines, ref_bands, notes, data, kind, periods, n_ranks, x_channel, y_channel,
        colors={s: theme.scale_color(s) if s in focus else theme.NEUTRAL for s in series_order},
        x_format=x_axis_format or date_fmt, clip=clip, margins=room or (pad, pad), pad=pad,
        point_size=point_size if show_points else 0, icon_size=icon_size,
    )

    hover_series = hover_selection(_SERIES, name=_HOVER_SERIES)
    hover_point = hover_selection(_KEY, name=_HOVER_POINT)
    click = click_selection(selection_name, series, nearest=True)
    legend = (
        legend_selection(_SERIES, _LEGEND_PARAM)
        if show_legend and legend_highlight and focus else None
    )
    scales = scale_selection(zoom, pan, encodings=["x", "y"])
    highlighters = [p for p in (hover_series if hover_highlight else None, click, legend)
                    if p is not None]

    def opacity(levels: tuple[float, float, float], points: bool = False):
        return _opacity(levels, highlighters, hover_point if points else None,
                        marker_only=points)

    color = alt.Color(
        f"{_SERIES}:N", sort=focus, title=None,
        legend=_legend(show_legend, legend_position, len(focus),
                       None if clip else names_room),
        scale=alt.Scale(**{**palette_scale(palette, False, reverse_palette, domain=focus),
                           "domain": focus}),
    )
    big = max(point_size * 1.8, _HOVER_POINT_MIN)
    size = alt.when(hover_point).then(alt.value(big)).otherwise(alt.value(point_size))
    line_mark = {"strokeWidth": line_width, "clip": clip,
                 "invalid": "break-paths-show-domains"}
    if interpolate != "bump":
        line_mark["interpolate"] = interpolate

    layers = bands + rules
    context = lines[~lines[_FOCUS]]
    if len(context):  # 1. Gray series (below the ones in color)
        layers.append(
            alt.Chart(context).mark_line(color=theme.NEUTRAL, **line_mark)
            .encode(x=x_enc, y=y_enc, detail=f"{_SERIES}:N",
                    opacity=opacity(_CONTEXT_LINE))
        )
        layers.append(
            alt.Chart(data[~data[_FOCUS]]).mark_point(filled=True, color=theme.NEUTRAL,
                                                      clip=clip)
            .encode(x=x_enc, y=y_enc, size=size, opacity=opacity(_CONTEXT_LINE, True))
        )
    # 2. Series in color. The first layer with color carries the legend and its selection
    #    (Vega-Lite only makes the legend of that layer interactive)
    layers.append(add_params(
        alt.Chart(lines[lines[_FOCUS]]).mark_line(**line_mark)
        .encode(x=x_enc, y=y_enc, color=color, opacity=opacity(_FOCUS_LINE)),
        legend,
    ))
    layers.append(
        alt.Chart(data[data[_FOCUS]]).mark_point(filled=True, clip=clip)
        .encode(x=x_enc, y=y_enc, color=color, size=size,
                opacity=opacity(_FOCUS_LINE, True))
    )
    # 3. Icons: images (with their own colors) and silhouettes (in the color of the series)
    layers += _icon_layers(data, icon_specs, x_enc, y_enc, color, icon_size, clip,
                           opacity(_ICON), opacity(_FOCUS_LINE), opacity(_CONTEXT_LINE))
    # 4. Names of the series at the end (and/or the start) of the lines
    if end_labels:
        layers += _label_layers(data, end_labels, x_enc, y_enc, color, radius, icon_size,
                                clip, opacity(_FOCUS_TEXT), opacity(_CONTEXT_TEXT))
    layers += texts  # 5. Those of the bands and the reference lines, and the notes
    # 6. Invisible layer (one point per series and period, on top of everything): hover,
    #    click, zoom/pan and tooltip
    selectors = alt.Chart(data).mark_point(opacity=0, clip=clip).encode(
        x=x_enc, y=y_enc, tooltip=_tooltip(x, y, series, x_title, ranking, tooltip_fields),
    )
    layers.append(add_params(selectors, hover_series, hover_point, click, scales))

    return finalize(alt.layer(*layers), width=width, height=height, title=title)


def _legend(
    show: bool, position: LegendPosition | None, n_series: int,
    names_room: tuple[float, float] | None,
) -> alt.Legend | None:
    """
    Legend of the series in color, on the side given by `position`. None = at the top if there
    are few; with more than _TOP_LEGEND_MAX, on the right in a column (Vega doesn't split a top
    legend into rows: it would overflow the width). show=False -> None.
    names_room: (left, right) px taken by the names of the series outside the data area.
    """
    if not show:
        return None
    orient = position or ("top" if n_series <= _TOP_LEGEND_MAX else "right")
    # The names outside the data area don't count when Vega places the legend: on their side,
    # the legend goes after them
    offset = {}
    if names_room is not None and orient in ("left", "right"):
        offset["offset"] = max(_LEGEND_OFFSET, names_room[orient == "right"])
    return alt.Legend(orient=orient, symbolType="circle", **offset)


def _check_choice(name: str, value: object, choices: tuple) -> None:
    """Clear error if a parameter with fixed options receives something else."""
    if value not in choices:
        raise ValueError(f"bump_chart: {name} must be one of {list(choices)}; got {value!r}.")


# ---------- Data ----------

def _prepare(
    df: pd.DataFrame,
    x: str,
    y: str,
    series: str,
    ranking: Ranking | None,
    max_rank: int | None,
    tooltip_fields: list[str] | None,
) -> tuple[pd.DataFrame, ln.AxisKind, list]:
    """
    One row per (series, period) with its rank, sorted by series (order of appearance) and
    period. Also returns the type of the x axis ("T", "Q" or "N") and the periods in order
    (from lowest to highest if they are dates or numbers; of appearance if they are
    categories).

    Columns: x, y, series (as text: it is the one the click returns), the extra tooltip ones
    and the internal _SERIES, _X (position on the axis), _T (index of the period), _RANK,
    _KEY and _CHANGE.
    """
    extra = [f for f in (tooltip_fields or []) if f not in (x, y, series)]
    data = df[list(dict.fromkeys([x, y, series, *extra]))].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna(subset=[x, y, series])
    if pd.api.types.is_datetime64_any_dtype(data[x]) and data[x].dt.tz is not None:
        data[x] = data[x].dt.tz_localize(None)  # local time of the date, without a time zone
    data[_SERIES] = data[series].astype(str)
    kind = ln.x_kind(data[x])

    # Repeated rows (same series and period): mean of the value, or first rank
    how = "mean" if ranking else "first"
    data = data.groupby([_SERIES, x], sort=False, as_index=False).agg(
        {y: how, **{f: "first" for f in extra}},
    )
    data[series] = data[_SERIES]
    if kind == "N":
        # Order of appearance in df, also counting the rows without a value (otherwise, a period
        # whose first row is empty would go to the end)
        present = set(data[x])
        periods = [p for p in pd.unique(df[x].dropna()) if p in present]
    else:
        periods = sorted(pd.unique(data[x]).tolist())
    data[_T] = data[x].map({p: i for i, p in enumerate(periods)}).astype(int)
    data[_X] = data[_T] if kind == "N" else data[x]

    if ranking:
        # method="first": ties are broken by order of appearance (no overlaps)
        data[_RANK] = data.groupby(_T)[y].rank(method="first",
                                               ascending=ranking == "ascending")
    else:
        data[_RANK] = data[y].astype(float)
    if max_rank is not None:
        data = data[data[_RANK] <= max_rank]

    order = {s: i for i, s in enumerate(pd.unique(data[_SERIES]))}
    data = (data.assign(_s=data[_SERIES].map(order))
            .sort_values(["_s", _T], kind="stable").drop(columns="_s")
            .reset_index(drop=True))
    data[_KEY] = data[_SERIES] + "|" + data[_T].astype(str)
    data[_CHANGE] = _rank_change(data)
    return data, kind, periods


def _rank_change(data: pd.DataFrame) -> list[str]:
    """
    Change of rank of each row from the previous period, as text: "▲ 2" (it went up two
    places), "▼ 1", "=" or "New" (it wasn't in the previous period). In the very first
    period, "-".
    """
    by_series = data.groupby(_SERIES, sort=False)
    prev_t, prev_rank = by_series[_T].shift(1), by_series[_RANK].shift(1)
    out = []
    for t, rank, pt, pr in zip(data[_T], data[_RANK], prev_t, prev_rank):
        if t == 0:
            out.append(ln.MISSING)
        elif pd.isna(pt) or pt != t - 1:
            out.append("New")
        elif pr == rank:
            out.append("=")
        else:
            out.append(f"{'▲' if rank < pr else '▼'} {abs(pr - rank):g}")
    return out


def _isolated(data: pd.DataFrame) -> pd.Series:
    """True for points without a neighboring period: without a marker they wouldn't show."""
    by_series = data.groupby(_SERIES, sort=False)[_T]
    joined_before = by_series.shift(1) == data[_T] - 1
    joined_after = by_series.shift(-1) == data[_T] + 1
    return ~(joined_before | joined_after)


def _focus_series(
    data: pd.DataFrame,
    series_order: list,
    highlight: Sequence[str] | None,
    top: int | None,
) -> list:
    """
    Series in color, in order of appearance: all of them without highlight or highlight_top;
    otherwise, those in `highlight` plus the `top` with the best rank in the last period.
    """
    if highlight is None and top is None:
        return list(series_order)
    if isinstance(highlight, str):  # a single name instead of a list
        highlight = [highlight]
    chosen = {str(s) for s in (highlight or [])}
    if top and len(data):
        last = data[data[_T] == data[_T].max()].nsmallest(top, _RANK, keep="first")
        chosen |= set(last[_SERIES])
    return [s for s in series_order if s in chosen]


def _auto_date_format(periods: list) -> str:
    """Date format according to the periods: years, months or days."""
    dates = pd.DatetimeIndex(periods)
    # Ignoring the time: dates such as 2009-01-01 08:00 (midnight in another zone) are months
    if len(dates) and (dates.day == 1).all():
        return "%Y" if (dates.month == 1).all() else "%b %Y"
    return "%b %d, %Y"


def _period_text(data: pd.DataFrame, x: str, kind: str, date_format: str | None) -> list:
    """The period of each row as text, for the tooltip."""
    if kind == "T":
        return [d.strftime(date_format) for d in data[x]]
    if kind == "Q":
        return [str(int(v)) if float(v).is_integer() else str(v) for v in data[x]]
    return data[x].astype(str).tolist()


def _line_data(data: pd.DataFrame, series: str, interpolate: Interpolate) -> pd.DataFrame:
    """
    Points of the lines: those of each series and, with "bump", the intermediate ones of each
    stretch between two consecutive periods with a different rank (smoothstep curve: flat at
    the ends). Between two non-consecutive periods (the series is missing in some), a row
    without a rank is inserted to break the line.
    """
    cols = [_SERIES, series, _FOCUS]
    if not len(data):
        return data[[*cols, _X, _RANK]].copy()
    dates = data[_X].dtype.kind == "M"
    # Dates as ms since 1970 to interpolate (and back to dates at the end)
    numeric_x = (data[_X] - _EPOCH) / pd.Timedelta(milliseconds=1) if dates else data[_X]
    rows: list[tuple] = []
    u = np.linspace(0, 1, _BUMP_SAMPLES)[1:-1]
    smooth = 3 * u ** 2 - 2 * u ** 3
    for (s, user_s, focus), g in data.groupby(cols, sort=False):
        xs, ranks, ts = numeric_x[g.index].to_numpy(float), g[_RANK].to_numpy(), g[_T].to_numpy()
        for i in range(len(g)):
            rows.append((s, user_s, focus, xs[i], ranks[i]))
            if i + 1 == len(g):
                break
            if ts[i + 1] != ts[i] + 1:  # gap: breaks the line
                rows.append((s, user_s, focus, (xs[i] + xs[i + 1]) / 2, np.nan))
            elif interpolate == "bump" and ranks[i + 1] != ranks[i]:
                mid_x = xs[i] + (xs[i + 1] - xs[i]) * u
                mid_r = ranks[i] + (ranks[i + 1] - ranks[i]) * smooth
                rows += [(s, user_s, focus, a, b) for a, b in zip(mid_x, mid_r)]
    out = pd.DataFrame(rows, columns=[*cols, _X, _RANK])
    if dates:
        out[_X] = _EPOCH + pd.to_timedelta(out[_X].round(), unit="ms")
    return out


# ---------- Icons ----------

def _parse_icons(icons: Mapping[str, str] | None) -> dict[str, tuple[str, str]]:
    """{series: ("shape", path) or ("image", url)}: see core.icons.parse_icons."""
    return parse_icons(icons, "bump_chart")


def _add_icons(data: pd.DataFrame, icons: dict, side: IconSide) -> None:
    """Icon columns: which points have one and which icon it is (according to icon_side)."""
    by_series = data.groupby(_SERIES, sort=False)[_T]
    first = data[_T] == by_series.transform("min")
    last = data[_T] == by_series.transform("max")
    where = {"left": first, "right": last, "both": first | last,
             "all": pd.Series(True, index=data.index)}[side]
    kind = data[_SERIES].map(lambda s: icons.get(s, (None, None))[0])
    data[_HAS_ICON] = where & kind.notna()
    data[_ICON_KEY] = data[_SERIES].where(data[_HAS_ICON] & (kind == "shape"))
    data[_ICON_URL] = [
        icons[s][1] if has and icons[s][0] == "image" else None
        for s, has in zip(data[_SERIES], data[_HAS_ICON])
    ]


def _icon_layers(
    data: pd.DataFrame,
    icons: dict,
    x_enc: alt.X,
    y_enc: alt.Y,
    color: alt.Color,
    icon_size: int,
    clip: bool,
    image_opacity,
    focus_opacity,
    context_opacity,
) -> list[alt.Chart]:
    """Icon layers: images with their own colors and silhouettes in the color of their series."""
    layers = []
    images = data[data[_ICON_URL].notna()]
    if len(images):
        layers.append(
            alt.Chart(images).mark_image(width=icon_size, height=icon_size, clip=clip)
            .encode(x=x_enc, y=y_enc, url=f"{_ICON_URL}:N", opacity=image_opacity)
        )
    shapes = data[data[_ICON_KEY].notna()]
    if len(shapes):
        keys = pd.unique(shapes[_SERIES]).tolist()
        shape = alt.Shape(f"{_ICON_KEY}:N", legend=None,
                          scale=alt.Scale(domain=keys, range=[icons[k][1] for k in keys]))
        mark = {"filled": True, "size": icon_size ** 2, "clip": clip, "strokeWidth": 0}
        for focus, opacity in ((False, context_opacity), (True, focus_opacity)):
            part = shapes[shapes[_FOCUS] == focus]
            if not len(part):
                continue
            paint = {"color": color} if focus else {}
            extra = {} if focus else {"color": theme.NEUTRAL}
            layers.append(
                alt.Chart(part).mark_point(**mark, **extra)
                .encode(x=x_enc, y=y_enc, shape=shape, opacity=opacity, **paint)
            )
    return layers


# ---------- Labels ----------

def _label_layers(
    data: pd.DataFrame,
    end_labels: EndLabels,
    x_enc: alt.X,
    y_enc: alt.Y,
    color: alt.Color,
    radius: float,
    icon_size: int,
    clip: bool,
    focus_opacity,
    context_opacity,
) -> list[alt.Chart]:
    """
    Name of each series to the right of the last period and/or to the left of the first one,
    separated from the marker (or from the icon, if there is one at that point). Only the
    series present in that period: a name in the middle of the chart would cover lines.
    """
    ends = []
    if end_labels in ("right", "both"):
        ends.append(("right", data[_T] == data[_T].max()))
    if end_labels in ("left", "both"):
        ends.append(("left", data[_T] == data[_T].min()))
    layers = []
    for side, mask in ends:
        rows = data[mask].copy()
        rows[_LABEL] = rows[_SERIES]
        # Gap from the center of the point: that of the icon if it has one, otherwise the marker's
        rows["_gph_dx"] = np.where(rows[_HAS_ICON], icon_size / 2, radius) + _LABEL_GAP
        for focus, opacity in ((False, context_opacity), (True, focus_opacity)):
            part = rows[rows[_FOCUS] == focus]
            if not len(part):
                continue
            for dx, chunk in part.groupby("_gph_dx", sort=False):
                paint = {"color": color} if focus else {}
                extra = {} if focus else {"color": theme.NEUTRAL}
                layers.append(
                    alt.Chart(chunk).mark_text(
                        align="left" if side == "right" else "right",
                        dx=float(dx) if side == "right" else -float(dx),
                        fontSize=_LABEL_FONT, clip=clip, **extra,
                    ).encode(x=x_enc, y=y_enc, text=f"{_LABEL}:N", opacity=opacity,
                             **paint)
                )
    return layers


# ---------- Reference lines, bands and notes ----------

def _annotations(
    ref_lines: Sequence[RefLine | dict] | None,
    ref_bands: Sequence[RefBand | dict] | None,
    notes: Sequence[Note | dict] | None,
    data: pd.DataFrame,
    kind: str,
    periods: list,
    n_ranks: int,
    x_channel,
    y_channel,
    *,
    colors: dict,
    x_format: str | None,
    clip: bool,
    margins: tuple[float, float],
    pad: float,
    point_size: float,
    icon_size: float,
) -> tuple[list[alt.Chart], list[alt.Chart], list[alt.Chart]]:
    """
    Layers of the bands, of the reference lines and of their texts with the notes. They go on the
    axes of the chart: categories by their position and ranks going down, each one with half a
    rank above and below.

    colors : that of each series. margins : px on the left and right of the data area without
        points (`pad`: those taken by half a marker).
    """
    lines, bands = as_list(ref_lines, RefLine), as_list(ref_bands, RefBand)
    notes = as_list(notes, Note)
    if kind == "N":
        lines, bands, notes = (on_categories(items, periods) for items in (lines, bands, notes))
        at = {period: i for i, period in enumerate(periods)}
        lines = [replace(line, value=at[line.value], show_value=False,
                         label=ref_line_text(line, line.value, "N")) if line.axis == "x" else line
                 for line in lines]
        bands = [_whole_periods(band, at) if band.axis == "x" else band for band in bands]
        notes = [replace(note, x=at[note.x]) for note in notes]
    elif kind == "Q" and x_format is None and all(float(p).is_integer() for p in periods):
        x_format = "d"  # years: 1990, not 1,990

    low, high = 0.5, n_ranks + 0.5  # ends of the axis
    # The name of a statistic (not a number) stays
    lines = [line for line in lines if line.axis == "x" or line.value in REF_STATS
             or low <= float(line.value) <= high]
    bands = [band for band in (_whole_ranks(band, low, high) for band in bands) if band]
    ranks = [pd.to_numeric(note.y, errors="coerce") for note in notes]
    notes = [note for note, rank in zip(notes, ranks) if pd.isna(rank) or low <= rank <= high]

    channels = {"x_channel": x_channel, "y_channel": y_channel,
                "x_kind": "Q" if kind == "N" else kind, "series_colors": colors, "clip": clip}
    rects, band_texts = ref_band_layers(bands, y_reversed=True, **channels)
    rules, line_texts = ref_line_layers(
        lines, values=data[_RANK], groups=data[_SERIES], value_format=".2~f",
        date_format=x_format or "", x_format=x_format, text_top=band_label_room(bands), **channels,
    )
    # The texts of the horizontal ones start at the edges, where the points of the first and the
    # last period are: they move past them
    for text in band_texts + line_texts:
        edge = text.mark._kwds.get("x")
        if edge == 0:
            text.mark.dx = margins[0] + pad
        elif edge == "width":
            text.mark.dx = -margins[1] - pad

    # The ring of a note goes around the marker of its point; an icon takes its place
    ring = point_size ** 0.5 + 2 * _RING_GAP if point_size else _RING
    icons, placed, rooms = data[data[_HAS_ICON]], [], []
    for note in notes:
        on_icon = ((icons[_X] == _x_value(note.x, kind)) & (icons[_RANK] == note.y)).any()
        placed.append(replace(note, marker=False) if on_icon else note)
        rooms.append(icon_size / 2 if on_icon else max(0, (ring - _RING) / 2))
    return rects, rules, band_texts + line_texts + note_layers(
        placed, rooms=rooms, marker_size=ring ** 2, **channels)


def _x_value(value: object, kind: str) -> object:
    """A position of the x axis as it is in the data. None = it isn't one."""
    try:
        return pd.Timestamp(value) if kind == "T" else float(value)
    except (TypeError, ValueError):
        return None


def _whole_periods(band: RefBand, at: dict) -> RefBand:
    """Band over categories with the limits at their position (`at`) and half a step further, so
    both are included whole. At the first and last one, up to the edge of the chart."""
    last = len(at) - 1
    start = None if band.start is None or at[band.start] == 0 else at[band.start] - 0.5
    end = None if band.end is None or at[band.end] == last else at[band.end] + 0.5
    if start is None and end is None and not (band.start is None and band.end is None):
        return replace(band, axis="y", start=1, end=np.inf)  # all of them, like all the ranks
    return replace(band, start=start, end=end)


def _whole_ranks(band: RefBand, low: float, high: float) -> RefBand | None:
    """Band over ranks with half a rank more on each side, so both are included whole, cut to the
    ends of the axis. None = outside of it. What isn't a number stays: ref_band_layers explains the
    error."""
    limits = [band.start, band.end]
    numbers = [pd.to_numeric(limit, errors="coerce") for limit in limits]
    if band.axis != "y" or limits == [None, None] or any(
            pd.isna(n) and limit is not None for n, limit in zip(numbers, limits)):
        return band
    start, end = (None if pd.isna(n) else float(n) for n in numbers)
    if start is not None and end is not None:
        start, end = sorted((start, end))
    start = low if start is None else max(low, start - 0.5)
    end = high if end is None else min(high, end + 0.5)
    return replace(band, start=start, end=end) if start < end else None


# ---------- Axes, opacity and tooltip ----------

def _label_room(
    series_order: list,
    end_labels: EndLabels | None,
    radius: float,
    icon_size: float,
    pad: float,
) -> tuple[float, float]:
    """
    Margin (px) on the left and right of the data area for the names of the series when they
    go inside (with zoom/pan): that of the longest name plus the gap from the point, or only
    `pad` on the side without names.
    """
    chars = max((len(s) for s in series_order), default=0)
    text = chars * _CHAR_PX + max(radius, icon_size / 2) + _LABEL_GAP
    left = text if end_labels in ("left", "both") else 0
    right = text if end_labels in ("right", "both") else 0
    return left + pad, right + pad


def _x_channel(
    field: str,
    kind: str,
    periods: list,
    title: str | None,
    show_grid: bool,
    axis_format: str | None,
    pad: float,
    room: tuple[float, float] | None,
) -> alt.X:
    """
    Continuous x axis for `field`: dates, numbers or the index of each category (with its name as
    the label). Up to _MAX_TICKS periods, one tick per period. `pad` (px) leaves room for the
    markers and icons at the ends; `room` = (left, right) in px replaces pad when the names
    of the series go inside the data area.
    """
    axis = {**grid_kwargs(show_grid), "labelOverlap": True, "labelAngle": 0}
    scale = {"nice": False}
    if room:
        scale.update(rangeMin=room[0], rangeMax=alt.expr(f"width - {room[1]:g}"))
    else:
        scale["padding"] = pad
    if kind == "N":
        labels = [str(p) for p in periods]
        axis["values"] = list(range(len(periods)))
        axis["labelExpr"] = f"{_vega_list(labels)}[datum.value] || ''"
        axis["labelFlush"] = False
        axis["tickMinStep"] = 0.5  # see _MIN_STEP_NOTE
        scale["zero"] = False
        if len(periods) == 1:  # domain of a single value: centered
            scale["domain"] = [-1, 1]
        return alt.X(f"{field}:Q", title=title, axis=alt.Axis(**axis), scale=alt.Scale(**scale))
    if kind == "Q":
        scale["zero"] = False
        if axis_format is None and all(float(p).is_integer() for p in periods):
            axis_format = "d"  # years: 2024, not 2,024
        if len(periods) <= _MAX_TICKS:
            axis["values"] = [float(p) for p in periods]
            if len(periods) > 1:  # see _MIN_STEP_NOTE
                axis["tickMinStep"] = float(np.diff(np.asarray(periods, float)).min()) / 2
        if len(periods) == 1:
            scale["domain"] = [float(periods[0]) - 1, float(periods[0]) + 1]
    elif len(periods) <= _MAX_TICKS:
        axis["values"] = [_datetime(p) for p in periods]
    if axis_format:
        axis["format"] = axis_format
    return alt.X(f"{field}:{kind}", title=title, axis=alt.Axis(**axis), scale=alt.Scale(**scale))


# _MIN_STEP_NOTE: with format "d" Vega-Lite adds tickMinStep=1 to the axis and Vega 6 then
# limits the ticks to span/minStep: with the years 2020, 2021 and 2022 only 2 remain and the
# middle one is dropped (vl-convert, with its older Vega, does draw them). A tickMinStep of
# half the gap between periods keeps all the ticks in `values`.


def _datetime(value: pd.Timestamp) -> alt.DateTime:
    """Date as a Vega-Lite DateTime (local time, like the dates in the data)."""
    ts = pd.Timestamp(value)
    return alt.DateTime(year=ts.year, month=ts.month, date=ts.day, hours=ts.hour,
                        minutes=ts.minute, seconds=ts.second)


def _vega_list(values: list[str]) -> str:
    """List of texts as a literal of a Vega expression."""
    return "[" + ", ".join(theme._vega_literal(v) for v in values) + "]"


def _y_channel(
    field: str,
    n_ranks: int,
    height: int,
    title: str | None,
    axis_format: str | None,
    show_axis: bool,
    show_grid: bool,
) -> alt.Y:
    """
    Rank axis for `field`: 1 at the top, with a margin of half a rank above and below. One tick per
    rank if they fit (_MIN_RANK_PX px each); otherwise, integers picked by Vega.
    """
    axis = value_axis(axis_format or "d", show_axis, show_grid)
    if n_ranks * _MIN_RANK_PX <= height:
        axis.values = list(range(1, n_ranks + 1))
    else:
        axis.tickMinStep = 1
    scale = alt.Scale(domain=[0.5, n_ranks + 0.5], reverse=True, nice=False, zero=False)
    return alt.Y(f"{field}:Q", title=title, axis=axis, scale=scale)


def _opacity(
    levels: tuple[float, float, float],
    highlighters: list[alt.Parameter],
    hover_point: alt.Parameter | None,
    marker_only: bool,
):
    """
    Opacity of a layer: `levels` = (normal, highlighted, dimmed).

    Each selection that highlights (hover on a line, click, legend), in that order of
    priority: if it picks this series, highlighted; if it picks another one, dimmed. With none
    active, normal. In the markers (marker_only), the point under the cursor is always visible
    and the points without a marker (false _MARKER) are not.
    """
    normal, strong, dim = (alt.value(v) for v in levels)
    rule = None

    def add(predicate, value):
        nonlocal rule
        rule = (rule.when if rule is not None else alt.when)(predicate).then(value)

    if hover_point is not None:
        add(hover_point, alt.value(1))
    if marker_only:
        add(~alt.datum[_MARKER], alt.value(0))
    for param in highlighters:
        add(alt.ParameterPredicate(param=param.name, empty=False), strong)
        add(alt.LogicalNotPredicate(**{"not": alt.ParameterPredicate(param=param.name,
                                                                      empty=True)}), dim)
    return rule.otherwise(normal) if rule is not None else normal


def _tooltip(
    x: str,
    y: str,
    series: str,
    x_title: str | None,
    ranking: Ranking | None,
    tooltip_fields: list[str] | None,
) -> list[alt.Tooltip]:
    """Series, period, rank, change from the previous period and value (with ranking)."""
    tips = [
        alt.Tooltip(f"{escape_field(series)}:N", title=series),
        alt.Tooltip(f"{_PERIOD}:N", title=x_title or x),
        alt.Tooltip(f"{_RANK}:Q", title="Rank", format="~g"),
        alt.Tooltip(f"{_CHANGE}:N", title="Change"),
    ]
    if ranking:
        tips.append(alt.Tooltip(f"{_VALUE}:N", title=y))
    extra = [f for f in (tooltip_fields or []) if f not in (x, y, series)]
    return build_tooltip(tips, extra)
