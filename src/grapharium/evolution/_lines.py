"""
Shared pieces of the line charts over an ordered x axis (line, dual_axis).

Both share: long data preparation (one row per series and x, gaps with NaN), type and
encoding of the x axis, a table with one row per x for the tooltip (with the value of each
series already formatted), the vertical cursor rule, the points under the cursor and the
dash patterns per series. Private module: not re-exported.
"""

from collections.abc import Callable

import altair as alt
import pandas as pd

from grapharium.core import LineDash, build_tooltip, format_value, grid_kwargs
from grapharium.core.reference import AxisKind
from grapharium.core import theme
from grapharium.core.legend import LegendPosition
from grapharium.core.theme import LINE_DASHES

# Opacities and sizes of the visual feedback
DIM_LEGEND = 0.2  # series not chosen in the legend
RULE_OPACITY = 0.6  # vertical cursor rule
HOVER_POINT_MIN = 70  # minimum area (px²) of the highlighted point under the cursor
DASH_BASE_WIDTH = 2  # thickness the LINE_DASHES patterns are designed for
DASH_LEGEND_SIZE = 400  # area of the legend symbol with line_dash (≈ 20 px long)

# Internal columns (prefixed so they don't clash with the user's)
SERIES = "_gph_series"
ISOLATED = "_gph_isolated"  # point without valid neighbors: without a dot it wouldn't show
# Copy of x encoded by all the layers. The original column is not encoded, so Vega doesn't
# convert it to a date and the click returns it as ISO text ("2026-01-01T00:00:00") and not as
# milliseconds in the browser's local time.
X = "_gph_x"

MISSING = "-"  # in the tooltip, a series without data at that x (Vega would write "null")


def value_col(i: int) -> str:
    """Internal column with the value of series i, already formatted (tooltip per x value)."""
    return f"_gph_v{i}"


def prepare(
    df: pd.DataFrame, x: str, y: str, series: str | None,
) -> tuple[pd.DataFrame, AxisKind, list, list]:
    """
    Long data ready to draw: one row per (series, x) sorted by series and by x, keeping the
    NaN in `y` (they break the line) and with the isolated point flag.

    Also returns the type of the x axis ("T", "Q" or "N"), the order of x (from lowest to
    highest if it is continuous, of appearance if it holds categories) and that of the series.
    """
    cols = list(dict.fromkeys([x, y] + ([series] if series else [])))
    data = df[cols].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna(subset=[c for c in cols if c != y])
    data[SERIES] = data[series].astype(str) if series else str(y)
    kind = x_kind(data[x])
    series_order = pd.unique(data[SERIES]).tolist()

    # Repeated rows (same x and series) -> mean. If they are all NaN, it stays NaN (break).
    data = data.groupby([SERIES, x], sort=False, as_index=False)[y].mean()
    if kind == "N":
        order = pd.unique(data[x]).tolist() if len(data) else []
        rank = {v: i for i, v in enumerate(order)}
        data = data.assign(_k=data[x].map(rank))
    else:
        order = sorted(pd.unique(data[x]).tolist())
        data = data.assign(_k=data[x])
    data["_s"] = data[SERIES].map({s: i for i, s in enumerate(series_order)})
    data = data.sort_values(["_s", "_k"], kind="stable").drop(columns=["_s", "_k"])
    data = data.reset_index(drop=True)

    data[X] = data[x]
    # Isolated point: has a value, but there is none before or after it in its series
    by_series = data.groupby(SERIES, sort=False)[y]
    data[ISOLATED] = (
        data[y].notna() & by_series.shift(1).isna() & by_series.shift(-1).isna()
    )
    return data, kind, order, series_order


def iso(dates: pd.Series) -> pd.Series:
    """Dates -> ISO 8601 text ("2026-01-01T00:00:00"; with a time zone, its offset)."""
    return dates.map(pd.Timestamp.isoformat).astype(object)


def x_kind(values: pd.Series) -> AxisKind:
    """Type of the x axis by the column: dates -> "T", numbers -> "Q", the rest -> "N"."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return "T"
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        return "Q"
    return "N"


def x_encoder(
    kind: AxisKind,
    order: list,
    *,
    title: str | None,
    show_grid: bool,
    axis_format: str | None,
    clip: bool,
    gap: float | None = None,
    fix_order: bool = False,
) -> Callable[[str], alt.X]:
    """
    Function that encodes a field on the x axis, the same in all the layers (same title, axis
    and scale; otherwise, Vega-Lite mixes titles or fails when merging the axes).

    Categories in the order of `order`; numbers without forcing 0. axis_format=None with dates
    that span 2 years or more (and no zoom/pan, clip=False): one tick per year. `gap`: with
    categories and bars, gap between them (fraction of the step); None = Vega-Lite's.
    fix_order: with categories, writes `order` as the domain too. Needed without static_domains
    (legend_zoom): with a layer that only has some categories (a vertical reference line, a band),
    Vega-Lite ignores `sort` and puts them in alphabetical order.
    """
    # Dates over 2+ years: one tick per year. Vega would pick ticks every few months and, when
    # removing the labels that overlap, could leave only months ("October, April"). Not with
    # zoom/pan: zooming in needs month or day ticks.
    yearly_ticks = (
        kind == "T" and not clip and len(order) > 1
        and (order[-1] - order[0]) >= pd.Timedelta(days=730)
    )

    def encode(field: str) -> alt.X:
        axis = grid_kwargs(show_grid)
        if axis_format:
            axis["format"] = axis_format
        elif yearly_ticks:
            axis.update(format="%Y", tickCount={"interval": "year", "step": 1})
        kwargs = {}
        if kind == "N":
            axis.update(labelAngle=0, labelOverlap=True)
            kwargs["sort"] = order
            if gap is not None:
                kwargs["scale"] = alt.Scale(paddingInner=gap)
                axis["labelFlush"] = False  # see _bars.category_encoding
            if fix_order:
                kwargs["scale"] = alt.Scale(
                    domain=order, **({} if gap is None else {"paddingInner": gap}))
        elif kind == "Q":
            kwargs["scale"] = alt.Scale(zero=False)
        return alt.X(f"{field}:{kind}", title=title, axis=alt.Axis(**axis), **kwargs)

    return encode


def columns(
    data: pd.DataFrame,
    df: pd.DataFrame,
    x: str,
    y: str,
    order: list,
    series_order: list,
    value_formats: list[str],
    tooltip_fields: list[str] | None,
) -> pd.DataFrame:
    """
    One row per x with the value of each series as text (_gph_v0, _gph_v1...), written in the
    format of its series (value_formats, one per series; core.format_value) and "-" if the
    series lacks that x.
    """
    wide = data.pivot(index=x, columns=SERIES, values=y)
    wide = wide.reindex(index=order, columns=series_order)
    out = pd.DataFrame({x: pd.Series(order, dtype=data[x].dtype)})
    out[X] = out[x]
    for i, (s, fmt) in enumerate(zip(series_order, value_formats)):
        out[value_col(i)] = [format_value(v, fmt) or MISSING for v in wide[s].to_numpy()]
    if tooltip_fields:
        extra = df[[x, *[f for f in tooltip_fields if f != x]]].dropna(subset=[x])
        out = out.merge(extra.drop_duplicates(subset=x), on=x, how="left")
    return out


def tooltip(
    x: str,
    kind: AxisKind,
    x_title: str | None,
    titles: list[str],
    date_format: str,
    tooltip_fields: list[str] | None,
) -> list[alt.Tooltip]:
    """
    Tooltip per x: the value of x and of each series (titles: one title per series). The values
    come already formatted from pandas (see columns).
    """
    x_kwargs = {"format": date_format} if kind == "T" else {}
    tips = [alt.Tooltip(f"{X}:{kind}", title=x_title or x, **x_kwargs)]
    tips += [alt.Tooltip(f"{value_col(i)}:N", title=t) for i, t in enumerate(titles)]
    return build_tooltip(tips, tooltip_fields)


def selected(click: alt.Parameter) -> alt.ParameterPredicate:
    """Click predicate that is false with nothing selected (it doesn't highlight everything)."""
    return alt.ParameterPredicate(param=click.name, empty=False)


def _hover_or_click(hover: alt.Parameter, click: alt.Parameter | None) -> dict:
    """Filter: the x under the cursor or the one selected with a click."""
    focus = [{"param": hover.name, "empty": False}]
    if click is not None:
        focus.append({"param": click.name, "empty": False})
    return {"or": focus}


def cursor_rule(
    cols: pd.DataFrame,
    x_enc: alt.X,
    hover: alt.Parameter,
    click: alt.Parameter | None,
    clip: bool,
) -> alt.Chart:
    """
    Vertical rule at the x of the cursor (and at the one selected with a click).

    Filtered (only the rule of that x exists) instead of one per x with conditional opacity:
    this way each cursor movement recomputes one or two marks, not all of them. It requires
    fixed domains (core.static_domains) so the scales aren't recomputed.
    """
    opacity = (
        alt.when(selected(click)).then(alt.value(1)).otherwise(alt.value(RULE_OPACITY))
        if click is not None else alt.value(RULE_OPACITY)
    )
    return (
        alt.Chart(cols).transform_filter(_hover_or_click(hover, click))
        .mark_rule(color=theme.NEUTRAL, strokeWidth=1, clip=clip)
        .encode(x=x_enc, opacity=opacity)
    )


def point_layers(
    points: pd.DataFrame,
    encode: dict,
    hover: alt.Parameter,
    click: alt.Parameter | None,
    legend: alt.Parameter | None,
    show_points: bool,
    point_size: int,
    mark: dict,
) -> list[alt.Chart]:
    """
    Points of a line, in two layers:

    - markers: all of them with show_points, or only those isolated between gaps (ISOLATED
      column, without a dot they wouldn't show). When the legend picks other series they are
      dimmed (or hidden, without show_points).
    - focus: those at the x under the cursor or selected, larger and opaque. Filtered by the
      hover (only those points exist) instead of changing the size of them all: each cursor
      movement recomputes a few marks. It requires fixed domains (core.static_domains) so the
      scales aren't recomputed.

    encode : common channels (x, y, color); mark : mark_point properties.
    """
    hidden = DIM_LEGEND if show_points else 0
    opacity = (
        alt.when(~legend).then(alt.value(hidden)).otherwise(alt.value(1))
        if legend is not None else alt.value(1)
    )
    markers = alt.Chart(points)
    if not show_points:
        markers = markers.transform_filter(alt.datum[ISOLATED])
    big = max(point_size * 2, HOVER_POINT_MIN)
    return [
        markers.mark_point(**mark).encode(**encode, size=alt.value(point_size),
                                          opacity=opacity),
        alt.Chart(points).transform_filter(_hover_or_click(hover, click))
        .mark_point(**mark).encode(**encode, size=alt.value(big), opacity=opacity),
    ]


def series_legend(
    show: bool, line_dash: dict | None, line_width: float, position: LegendPosition = "top",
    offset: float | None = None,
) -> alt.Legend | None:
    """
    Legend of the series, on the side given by `position`. With line_dash it draws the dash of
    each series in its color: longer so the pattern shows, and with the thickness of the line
    (the Streamlit theme thickens it). Without line_dash, a circle. `offset`: px from the data
    area (None = Vega's). show=False -> None.
    """
    if not show:
        return None
    kwargs = (
        {"symbolType": "stroke", "symbolSize": DASH_LEGEND_SIZE,
         "symbolStrokeWidth": line_width}
        if line_dash else {"symbolType": "circle"}
    )
    if offset is not None:
        kwargs["offset"] = offset
    return alt.Legend(orient=position, **kwargs)


def dash_range(
    line_dash: dict[str, LineDash | list[float]], series_order: list, width: float,
) -> list[list[float]]:
    """strokeDash pattern of each series, in the order of series_order."""
    by_series = {str(k): v for k, v in line_dash.items()}
    return [dash_pattern(by_series.get(s, "solid"), width) for s in series_order]


def dash_pattern(dash: LineDash | list[float], width: float) -> list[float]:
    """
    strokeDash pattern of a series.

    Named dashes (core.theme.LINE_DASHES, designed for a thickness of 2 px) scale with the
    thickness, as in matplotlib: with thick lines, dashes and gaps grow in proportion. No dash is
    shorter than the thickness, so the dot of "dotted" is a square and not a sliver. The user's
    lists are taken in px as they are.
    """
    if isinstance(dash, str):
        if dash not in LINE_DASHES:
            raise ValueError(f"line_dash values must be one of {list(LINE_DASHES)} or a "
                             f"list of px; got {dash!r}.")
        scale = max(width, 1) / DASH_BASE_WIDTH
        pattern = [
            max(v * scale, width) if i % 2 == 0 else v * scale
            for i, v in enumerate(LINE_DASHES[dash])
        ]
    else:
        pattern = [float(v) for v in dash]
    if len(pattern) % 2:  # odd: SVG repeats it so dash and gap alternate
        pattern *= 2
    if not any(pattern[1::2]):
        return [1.0, 0.0]  # solid (no gaps; Vega-Lite doesn't support [] in the range)
    return pattern
