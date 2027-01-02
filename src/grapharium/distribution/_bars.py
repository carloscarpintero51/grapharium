"""
Shared pieces of the bar charts by series (stacked and grouped).

Both share: long data preparation, tooltip per column (the value of x and of each
series), an invisible strip that receives hover/click/tooltip, legend highlighting and
the same opacity logic. Private module: not re-exported.

Orientation: the code talks about the "category axis" (column x) and the "value axis"
(column y). In vertical charts they are the x and y channels of Vega-Lite; in horizontal
charts, the other way round. bar_encoding, end_corners and end_label do that translation
in a single place.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import altair as alt
import pandas as pd

from grapharium.core import (
    Note,
    Orientation,
    RefBand,
    RefLine,
    add_params,
    approx_text_len,
    as_list,
    band_label_room,
    build_tooltip,
    click_selection,
    hover_selection,
    note_layers,
    note_size,
    on_categories,
    ref_band_layers,
    ref_line_layers,
    ref_text_room,
    text_width,
    value_axis,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition

# Opacities of the visual feedback
DIM_LEGEND = 0.2  # series not chosen in the legend
DIM_CLICK = 0.35  # columns not selected with a click
DIM_HOVER = 0.6  # columns other than the one under the cursor
RADIUS = 4  # radius of the outer corners of the bars
PADDING = 0.2  # gap between categories (fraction of the step of each one)

# Internal columns (prefixed so they don't clash with the user's)
SERIES = "_gph_series"
ORDER = "_gph_order"
TOTAL = "_gph_total"
YMIN, YMAX = "_gph_ymin", "_gph_ymax"  # hover strip on the value axis
SHOW_LABEL = "_gph_show_label"
Y0, Y1 = "_gph_y0", "_gph_y1"  # start and end of each segment (value axis)
CORNER = "_gph_corner"  # "top" | "bottom" | "none": which corners to round

# Approximate sizes of the labels (fontSize 11), to reserve room for them (label_px).
# Slightly generous: the theme's web font is wider than the fallback one.
LABEL_CHAR_PX = 7  # average width of a character
LABEL_MARGIN_PX = 10  # dx of end_label plus a small margin
LEGEND_GAP = 12  # px between the legend and the reference line texts of its side
_BAND_TEXT_PX = 14  # height of the text of a band, with its margin
LABEL_LINE_PX = 16  # height of the label above the bar, with its dy
_NOTE_NEAR = 0.03  # a note this close to the end of a bar (share of the range) is on its label
LABEL_MAX_FRACTION = 0.5  # cap on the data area that labels can reserve (per side)


def value_col(i: int) -> str:
    """Internal column with the value of series i (for the tooltip per column)."""
    return f"_gph_v{i}"


def x_labels(s: pd.Series, date_format: str) -> pd.Series:
    """Dates -> text with date_format; anything else is left as is."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.strftime(date_format)
    return s


def prepare_long(
    df: pd.DataFrame, x: str, y: str, series: str | None, date_format: str,
) -> tuple[pd.DataFrame, list, list]:
    """
    One row per (x, series), sorted by series, plus the order of x and of the series.

    Drops NaN, adds up repeated rows (same x and series) and keeps the order of
    appearance. Without `series`, all the rows form one series named after `y`.
    """
    cols = [x, y] + ([series] if series else [])
    data = df[cols].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna()
    data[x] = x_labels(data[x], date_format)
    data[SERIES] = data[series].astype(str) if series else y

    order = pd.unique(data[x]).tolist()
    series_order = pd.unique(data[SERIES]).tolist()

    data = data.groupby([x, SERIES], sort=False, as_index=False)[y].sum()
    data[ORDER] = data[SERIES].map({s: i for i, s in enumerate(series_order)})
    data = data.sort_values(ORDER, kind="stable").reset_index(drop=True)
    return data, order, series_order


def stack_segments(data: pd.DataFrame, x: str, value: str) -> pd.DataFrame:
    """
    Adds to `data` (output of prepare_long) the start (Y0) and end (Y1) of each segment
    in the stack of its x, stacking `value` in the order of the series.

    Positives and negatives are stacked separately from 0. CORNER marks the top segment
    of the positive stack ("top") and the bottom one of the negative stack ("bottom") to
    round their corners.
    """
    positive = data[value].clip(lower=0)
    negative = data[value].clip(upper=0)
    pos_end = positive.groupby(data[x]).cumsum()
    neg_end = negative.groupby(data[x]).cumsum()
    is_pos = data[value] >= 0
    data[Y1] = pos_end.where(is_pos, neg_end)
    data[Y0] = (pos_end - positive).where(is_pos, neg_end - negative)

    data[CORNER] = "none"
    last_pos = data[is_pos & (data[value] != 0)].groupby(x, sort=False).tail(1).index
    last_neg = data[~is_pos].groupby(x, sort=False).tail(1).index
    data.loc[last_pos, CORNER] = "top"
    data.loc[last_neg, CORNER] = "bottom"
    return data


def segment_layers(
    data: pd.DataFrame,
    encoding: dict,
    legend: alt.Parameter | None,
    orientation: Orientation,
    radius: float,
    size: dict,
) -> list[alt.Chart]:
    """
    Layers of the stacked segments (output of stack_segments), split by corner to round
    only the ends of each stack (with `radius` px): mark properties can't depend on
    datum. The legend parameter goes only on the first layer. `size`: mark arguments with the
    thickness of the bars (gap_and_size).
    """
    base = alt.Chart(data).encode(**encoding)
    inner = base.transform_filter(alt.datum[CORNER] == "none").mark_bar(**size)
    top = base.transform_filter(alt.datum[CORNER] == "top").mark_bar(
        **end_corners(orientation, positive=True, radius=radius), **size,
    )
    bottom = base.transform_filter(alt.datum[CORNER] == "bottom").mark_bar(
        **end_corners(orientation, positive=False, radius=radius), **size,
    )
    return [add_params(inner, legend), top, bottom]


def prepare_columns(
    data: pd.DataFrame,
    df: pd.DataFrame,
    x: str,
    y: str,
    order: list,
    series_order: list,
    date_format: str,
    tooltip_fields: list[str] | None,
    extent: tuple[float, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    One row per x for the hover layer: the value of each series (_gph_v0, _gph_v1...), the
    total and the vertical strip [extent] that covers the full height of the chart.

    Also returns the wide table (x × series, missing = 0) for the calculations specific
    to each chart.
    """
    wide = data.pivot(index=x, columns=SERIES, values=y)
    wide = wide.reindex(index=order, columns=series_order).fillna(0)
    columns = pd.DataFrame({x: order})
    for i, s in enumerate(series_order):
        columns[value_col(i)] = wide[s].to_numpy()
    columns[TOTAL] = wide.sum(axis=1).to_numpy()
    columns[YMIN], columns[YMAX] = min(extent[0], 0), max(extent[1], 0)

    if tooltip_fields:
        extra = df[[x, *tooltip_fields]].copy()
        extra[x] = x_labels(extra[x], date_format)
        extra = extra.drop_duplicates(subset=x)
        columns = columns.merge(extra, on=x, how="left")
    return columns, wide


def label_px(
    values, value_format: str, orientation: Orientation, gap: float = 0,
) -> float:
    """
    Room (px, along the value axis) taken by the longest label of `values` written next
    to the end of its bar (end_label). 0 = no labels.

    In vertical charts it is the height of one line plus the dy; in horizontal charts,
    the estimated width of the text (characters × LABEL_CHAR_PX) plus the dx. `gap` =
    extra separation between the bar and the label (e.g. the radius of a lollipop's dot).
    """
    values = [float(v) for v in values if pd.notna(v)]
    if not values:
        return 0.0
    if orientation == "vertical":
        return LABEL_LINE_PX + gap
    chars = max(approx_text_len(v, value_format) for v in values)
    return chars * LABEL_CHAR_PX + LABEL_MARGIN_PX + gap


def label_scale(
    orientation: Orientation, high_px: float = 0, low_px: float = 0,
    notes: "BarNotes | None" = None, top: float = 0,
) -> alt.Scale | None:
    """
    Value axis scale that leaves `high_px` px free after the positive end and `low_px`
    before the negative one, for the labels of the longest bars.

    Text takes a fixed number of pixels: a margin in data units (a % of the range) is too
    much in a wide chart and not enough in a narrow one. So the range is shortened (the
    domain is not extended) with an expression on Vega's `width` / `height` signal, the
    real size of the data area (with width="container" or in Streamlit it isn't known when
    the spec is built). The domain still comes from the data, so it also works when the
    legend filters series (legend_zoom). Labels never take more than LABEL_MAX_FRACTION of
    the area. None = no room needed.

    notes : they also need room, if their text goes beyond the longest bar.
    top : in vertical charts, px at the top of the data area that the scale doesn't use (the box of
        histogram_boxplot).
    """
    size = "height" if orientation == "vertical" else "width"
    if top:
        size = f"({size} - {top:g})"

    def room(px: float, beyond: list[tuple[float, float]]) -> str | None:
        wanted = [f"{px:g}"] if px else []
        if beyond:
            # Each note: the px it takes minus those between its point and the longest bar (a
            # `share` of what the scale has left), solved for the room
            needs = [f"({need:g} - {share:.4g} * {size}) / {1 - share:.4g}"
                     for need, share in beyond]
            wanted = [f"max({', '.join(['0', *wanted, *needs])})"]
        return f"min({wanted[0]}, {size} * {LABEL_MAX_FRACTION})" if wanted else None

    high = room(high_px, notes.high if notes else [])
    low = room(low_px, notes.low if notes else [])
    if not high and not low:
        return None
    if orientation == "vertical":
        # Range of y: from bottom (height) to top (0)
        kwargs = {"rangeMax": alt.ExprRef(f"{top:g} + {high}" if top else high)} if high else {}
        if low:
            kwargs["rangeMin"] = alt.ExprRef(f"height - {low}")
    else:
        kwargs = {"rangeMax": alt.ExprRef(f"width - {high}")} if high else {}
        if low:
            kwargs["rangeMin"] = alt.ExprRef(low)
    return alt.Scale(**kwargs)


def category_encoding(
    x: str, order: list, title: str | None, orientation: Orientation, gap: float = PADDING,
    fix_order: bool = False,
) -> alt.X | alt.Y:
    """
    Category axis in input order, shared by all the layers. In horizontal charts the
    first category is at the top. `gap`: between categories (fraction of the step of each
    one); hover_layer needs the same one.

    fix_order : writes `order` as the domain too. Needed when a layer only has some categories
        (bands and notes): Vega-Lite would ignore `sort` and put them in alphabetical order.
    """
    domain = {"domain": order} if fix_order else {}
    kwargs = {"sort": order, "title": title, "scale": alt.Scale(paddingInner=gap, **domain)}
    # With hardly any gap, the first and last bands touch the ends of the axis and Streamlit's
    # theme (labelFlush) would move their labels off the center of the bar
    flush = {} if gap == PADDING else {"labelFlush": False}
    if orientation == "vertical":
        axis = alt.Axis(labelAngle=0, labelLimit=120, labelOverlap=True, **flush)
        return alt.X(f"{x}:N", axis=axis, **kwargs)
    return alt.Y(f"{x}:N", axis=alt.Axis(labelLimit=160, **flush), **kwargs)


def full_band(orientation: Orientation) -> dict:
    """
    Mark argument so that each bar fills its whole band and the gap is only that of the
    scale: Streamlit's theme (bar.discreteBandSize = 0.85) narrows the bars otherwise.
    """
    return {"width" if orientation == "vertical" else "height": alt.RelativeBandSize(1)}


def value_encoding(
    field: str,
    title: str | None,
    axis_format: str | None,
    orientation: Orientation,
    scale: alt.Scale | None = None,
    show_axis: bool = True,
    show_grid: bool = True,
) -> alt.X | alt.Y:
    """
    Value axis with its own format (or Vega's automatic one), an optional scale and
    visible or hidden tick labels / grid (core.value_axis).

    With the range shortened for the labels (label_scale), the axis ends before the edge
    of the data area: the tick labels at the ends are centered (labelFlush=False);
    aligned inwards they would overlap their neighbor.
    """
    axis = value_axis(axis_format, show_axis, show_grid)
    kwargs = {"title": title, "axis": axis}
    if scale is not None:
        kwargs["scale"] = scale
        if scale.rangeMin is not alt.Undefined or scale.rangeMax is not alt.Undefined:
            axis.labelFlush = False
    channel = alt.Y if orientation == "vertical" else alt.X
    return channel(f"{field}:Q", **kwargs)


def bar_encoding(
    orientation: Orientation,
    *,
    category: alt.X | alt.Y,
    value: alt.X | alt.Y | str,
    value2: str | None = None,
    offset: str | None = None,
    offset_order: list | None = None,
    offset_padding: float = 0.1,
) -> dict:
    """
    Bar encoding with the channels of the orientation: category, value, end of the range
    (value2, stacked bars) and offset within the group (offset, grouped bars: spreads the
    bars of each category within its band).
    """
    cat, val = ("x", "y") if orientation == "vertical" else ("y", "x")
    encoding = {cat: category, val: value}
    if value2:
        encoding[f"{val}2"] = value2
    if offset:
        offset_cls = alt.XOffset if orientation == "vertical" else alt.YOffset
        encoding[f"{cat}Offset"] = offset_cls(
            f"{offset}:N", sort=offset_order, scale=alt.Scale(paddingInner=offset_padding),
        )
    return encoding


def offset_center(series: object, orientation: Orientation) -> str:
    """Vega expression with the px from the center of a category to the bar of `series` in its group
    (the offset of bar_encoding)."""
    cat = "x" if orientation == "vertical" else "y"
    place = f"scale('{cat}Offset', {theme._vega_literal(series)})"
    return f"({place} + bandwidth('{cat}Offset') / 2 - bandwidth('{cat}') / 2)"


def check_radius(chart: str, radius: float) -> None:
    """ValueError if corner_radius is not a number >= 0 (px)."""
    if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not radius >= 0:
        raise ValueError(f"{chart}: corner_radius must be >= 0 (px); got {radius!r}.")


def check_gap(chart: str, name: str, gap: float) -> None:
    """ValueError if a gap parameter (`name`) is not a number from 0 to less than 1."""
    if isinstance(gap, bool) or not isinstance(gap, (int, float)) or not 0 <= gap < 1:
        raise ValueError(f"{chart}: {name} must be from 0 to less than 1; got {gap!r}.")


def gap_and_size(
    chart: str, category_gap: float | None, orientation: Orientation,
) -> tuple[float, dict]:
    """
    Validates `category_gap` and returns the gap of the scale and the mark arguments with the
    thickness of the bars: with None, the usual ones (PADDING, and the thickness of the theme);
    with a value, that gap exactly (full_band).
    """
    if category_gap is None:
        return PADDING, {}
    check_gap(chart, "category_gap", category_gap)
    return category_gap, full_band(orientation)


def end_corners(orientation: Orientation, positive: bool, radius: float = RADIUS) -> dict:
    """
    Radius (`radius` px) of the corners at the end away from 0: top/bottom in vertical
    charts, right/left in horizontal ones. Vega limits it to half the thickness of the
    bar.
    """
    if orientation == "vertical":
        corners = ("TopLeft", "TopRight") if positive else ("BottomLeft", "BottomRight")
    else:
        corners = ("TopRight", "BottomRight") if positive else ("TopLeft", "BottomLeft")
    return {f"cornerRadius{c}": radius for c in corners}


def end_label(orientation: Orientation, positive: bool) -> dict:
    """Position of a label next to the end of the bar, on the outside."""
    if orientation == "vertical":
        return {"dy": -8 if positive else 8}
    return {"dx": 6, "align": "left"} if positive else {"dx": -6, "align": "right"}


def color_encoding(
    series_order: list, legend: bool = True, fixed_domain: bool = False,
    palette: dict | None = None, legend_position: LegendPosition = "top",
    legend_offset: float | None = None,
) -> alt.Color:
    """
    One color per series (the theme's categorical palette), with its legend. Series i
    gets color i of the palette: the domain follows the order of series_order.

    fixed_domain : explicit domain (series_order). Needed when the legend filters the
        data (legend_zoom): otherwise the legend would keep only the chosen series and no
        other could be picked.
    palette : alt.Scale arguments of a custom palette (core.theme.palette_scale).
        None or {} = the theme's palette.
    legend_offset : px from the data area to the legend (Annotations.legend_offset). None =
        Vega's.
    """
    offset = {} if legend_offset is None else {"offset": legend_offset}
    scale = dict(palette or {})
    if fixed_domain:
        scale["domain"] = series_order
    return alt.Color(
        f"{SERIES}:N", sort=series_order, title=None,
        legend=(alt.Legend(orient=legend_position, symbolType="circle", **offset)
                if legend else None),
        scale=alt.Scale(**scale) if scale else alt.Undefined,
    )


def ref_layers(
    chart: str,
    ref_lines: Sequence[RefLine | dict] | None,
    value_enc: Callable[[str], alt.X | alt.Y],
    orientation: Orientation,
    values: pd.Series,
    value_format: str,
    *,
    groups: pd.Series | None = None,
    series_colors: dict | None = None,
    clip: bool = False,
    text_top: float = 0,
) -> tuple[list[alt.Chart], list[alt.Chart]]:
    """
    Reference lines of a chart with a category axis: (rules, texts), always on the value axis
    (vertical in horizontal charts), whatever RefLine.axis is.

    chart : name of the function, for the errors.
    value_enc : encoding of a field on the value axis, with the axis and scale of the bars.
    values : values for the statistics. groups : series of each one; None = the chart doesn't
        accept RefLine.series (ValueError).
    series_colors : color of each series (theme.scale_color). None = gray.
    """
    channel = "x" if orientation == "horizontal" else "y"
    lines = []
    for line in ref_lines or []:
        line = RefLine(**line) if isinstance(line, dict) else line
        if groups is None and line.series is not None:
            raise ValueError(f"{chart}: RefLine.series is not available here; got "
                             f"{line.series!r}. The statistics are those of all the bars.")
        lines.append(replace(line, axis=channel))
    return ref_line_layers(
        lines, x_channel=value_enc, y_channel=value_enc, x_kind="Q",
        values=values, x_values=values, groups=groups, series_colors=series_colors,
        value_format=value_format, x_format=value_format, clip=clip, text_outside=True,
        text_top=text_top,
    )


@dataclass
class BarNotes:
    """Notes of a bar chart, ready to draw (bar_notes)."""

    notes: list[Note]
    rooms: list[float]  # px taken next to each one by the label of its bar
    high: list[tuple[float, float]]  # room after the positive end: (px, share of the range free)
    low: list[tuple[float, float]]  # same, before the negative one
    extent: tuple[float, float]  # lowest and highest value drawn, with those of the notes


def bar_notes(
    notes: Sequence[Note | dict] | None,
    df: pd.DataFrame,
    x: str,
    order: list,
    orientation: Orientation,
    date_format: str,
    extent: tuple[float, float],
    labels: dict[Any, list[tuple[float, float]]] | None = None,
    spans: dict[Any, tuple[float, float]] | None = None,
) -> BarNotes:
    """
    The notes on the categories of the chart (`order`), each one on a side of its point: without
    `position`, beyond the end of the bar (away from 0), where nothing covers it.

    extent : lowest and highest value drawn.
    labels : {category: [(value, px), ...]} with the labels at the ends of each bar (bar_labels),
        which the notes on that end leave in between. With bars by series,
        {(category, series): ...}.
    spans : {category: (lowest, highest)} of marks that don't start at 0 (boxes, dumbbells, the
        steps of a waterfall), also by (category, series). The notes go away from them, and those
        inside go to one side, across the axis of values. None = bars, from 0.
    """
    vertical = orientation == "vertical"
    up, down, across = ("top", "bottom", "right") if vertical else ("right", "left", "top")
    values = [pd.to_numeric(note.y, errors="coerce") for note in as_list(notes, Note)]
    drawn = [*extent, *(v for v in values if pd.notna(v)), *([0.0] if spans is None else [])]
    low, high = min(drawn), max(drawn)
    span = high - low
    out = BarNotes([], [], [], [], (low, high))

    def of(table: dict | None, note: Note, missing: Any) -> Any:
        """What `table` has for the mark of the note: that of its series or the whole category."""
        table = table or {}
        return table.get((note.x, note.series), table.get(note.x, missing))

    for note in on_categories(as_list(notes, Note), order, category_label(df[x], date_format)):
        if pd.isna(note.y):
            continue
        value = pd.to_numeric(note.y, errors="coerce")
        if pd.isna(value):
            raise ValueError(f"Note.y must be a number; got {note.y!r}")
        start, end = of(spans, note, (0.0, 0.0))
        # Close to an end counts as on it: the value of a note is usually rounded
        near = _NOTE_NEAR * span if spans else 0
        if value >= end or end - value <= min(near, value - start):
            beyond = up
        else:
            beyond = down if value - start <= near else across
        note = replace(note, position=note.position or beyond)
        middle = (start + end) / 2
        room = max((px for at, px in of(labels, note, [])
                    if note.position == beyond and abs(at - value) <= _NOTE_NEAR * span
                    # In a very short mark, the label of its other end is on the other side
                    and not (spans and ((beyond == up and at < middle)
                                        or (beyond == down and at > middle)))), default=0)
        out.notes.append(note)
        out.rooms.append(room)
        need = room + note_size(note, "y" if vertical else "x")
        for side, free, rows in ((up, high - value, out.high), (down, value - low, out.low)):
            share = free / span if span else 0
            if note.position == side and share < 1:
                rows.append((need, share))
    return out


def marked_values(
    ref_lines: Sequence[RefLine | dict] | None, ref_bands: Sequence[RefBand | dict] | None,
) -> list[float]:
    """Numbers of the lines and bands on the value axis, for the charts that set its domain (the
    statistics are always within the data)."""
    values = [line.value for line in as_list(ref_lines, RefLine)]
    for band in as_list(ref_bands, RefBand):
        if band.axis != "x":
            values += [band.start, band.end]
    numbers = (pd.to_numeric(value, errors="coerce") for value in values)
    return [float(number) for number in numbers if pd.notna(number)]


def bar_labels(
    keys: Iterable, ends: Iterable[float], values: Iterable[float], value_format: str,
    orientation: Orientation, gap: float = 0,
) -> dict[Any, list[tuple[float, float]]]:
    """{key: [(end of the bar, px of its label)]}, for bar_notes. `gap`: see label_px."""
    return {key: [(float(end), label_px([value], value_format, orientation, gap))]
            for key, end, value in zip(keys, ends, values)}


def category_label(values: pd.Series, date_format: str) -> Callable[[Any], str]:
    """How the chart writes a category of the column `values` (x_labels)."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return lambda v: pd.Timestamp(v).strftime(date_format)
    return str


@dataclass
class Annotations:
    """Layers of the reference lines, bands and notes of a bar chart (annotations)."""

    bands: list[alt.Chart]  # below the bars
    rules: list[alt.Chart]  # over the bars, below the labels
    texts: list[alt.Chart]  # of the lines and the bands
    notes: list[alt.Chart]  # over everything, below the hover strip
    series_notes: list[alt.Chart]  # those of a series: they have the SERIES column
    fix_order: bool  # some layer only has some categories (category_encoding)
    room: dict[str, float]  # px taken outside the data area, by side

    def __bool__(self) -> bool:
        return bool(self.bands or self.rules or self.texts or self.notes or self.series_notes)

    def legend_offset(self, position: LegendPosition) -> float | None:
        """Offset of the legend (px) so it doesn't cover the texts of its side. None = Vega's."""
        room = self.room.get(position, 0)
        return room + LEGEND_GAP if room else None


def annotations(
    chart: str,
    df: pd.DataFrame,
    x: str,
    order: list,
    category_enc: Callable[[str], alt.X | alt.Y],
    value_enc: Callable[[str], alt.X | alt.Y],
    orientation: Orientation,
    *,
    ref_lines: Sequence[RefLine | dict] | None,
    ref_bands: Sequence[RefBand | dict] | None,
    notes: BarNotes,
    values: pd.Series,
    value_format: str,
    date_format: str,
    gap: float,
    groups: pd.Series | None = None,
    colors: dict | None = None,
    series_shift: Callable[[Any], str | None] | None = None,
    clip: bool = False,
) -> Annotations:
    """
    Reference lines, bands and notes of a bar chart (or of boxes, dumbbells...). Their x is the
    category and their y the value, whatever the orientation (the lines always go on the value
    axis).

    df, x, date_format : to find the category of a date, which the chart writes as text.
    order : categories of the chart. Bands and notes on another one are left out.
    category_enc / value_enc : encoding of a field on each axis, the same as that of the bars.
    values, groups, value_format : see ref_layers. groups = None: RefLine.series isn't available.
    gap : that of category_encoding: the bands cover the gap between their categories.
    colors : color of each series, for the `series` of the bands, the notes and the lines. None =
        there are no series.
    series_shift : see note_layers.
    clip : clips everything to the data area (with zoom/pan).

    The texts go outside the data area, or the bars would cover them. Those of the lines and of the
    bands over the values share the same side, so they are placed together (ref_line_layers). With
    `clip` they go inside, or they would be cut.
    """
    horizontal = orientation == "horizontal"
    outside = not clip
    low, high = notes.extent
    shown_bands = on_categories(as_list(ref_bands, RefBand), order,
                                category_label(df[x], date_format))
    shown_notes = notes.notes

    # Labels of the bands over the values: texts of a line without a rule, at the start of the band
    # in horizontal charts and in its middle in vertical ones
    labels = []
    for band in shown_bands:
        if outside and band.axis != "x" and band.label:
            limits = [pd.to_numeric(v, errors="coerce") for v in (band.start, band.end)]
            start = min(low, limits[1]) if pd.isna(limits[0]) else limits[0]
            end = max(high, limits[0]) if pd.isna(limits[1]) else limits[1]
            color = band.color or (colors or {}).get(band.series)
            labels.append(RefLine(min(start, end) if horizontal else (start + end) / 2,
                                  label=band.label, color=color, width=0))
    # To the channels of the drawing: in horizontal charts the value goes on x
    if horizontal:
        other = {"x": "y", "y": "x"}
        shown_bands = [replace(band, axis=other.get(band.axis, band.axis)) for band in shown_bands]
        shown_notes = [replace(note, x=note.y, y=note.x) for note in shown_notes]
    category_axis = "y" if horizontal else "x"
    if outside:
        shown_bands = [band if band.axis == category_axis else replace(band, label=None)
                       for band in shown_bands]
    rules, texts = ref_layers(chart, [*as_list(ref_lines, RefLine), *labels], value_enc,
                              orientation, values, value_format, groups=groups,
                              series_colors=colors, clip=clip,
                              text_top=0 if outside else band_label_room(shown_bands))
    axes = {
        "x_channel": value_enc if horizontal else category_enc,
        "y_channel": category_enc if horizontal else value_enc,
        "x_kind": "Q" if horizontal else "N", "y_kind": "N" if horizontal else "Q",
        "series_colors": colors, "clip": clip,
    }

    bands, band_texts = ref_band_layers(shown_bands, **axes, text_outside=outside,
                                        category_pad=gap / 2 / (1 - gap))

    def draw(with_series: bool) -> list[alt.Chart]:
        chosen = [(note, room) for note, room in zip(shown_notes, notes.rooms)
                  if (note.series is not None) == with_series]
        return note_layers([note for note, _ in chosen], **axes,
                           rooms=[room for _, room in chosen], series_shift=series_shift,
                           series_field=SERIES if with_series else None)

    names = [band.label for band in shown_bands if band.label]
    label_px = 0 if not names else (
        max(map(text_width, names)) + 4 if horizontal else _BAND_TEXT_PX)
    lines_px = ref_text_room(texts, "x" if horizontal else "y")
    if not outside:
        label_px = lines_px = 0
    return Annotations(
        bands=bands, rules=rules, texts=texts + band_texts, notes=draw(False),
        series_notes=draw(True),
        fix_order=bool(shown_notes) or any(band.axis == category_axis for band in shown_bands),
        room={"right": label_px, "top": lines_px} if horizontal
        else {"top": label_px, "right": lines_px},
    )


def series_colors(series_order: list) -> dict:
    """Color of each series, read from the color scale of the chart (for ref_layers)."""
    return {s: theme.scale_color(s) for s in series_order}


def selections(
    x: str, series: str | None, selection_name: str | None, legend_highlight: bool,
) -> tuple[alt.Parameter, alt.Parameter | None, alt.Parameter | None]:
    """Hover and click per column (field x) and legend highlighting (per series)."""
    hover = hover_selection(x, nearest=False)  # nearest doesn't apply to bars
    click = click_selection(selection_name, x)
    legend = (
        alt.selection_point(fields=[SERIES], bind="legend")
        if series and legend_highlight else None
    )
    return hover, click, legend


def bar_opacity(
    hover: alt.Parameter,
    click: alt.Parameter | None,
    legend: alt.Parameter | None,
    full: float = 1.0,
):
    """
    Opacity of the bars: legend > click > hover. For the hover, empty=True makes all the
    columns fully visible when the cursor is not over the chart.

    full : opacity when not dimmed (1 = opaque). Dimmed values scale with it, for marks
        that are already translucent (e.g. the background bar of target_bar_chart).
    """
    opacity = None
    if legend is not None:
        opacity = alt.when(~legend).then(alt.value(DIM_LEGEND * full))
    if click is not None:
        opacity = (opacity.when if opacity else alt.when)(~click).then(
            alt.value(DIM_CLICK * full),
        )
    not_hovered = alt.LogicalNotPredicate(
        **{"not": alt.ParameterPredicate(param=hover.name, empty=True)}
    )
    opacity = (opacity.when if opacity else alt.when)(not_hovered).then(
        alt.value(DIM_HOVER * full),
    )
    return opacity.otherwise(alt.value(full))


def merge_tooltip_fields(
    data: pd.DataFrame, df: pd.DataFrame, x: str, fields: list[str], date_format: str,
) -> pd.DataFrame:
    """
    Adds to `data` (one row per value of `x`, already as text) the extra tooltip columns,
    taking the first value of each x in `df`.
    """
    extra = df[[x, *[f for f in fields if f != x]]].dropna(subset=[x]).copy()
    extra[x] = x_labels(extra[x], date_format).astype(str)
    return data.merge(extra.drop_duplicates(subset=x), on=x, how="left")


def column_tooltip(
    x: str,
    x_title: str | None,
    series: str | None,
    series_order: list,
    value_name: str,
    value_format: str,
    show_total: bool,
    tooltip_fields: list[str] | None,
) -> list[alt.Tooltip]:
    """Tooltip per column: x, the value of each series and optionally the total."""
    tooltip = [alt.Tooltip(f"{x}:N", title=x_title or x)]
    if series:
        tooltip += [
            alt.Tooltip(f"{value_col(i)}:Q", title=str(s), format=value_format)
            for i, s in enumerate(series_order)
        ]
        if show_total and len(series_order) > 1:
            tooltip.append(alt.Tooltip(f"{TOTAL}:Q", title="Total", format=value_format))
    else:
        tooltip.append(alt.Tooltip(f"{TOTAL}:Q", title=value_name, format=value_format))
    return build_tooltip(tooltip, tooltip_fields)


def hover_layer(
    columns: pd.DataFrame,
    category: alt.X | alt.Y,
    tooltip: list[alt.Tooltip],
    hover: alt.Parameter,
    click: alt.Parameter | None,
    orientation: Orientation,
    clip: bool = False,
    full_span: bool = False,
    gap: float = PADDING,
) -> alt.Chart:
    """
    Invisible layer: a strip across the whole chart for each category that carries the
    hover, the click and the tooltip, so the tooltip shows anywhere in the column (or row,
    in horizontal charts). Its thickness is the full step (bar + gap) so it doesn't flicker
    between bars. It must be the last one in the layer, to stay on top and receive the
    cursor.

    clip=True clips the strip to the data area: for charts with zoom/pan, whose strip
    extends far beyond the data to cover the row even when zoomed out.

    full_span=True covers the height (or width) in px, without the YMIN / YMAX columns:
    the strip is not part of the domain of the value axis. For legend_zoom, where the
    domain must follow only the visible series, and to also cover the room for the labels
    (label_scale), which is outside the domain.

    gap : that of category_encoding, to work out the full step.
    """
    size = "width" if orientation == "vertical" else "height"
    if full_span:
        cat, val = ("x", "y") if orientation == "vertical" else ("y", "x")
        end = "height" if orientation == "vertical" else "width"
        encoding = {cat: category, val: alt.value(0), f"{val}2": alt.value(end)}
    else:
        encoding = bar_encoding(orientation, category=category, value=f"{YMIN}:Q",
                                value2=f"{YMAX}:Q")
    layer = alt.Chart(columns).mark_bar(
        opacity=0, clip=clip, **{size: {"band": 1 / (1 - gap)}},
    )
    return add_params(layer.encode(tooltip=tooltip, **encoding), hover, click)
