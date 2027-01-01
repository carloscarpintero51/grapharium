"""
Dumbbell (Cleveland dot plot): two values per category, joined by a line.

Each category is a row with one dot per subgroup (e.g. 1931 and 1932) and a line between
the lowest and the highest, which makes the distance between them visible. It is the
two-dot "lollipop": it compares the subgroups within each category, and the categories
with each other, with much less ink than grouped bars.

It supports more than two series (e.g. men, total and women, or minimum, percentiles and
maximum), shapes and icons per series, the line in the color of a series or as a gradient,
diverging colors, icons or flags next to each category, reference lines, bands and notes.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Literal, get_args

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    ChartWidth,
    Note,
    Orientation,
    Palette,
    PointShape,
    RefBand,
    RefLine,
    ValueFormat,
    add_params,
    approx_text_len,
    as_list,
    build_tooltip,
    finalize,
    on_categories,
    scale_selection,
)
from grapharium.core import theme
from grapharium.core.icons import ICON_NAMES, icon_path, parse_icons
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.core.theme import palette_scale

# Pieces shared with the bar charts (category axis, long data, colors per series, opacity,
# hover strip). They live in distribution because they were born there.
from grapharium.distribution import _bars as b

DumbbellSort = Literal["input", "difference", "first", "last"]
# Dot shapes: Vega-Lite's plus "tick" (a short bar, perpendicular to the line). A Material
# Symbols icon or an SVG path also work (see point_shape).
DumbbellShape = Literal[
    "circle", "square", "diamond", "cross", "triangle-up", "triangle-down", "stroke",
    "tick",
]
LineColor = Literal["neutral", "direction", "gradient"]
DumbbellLegendPosition = LegendPosition | Literal["inline"]
LabelMode = Literal["values", "difference"]

_LINE_WIDTH = 2  # default thickness of the line that joins the dots (px)
_LINE_ALPHA = 0.6  # opacity of the line when it has the color of the series
_DEFAULT_SIZE = 100  # area of the dots of the series without a size of their own (px²)
_PAD = 0.04  # margin of the value axis on each side, as a fraction of the data range
_STRIP_REACH = 50  # the hover strip reaches 50 ranges away (see hover_layer)
_ICON_GAP = 4  # px between the icon of a category and the data area
_ICON_LABEL_GAP = 6  # px between the icon of a category and its label
_NAME_GAP = 3  # px between a dot and the name of its series (legend_position="inline")

# "tick": a bar of 1/5 of the side of the box, perpendicular to the line
_TICK = {
    "horizontal": "M-0.1,-1H0.1V1H-0.1Z",
    "vertical": "M-1,-0.1H1V0.1H-1Z",
}
_VEGA_SHAPES = frozenset(get_args(PointShape))

# Approximate text sizes, to reserve room for the labels (see _domain)
_CHAR_PX = 6.5  # average width of a character at fontSize 11
_LINE_PX = 13  # height of a line at fontSize 11
_ASSUMED_PX = 500  # assumed size of the data area with width="container"

# Internal columns (prefixed so they don't clash with the user's)
_LO, _HI = "_gph_lo", "_gph_hi"  # ends of the line of each category
_LO_KEY, _HI_KEY = "_gph_lo_key", "_gph_hi_key"  # series (its color) of each end
_DIFF = "_gph_diff"  # second series of the pair - first one (see line_between)
_END, _END_KEY = "_gph_end", "_gph_end_key"  # dot of the second series of the pair
_DIFF_SIDE = "_gph_diff_side"  # "low" | "high": where the difference label goes
_SIDE = "_gph_side"  # "low" | "high" | "": where the label of each dot goes
_INDEX = "_gph_index"  # position of the series (the color with diverging)


def dumbbell_chart(
    df: pd.DataFrame,
    x: str = "category",
    y: str = "value",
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
    date_format: str = "%b %Y",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    sort: DumbbellSort = "input",
    zero: bool = False,
    show_labels: bool = False,
    label_mode: LabelMode = "values",
    point_size: int | Mapping[str, int] = 100,
    point_shape: DumbbellShape | str | Mapping[str, DumbbellShape | str] = "circle",
    line_between: tuple[str, str] | None = None,
    line_color: LineColor = "neutral",
    line_width: float = _LINE_WIDTH,
    show_legend: bool = True,
    legend_position: DumbbellLegendPosition = "top",
    legend_highlight: bool = True,
    orientation: Orientation = "horizontal",
    palette: Palette | None = None,
    reverse_palette: bool = False,
    diverging: bool = False,
    icons: Mapping[str, str] | None = None,
    icon_size: int = 18,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Dumbbell (Cleveland dot plot): compares two numeric values within each category, e.g. the
    yield of each barley variety in 1931 and in 1932.

    Each category is a row with one dot per series, colored with the theme's categorical
    palette (it is not a traffic light: the color only tells the series apart), and a line
    from the lowest value to the highest (gray, or in the color of the series with
    `line_color`). Hovering over a row highlights it and the tooltip gives the value of each
    series and the difference. Zoom/pan only on the value axis (the category one is
    discrete).

    Designed for two series; with more (e.g. men, total and women, or the minimum, the
    percentiles and the maximum, already computed in pandas), each row has one dot per series
    and the line goes from the lowest to the highest, or between the two in `line_between`.

    Sample data (long format; for wide data, core.to_long)::

        | variety   | year | yield |
        | Glabron   | 1931 | 37.3  |
        | Glabron   | 1932 | 29.4  |
        | Manchuria | 1931 | 34.2  |

    Parameters
    ----------
    df : DataFrame in long format (one row per category and series). It is not modified.
    x : column with the categories (one row per value; vertical axis in horizontal charts,
        horizontal axis in vertical ones). The order is the order of appearance in `df` (top
        to bottom, or left to right) unless another one is set with `sort`. If it holds
        dates, it is converted to text with `date_format`.
    y : numeric column with the value of each dot. Repeated rows (same category and series)
        are added up. Rows with NaN in `x`, `y` or `series` are dropped; if a category is
        left with a single dot, it is drawn without a line.
    series : column with the subgroup of each dot (e.g. the year). The order of the series
        (colors, legend and the subtraction of the difference) is the order of appearance in
        `df`.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. In horizontal charts, ~25 px per category is comfortable.
    title : chart title (None = no title).
    x_title : title of the category axis (column `x`), wherever the orientation places it.
        None = no title.
    y_title : title of the value axis. None = no title.
    value_format : d3 format of the values in the tooltip and the labels.
    axis_format : d3 format of the value axis tick labels (e.g. "$.2s" -> $1.5k).
        None = Vega's automatic format.
    show_value_axis : shows the tick labels (numbers) of the value axis: the x axis in
        horizontal charts, the y axis in vertical ones. False hides them along with the axis
        title; useful with show_labels.
    show_grid : shows the grid lines of the value axis.
    date_format : strftime format used to show `x` when it holds dates. The selection event
        returns that text (e.g. "Oct 2026").
    tooltip_fields : extra columns in the tooltip (first value of each category).
    selection_name : name of the click selection (per row, field `x`). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. None = no selection.
    zoom : mouse wheel zoom on the value axis (double click resets it).
    pan : drag to move along the value axis (double click resets it).
    sort : order of the categories.
        "input": the order of appearance in `df`.
        "difference": by the difference (see `line_between`), from highest to lowest.
        "first" / "last": by the value of the first / last series, from highest to lowest.
        "From highest to lowest" is top to bottom in horizontal charts and left to right in
        vertical ones. Categories without that value go at the end.
    zero : includes 0 on the value axis. False by default: in a dot plot what matters is the
        distance between the dots, not their length from 0 (there are no bars), and without
        0 the differences are easier to see.
    show_labels : writes labels next to the dots, on the outside of the row (which labels,
        according to `label_mode`).
    label_mode : what `show_labels` writes.
        "values": the value of the dots at the ends of each row: the lowest to the left (or
        below) and the highest to the right (or above). With more than two series, the dots
        in between get no label.
        "difference": only the signed difference (e.g. "+110", "−45"), next to the dot of the
        second series of the pair (see `line_between`) and in its color. It needs at least
        two series.
    point_size : area of the dots in px² (100 ≈ 11 px in diameter). A dict {series: area}
        gives each series its own size (the missing ones, 100), e.g. a smaller dot for the
        total.
    point_shape : shape of the dots. One for all, or a dict {series: shape} (the missing ones,
        "circle"); with a dict, the legend shows the shape of each series. Each shape can be:
        one of Vega's ("circle", "square", "diamond", "triangle-up"...);
        "tick": a short bar perpendicular to the line (better with point_size ~250);
        a Material Symbols icon by name ("man", ":material/flight:", see
        core.icons.ICON_NAMES) or the text of its SVG (from fonts.google.com/icons), drawn as
        a silhouette in the color of its series;
        an SVG path in the box from -1 to 1 (Vega's `shape`, e.g. "M-1,0L1,0").
    line_between : (series_a, series_b): the line joins only those two series, and the
        difference (tooltip, sort="difference", label_mode="difference") is b - a.
        None = the line goes from the lowest to the highest of each row and the difference is
        the last series minus the first. Useful with more than two series, e.g. the line
        between men and women and the total as one more dot.
    line_color : color of the line.
        "neutral": gray (default).
        "direction": the color of the series at its highest end: with two series, that of the
        second one if the row increases (b > a) and that of the first one if it decreases.
        "gradient": a gradient from the color of the series at one end to that of the other
        (with `diverging`, going through the central color of the palette).
        With the colors of the series, the line is slightly translucent so it doesn't compete
        with the dots.
    line_width : thickness of the line in px. With "direction" or "gradient", a thick line
        (5-8 px) shows the color better.
    show_legend : shows which color (and shape) each series is.
    legend_position : where the legend goes.
        "top" (default), "bottom", "left" or "right": Vega's legend, on that side.
        "inline": the name of each series written above its dot in the first row (or to the
        right, in vertical charts), in its color; it takes less room and is read without
        looking back and forth. With `diverging` it is always "inline".
    legend_highlight : clicking the legend highlights that series and dims the others
        (shift+click for several; double click clears). Only with `show_legend` and
        without "inline" (nor `diverging`).
    orientation : "horizontal" (default, the classic Cleveland dot plot: categories on the
        vertical axis, better with long names or many categories) or "vertical".
    palette : custom colors instead of the theme's palette: a Vega scheme by name
        ("tableau10", "set2", "dark2"... or, with `diverging`, a diverging one such as
        "redblue") or a list of CSS colors, one per series in the order of `series` (cycling
        if there are more; with `diverging`, from one end to the other and Vega interpolates
        between them). A custom palette looks the same in Streamlit's light and dark modes.
        None = the theme's (in Streamlit, the one in config.toml).
        A dict {series: color} sets the color of each series, whatever their order (the
        missing ones, in gray). It doesn't support `diverging`.
    reverse_palette : reverses the order of the colors (of the custom palette or the
        theme's).
    diverging : colors from the theme's diverging palette (or from `palette`): the first
        series at one end, the last one at the other and the rest in between (with three
        series, the middle one in the neutral color at the center, e.g. a total between men
        and women). For two opposite poles (winter / summer, for / against). The legend
        becomes "inline" (a diverging scale has no symbol legend) and there is no
        legend_highlight.
    icons : one icon or flag per category, {category: icon}, between its label and the data
        area. Categories are compared as text (with dates, the text from `date_format`); the
        missing ones get no icon. Each icon can be:
        an image URL (e.g. a flag from https://allsvgicons.com/pack/flag/:
        "https://i.allsvgicons.com/flag/de-4x3.svg"), a data URI, the path of an image file
        or the text of an SVG, drawn with their own colors;
        a Material Symbols icon by name ("home", ":material/flight:") or an SVG path
        ("M..."), drawn as a gray silhouette.
        Images from a URL are loaded by the browser: exporting with save_image needs a
        connection; a file or an SVG is embedded in the spec.
    icon_size : side of the icons in px (images keep their aspect ratio).
    ref_lines : reference lines on the value axis (list of core.RefLine or dicts with its
        fields): a fixed value (a target) or a statistic of all the dots or of one series
        (RefLine.series, which takes its color). They always go on the value axis (vertical
        in horizontal charts), whatever RefLine.axis is, with their text outside the data area
        (inside with zoom/pan, which clips it).
    ref_bands : shaded ranges behind the dots (list of core.RefBand or dicts with its fields):
        of values (axis="y", the default: a target range) or of categories (axis="x"), whatever the
        orientation. A band on a category that isn't in the chart isn't drawn. Their text goes
        outside the data area (inside with zoom/pan). See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with the
        category in `x` and the value in `y`, whatever the orientation. With Note.series, in the
        color of that series. Without Note.position, a note on one of the ends of the line goes
        away from it (after its label) and one in between, to its side. A note on a category that
        isn't in the chart isn't drawn. See core.Note.
    """
    _check_choice("sort", sort, get_args(DumbbellSort))
    _check_choice("line_color", line_color, get_args(LineColor))
    check_legend_position("dumbbell_chart", legend_position, extra=("inline",))
    _check_choice("label_mode", label_mode, get_args(LabelMode))
    if diverging and isinstance(palette, Mapping):
        raise ValueError("dumbbell_chart: a palette dict {series: color} does not work "
                         "with diverging=True; pass a list of colors or a scheme name.")
    palette_scale(palette, diverging=diverging)  # validates the palette before preparing data
    category_icons = parse_icons(icons, "dumbbell_chart")
    data, order, series_order = b.prepare_long(df, x, y, series, date_format)
    data[x] = data[x].astype(str)
    order = [str(o) for o in order]
    pair = _pair(line_between, series_order)
    sizes = _per_series(point_size, series_order, _DEFAULT_SIZE, "point_size")
    shapes = _per_series(point_shape, series_order, "circle", "point_shape")
    shapes = {s: _shape(v, orientation) for s, v in shapes.items()}

    # Color: a series name on the categorical scale, or its position on the diverging one
    data[_INDEX] = data[b.SERIES].map({s: i for i, s in enumerate(series_order)})
    keys = {s: (float(i) if diverging else s) for i, s in enumerate(series_order)}
    rows = _rows(data, x, y, order, series_order, pair, keys,
                 pair if line_between is not None else None)
    order = _sort(rows, x, sort, len(series_order))
    data[_SIDE] = _label_side(data, x, y)

    differences = label_mode == "difference" and pair is not None
    label_format = _signed(value_format) if differences else value_format
    label_values = rows[_DIFF] if differences else data[y]
    fixed = [float(value) for value in (
        *(line.value for line in as_list(ref_lines, RefLine)),
        *(limit for band in as_list(ref_bands, RefBand) if band.axis != "x"
          for limit in (band.start, band.end)),
        *(note.y for note in on_categories(as_list(notes, Note), order,
                                           b.category_label(df[x], date_format))),
    ) if _is_number(value)]
    low, high = _domain(
        pd.concat([data[y], pd.Series(fixed, dtype=float)]), zero,
        show_labels, label_values, label_format, orientation, width, height,
    )
    reach = _STRIP_REACH * (high - low)
    rows[b.YMIN], rows[b.YMAX] = low - reach, high + reach
    if tooltip_fields:
        rows = b.merge_tooltip_fields(rows, df, x, tooltip_fields, date_format)

    def category_enc(field: str, fix_order: bool = True) -> alt.X | alt.Y:
        encoding = b.category_encoding(field, order, x_title, orientation, fix_order=fix_order)
        if not category_icons:
            return encoding
        # Room for the icons between the labels and the data area
        axis = encoding.to_dict().get("axis") or {}
        return encoding.axis(**axis, labelPadding=_ICON_GAP + icon_size + _ICON_LABEL_GAP)

    value_channel = "x" if orientation == "horizontal" else "y"
    inline = show_legend and (legend_position == "inline" or diverging)
    with_legend = show_legend and not inline
    hover, click, legend = b.selections(x, series, selection_name,
                                        legend_highlight and with_legend)
    scales = scale_selection(zoom, pan, encodings=[value_channel])
    clip = zoom or pan

    def encode(value, value2: str | None = None) -> dict:
        return b.bar_encoding(orientation, category=category, value=value, value2=value2)

    radius = np.sqrt(max(sizes.values(), default=_DEFAULT_SIZE)) / 2
    label_gap = int(radius) + 4  # from the center of the dot to the text
    row_notes = b.bar_notes(
        notes, df, x, order, orientation, date_format, (low, high),
        labels=_end_labels(data, rows, x, y, differences, label_format, orientation, int(radius))
        if show_labels and (differences or label_mode == "values") else None,
        spans={c: (ys.min(), ys.max()) for c, ys in data.groupby(x)[y]},
    )
    value_scale = b.label_scale(orientation, notes=row_notes) or alt.Scale()
    value_scale.domain, value_scale.nice, value_scale.zero = [low, high], False, False

    def value_enc(field: str):
        return b.value_encoding(
            field, y_title, axis_format, orientation, scale=value_scale,
            show_axis=show_value_axis, show_grid=show_grid,
        )

    scale_kwargs = _color_scale(palette, reverse_palette, diverging, series_order)
    color_type = "Q" if diverging else "N"
    varied_shapes = len(set(shapes.values())) > 1 or isinstance(point_shape, Mapping)
    center = _center(series_order) if diverging else None

    # 1. Bands and reference lines (below everything; the texts and the notes, above the dots)
    marks = b.annotations(
        "dumbbell_chart", df, x, order, category_enc, value_enc, orientation,
        ref_lines=ref_lines, ref_bands=ref_bands, notes=row_notes, values=data[y],
        value_format=value_format, date_format=date_format, gap=b.PADDING,
        groups=data[b.SERIES],
        colors={s: theme.NEUTRAL if diverging and k == center else theme.scale_color(k)
                for s, k in keys.items()},
        clip=clip,
    )
    category = category_enc(x, marks.fix_order)
    layers = [*marks.bands, *marks.rules]
    legend_offset = marks.legend_offset(legend_position)
    color = _centered(_INDEX, center, alt.Color(
        f"{_INDEX if diverging else b.SERIES}:{color_type}", title=None,
        scale=alt.Scale(**scale_kwargs),
        legend=_legend(with_legend, legend_position, varied_shapes and not diverging,
                       legend_offset),
    ))

    # 2. Line of each row (below the dots). The legend is per series, not per row
    line_opacity = b.bar_opacity(hover, click, None)
    layers.append(_line_layer(rows, encode, line_color, line_width, orientation,
                              diverging, center, color_type, scale_kwargs, line_opacity,
                              clip))

    # 3. Dots: one per series. They carry the value axis, with the domain computed here.
    opacity = b.bar_opacity(hover, click, legend)
    point_enc = {"color": color, "opacity": opacity, **encode(value_enc(y))}
    if varied_shapes:
        point_enc["shape"] = alt.Shape(
            f"{b.SERIES}:N", title=None,
            scale=alt.Scale(domain=series_order, range=[shapes[s] for s in series_order]),
            legend=_legend(with_legend, legend_position, True, legend_offset),
        )
    if isinstance(point_size, Mapping):
        point_enc["size"] = alt.Size(
            f"{b.SERIES}:N", legend=None,
            scale=alt.Scale(type="ordinal", domain=series_order,
                            range=[sizes[s] for s in series_order]),
        )
    single_shape = next(iter(shapes.values()), "circle")
    points = alt.Chart(data).mark_point(
        filled=True, clip=True,
        **({} if isinstance(point_size, Mapping) else {"size": point_size}),
        **({} if varied_shapes else {"shape": single_shape}),
    ).encode(**point_enc)
    layers.append(add_params(points, legend, scales))

    # 4. Labels: in the color of their series (the color scale, like the dots)
    if show_labels:
        if differences:
            layers += _difference_labels(rows, encode, orientation, label_gap, label_format,
                                         color_type, scale_kwargs, center, opacity)
        elif label_mode == "values":
            labels = alt.Chart(data).encode(
                text=alt.Text(f"{y}:Q", format=value_format),
                color=color, opacity=opacity, **encode(f"{y}:Q"),
            )
            # Two layers because the position (dx / dy + align) can't depend on datum
            for side, position in _label_positions(orientation, label_gap).items():
                layers.append(
                    labels.transform_filter(alt.datum[_SIDE] == side)
                    .mark_text(fontSize=11, clip=True, **position)
                )
    if inline:
        layers.append(_series_names(data, x, y, order, encode, color, orientation,
                                    radius + _NAME_GAP))
    layers += marks.texts + marks.notes + marks.series_notes

    # 5. Category icons, outside the data area, next to their labels
    layers += _icon_layers(category_icons, order, x, category, orientation, icon_size)

    tooltip = [alt.Tooltip(f"{x}:N", title=x_title or x)] + [
        alt.Tooltip(f"{b.value_col(i)}:Q", title=str(s), format=value_format)
        for i, s in enumerate(series_order)
    ]
    if len(series_order) == 2 or line_between is not None:
        tooltip.append(alt.Tooltip(f"{_DIFF}:Q", title="Difference", format=value_format))
    layers.append(
        b.hover_layer(rows, category, build_tooltip(tooltip, tooltip_fields), hover, click,
                      orientation, clip=True)
    )

    return finalize(alt.layer(*layers), width=width, height=height, title=title)


# ---------- Validation ----------

def _check_choice(name: str, value: object, choices: tuple) -> None:
    if value not in choices:
        options = ", ".join(repr(c) for c in choices)
        raise ValueError(f"dumbbell_chart: {name} must be one of {options}; "
                         f"got {value!r}.")


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def _pair(line_between: tuple[str, str] | None, series_order: list) -> tuple | None:
    """
    The two series of the line and of the difference (b - a): `line_between` or the first and
    the last. None if there are fewer than two series.
    """
    if line_between is None:
        return (series_order[0], series_order[-1]) if len(series_order) >= 2 else None
    if isinstance(line_between, str) or len(line_between) != 2:
        raise ValueError("dumbbell_chart: line_between must be a pair of series, e.g. "
                         f"('Male', 'Female'); got {line_between!r}.")
    a, b_ = (str(s) for s in line_between)
    if a == b_:
        raise ValueError(f"dumbbell_chart: line_between needs two different series; "
                         f"got {line_between!r}.")
    missing = [s for s in (a, b_) if s not in series_order]
    if missing and series_order:
        raise ValueError(f"dumbbell_chart: line_between has series not in the data: "
                         f"{missing}; the series are {series_order}.")
    return None if missing else (a, b_)


def _per_series(value, series_order: list, default, name: str) -> dict:
    """{series: value} of a parameter that accepts one value or a dict per series."""
    if not isinstance(value, Mapping):
        return {s: value for s in series_order} if series_order else {"": value}
    mapped = {str(k): v for k, v in value.items()}
    if name == "point_size":
        bad = {k: v for k, v in mapped.items() if not _is_number(v) or v <= 0}
        if bad:
            raise ValueError(f"dumbbell_chart: point_size values must be numbers > 0; "
                             f"got {bad}.")
    return {s: mapped.get(str(s), default) for s in series_order}


def _shape(shape: str, orientation: Orientation) -> str:
    """Vega shape of a point_shape value (name, "tick", icon or path)."""
    if not isinstance(shape, str) or not shape.strip():
        raise ValueError(f"dumbbell_chart: point_shape must be a shape name, an icon or "
                         f"an SVG path; got {shape!r}.")
    shape = shape.strip()
    if shape == "tick":
        return _TICK[orientation]
    if shape in _VEGA_SHAPES:
        return shape
    name = shape.removeprefix(":material/").removesuffix(":")
    if name in ICON_NAMES or shape.startswith(":material/") or "<svg" in shape.lower():
        return icon_path(shape)
    if shape[0] in "Mm":  # Vega path, in the box from -1 to 1
        return shape
    raise ValueError(
        f"dumbbell_chart: unknown point_shape {shape!r}. Use one of "
        f"{list(get_args(DumbbellShape))}, a Material Symbols icon such as 'man' (see "
        "core.icons.ICON_NAMES), SVG markup or an SVG path."
    )


def _signed(fmt: str) -> str:
    """d3 format with a sign on the positives too (",.0f" -> "+,.0f")."""
    fill, sign, rest = re.match(r"^((?:.?[<>=^])?)([-+( ]?)(.*)$", fmt).groups()
    return fmt if sign else f"{fill}+{rest}"


# ---------- Data ----------

def _rows(
    data: pd.DataFrame,
    x: str,
    y: str,
    order: list,
    series_order: list,
    pair: tuple | None,
    keys: dict,
    line_pair: tuple | None = None,
) -> pd.DataFrame:
    """
    One row per category: value of each series (_gph_v0, _gph_v1...; NaN if missing), ends of
    the line with the series (its color key) of each one, difference between the two series of
    the pair and the dot of the second one (for the difference label).

    line_pair = the two series of line_between: the line goes only between them (no line if
    one is missing). None = from the lowest to the highest of all the series.
    """
    wide = data.pivot(index=x, columns=b.SERIES, values=y)
    wide = wide.reindex(index=order, columns=series_order)
    rows = pd.DataFrame({x: pd.Series(order, dtype=object)})  # text even if it is empty
    for i, s in enumerate(series_order):
        rows[b.value_col(i)] = wide[s].to_numpy()

    # Line: from the lowest to the highest of all the series, or between the two in line_between
    line = wide if line_pair is None else wide[list(line_pair)]
    if line_pair is not None:
        line = line.where(line.notna().all(axis=1))  # both or nothing
    values = line.to_numpy(dtype=float).reshape(len(order), len(line.columns))
    columns = list(line.columns)
    has = ~np.isnan(values).all(axis=1) if columns else np.zeros(len(order), bool)
    lo_i, hi_i = np.zeros(len(order), int), np.zeros(len(order), int)
    lo_v, hi_v = np.full(len(order), np.nan), np.full(len(order), np.nan)
    if has.any():
        lo_i[has] = np.nanargmin(values[has], axis=1)
        hi_i[has] = np.nanargmax(values[has], axis=1)
        lo_v[has] = np.nanmin(values[has], axis=1)
        hi_v[has] = np.nanmax(values[has], axis=1)
    rows[_LO], rows[_HI] = lo_v, hi_v
    rows[_LO_KEY] = [keys[columns[i]] if h else None for i, h in zip(lo_i, has)]
    rows[_HI_KEY] = [keys[columns[i]] if h else None for i, h in zip(hi_i, has)]

    if pair is not None:
        a, b_ = wide[pair[0]], wide[pair[1]]
        rows[_DIFF] = (b_ - a).to_numpy()
        rows[_END] = b_.to_numpy()
        rows[_END_KEY] = keys[pair[1]]
        rows[_DIFF_SIDE] = np.where((b_ >= a).to_numpy(), "high", "low")
    else:
        rows[_DIFF] = rows[_END] = np.nan
        rows[_END_KEY] = None
        rows[_DIFF_SIDE] = ""
    return rows


def _sort(rows: pd.DataFrame, x: str, sort: DumbbellSort, n_series: int) -> list:
    """Order of the categories by `sort` (from highest to lowest; without a value, at the end)."""
    if sort == "input" or not len(rows):
        return rows[x].tolist()
    keys = {
        "difference": _DIFF,
        "first": b.value_col(0),
        "last": b.value_col(max(n_series - 1, 0)),
    }
    if keys[sort] not in rows:  # no series
        return rows[x].tolist()
    ranked = rows.sort_values(keys[sort], ascending=False, kind="stable", na_position="last")
    return ranked[x].tolist()


def _label_side(data: pd.DataFrame, x: str, y: str) -> pd.Series:
    """
    "low" for the lowest dot of each category, "high" for the highest and "" for the ones in
    between. If a category has a single dot, it is "high". With equal values, the first one in
    the order of the series is "low".
    """
    ranked = data.sort_values([x, y], kind="stable")
    position = ranked.groupby(x, sort=False).cumcount()
    size = ranked.groupby(x, sort=False)[y].transform("size")
    side = np.select([position == size - 1, position == 0], ["high", "low"], default="")
    return pd.Series(side, index=ranked.index).reindex(data.index)


# ---------- Colors ----------

def _color_scale(
    palette: Palette | None, reverse: bool, diverging: bool, series_order: list,
) -> dict:
    """
    alt.Scale arguments for the color of the series: explicit domain (the order of the series;
    this way the color legend merges with the shape one) and the categorical palette, or with
    `diverging` a continuous scale over the position of each series (0 ... n-1) with the
    center in the middle.
    """
    if diverging:
        top = max(len(series_order) - 1, 1)
        return {"domain": [0, top], "domainMid": top / 2,
                **palette_scale(palette, diverging=True, reverse=reverse)}
    kwargs = palette_scale(palette, diverging=False, reverse=reverse, domain=series_order)
    if series_order:
        kwargs.setdefault("domain", series_order)
    return kwargs


def _legend(
    show: bool, position: str, shapes: bool, offset: float | None = None,
) -> alt.Legend | None:
    """
    Legend on one side; with shapes per series, each symbol has its own. `offset`: px from the data
    area (Annotations.legend_offset); None = Vega's.
    """
    if not show:
        return None
    return alt.Legend(orient=position, **({} if shapes else {"symbolType": "circle"}),
                      **({} if offset is None else {"offset": offset}))


def _center(series_order: list) -> float | None:
    """
    Position of the series at the center of the diverging palette (with an odd number of
    series, at least 3); None if there is none right at the center.
    """
    n = len(series_order)
    return (n - 1) / 2 if n >= 3 and n % 2 else None


def _centered(field: str, center: float | None, color):
    """
    The color `color`, except for the series at the center of the diverging palette, in gray
    (NEUTRAL): the center of a diverging palette is almost white (or almost black in dark
    mode) and a dot or a text in that color wouldn't be visible.
    """
    if center is None:
        return color
    return alt.condition(alt.datum[field] == center, alt.value(theme.NEUTRAL), color)


def _key_color(
    field: str, color_type: str, scale_kwargs: dict, center: float | None = None,
):
    """Color of another layer from a column with the key of a series (same scale)."""
    return _centered(field, center, alt.Color(f"{field}:{color_type}", legend=None,
                                              scale=alt.Scale(**scale_kwargs)))


def _gradient(
    orientation: Orientation, diverging: bool, center: float | None,
) -> alt.ExprRef:
    """
    Gradient from the color of the series at the lowest end (_gph_lo_key) to that of the highest
    (_gph_hi_key), read from the `color` scale in Vega (it follows the Streamlit theme). It goes
    from the lowest to the highest value: left to right in horizontal charts, bottom to top in
    vertical ones. With `diverging`, the middle of the gradient is gray, and so is the center
    series (`center`: its position, or None with an even number of series).
    """
    neutral = f"'{theme.NEUTRAL}'"

    def color(key: str) -> str:
        if center is None:
            return f"scale('color', {key})"
        return f"({key} === {center:g} ? {neutral} : scale('color', {key}))"

    def stop(offset: float, value: str) -> str:
        return f"{{offset: {offset}, color: {value}}}"

    lo, hi = f"datum.{_LO_KEY}", f"datum.{_HI_KEY}"
    stops = [stop(0, color(lo))]
    if diverging:
        stops.append(stop(0.5, neutral))
    stops.append(stop(1, color(hi)))
    direction = ("x1: 0, x2: 1, y1: 0, y2: 0" if orientation == "horizontal"
                 else "x1: 0, x2: 0, y1: 1, y2: 0")
    return alt.ExprRef(
        f"{{gradient: 'linear', {direction}, stops: [{', '.join(stops)}]}}"
    )


# ---------- Layers ----------

def _line_layer(
    rows: pd.DataFrame,
    encode,
    line_color: LineColor,
    line_width: float,
    orientation: Orientation,
    diverging: bool,
    center: float | None,
    color_type: str,
    scale_kwargs: dict,
    opacity,
    clip: bool,
) -> alt.Chart:
    """
    Line of each row: a rule, gray or in the color of the series at its highest end, or a thin
    bar with a gradient (a horizontal rule is 0 px high and Vega doesn't draw a gradient on it
    in SVG).
    """
    span = encode(f"{_LO}:Q", f"{_HI}:Q")
    extra = {"clip": True} if clip else {}
    if line_color == "gradient":
        thickness = {"height" if orientation == "horizontal" else "width": line_width}
        return alt.Chart(rows).mark_bar(
            fill=_gradient(orientation, diverging, center), fillOpacity=_LINE_ALPHA,
            **thickness, **extra,
        ).encode(opacity=opacity, **span)
    if line_color == "direction":
        return alt.Chart(rows).mark_rule(
            strokeWidth=line_width, strokeOpacity=_LINE_ALPHA, **extra,
        ).encode(color=_key_color(_HI_KEY, color_type, scale_kwargs, center),
                 opacity=opacity, **span)
    return alt.Chart(rows).mark_rule(
        color=theme.NEUTRAL, strokeWidth=line_width, **extra,
    ).encode(opacity=opacity, **span)


def _label_positions(orientation: Orientation, gap: int) -> dict:
    """Position of the labels on the outside of the dots at the ends."""
    if orientation == "horizontal":
        return {
            "low": {"dx": -gap, "align": "right"},
            "high": {"dx": gap, "align": "left"},
        }
    return {
        "low": {"dy": gap, "baseline": "top"},
        "high": {"dy": -gap, "baseline": "bottom"},
    }


def _end_labels(
    data: pd.DataFrame, rows: pd.DataFrame, x: str, y: str, differences: bool,
    label_format: str, orientation: Orientation, radius: int,
) -> dict:
    """Labels of each category, for the notes on its dots (labels of b.bar_notes)."""
    if differences:
        shown = rows[rows[_DIFF].notna()]
        return b.bar_labels(shown[x], shown[_END], shown[_DIFF], label_format, orientation, radius)
    labels = {}
    shown = data[data[_SIDE] != ""]
    for category, value in zip(shown[x], shown[y]):
        px = b.label_px([value], label_format, orientation, radius)
        labels.setdefault(category, []).append((value, px))
    return labels


def _difference_labels(
    rows: pd.DataFrame,
    encode,
    orientation: Orientation,
    gap: int,
    label_format: str,
    color_type: str,
    scale_kwargs: dict,
    center: float | None,
    opacity,
) -> list[alt.Chart]:
    """The signed difference next to the dot of the second series of the pair, on the outside."""
    labels = alt.Chart(rows[rows[_DIFF].notna()]).encode(
        text=alt.Text(f"{_DIFF}:Q", format=label_format),
        color=_key_color(_END_KEY, color_type, scale_kwargs, center),
        opacity=opacity, **encode(f"{_END}:Q"),
    )
    return [
        labels.transform_filter(alt.datum[_DIFF_SIDE] == side)
        .mark_text(fontSize=11, clip=True, **position)
        for side, position in _label_positions(orientation, gap).items()
    ]


def _series_names(
    data: pd.DataFrame, x: str, y: str, order: list, encode, color: alt.Color,
    orientation: Orientation, gap: float,
) -> alt.Chart:
    """
    "Inline" legend: the name of each series above its dot in the first row where it appears
    (to the right, in vertical charts), in the color of the series.
    """
    rank = {c: i for i, c in enumerate(order)}
    names = (data.assign(_gph_rank=data[x].map(rank))
             .sort_values("_gph_rank", kind="stable")
             .drop_duplicates(subset=b.SERIES))
    position = ({"dy": -gap, "baseline": "bottom"} if orientation == "horizontal"
                else {"dx": gap, "align": "left"})
    return alt.Chart(names.drop(columns="_gph_rank")).mark_text(
        fontSize=11, fontWeight="bold", **position,
    ).encode(text=f"{b.SERIES}:N", color=color,
             **encode(f"{y}:Q"))


def _icon_layers(
    icons: dict[str, tuple[str, str]],
    order: list,
    x: str,
    category: alt.X | alt.Y,
    orientation: Orientation,
    icon_size: int,
) -> list[alt.Chart]:
    """
    Category icons between their label and the data area (the axis leaves room with
    labelPadding). Images with their own colors; silhouettes in gray, one layer per icon (a
    shape encoding would share the scale with that of the series).
    """
    present = [c for c in order if c in icons]
    if not present:
        return []
    offset = _ICON_GAP + icon_size / 2
    if orientation == "horizontal":
        position = {"x": alt.value(-offset)}
    else:
        position = {"y": alt.value(alt.ExprRef(f"height + {offset:g}"))}
    cat = "y" if orientation == "horizontal" else "x"
    layers = []
    images = pd.DataFrame({x: [c for c in present if icons[c][0] == "image"]})
    images["_gph_icon_url"] = [icons[c][1] for c in images[x]]
    if len(images):
        layers.append(
            alt.Chart(images).mark_image(width=icon_size, height=icon_size)
            .encode(url="_gph_icon_url:N", **{cat: category}, **position)
        )
    shapes = [c for c in present if icons[c][0] == "shape"]
    for path in dict.fromkeys(icons[c][1] for c in shapes):
        chunk = pd.DataFrame({x: [c for c in shapes if icons[c][1] == path]})
        layers.append(
            alt.Chart(chunk).mark_point(
                shape=path, filled=True, strokeWidth=0, size=icon_size ** 2,
                color=theme.NEUTRAL,
            ).encode(**{cat: category}, **position)
        )
    return layers


def _domain(
    values: pd.Series,
    zero: bool,
    show_labels: bool,
    label_values: pd.Series,
    label_format: str,
    orientation: Orientation,
    width: ChartWidth,
    height: int,
) -> tuple[float, float]:
    """
    Domain of the value axis: the range of the data (with 0 if `zero`) plus a margin on each
    side so the dots don't touch the edge and, with labels, so they fit on the outside of the
    dots at the ends.

    It is computed here (and not by Vega's automatic domain) because the hover strip extends
    far beyond the data and, if it were part of the domain, it would squash the chart. With
    zoom/pan, Vega changes it on interaction.

    The text measures pixels and the axis data units: if the label takes a fraction f of the
    data area on each side, the range must grow to range / (1 - 2f).
    """
    values = values.dropna()
    if values.empty:
        return -1.0, 1.0
    low, high = float(values.min()), float(values.max())
    if zero:
        low, high = min(low, 0.0), max(high, 0.0)
    span = high - low or abs(high) or 1.0

    fraction = _PAD
    label_values = label_values.dropna()
    if show_labels and not label_values.empty:
        if orientation == "horizontal":
            chars = approx_text_len(float(label_values.abs().max()), label_format)
            axis_px = width if isinstance(width, int) else _ASSUMED_PX
            text_px = chars * _CHAR_PX + 14
        else:
            axis_px, text_px = height, _LINE_PX + 14
        fraction += text_px / max(axis_px, 1)
    fraction = min(fraction, 0.3)
    pad = (span / (1 - 2 * fraction) - span) / 2
    # With 0 requested and all the values of the same sign, 0 sits at the edge, no margin
    lo_pad = 0.0 if zero and low == 0 else pad
    hi_pad = 0.0 if zero and high == 0 else pad
    return low - lo_pad, high + hi_pad
