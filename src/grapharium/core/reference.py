"""
Reference lines: fixed straight lines on an axis that give context to the data.

- On the x axis (vertical): an event that separates or explains trends (a crisis, a
  launch...).
- On the y axis (horizontal): a fixed value (target, limit) or a statistic of the data
  ("mean", "median", "min", "max"), of all of it or of a single series.

Each chart takes them as a list of RefLine and draws them with ref_line_layers, which is
told how to encode each axis so that the lines share scale and axis with the rest.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import altair as alt
import pandas as pd

from grapharium.core.formatting import LineDash, format_value
from grapharium.core import theme
from grapharium.core.theme import LINE_DASHES

AxisKind = Literal["T", "Q", "N"]  # kind of axis: dates, numbers or categories
RefStat = Literal["mean", "median", "min", "max"]
REF_STATS = ("mean", "median", "min", "max")

# Internal columns in the data of each line
_VALUE = "_gph_ref"
_TEXT = "_gph_ref_text"

_FONT_SIZE = 11
_ROW_HEIGHT = 14  # height of a row of text (px), to stagger the labels of the vertical lines


@dataclass(frozen=True)
class RefLine:
    """
    A reference line.

    value : where the line goes. On the y axis, a number or a statistic of the data ("mean",
        "median", "min", "max"). On the x axis, a value of the axis: a date ("2008-09-15" or
        pd.Timestamp), a number or a category; in charts where x is a numeric variable
        (scatter_chart), a statistic too.
    axis : "y" (horizontal line, the default) or "x" (vertical line).
    label : text next to the line (e.g. "Mean", "Lehman Brothers"). None = no text.
    show_value : adds the value of the line to the text ("Mean: 1,234.56"), in the chart's
        format (value_format on y, date_format for dates).
    color : CSS color of the line and its text. None = the theme's neutral gray, or the color
        of `series` if given. Prefer mid tones: they read well in light and dark mode.
    dash : stroke: "solid", "dashed" (the default), "dotted", "dashdot" or a list of px
        [dash, gap, ...].
    width : thickness in px.
    series : with a statistic, computes it only on that series (and takes its color).
        None = on all the data.

    Examples::

        RefLine("mean", label="Mean", show_value=True)
        RefLine(500, label="Target", color="#00A972", dash="solid")
        RefLine("2008-09-15", axis="x", label="Lehman Brothers")
        RefLine("median", series="GOOG", label="GOOG median")
    """

    value: Any
    axis: Literal["x", "y"] = "y"
    label: str | None = None
    show_value: bool = False
    color: str | None = None
    dash: LineDash | list[int] = "dashed"
    width: float = 1.5
    series: str | None = None


def ref_line_layers(
    lines: Sequence[RefLine | dict] | None,
    *,
    x_channel: Callable[[str], alt.X],
    y_channel: Callable[[str], alt.Y],
    x_kind: AxisKind,
    values: pd.Series,
    groups: pd.Series | None = None,
    series_colors: dict[Any, str | alt.ExprRef] | None = None,
    value_format: str = ",.2f",
    date_format: str = "%b %d, %Y",
    clip: bool = False,
    x_values: pd.Series | None = None,
    x_format: str | None = None,
    text_top: float = 0,
) -> tuple[list[alt.Chart], list[alt.Chart]]:
    """
    Layers of the reference lines: (rules, texts). They are separate so that the chart can put
    the rules below the data and the texts on top, without covering each other.

    lines : the lines (RefLine or a dict with the same fields). None or [] = none.
    x_channel / y_channel : build the encoding of a field on each axis, with the same title,
        axis and scale as the rest of the chart (otherwise Vega-Lite mixes titles or fails
        when merging the axes).
    x_kind : type of the x axis ("T", "Q" or "N"), to convert and write the values.
    values : values of the y axis, for the statistics.
    groups : series of each value (same index as `values`), for RefLine.series.
    series_colors : color of each series, for lines with `series` and no color of their own.
        Prefer core.theme.scale_color(series) to a hardcoded color: Vega reads it from the
        chart's color scale, so it matches the series even when Streamlit's theme changes the
        palette.
    value_format / date_format : format of the value in the text (y axis / dates).
    clip : clips the lines to the data area (with zoom/pan).
    x_values : values of the x axis (same index as `values`), to accept statistics in
        vertical lines too (e.g. in a scatter, where x is a numeric variable). None =
        statistics only work on the y axis.
    x_format : d3 format of the x value in the text when the x axis is numeric.
        None = short number ("1,234.5").
    text_top : distance (px) from the top edge of the data area at which the text of vertical
        lines starts. 0 = at the very top; more, when something else takes up the top part
        (e.g. the box of histogram_boxplot).

    A statistic without data (e.g. an empty DataFrame) draws nothing.
    """
    rules, texts = [], []
    stacked = 0  # texts of vertical lines already written (each one moves down a row)
    for line in lines or []:
        line = RefLine(**line) if isinstance(line, dict) else line
        value = _resolve(line, x_kind, values, groups, x_values)
        if value is None:
            continue
        text = _text(line, value, x_kind, value_format, date_format, x_format)
        color = line.color or (series_colors or {}).get(line.series) or theme.NEUTRAL
        dash = _dash(line.dash)

        data = pd.DataFrame({_VALUE: [value], _TEXT: [text]})
        encoding = {"x": x_channel(_VALUE)} if line.axis == "x" else {"y": y_channel(_VALUE)}
        base = alt.Chart(data).encode(**encoding)
        rules.append(base.mark_rule(
            color=color, strokeDash=dash, strokeWidth=line.width, clip=clip,
        ))
        if text:
            texts.append(base.mark_text(
                color=color, fontSize=_FONT_SIZE, clip=clip,
                **_text_position(line.axis, stacked, text_top),
            ).encode(text=alt.Text(f"{_TEXT}:N")))
            stacked += line.axis == "x"
    return rules, texts


def _resolve(
    line: RefLine,
    x_kind: AxisKind,
    values: pd.Series,
    groups: pd.Series | None,
    x_values: pd.Series | None = None,
) -> Any:
    """Position of the line on its axis (computes the statistic). None = don't draw it."""
    if line.axis not in ("x", "y"):
        raise ValueError(f"RefLine.axis must be 'x' or 'y', got {line.axis!r}")
    stat = line.value if isinstance(line.value, str) and line.value in REF_STATS else None

    if line.axis == "x":
        if stat and x_values is None:
            raise ValueError(f"RefLine: statistics like {stat!r} only apply to axis='y'")
        if stat:
            return _stat(line, stat, x_values, groups)
        if x_kind == "T":
            return pd.Timestamp(line.value)
        return float(line.value) if x_kind == "Q" else line.value

    if not stat:
        return float(line.value)
    return _stat(line, stat, values, groups)


def _stat(
    line: RefLine, stat: RefStat, values: pd.Series, groups: pd.Series | None,
) -> float | None:
    """Statistic of `values` (only of the line's series, if it has one). None = no data."""
    data = pd.to_numeric(values, errors="coerce")
    if line.series is not None:
        if groups is None or line.series not in set(groups):
            available = [] if groups is None else list(pd.unique(groups))
            raise ValueError(f"RefLine.series {line.series!r} not found in {available}")
        data = data[groups == line.series]
    result = getattr(data, stat)()
    return None if pd.isna(result) else float(result)


def _text(
    line: RefLine,
    value: Any,
    x_kind: AxisKind,
    value_format: str,
    date_format: str,
    x_format: str | None = None,
) -> str:
    """Text of the line: "label", "value" or "label: value" ("" = no text)."""
    if not line.show_value:
        return line.label or ""
    if line.axis == "y":
        shown = format_value(value, value_format)
    elif x_kind == "T":
        shown = value.strftime(date_format)
    elif x_kind == "Q":
        shown = format_value(value, x_format) if x_format else f"{value:,g}"
    else:
        shown = str(value)
    return f"{line.label}: {shown}" if line.label else shown


def _dash(dash: LineDash | list[int]) -> list[int]:
    """Vega strokeDash pattern for a named stroke or a list of px."""
    if isinstance(dash, str):
        if dash not in LINE_DASHES:
            raise ValueError(f"RefLine.dash must be one of {list(LINE_DASHES)} or a list "
                             f"of px, got {dash!r}")
        return LINE_DASHES[dash]
    return list(dash)


def _text_position(axis: str, row: int = 0, top: float = 0) -> dict:
    """
    Where the text goes: on a horizontal line, above it at the right end; on a vertical one,
    at the very top, to its right.

    row : number of vertical line texts written before. Each one moves down a row (like a
        staircase) so that two nearby lines (e.g. the mean and the median) don't write their
        text in the same place.
    top : px from the top edge where the text of a vertical line starts.
    """
    if axis == "y":
        return {"x": "width", "align": "right", "baseline": "bottom", "dy": -3}
    return {"y": top, "align": "left", "baseline": "top", "dx": 4,
            "dy": 2 + row * _ROW_HEIGHT}
