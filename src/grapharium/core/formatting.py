"""
Types shared by the chart parameters (they give autocompletion in the editor) and
format_value, which writes values with a d3 format from Python.
"""

import math
import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

import pandas as pd

# Most common d3 formats (the editor suggests them); any other d3 format works too.
# "$,.2f" -> $1,234.56 | "$,.0f" -> $1,235 | "$.2s" -> $1.2k
# ",.2f"  -> 1,234.56  | ",.0f"  -> 1,235  | ".1%"  -> 12.3%  | ".0%" -> 12%
ValueFormat = Literal["$,.2f", "$,.0f", "$.2s", ",.2f", ",.0f", ".1%", ".0%"]

# Vega-Lite point shapes (an SVG path as text works too).
PointShape = Literal[
    "circle", "square", "diamond", "cross", "triangle-up", "triangle-down", "stroke",
]

# Width of the chart: "container" fits the container; an int sets the width in px.
ChartWidth = int | Literal["container"]

# Orientation of bar charts: "vertical" = categories on the x axis;
# "horizontal" = categories on the y axis (better with long labels or many categories).
Orientation = Literal["vertical", "horizontal"]

# Stroke style of a line (the patterns are in core.theme.LINE_DASHES). A list of px
# [dash, gap, ...] works too.
LineDash = Literal["solid", "dashed", "dotted", "dashdot"]

# A chart's own color palette: the name of a Vega scheme ("blues", "viridis", "redblue"...
# the editor suggests them), a list of CSS colors from lowest to highest value or, on
# category scales, a dict {category: color}. The list of names is internal to Altair; if it
# ever moves, the type falls back to plain text (core.theme.palette_scale still validates it).
try:
    from altair.vegalite.v6.schema._typing import ColorScheme_T as ColorSchemeName
except ImportError:  # pragma: no cover
    ColorSchemeName = str
Palette = ColorSchemeName | list[str] | dict[str, str]

# SI prefixes of d3's "s" format (1.2k, 3.4M...), by exponent of 10
_SI_PREFIXES = {
    -24: "y", -21: "z", -18: "a", -15: "f", -12: "p", -9: "n", -6: "µ", -3: "m",
    0: "", 3: "k", 6: "M", 9: "G", 12: "T", 15: "P", 18: "E", 21: "Z", 24: "Y",
}
_MINUS = "−"  # d3 writes negatives with the typographic minus sign (−), not "-"


def format_value(value: float | None, fmt: str) -> str:
    """
    Writes `value` with the d3 format `fmt`, imitating it with Python's formatting, for text
    that is put together in pandas (e.g. "Mean: 1,234.56") and must look the same as the
    tooltip, which Vega formats.

    Covers the formats in ValueFormat and, in general, `[$][,][.precision][type]` with the
    types f, %, d, e, g and s (SI prefix: 1.2k), plus `~` (drops trailing zeros after the
    point). If the format can't be imitated it returns str(value). NaN or None -> "".
    """
    if value is None or pd.isna(value):
        return ""
    spec = fmt.replace("~", "").replace("$", "")
    fixed = re.fullmatch(r"(,?)(?:\.(\d+))?([f%d])", spec)
    try:
        if spec.endswith("s"):
            text = _si(float(value), spec[:-1])
        elif fixed:
            text = _fixed(float(value), *fixed.groups())
        else:
            text = format(float(value), spec)
    except (ValueError, TypeError, ArithmeticError):
        return str(value)
    if "~" in fmt and "." in text:
        number = re.match(r"-?[\d,]*\.?\d*", text).group()
        trimmed = number.rstrip("0").rstrip(".") if "." in number else number
        text = trimmed + text[len(number):]
    negative = text.startswith("-")
    text = text.lstrip("-")
    if negative and not re.search(r"[1-9]", text):  # -0.00 -> 0.00, like d3
        negative = False
    if "$" in fmt:
        text = "$" + text
    return (_MINUS if negative else "") + text


def _fixed(value: float, comma: str, precision: str | None, kind: str) -> str:
    """
    d3's f, % and d types with its rounding: ties go away from 0 (12.5 -> 13), whereas Python
    takes them to the even number (12.5 -> 12).
    """
    decimals = 0 if kind == "d" else int(precision or 6)  # d3: without precision, 6
    scaled = Decimal(value) * (100 if kind == "%" else 1)
    rounded = scaled.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    return format(rounded, f"{comma}.{decimals}f") + ("%" if kind == "%" else "")


def _si(value: float, spec: str) -> str:
    """d3's "s" format: `precision` significant digits and an SI prefix (k, M, G...)."""
    match = re.fullmatch(r",?(?:\.(\d+))?", spec)
    if not match:
        raise ValueError(f"unsupported SI format: {spec!r}")
    digits = max(1, int(match.group(1) or 6))  # d3: without precision, 6 digits
    rounded = float(f"{value:.{digits - 1}e}")  # round before choosing the prefix
    if rounded == 0:
        return f"{0:.{digits - 1}f}"
    exponent = min(24, max(-24, math.floor(math.log10(abs(rounded)) / 3) * 3))
    scaled = rounded / 10**exponent
    decimals = max(0, digits - 1 - math.floor(math.log10(abs(scaled))))
    return f"{scaled:.{decimals}f}{_SI_PREFIXES[exponent]}"
