"""
Shared pieces of a classifier's curves by threshold (roc_curve_chart and
precision_recall_chart): the model's inputs (labels and scores) turned into one binary curve per
model or per class, and the drawing of two rates from 0 to 1 in a square chart with the legend
next to it, with its annotations (reference lines, bands and notes).

The functions receive `chart` (the name of the chart) to start the error messages with it.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    Note,
    RefBand,
    RefLine,
    as_list,
    format_value,
    note_layers,
    ref_band_layers,
    ref_line_layers,
    value_axis,
)
from grapharium.core.annotations import NotePosition, text_width
from grapharium.core.legend import LegendPosition, is_horizontal, legend_columns
from grapharium.core.reference import REF_STATS, ref_line_text

# Labels or scores: list, tuple, numpy array, or pandas Series, Index or DataFrame
ArrayLike = Sequence | np.ndarray | pd.Series | pd.Index | pd.DataFrame

INFINITY = "∞"  # threshold of the first point: no sample is predicted positive
UNDEFINED = "n/a"  # metric of a curve that can't be computed
TICK_COUNT = 5  # axis ticks: 0, 0.2, 0.4... (with more, Vega switches to 0.00, 0.10...)
# Legend at a side of the square (square=True): its width is estimated in Python from the
# longest text, because Vega doesn't expose the width of a legend in its expressions
LEGEND_GAP = 16  # gap (px) between the square and the legend
LEGEND_SYMBOL = 30  # stroke symbol and its separation from the text (px)
CHAR_WIDTH = 8  # width (px) per character of the legend text: generous (the font of
# Streamlit is wider than Vega's, and digits are wider than average)
LEGEND_LABEL_MAX = 260  # maximum width (px) of a legend text
LEGEND_SHARE = 0.45  # maximum share of the width for the legend (narrow containers)
# Space (px) reserved to the left of the square for the y axis: its numbers ("0.0"... or "100%")
# with their ticks, and its title. Generous: the axis must always stay inside the area (see
# Square)
AXIS_LABELS = 40
AXIS_TITLE = 22
# Texts of the reference lines and bands
_FONT_SIZE = 11
_ROW = 14  # height (px) of each row of texts at the bottom of the chart
_TEXT_GAP = 4  # px between a line (or the edge of a band) and its text
_NEAR = 0.01  # a note this close to a marked threshold is on it: usually rounded
_RATE_ERROR = 1e-9  # rounding error of a computed rate (1.0000000000000002)
# Internal columns of the texts of the bands
_AT, _TEXT = "_gph_band_at", "_gph_band_text"


@dataclass
class Curve:
    """A curve to draw: its name, the binary truth and the score of each sample."""

    name: str
    truth: np.ndarray  # float: 1 = positive class, 0 = not, NaN = no class
    score: np.ndarray  # float: higher = more positive


# ---------------------------------------------------------------- inputs -> curves


def parse_curves(
    y_true: ArrayLike,
    y_score: ArrayLike | Mapping[str, ArrayLike],
    pos_label,
    labels: ArrayLike | None,
    display_labels: Sequence[str] | None,
    chart: str,
) -> tuple[list[Curve], str]:
    """
    The curves to draw and the type of input: "binary" (one curve), "models" (dict, one per model)
    or "multiclass" (one per class, one against the rest).
    """
    actual = _as_labels(y_true, chart)
    classes = _classes(actual, labels, chart)
    names = _names(classes, display_labels, chart)

    if isinstance(y_score, Mapping):
        if not y_score:
            raise ValueError(f"{chart}: the y_score dict can't be empty.")
        curves = []
        for key, scores in y_score.items():
            score = _as_scores(scores, len(actual), f"y_score[{key!r}]", chart)
            if score.ndim == 2 and score.shape[1] != 2:
                raise ValueError(
                    f"{chart}: a dict of models is for binary classifiers; "
                    f"y_score[{key!r}] has {score.shape[1]} columns. For multiclass, "
                    "pass one model's predict_proba (one curve per class)."
                )
            positive = _positive(classes, pos_label, chart)
            curves.append(Curve(str(key), _is(actual, positive),
                                _binary_column(score, classes, positive, chart)))
        return curves, "models"

    score = _as_scores(y_score, len(actual), "y_score", chart)
    if score.ndim == 2 and score.shape[1] > 2:
        if pos_label is not None:
            raise ValueError(f"{chart}: pos_label is only for binary scores; "
                             "multiclass draws one curve per class.")
        if len(classes) != score.shape[1]:
            raise ValueError(
                f"{chart}: y_score has {score.shape[1]} columns but there are "
                f"{len(classes)} classes ({classes!r}). Pass labels=model.classes_ "
                "(the class of each column)."
            )
        curves = [
            Curve(str(name), _is(actual, c), score[:, i])
            for i, (c, name) in enumerate(zip(classes, names))
        ]
        return curves, "multiclass"

    positive = _positive(classes, pos_label, chart)
    name = names[classes.index(positive)] if positive in classes else positive
    curve = Curve(str(name), _is(actual, positive),
                  _binary_column(score, classes, positive, chart))
    return [curve], "binary"


def _as_labels(values: ArrayLike, chart: str) -> pd.Series:
    """
    Actual classes as a Series of objects (index 0..n-1, to pair them with the scores by position).
    One dimension only.
    """
    array = np.asarray(values, dtype=object)
    if array.ndim != 1:
        raise ValueError(f"{chart}: y_true must be one label per sample (1-D); "
                         f"got shape {array.shape}.")
    return pd.Series([_native(v) for v in array], dtype=object)


def _native(v):
    """numpy scalar -> Python type (the Vega-Lite spec is JSON)."""
    return v.item() if isinstance(v, np.generic) else v


def _as_scores(values: ArrayLike, n: int, name: str, chart: str) -> np.ndarray:
    """Scores as a float array of 1 or 2 dimensions, with one row per sample."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{chart}: {name} must be numeric scores.") from error
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim not in (1, 2):
        raise ValueError(f"{chart}: {name} must be 1-D or 2-D; got shape "
                         f"{array.shape}.")
    if len(array) != n:
        raise ValueError(f"{chart}: y_true and {name} must have the same "
                         f"length; got {n} and {len(array)}.")
    return array


def _classes(actual: pd.Series, labels: ArrayLike | None, chart: str) -> list:
    """Classes in the order of the columns of y_score: `labels` or those of y_true, sorted."""
    if labels is not None:
        classes = list(dict.fromkeys(_native(v) for v in np.asarray(labels, dtype=object)))
        if not classes:
            raise ValueError(f"{chart}: labels can't be empty.")
        return classes
    classes = list(dict.fromkeys(actual.dropna()))
    try:
        return sorted(classes)
    except TypeError:
        return classes


def _names(classes: list, display_labels: Sequence[str] | None, chart: str) -> list:
    """Name of each class (display_labels or the class itself)."""
    if display_labels is None:
        return classes
    names = list(display_labels)
    if len(names) != len(classes):
        raise ValueError(
            f"{chart}: display_labels must have one name per class "
            f"({len(classes)}: {classes!r}); got {len(names)}."
        )
    return names


def _positive(classes: list, pos_label, chart: str):
    """
    Positive class of a binary problem: pos_label or the highest of the sorted classes (column 1 of
    predict_proba). With more than two classes, it must be specified.
    """
    if pos_label is not None:
        return _native(pos_label)
    if len(classes) > 2:
        raise ValueError(
            f"{chart}: y_true has {len(classes)} classes; pass pos_label for a "
            "one-vs-rest curve, or the 2-D scores of all classes (predict_proba) for "
            "one curve per class."
        )
    return classes[-1] if classes else 1


def _binary_column(score: np.ndarray, classes: list, positive, chart: str) -> np.ndarray:
    """Score of the positive class: the 1-D array itself or its column in one with 2."""
    if score.ndim == 1:
        return score
    if positive not in classes or len(classes) != 2:
        raise ValueError(
            f"{chart}: can't tell which of the 2 y_score columns is the positive "
            f"class {positive!r} (classes: {classes!r}). Pass labels=model.classes_ or "
            "the positive column only (y_score[:, 1])."
        )
    return score[:, classes.index(positive)]


def _is(actual: pd.Series, positive) -> np.ndarray:
    """Binary truth (float to keep the NaN: samples without a class)."""
    truth = (actual == positive).to_numpy(dtype=float)
    return np.where(actual.isna().to_numpy(), np.nan, truth)


def ranked(curve: Curve) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Valid samples (with class and score) sorted from highest to lowest score, and the last index of
    each distinct score: that is where the TP and FP of each threshold are counted.
    """
    valid = ~(np.isnan(curve.truth) | np.isnan(curve.score))
    truth, score = curve.truth[valid].astype(bool), curve.score[valid]
    order = np.argsort(-score, kind="mergesort")
    truth, score = truth[order], score[order]
    last = np.r_[np.flatnonzero(np.diff(score)), truth.size - 1] if truth.size else \
        np.array([], dtype=int)
    return truth, score, last


def thresholds_columns(thresholds: np.ndarray, threshold_format: str) -> dict:
    """
    Threshold of each point for the click event (infinity doesn't fit in JSON: None) and its text
    for the tooltip.
    """
    finite = np.isfinite(thresholds)
    return {
        "threshold": [float(t) if f else None for t, f in zip(thresholds, finite)],
        "text": [format_value(t, threshold_format) if f else INFINITY
                 for t, f in zip(thresholds, finite)],
    }


def legend_label(name: str, value: float | None, show: bool, unnamed: bool,
                 value_format: str, metric: str) -> str:
    """Legend text: "name (AUC = 0.912)", "AUC = 0.912" or just the name."""
    if not show:
        return name
    text = UNDEFINED if value is None else format_value(value, value_format)
    return f"{metric} = {text}" if unnamed else f"{name} ({metric} = {text})"


# ---------------------------------------------------------------- drawing


class Square:
    """
    Position of the square chart in x, as Vega expressions (with width="container" the width isn't
    known until it is drawn). The block y axis + square + legend (or, with `legend_left`, legend +
    y axis + square) is centered in the width, like heatmap_chart; the side is the height, if it
    fits leaving `axis_room` px on the left for the y axis and `reserve` px for the legend (0 if it
    goes at the top or bottom: Vega makes room for it); otherwise, whatever is left (the chart comes
    out a bit taller than wide).

    - The y axis is moved (offset) to the edge of the square, but the square never starts before
      `axis_room`: the axis always stays inside the area. If it stuck out, Vega would subtract its
      width when computing that of the chart, which in turn moves the axis; that circular
      dependency isn't always resolved and the title came out clipped.
    - Only the width is trimmed: when the height was trimmed too, the vertical grid lines still
      took up the full height (Vega only trims the horizontal ones to the x range).
    """

    def __init__(self, reserve: float, axis_room: float, legend_left: bool = False):
        # In narrow containers the legend doesn't take more than LEGEND_SHARE of the width: its
        # texts are shortened with "…" (the tooltip gives the full name)
        self.reserve = f"min({reserve}, width * {LEGEND_SHARE})" if reserve else "0"
        self.side = f"max(0, min(width - {axis_room} - {self.reserve}, height))"
        # (width - block) / 2 + y axis, with block = axis_room + side + legend
        if legend_left:
            before = f"{axis_room} + {self.reserve}"
            self.left = f"max({before}, (width + {before} - {self.side}) / 2)"
            self.legend_x = f"{self.left} - {axis_room} - {self.reserve}"
        else:
            self.left = (f"max({axis_room}, "
                         f"(width + {axis_room} - {self.side} - {self.reserve}) / 2)")
            self.legend_x = f"{self.left} + {self.side} + {LEGEND_GAP}"
        self.right = f"{self.left} + {self.side}"

    @classmethod
    def build(cls, legend_texts: list[str], legend_position: LegendPosition | None,
              show_value_axis: bool, y_title: str | None) -> "Square":
        """
        Square that leaves room for the y axis and, at the sides, for the legend (its longest
        text). legend_position=None: no legend.
        """
        reserve = side_room(legend_texts, legend_position, LEGEND_SYMBOL)
        axis_room = (AXIS_LABELS + (AXIS_TITLE if y_title else 0)) if show_value_axis else 0
        return cls(reserve, axis_room, legend_position == "left")

    def legend(self, symbol: float) -> dict:
        """
        Arguments of alt.Legend for a legend at a side of the square, right next to it (in the
        reserved space). The text doesn't go past that space: if the font is wider than estimated,
        it is cut with "…" instead of leaving the chart. `symbol`: px of the symbol.
        """
        return dict(
            orient="none",
            labelLimit=alt.expr(f"max(0, {self.reserve} - {LEGEND_GAP + symbol})"),
            legendX=alt.expr(self.legend_x),
            legendY=0,
        )

    def fit(self, layers: Sequence[alt.Chart]) -> None:
        """
        Takes the reference lines and bands among `layers` to the edges of the square: what has no
        position in x (a horizontal line, the open side of a band, a text at the edge) goes from
        0 to the width of the chart, which is wider.
        """
        edges = {0: alt.expr(self.left), "width": alt.expr(self.right)}
        for layer in layers:
            mark, encoding = layer.mark._kwds, layer.encoding._kwds
            x, x2 = (encoding.get(key, alt.Undefined) for key in ("x", "x2"))
            if mark["type"] in ("rect", "rule") and x is alt.Undefined:
                encoding["x"], encoding["x2"] = alt.XValue(edges[0]), alt.X2Value(edges["width"])
            elif isinstance(x2, alt.X2Value):
                encoding["x2"] = alt.X2Value(edges[x2._kwds["value"]])
            elif mark["type"] == "text" and x is alt.Undefined:
                mark["x"] = edges[mark["x"]]


def side_room(texts: list[str], position: LegendPosition | None, symbol: float) -> float:
    """Width (px) to reserve for a legend at a side of the square: 0 in the other positions."""
    if position is None or is_horizontal(position):
        return 0
    return LEGEND_GAP + symbol + min(LEGEND_LABEL_MAX,
                                     CHAR_WIDTH * max((len(t) for t in texts), default=0))


def row_legend(texts: list[str], symbol: float, limit: float) -> dict:
    """
    Arguments of alt.Legend for a legend at the top or bottom: it wraps if it doesn't fit, and a
    text is cut if it is wider than the chart or than `limit` px. `symbol`: px of the symbol.
    """
    return dict(labelLimit=alt.expr(f"max(0, min({limit}, width - {symbol}))"),
                columns=legend_columns(texts, CHAR_WIDTH, symbol, limit))


def position(
    channel: str,
    field: str,
    title: str | None,
    axis_format: str | None,
    show_axis: bool,
    show_grid: bool,
    box: Square | None,
) -> alt.X | alt.Y:
    """
    Axis of a rate: fixed domain from 0 to 1. With the square (box), the x range is trimmed to its
    side and its position, and the y axis is moved to its left edge (see Square); the y one always
    uses the full height.
    """
    axis = value_axis(axis_format, show_axis, show_grid)
    axis.tickCount = TICK_COUNT
    scale = {}
    if box is not None:
        if channel == "x":
            scale = {"rangeMin": alt.expr(box.left),
                     "rangeMax": alt.expr(f"{box.left} + {box.side}")}
        else:
            axis.offset = alt.expr(f"-({box.left})")
    enc = alt.X if channel == "x" else alt.Y
    # stack=None: the fill isn't stacked (Vega-Lite stacks areas by default)
    return enc(f"{field}:Q", title=title, axis=axis, stack=None,
               scale=alt.Scale(domain=[0, 1], nice=False, **scale))


def legend(
    box: Square | None, line_width: float, position: LegendPosition, texts: list[str],
) -> alt.Legend:
    """
    Legend outside the data area, on the side given by `position`. With the square, at its sides it
    goes right next to it (see Square.legend); at the top and bottom it is centered with
    core.legend.center_legend.
    """
    kwargs = dict(symbolType="stroke", symbolStrokeWidth=line_width)
    if is_horizontal(position):
        kwargs.update(orient=position, **row_legend(texts, LEGEND_SYMBOL, LEGEND_LABEL_MAX))
    elif box is not None:
        kwargs.update(box.legend(LEGEND_SYMBOL))
    else:  # Vega measures the legend and makes room for it: the general limit is enough
        kwargs.update(orient=position, labelLimit=LEGEND_LABEL_MAX)
    return alt.Legend(**kwargs)


# ---------------------------------------------------------------- annotations


def rate_annotations(
    ref_lines: Sequence[RefLine | dict] | None,
    ref_bands: Sequence[RefBand | dict] | None,
    notes: Sequence[Note | dict] | None,
    *,
    x_channel: Callable[[str], alt.X],
    y_channel: Callable[[str], alt.Y],
    colors: dict[str, str | alt.ExprRef],
    value_format: str,
    height: int,
    box: Square | None,
    clip: bool,
    rings: Sequence[tuple[float, float]],
    ring_size: float,
    beside: NotePosition,
    chart: str,
) -> tuple[list[alt.Chart], list[alt.Chart]]:
    """
    Layers of the annotations of a chart of two rates: (bands and lines, to put below the curves;
    texts and notes, to put on top of them).

    The texts go where there are no curves, which use the top of the chart: those of the vertical
    lines and bands at the bottom, one row each, and those of the horizontal ones on the right,
    above the line or the start of the band. A note goes to the right of its point, or on the side
    `beside` if its text doesn't fit there.

    colors : that of each curve, by its name. rings : points (x, y) where the chart draws a ring of
        its own of `ring_size` px² (the best threshold): the notes there go without theirs.
    """
    lines, bands, notes = (
        [item if item.series is None else replace(item, series=str(item.series))
         for item in as_list(items, cls)]
        for items, cls in ((ref_lines, RefLine), (ref_bands, RefBand), (notes, Note))
    )
    _check_rates(lines, bands, notes, chart)

    channels = {"x_channel": x_channel, "y_channel": y_channel, "x_kind": "Q",
                "series_colors": colors, "clip": clip}
    rects, _ = ref_band_layers(bands, **channels)
    rules, line_texts = ref_line_layers(
        lines, values=pd.Series(dtype=float), value_format=value_format, x_format=value_format,
        **channels,
    )
    texts = [_band_text(band, rect.mark.color, x_channel, y_channel, height, clip)
             for band, rect in zip(bands, rects) if band.label]
    row = int(any(band.axis == "x" and band.label for band in bands))
    written = [line for line in lines if line.label or line.show_value]
    for line, text in zip(written, line_texts):
        if line.axis == "x":
            at = float(line.value)
            shown = ref_line_text(line, at, "Q", x_format=value_format)
            left = at > 0.5 and not _fits(at, text_width(shown), height)
            text.mark._kwds.update(
                y="height", baseline="bottom", dy=-2 - row * _ROW,
                align="right" if left else "left", dx=-_TEXT_GAP if left else _TEXT_GAP)
            row += 1

    placed, rooms = [], []
    for note in notes:
        width = note.distance + max(map(text_width, str(note.text).split("\n")))
        on_ring = any(_near(note.x, x) and _near(note.y, y) for x, y in rings)
        side = "right" if pd.isna(note.x) or _fits(float(note.x), width, height) else beside
        placed.append(replace(note, position=note.position or side,
                              marker=note.marker and not on_ring))
        rooms.append(math.ceil(ring_size ** 0.5 / 2) if on_ring else 0)

    below, above = rects + rules, texts + line_texts
    if box is not None:
        box.fit(below + above)
    return below, above + note_layers(placed, rooms=rooms, **channels)


def _check_rates(
    lines: list[RefLine], bands: list[RefBand], notes: list[Note], chart: str,
) -> None:
    """The axes always go from 0 to 1: anything else is a mistake (90 instead of 0.9)."""
    for line in lines:
        if isinstance(line.value, str) and line.value in REF_STATS:
            raise ValueError(f"{chart}: RefLine doesn't take statistics here (the points of a "
                             f"curve are thresholds, not samples); got {line.value!r}.")
    values = [("RefLine.value", line.value) for line in lines]
    for band in bands:
        values += [("RefBand.start", band.start), ("RefBand.end", band.end)]
    for note in notes:
        values += [("Note.x", note.x), ("Note.y", note.y)]
    for name, value in values:
        if pd.isna(value):  # the edge of the chart, or a note that isn't drawn
            continue
        number = pd.to_numeric(value, errors="coerce")
        if not -_RATE_ERROR <= number <= 1 + _RATE_ERROR:  # with NaN (not a number), too
            raise ValueError(f"{chart}: {name} must be a rate from 0 to 1; got {value!r}.")


def _fits(at: float, width: float, height: int) -> bool:
    """A text of `width` px that starts at the rate `at` of the x axis doesn't leave the chart,
    whose width is its height (without the square, more)."""
    return at * height + _TEXT_GAP + width <= height


def _near(a: float, b: float) -> bool:
    number = pd.to_numeric(a, errors="coerce")
    return pd.notna(number) and abs(number - b) <= _NEAR


def _band_text(
    band: RefBand, color: str | alt.ExprRef, x_channel: Callable[[str], alt.X],
    y_channel: Callable[[str], alt.Y], height: int, clip: bool,
) -> alt.Chart:
    """Text of a band: at its bottom right if it is horizontal; at the bottom and next to its start
    if it is vertical (next to its end if it doesn't fit)."""
    start, end = band.start, band.end
    if start is not None and end is not None:
        start, end = sorted((float(start), float(end)))
    if band.axis == "y":
        at, edge, channel = start, {"y": "height"}, y_channel
        place = {"x": "width", "align": "right", "dx": -_TEXT_GAP, "dy": -3}
    else:
        channel, place = x_channel, {"y": "height", "dy": -2}
        if _fits(float(start or 0), text_width(band.label), height):
            at, edge = start, {"x": 0}
            place.update(align="left", dx=_TEXT_GAP)
        else:
            at, edge = end, {"x": "width"}
            place.update(align="right", dx=-_TEXT_GAP)
    if at is None:  # up to the edge of the chart
        place.update(edge)
    data = pd.DataFrame({_AT: [at], _TEXT: [band.label]})
    return alt.Chart(data).mark_text(
        color=color, fontSize=_FONT_SIZE, baseline="bottom", clip=clip, **place,
    ).encode(text=alt.Text(f"{_TEXT}:N"), **({} if at is None else {band.axis: channel(_AT)}))
