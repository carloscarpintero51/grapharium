"""
Prediction error of a regression: where the model gets it right and where it fails, one point per
sample.

Two views, like scikit-learn's PredictionErrorDisplay:

- "actual_vs_predicted": the predicted value (x) against the actual one (y). A perfect model leaves
  all the points on the diagonal y = x; those above are underestimates and those below,
  overestimates. Both axes share the scale and the plot is square: the diagonal comes out at 45°.
- "residuals": the predicted value (x) against the residual (y = actual - predicted). A good model
  leaves a shapeless cloud around y = 0; a funnel (the error grows with the value) or a curve (the
  model misses a relationship) are easier to see here.

It receives what the model gives (the actual values and those of predict) and computes the metrics
with numpy, without scikit-learn: R², MAE and RMSE go in the legend. It draws with scatter_chart
(one color series per model) and adds the reference line.

Layers, from bottom to top: the reference line (diagonal or zero) and those of scatter_chart
(points, with the hover, the click, the legend and the zoom/pan; the point under the cursor or
selected). The bands of ref_bands go below the reference line, and the lines of ref_lines, between
it and the points.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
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
    as_list,
    format_value,
)
from grapharium.core import theme
from grapharium.core.formatting import Palette
from grapharium.core.legend import (
    LegendPosition,
    center_legend,
    check_legend_position,
    is_horizontal,
)
from grapharium.core.reference import REF_STATS
from grapharium.correlation.scatter import _nice_domain, scatter_chart
from grapharium.ml._binary import (
    UNDEFINED,
    ArrayLike,
    Square,
    row_legend,
    side_room,
)

PredictionKind = Literal["actual_vs_predicted", "residuals"]
Metric = Literal["r2", "mae", "rmse"]

_NAME = "prediction_error_chart"  # for the error messages
_KINDS = ("actual_vs_predicted", "residuals")
_METRICS = {"r2": "R²", "mae": "MAE", "rmse": "RMSE"}

# Data columns (they appear like this in the tooltip)
_PREDICTED, _ACTUAL, _RESIDUAL = "Predicted", "Actual", "Residual"
_MODEL, _SAMPLE = "Model", "Sample"
_UNNAMED = "Predictions"  # name of the model when y_pred isn't a dict

_R2_FORMAT = ".3f"
_REF_DASH = [6, 4]
# With zoom/pan, the reference line is extended by this multiple of the range on each side (clipped
# to the data area) so it still crosses the chart when zooming out or moving. Not much: a very long
# dashed line is traced again in full on each repaint (the hover) in browsers that don't discard
# the strokes out of view, and the chart gets slow, more so in full screen
_REF_REACH = 2
_SYMBOL_ROOM = 26  # legend symbol (dot) and its separation from the text (px)
_AXIS_CHAR = 7  # width (px) per character of the y axis numbers
_AXIS_TICKS = 12  # y axis ticks and their separation from the numbers (px)
_AXIS_TITLE = 22
_LEGEND_LIMIT = 420  # maximum width (px) of a legend text without the square


def prediction_error_chart(
    y_true: ArrayLike,
    y_pred: ArrayLike | Mapping[str, ArrayLike],
    *,
    kind: PredictionKind = "actual_vs_predicted",
    sample_names: ArrayLike | None = None,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    axis_format: ValueFormat | str | None = None,
    x_axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = True,
    show_x_grid: bool = True,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    metrics: Sequence[Metric] = ("r2", "rmse"),
    subsample: int | None = 1000,
    random_state: int = 0,
    square: bool = True,
    show_reference: bool = True,
    palette: Palette | None = None,
    point_shape: str = "circle",
    point_size: int = 40,
    filled: bool = True,
    opacity: float = 0.6,
    show_legend: bool = True,
    legend_position: LegendPosition = "right",
    legend_highlight: bool = True,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Prediction error of a regression: predicted value against the actual one (or against the
    residual), one point per sample, with the line of a perfect model. The R² and RMSE of the model
    go in the legend.

    Hovering highlights the closest sample and the tooltip gives its actual value, the predicted
    one and the residual. With several models (dict), one per color; clicking the legend highlights
    one.

    Inputs, just as the model gives them::

        prediction_error_chart(y_test, model.predict(X_test))
        prediction_error_chart(y_test, model.predict(X_test), kind="residuals")
        # several models: one per color, in the order of the dict
        prediction_error_chart(y_test, {"Ridge": p1, "Random forest": p2})

    Parameters
    ----------
    y_true : actual value of each sample (list, array, Series...). It is not modified. If it is a
        Series, its index identifies the samples in the click event.
    y_pred : predictions, in the same order and with the same length as y_true:
        1-D (or one column): those of one model (model.predict(X));
        dict {name: predictions} or DataFrame (one column per model): several models, one per
        color, in their order.
        Samples without an actual value or a prediction (NaN) are dropped (only in the model that
        lacks it).
    kind : what is drawn on the y axis:
        "actual_vs_predicted" (default): the actual value. The diagonal y = x is the perfect
        prediction: above it the model falls short, below it overshoots;
        "residuals": the residual (actual - predicted). The line y = 0 is the perfect prediction; a
        pattern in the cloud (funnel, curve) points to a systematic error.
        In both, x is the predicted value.
    sample_names : name of each sample (in the order of y_true), e.g. the car model. It goes first
        in the tooltip. None = no name.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. With square, also the width of the plot (if it fits).
    title : chart title (None = no title).
    x_title : title of the x axis. None = no title (the tooltip says "Predicted").
    y_title : title of the y axis. None = no title (the tooltip says "Actual" or "Residual").
    value_format : d3 format of the values in the tooltip and of MAE and RMSE in the legend.
    axis_format : d3 format of the y axis tick labels. None = automatic. In "actual_vs_predicted",
        also that of the x axis if x_axis_format isn't given (both axes measure the same thing).
    x_axis_format : d3 format of the x axis tick labels. None = automatic (or that of axis_format,
        see above).
    show_value_axis : shows the tick labels (numbers) of the y axis.
    show_grid : shows the y axis grid (horizontal lines).
    show_x_grid : shows the x axis grid (vertical lines).
    selection_name : name of the click selection: it picks the closest sample. Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{"index": value}], with the index of the sample in
        y_true (its position, or the index of the Series). With several models, the same index is
        the same sample in all of them. None = no selection.
    zoom : mouse wheel zoom on both axes (double click resets it).
    pan : drag to move along both axes (double click resets it).
    metrics : metrics of each model in the legend, in this order:
        "r2": coefficient of determination (1 = perfect; 0 = like always predicting the mean; it
        can be negative);
        "mae": mean absolute error, in the units of the target;
        "rmse": root mean squared error, in the units of the target (it punishes large errors
        more). They are computed with all the valid samples, also with subsample. With a single
        model the legend is just "R² = 0.874 · RMSE = 3.10"; with several, "Ridge (R² = 0.874 ·
        RMSE = 3.10)". () = no metrics (and no legend with a single model).
    subsample : draws at most this number of samples, chosen at random (the same ones in all the
        models), so the chart doesn't get saturated or slow with many samples. None = all of them.
    random_state : seed of the random sample of subsample (same seed, same points).
    square : in "actual_vs_predicted", square plot (default): both axes with the same range and the
        same scale, with the side equal to the height, so the diagonal comes out at 45° and the
        distances to it read the same in both directions. The square and the legend (right next to
        it) are centered in the width. False = fills the whole width (the axes still have the same
        range). No effect in "residuals".
    show_reference : draws the dashed line of the perfect prediction (y = x or y = 0).
    palette : custom colors of the models instead of the theme's: a categorical Vega scheme
        ("tableau10", "set2"...) or a list of CSS colors, one per model in their order. None = the
        theme's palette.
        A dict {category: color} sets the color of each category, whatever their order (the missing
        ones, in gray; only with a categorical scale).
    point_shape : shape of the markers ("circle", "square", "diamond"...).
    point_size : area of the markers in px².
    filled : filled markers (True) or only the outline (False).
    opacity : opacity of the points (0-1). Below 1 it shows where they pile up.
    show_legend : shows the legend, with the metrics of each model.
    legend_position : side of the plot for the legend: "right" (default), "left", "top" or
        "bottom". With square, right next to the square at the sides and centered at the top and
        bottom, where it wraps into several rows if it doesn't fit.
    legend_highlight : clicking the legend highlights that model and dims the others (shift+click
        for several; double click clears). Only with several models.
    ref_lines : reference lines (list of core.RefLine or dicts with its fields), horizontal or
        vertical (axis="x"), at a fixed value or at a statistic ("mean", "median", "min", "max") of
        that axis: with `series`, that of a model; without it, that of all of them. Like the
        metrics, it is computed with all the valid samples, also with subsample. See core.RefLine.
    ref_bands : shaded ranges below the points (list of core.RefBand or dicts with its fields): in
        "residuals", RefBand(-5, 5) is the error you accept; with axis="x", a range of predicted
        values. See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with the
        predicted value in `x` and the one of the y axis (actual or residual) in `y`. See core.Note.

    The lines, bands and notes count for the domain of the axes; in "actual_vs_predicted", for that
    of both, which is the same.

    No tooltip_fields: the input is arrays, not a DataFrame with more columns (the name of each
    sample goes in sample_names).
    """
    check_legend_position(_NAME, legend_position)
    if kind not in _KINDS:
        raise ValueError(f"{_NAME}: kind must be one of {list(_KINDS)}; got {kind!r}.")
    unknown = [m for m in metrics if m not in _METRICS]
    if isinstance(metrics, str) or unknown:
        raise ValueError(f"{_NAME}: metrics must be a list of {list(_METRICS)}; "
                         f"got {metrics!r}.")
    if subsample is not None and subsample < 1:
        raise ValueError(f"{_NAME}: subsample must be >= 1 or None; got {subsample!r}.")

    truth, index = _truth(y_true)
    preds = _predictions(y_pred, len(truth))
    names = _sample_names(sample_names, len(truth))
    unnamed = not isinstance(y_pred, (Mapping, pd.DataFrame))
    scores = {model: _metrics(truth, pred) for model, pred in preds.items()}
    labels = {model: _legend_label(model, scores[model], metrics, unnamed, value_format)
              for model in preds}
    data = _table(truth, preds, index, names, subsample, random_state)
    lines, bands = as_list(ref_lines, RefLine), as_list(ref_bands, RefBand)
    notes = as_list(notes, Note)

    residuals = kind == "residuals"
    y = _RESIDUAL if residuals else _ACTUAL
    with_color = len(preds) > 1 or bool(metrics)
    with_legend = show_legend and with_color
    square = square and not residuals
    if subsample is not None and len(truth) > subsample:
        every = _table(truth, preds, index, None, None, random_state)
        lines = [_resolve_stat(line, every, y) for line in lines]
    x_marks, y_marks = (_marks(lines, bands, notes, axis) for axis in ("x", "y"))
    if residuals:
        # The y axis always includes 0 (the reference line). Explicit domains: the line, extended
        # beyond the axes, must not widen them
        y_domain = _nice_domain(pd.concat([data[y], pd.Series([0.0]), y_marks]), None, None,
                                False)
        x_domain = _nice_domain(pd.concat([data[_PREDICTED], x_marks]), None, None, False)
    else:
        # Same range on both axes: the diagonal goes from corner to corner
        both = pd.concat([data[_PREDICTED], data[_ACTUAL], x_marks, y_marks])
        x_domain = y_domain = _nice_domain(both, None, None, False)
        x_axis_format = x_axis_format or axis_format
    tooltip_fields = [_ACTUAL if residuals else _RESIDUAL]

    chart = scatter_chart(
        data, x=_PREDICTED, y=y, color=_MODEL if with_color else None,
        label=_SAMPLE if names is not None else None, width=width, height=height,
        title=title, x_title=x_title, y_title=y_title, value_format=value_format,
        axis_format=axis_format, x_axis_format=x_axis_format,
        show_value_axis=show_value_axis, show_grid=show_grid, show_x_grid=show_x_grid,
        tooltip_fields=tooltip_fields, selection_name=selection_name, zoom=zoom,
        pan=pan, x_domain=_pair(x_domain), y_domain=_pair(y_domain),
        color_scheme="categorical", palette=palette, color_title="",
        point_shape=point_shape, point_size=point_size, filled=filled,
        opacity=opacity, show_legend=with_legend, legend_position=legend_position,
        legend_highlight=legend_highlight and len(preds) > 1,
        ref_lines=lines, ref_bands=bands, notes=notes,
    )
    if with_color and unnamed:
        _drop_tooltip(chart, _MODEL)  # a single unnamed model: nothing to say
    _format_tooltip(chart, tooltip_fields[0], value_format)

    box = None
    if square:
        box = _square(list(labels.values()), legend_position if with_legend else None,
                      show_value_axis, y_title, y_domain, axis_format)
        _place_square(chart, box)
        box.fit(chart.layer)
    if with_legend:
        _legend_labels(chart, labels, legend_position, box)

    if show_reference and len(data):
        points = next(layer for layer in chart.layer if layer.mark.type == "point")
        # Above the bands, which go first
        chart.layer.insert(len(bands), _reference(points.encoding.x, points.encoding.y, data, y,
                                                  residuals, x_domain, zoom or pan))
    centered = square and with_legend and is_horizontal(legend_position)
    return center_legend(chart) if centered else chart


# ---------------------------------------------------------------- inputs


def _truth(y_true: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Actual values (float) and the identifier of each sample (for the click)."""
    if isinstance(y_true, pd.DataFrame):
        if y_true.shape[1] != 1:
            raise ValueError(f"{_NAME}: y_true must be 1-D; got a DataFrame with "
                             f"{y_true.shape[1]} columns.")
        y_true = y_true.iloc[:, 0]
    if isinstance(y_true, pd.Series):
        index = y_true.index.to_numpy()
        values = y_true.to_numpy()
    else:
        values = np.asarray(y_true)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim != 1:
            raise ValueError(f"{_NAME}: y_true must be 1-D; got shape {values.shape}.")
        index = np.arange(len(values))
    return _numbers(values, "y_true"), index


def _numbers(values, name: str) -> np.ndarray:
    """Float array: anything that isn't a number (None, text) becomes NaN."""
    return pd.to_numeric(pd.Series(np.ravel(values)), errors="coerce").to_numpy(dtype=float)


def _predictions(y_pred, n: int) -> dict[str, np.ndarray]:
    """{model name: predictions}, each one with one value per sample."""
    if isinstance(y_pred, pd.DataFrame):
        y_pred = {str(c): y_pred[c] for c in y_pred.columns}
    if isinstance(y_pred, Mapping):
        if not y_pred:
            raise ValueError(f"{_NAME}: y_pred is an empty dict.")
        items = [(str(k), v) for k, v in y_pred.items()]
    else:
        items = [(_UNNAMED, y_pred)]
    preds = {}
    for name, values in items:
        array = np.asarray(values)
        if array.ndim == 2 and array.shape[1] == 1:
            array = array[:, 0]
        if array.ndim != 1:
            raise ValueError(f"{_NAME}: predictions of {name!r} must be 1-D; got shape "
                             f"{array.shape}. For several models pass a dict.")
        if len(array) != n:
            raise ValueError(f"{_NAME}: got {len(array)} predictions for {n} samples "
                             f"({name!r}).")
        preds[name] = _numbers(array, name)
    return preds


def _sample_names(sample_names, n: int) -> np.ndarray | None:
    """Name of each sample as text, or None."""
    if sample_names is None:
        return None
    names = np.ravel(np.asarray(sample_names, dtype=object))
    if len(names) != n:
        raise ValueError(f"{_NAME}: got {len(names)} sample_names for {n} samples.")
    return names


# ---------------------------------------------------------------- metrics and data


def _metrics(truth: np.ndarray, pred: np.ndarray) -> dict[str, float | None]:
    """R², MAE and RMSE with the valid samples (None if they can't be computed)."""
    valid = ~(np.isnan(truth) | np.isnan(pred))
    t, p = truth[valid], pred[valid]
    if not len(t):
        return {"r2": None, "mae": None, "rmse": None}
    error = t - p
    total = float(((t - t.mean()) ** 2).sum())
    r2 = 1 - float((error ** 2).sum()) / total if total > 0 else None
    return {"r2": r2, "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt((error ** 2).mean()))}


def _legend_label(model: str, scores: dict, metrics: Sequence[str], unnamed: bool,
                  value_format: str) -> str:
    """"R² = 0.874 · RMSE = 3.10" (one model) or "Ridge (R² = 0.874 · ...)"."""
    if not metrics:
        return model
    parts = []
    for metric in metrics:
        value = scores[metric]
        fmt = _R2_FORMAT if metric == "r2" else value_format
        text = UNDEFINED if value is None else format_value(value, fmt)
        parts.append(f"{_METRICS[metric]} = {text}")
    text = " · ".join(parts)
    return text if unnamed else f"{model} ({text})"


def _table(truth: np.ndarray, preds: dict[str, np.ndarray], index: np.ndarray,
           names: np.ndarray | None, subsample: int | None,
           random_state: int) -> pd.DataFrame:
    """One row per sample and model (without the incomplete ones), with the index of the
    sample."""
    keep = np.arange(len(truth))
    if subsample is not None and len(truth) > subsample:
        rng = np.random.default_rng(random_state)
        keep = np.sort(rng.choice(len(truth), subsample, replace=False))
    frames = []
    for model, pred in preds.items():
        frame = pd.DataFrame({_PREDICTED: pred[keep], _ACTUAL: truth[keep]},
                             index=pd.Index(index[keep]))
        frame[_RESIDUAL] = frame[_ACTUAL] - frame[_PREDICTED]
        frame[_MODEL] = model
        if names is not None:
            frame[_SAMPLE] = names[keep]
        frames.append(frame.dropna(subset=[_PREDICTED, _ACTUAL]))
    return pd.concat(frames)


def _resolve_stat(line: RefLine, data: pd.DataFrame, y: str) -> RefLine:
    """The line with its statistic already computed on all the samples: scatter_chart only receives
    those drawn. Without data (or with an unknown model) it stays, and scatter_chart decides."""
    if not isinstance(line.value, str) or line.value not in REF_STATS:
        return line
    rows = data if line.series is None else data[data[_MODEL] == line.series]
    value = getattr(rows[_PREDICTED if line.axis == "x" else y], line.value)()
    return line if pd.isna(value) else replace(line, value=float(value))


def _marks(lines: list[RefLine], bands: list[RefBand], notes: list[Note], axis: str) -> pd.Series:
    """Numbers of the lines, bands and notes on an axis, for its domain (the statistics are always
    within the data)."""
    values = [line.value for line in lines if line.axis == axis]
    for band in bands:
        if band.axis == axis:
            values += [band.start, band.end]
    values += [getattr(note, axis) for note in notes if pd.notna(note.x) and pd.notna(note.y)]
    return pd.to_numeric(pd.Series(values, dtype=object), errors="coerce").dropna().astype(float)


def _pair(domain: list[float] | None) -> tuple[float, float] | None:
    return (domain[0], domain[1]) if domain else None


# ---------------------------------------------------------------- drawing


def _encodings(chart: alt.LayerChart, channel: str):
    """The `channel` encodings (x or y) with a scale of each layer."""
    for layer in chart.layer:
        encoding = layer._kwds.get("encoding", alt.Undefined)
        if encoding is alt.Undefined:
            continue
        enc = encoding._kwds.get(channel, alt.Undefined)
        if isinstance(enc, (alt.X, alt.Y)):
            yield enc


def _drop_tooltip(chart: alt.LayerChart, field: str) -> None:
    """Removes `field` from the tooltip of the layers of scatter_chart."""
    for layer in chart.layer:
        encoding = layer._kwds.get("encoding", alt.Undefined)
        if encoding is alt.Undefined:
            continue
        tooltip = encoding._kwds.get("tooltip", alt.Undefined)
        if isinstance(tooltip, list):
            encoding._kwds["tooltip"] = [
                t for t in tooltip if getattr(t, "_kwds", {}).get("field") != field
            ]


def _format_tooltip(chart: alt.LayerChart, field: str, value_format: str) -> None:
    """Format of `field` in the tooltip (scatter_chart leaves the extras unformatted)."""
    for layer in chart.layer:
        encoding = layer._kwds.get("encoding", alt.Undefined)
        if encoding is alt.Undefined:
            continue
        tooltip = encoding._kwds.get("tooltip", alt.Undefined)
        for entry in tooltip if isinstance(tooltip, list) else []:
            # build_tooltip creates the extras with the name as shorthand
            names = (entry._kwds.get("field"), entry._kwds.get("shorthand"))
            if isinstance(entry, alt.Tooltip) and field in names:
                entry._kwds["format"] = value_format


def _square(legend_texts: list[str], legend_position: LegendPosition | None,
            show_value_axis: bool, y_title: str | None, domain: list[float] | None,
            axis_format: str | None) -> Square:
    """
    Square like that of the ROC curves (ml/_binary.Square), with the space of the y axis estimated
    from the longest text of its ends (the values don't go from 0 to 1).
    """
    reserve = side_room(legend_texts, legend_position, _SYMBOL_ROOM)
    axis_room = 0
    if show_value_axis:
        fmt = axis_format or ",~g"
        widest = max((len(format_value(v, fmt)) for v in (domain or [0])), default=1)
        axis_room = _AXIS_CHAR * max(widest, 3) + _AXIS_TICKS + (_AXIS_TITLE if y_title else 0)
    return Square(reserve, axis_room, legend_position == "left")


def _place_square(chart: alt.LayerChart, box: Square) -> None:
    """Trims the x range to the square and takes the y axis to its edge (see Square)."""
    for enc in _encodings(chart, "x"):
        scale = enc._kwds.get("scale", alt.Undefined)
        scale = alt.Scale() if scale is alt.Undefined else scale
        scale._kwds["rangeMin"] = alt.expr(box.left)
        scale._kwds["rangeMax"] = alt.expr(f"{box.left} + {box.side}")
        enc._kwds["scale"] = scale
        axis = enc._kwds.get("axis", alt.Undefined)
        if isinstance(axis, alt.Axis):
            # Vega counts the ticks with the total width: the same as on y (its side)
            axis._kwds["tickCount"] = alt.expr(f"ceil({box.side} / 40)")
    for enc in _encodings(chart, "y"):
        axis = enc._kwds.get("axis", alt.Undefined)
        if isinstance(axis, alt.Axis):
            axis._kwds["offset"] = alt.expr(f"-({box.left})")


def _legend_labels(chart: alt.LayerChart, labels: dict[str, str], position: LegendPosition,
                   box: Square | None) -> None:
    """
    Legend texts with the metrics of each model (labelExpr: the data and the tooltip keep the name
    of the model). With the square, at its sides, right next to it.
    """
    mapping = json.dumps(labels, ensure_ascii=False)
    for layer in chart.layer:
        encoding = layer._kwds.get("encoding", alt.Undefined)
        if encoding is alt.Undefined:
            continue
        color = encoding._kwds.get("color", alt.Undefined)
        if not isinstance(color, alt.Color):
            continue
        legend = color._kwds.get("legend", alt.Undefined)
        if not isinstance(legend, alt.Legend):
            continue
        legend._kwds["labelExpr"] = f"{mapping}[datum.label]"
        # Without the square Vega measures the legend and makes room for it: a longer one fits
        legend._kwds["labelLimit"] = _LEGEND_LIMIT
        if is_horizontal(position):
            legend._kwds.update(row_legend(list(labels.values()), _SYMBOL_ROOM, _LEGEND_LIMIT))
        elif box is not None:
            legend._kwds.update(box.legend(_SYMBOL_ROOM))


def _reference(x_enc: alt.X, y_enc: alt.Y, data: pd.DataFrame, y: str,
               residuals: bool, x_domain: list[float] | None,
               movable: bool) -> alt.Chart:
    """
    Perfect prediction: the diagonal y = x or the line y = 0, dashed and in gray, from edge to edge
    of the x axis. With zoom/pan (`movable`), extended by _REF_REACH times the range on each side
    (clipped). It uses the scales of the points layer, with their domain already fixed.
    """
    low, high = x_domain or [float(data[_PREDICTED].min()), float(data[_PREDICTED].max())]
    span = (high - low) or 1.0
    reach = _REF_REACH * span if movable else 0.0
    ends = [low - reach, high + reach]
    line = pd.DataFrame({_PREDICTED: ends, y: [0.0, 0.0] if residuals else ends})
    x_enc, y_enc = x_enc.copy(deep=True), y_enc.copy(deep=True)
    x_enc.field, y_enc.field = _PREDICTED, y
    return alt.Chart(line).mark_line(
        color=theme.NEUTRAL, strokeWidth=1, strokeDash=_REF_DASH, clip=True,
    ).encode(x=x_enc, y=y_enc)
