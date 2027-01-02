"""
Learning curve: whether the model learns or overfits, with the training and validation loss (or a
metric) throughout the training.

It receives what you already have at hand:

- The history per epoch of a neural network: Keras's History (model.fit), its dict
  (history.history) or the one you build yourself in PyTorch ({"train_loss": [...],
  "val_loss": [...]}), or a DataFrame with one row per epoch (pd.DataFrame(history), the CSV of a
  logger; an "epoch" or "step" column goes on the x axis).
- A model with the history inside: scikit-learn's MLPClassifier / MLPRegressor (loss_curve_ and
  validation_scores_), XGBoost (evals_result()) or LightGBM (evals_result_), also inside a
  Pipeline.
- The output of sklearn.model_selection.learning_curve (train_sizes, train_scores, test_scores):
  the curve by training size, with the mean of the folds and a band of ± one deviation.
- A dict {name: any of the above} to compare several trainings.

The name of each key tells which set it belongs to: "val_loss", "valid/loss" or "loss_val" are
validation, "train_loss" or "loss" training, "test_loss" test. It draws with line_chart (one line
per set, the rule and the tooltip with the value of all of them at the epoch under the cursor) and
adds the best validation epoch and the bands.

Layers, from bottom to top: the bands of ref_bands, those of the chart (± one deviation of the
folds, the gap between training and validation), the rule of the best epoch and those of line_chart
(the reference lines, the cursor rule, the lines, the points and the notes), the text and the ring
of the best epoch and, on top of everything, the invisible hover layer of line_chart.
"""

import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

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
    band_label_room,
    format_value,
    static_domains,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.evolution.line import Interpolate, line_chart

Split = Literal["train", "validation", "test"]

_NAME = "learning_curve_chart"  # for the error messages
_SPLITS: tuple[Split, ...] = ("train", "validation", "test")
_SPLIT_LABELS = {"train": "Train", "validation": "Validation", "test": "Test"}
# Words that mark the set in the name of a key, as a prefix or suffix separated by "_", "/", "-",
# "." or a space ("val_loss", "train/acc", "loss_test")
_SPLIT_WORDS = {
    "train": ("training", "train"),
    "validation": ("validation", "valid", "eval", "val"),
    "test": ("test",),
}
_SEPARATORS = "_/-. "
# Name of a whole evaluation set (keys of evals_result in XGBoost and LightGBM: "validation_0",
# "training", "valid_1"...)
_SPLIT_NAME = re.compile(
    r"^(training|train|validation|valid|eval|val|test)(?:[_/\-. ]?\w*)?$", re.IGNORECASE)
# Columns that go on the x axis of a DataFrame (in this order of preference)
_X_COLUMNS = ("epoch", "epochs", "step", "steps", "iteration", "iterations", "iter")
# Metrics where lower is better (losses and errors); for the rest, higher is better
_LOWER_IS_BETTER = re.compile(
    r"loss|error|err\b|mse|mae|mape|rmse|l1|l2|deviance|perplexity|logloss|nll",
    re.IGNORECASE)

# Data columns
_EPOCH = "Epoch"
_SIZE = "Training examples"  # x axis of the output of sklearn's learning_curve
_SERIES = "Series"
_STD_SUFFIX = " ± std"  # tooltip column with the deviation of a series
_GAP = "Gap"  # tooltip column with the gap (validation - training)
# Internal columns (prefixed so they don't clash with anything)
_LOW, _HIGH = "_gph_low", "_gph_high"
_TEXT = "_gph_text"

_STD_OPACITY = 0.15  # fill of the band of ± one deviation
_GAP_OPACITY = 0.12  # fill of the gap between training and validation
_FONT_SIZE = 11  # text of the best epoch, like that of the reference lines
_TEXT_ROW = 14  # height (px) of each row of texts at the top of the chart (reference lines)
_RING_SIZE = 200  # area (px²) of the ring of the best epoch
_SCORE = "score"  # metric of the output of sklearn's learning_curve


@dataclass
class _Curve:
    """A curve: the values of a metric on a set, along x."""

    run: str | None  # training (key of the dict of several); None = just one
    label: str  # name of the set in the legend ("Train", "validation_0"...)
    split: Split
    metric: str
    x: np.ndarray
    y: np.ndarray
    std: np.ndarray | None = None  # deviation between folds (learning_curve)


def learning_curve_chart(
    history: Any,
    metric: str | None = None,
    *,
    splits: Sequence[Split] | None = None,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.4f",
    axis_format: ValueFormat | str | None = None,
    x_axis_format: str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = True,
    show_x_grid: bool = False,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    auto_scale_y: bool = True,
    show_best: bool = True,
    higher_is_better: bool | None = None,
    show_gap: bool = False,
    show_std: bool = True,
    interpolate: Interpolate = "linear",
    line_width: float = 2,
    show_points: bool = False,
    point_size: int = 30,
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    legend_highlight: bool = True,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Learning curve: the training and validation loss (or a metric) per epoch, to see whether the
    model learns (both go down), lacks capacity (both stay high) or overfits (the validation one
    goes back up while the training one keeps going down).

    On hover, a rule marks the closest epoch and the tooltip gives the value of each curve. The
    best validation epoch is marked with a rule and a ring.

    Inputs::

        learning_curve_chart(model.fit(X, y, validation_split=0.2))  # Keras's History
        learning_curve_chart({"loss": train_losses, "val_loss": val_losses})  # PyTorch
        learning_curve_chart(history, "accuracy")       # another metric of the history
        learning_curve_chart(pd.read_csv("metrics.csv"))  # a logger: one row per epoch
        learning_curve_chart(MLPClassifier(early_stopping=True).fit(X, y))
        learning_curve_chart(XGBRegressor(...).fit(X, y, eval_set=[...]))
        learning_curve_chart(learning_curve(model, X, y))  # by training size
        learning_curve_chart({"Adam": h1, "SGD": h2}, splits=["validation"])

    Parameters
    ----------
    history : the training history. It accepts:
        - Keras's History (what model.fit returns) or its history.history dict.
        - A dict {key: one value per epoch}. The key tells the set and the metric: "loss" or
          "train_loss" -> training; "val_loss", "valid/loss", "loss_val" or "eval_loss" ->
          validation; "test_loss" -> test (prefix or suffix separated by "_", "/", "-", "." or a
          space). An "_epoch" suffix is ignored (PyTorch Lightning's "train_loss_epoch").
        - A DataFrame with one column per key, like the dict. If it has an "epoch" column (or
          "step", "iteration"), it goes on the x axis as it is (rows with the same epoch are
          merged: loggers that write train and validation in different rows); otherwise, one row
          per epoch, from 1.
        - A fitted model: MLPClassifier / MLPRegressor (loss_curve_ -> training "loss" and, with
          early_stopping, validation_scores_ -> validation "score"); XGBoost (evals_result(): one
          set per eval_set, with its name, e.g. "validation_0"); LightGBM (evals_result_). Inside a
          Pipeline, the last step that has it is used.
        - The tuple of sklearn.model_selection.learning_curve (train_sizes, train_scores,
          test_scores[, fit_times, score_times]): x axis = number of training examples, the mean
          of the folds (without the NaN) and their deviation (show_std). The metric is named
          "score".
        - A dict {name: history} with any of the above, to compare trainings (optimizers,
          architectures...): one line per training and set ("Adam · Validation"); the training
          ones, dashed. With many, splits=["validation"] is better: one line per training, with its
          name.
        NaN break the line. Epochs start at 1 (epoch 1 = after the first pass).
    metric : the metric to draw, without the set ("loss", "accuracy", "mae"...). None = "loss" if
        it is there; otherwise, the first one of the history.
    splits : sets to draw, from "train", "validation" and "test". None = all those available.
    width : "container" fits the container; an int sets the width in px.
    height : height in px.
    title : chart title (None = no title).
    x_title : title of the x axis. None = no title (the tooltip says "Epoch", the name of the
        DataFrame column or "Training examples").
    y_title : title of the y axis. None = no title.
    value_format : d3 format of the values in the tooltip.
    axis_format : d3 format of the y axis tick labels (e.g. ".0%" with accuracy). None = Vega's
        automatic format.
    x_axis_format : d3 format of the x axis tick labels. None = integers ("d"; ",d" with the number
        of examples).
    show_value_axis : shows the tick labels (numbers) of the y axis.
    show_grid : shows the y axis grid (horizontal lines).
    show_x_grid : shows the x axis grid (vertical lines).
    selection_name : name of the click selection: it picks the closest epoch (another click on the
        same one releases it). Use it with st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{"Epoch": 12}] (the key is the name of the x axis:
        "Epoch", the DataFrame column or "Training examples"). None = no selection.
    zoom : mouse wheel zoom on the x axis (double click resets it).
    pan : drag to move along the x axis (double click resets it).
    auto_scale_y : the y axis fits the range of the values (default) instead of starting at 0: the
        differences between curves are easier to see.
    show_best : marks the best epoch of each validation curve (or test, if there is no validation)
        with a ring and, with a single training, a vertical rule with its number ("Best epoch:
        12"): the one an early stopping would save. No effect with the output of learning_curve
        (there, more data isn't a "better epoch").
    higher_is_better : whether higher is better in the metric (accuracy, AUC, R²) or lower (losses,
        errors). None = inferred from the name: lower is better if it contains "loss", "error",
        "mse", "mae", "rmse", "deviance"...
    show_gap : fills in gray the gap between the training curve and the validation (or test) one
        and adds it to the tooltip ("Gap" = validation - training): the wider it opens, the more it
        overfits. Only with a single training that has both sets.
    show_std : with the output of learning_curve, a band of ± one deviation of the folds around
        each curve (and the deviation in the tooltip). No effect with the other histories.
    interpolate : shape of the line between points ("linear", "monotone", "step"...).
    line_width : thickness of the lines in px.
    show_points : draws a marker at each epoch (useful with few).
    point_size : area of the markers in px².
    show_legend : shows the legend. Only with more than one curve.
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right". With many series use a side: at the top and bottom the legend
        doesn't wrap.
    legend_highlight : clicking the legend highlights that curve and dims the others (shift+click
        for several; double click clears).
    ref_lines : reference lines (list of core.RefLine or dicts with its fields): horizontal at a
        value of the metric (a baseline, a target) or a statistic ("mean", "median", "min", "max"),
        or vertical at an epoch (the learning rate changes). With `series`, the statistic is that of
        a curve, by its name in the legend (RefLine("min", series="Validation")); without it, that
        of all the curves together. See core.RefLine.
    ref_bands : shaded ranges below the curves (list of core.RefBand or dicts with its fields), of
        epochs (axis="x", e.g. the warm-up) or of values (axis="y", the default). See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with the
        epoch in `x` and the value in `y`. See core.Note.

    No tooltip_fields: the input is a history, not a DataFrame with more columns.
    """
    check_legend_position(_NAME, legend_position)
    if splits is not None:
        unknown = [s for s in splits if s not in _SPLITS]
        if isinstance(splits, str) or unknown:
            raise ValueError(f"{_NAME}: splits must be a list of {list(_SPLITS)}; "
                             f"got {splits!r}.")

    curves, x_name = _parse_runs(history)
    available = list(dict.fromkeys(c.metric for c in curves))
    if metric is None:
        metric = "loss" if "loss" in available else (available[0] if available else "loss")
    elif available and metric not in available:
        raise ValueError(f"{_NAME}: metric {metric!r} not in the history; available: "
                         f"{available}.")
    curves = [c for c in curves if c.metric == metric
              and (splits is None or c.split in splits)]
    _name_series(curves)
    is_sizes = x_name == _SIZE
    if higher_is_better is None:
        higher_is_better = is_sizes or not _LOWER_IS_BETTER.search(metric)

    data = _table(curves, x_name, metric)
    order = list(dict.fromkeys(c.label for c in curves))
    runs = list(dict.fromkeys(c.run for c in curves))
    several = len(runs) > 1

    # Gap: training against validation (or test) of a single training
    gap_pair = _gap_pair(curves) if show_gap and not several else None
    std_curves = [c for c in curves if c.std is not None] if show_std else []
    tooltip_fields = []
    if gap_pair is not None:
        data[_GAP] = _gap_text(data, gap_pair, x_name, metric, value_format)
        tooltip_fields.append(_GAP)
    for curve in std_curves:
        column = f"{curve.label}{_STD_SUFFIX}"
        data[column] = _by_x(data, x_name, {
            x: format_value(s, value_format) for x, s in zip(curve.x, curve.std)
        })
        tooltip_fields.append(column)

    best = [] if is_sizes or not show_best else _best_points(curves, higher_is_better)

    # With several trainings, the training curves are dashed: the color tells the training and the
    # dash, the set
    line_dash = ({c.label: "dashed" for c in curves if c.split == "train"}
                 if several and len({c.split for c in curves}) > 1 else None)
    chart = line_chart(
        data, x=x_name, y=metric, series=_SERIES, width=width, height=height,
        title=title, x_title=x_title, y_title=y_title, value_format=value_format,
        axis_format=axis_format, show_value_axis=show_value_axis, show_grid=show_grid,
        tooltip_fields=tooltip_fields or None, selection_name=selection_name,
        zoom=zoom, pan=pan, show_x_grid=show_x_grid,
        x_axis_format=x_axis_format or (",d" if is_sizes else "d"),
        auto_scale_y=auto_scale_y, interpolate=interpolate, line_width=line_width,
        line_dash=line_dash, show_points=show_points, point_size=point_size,
        show_legend=show_legend and len(order) > 1, legend_position=legend_position,
        legend_highlight=legend_highlight, ref_lines=ref_lines, ref_bands=ref_bands, notes=notes,
    )
    if not len(data):
        return chart

    lines = next(l for l in chart.layer if _mark(l) == "line")
    x_enc, y_enc = lines.encoding.x, lines.encoding.y
    clip = bool(zoom or pan)

    # Rule of the best epoch (a single training) below the lines and its text above; the rings,
    # right below the invisible hover layer
    rule = []
    if best and not several:
        # Its text goes below those of the vertical bands and lines, also at the top
        taken = band_label_room(ref_bands) + _TEXT_ROW * sum(
            line.axis == "x" and bool(line.label or line.show_value)
            for line in as_list(ref_lines, RefLine))
        rule, text = _best_rule(best[0][1], data[x_name], x_name, x_enc, clip,
                                bottom=higher_is_better, top=taken)
        chart.layer.insert(len(chart.layer) - 1, text)
    for label, x, y in best:
        point = pd.DataFrame({x_name: [x], metric: [y]})
        chart.layer.insert(len(chart.layer) - 1, alt.Chart(point).mark_point(
            filled=False, size=_RING_SIZE, strokeWidth=2, opacity=1,
            stroke=theme.scale_color(label), clip=clip,
        ).encode(x=_retarget(x_enc, x_name), y=_retarget(y_enc, metric)))

    # Bands, below everything but those of ref_bands. Without a color channel: the legend (and its
    # click) is that of the first layer with color, which must still be that of the lines
    bands = []
    if gap_pair is not None:
        bands.append(_band(_gap_frame(gap_pair, x_name), x_name, x_enc, y_enc,
                           fill=theme.NEUTRAL, opacity=_GAP_OPACITY, clip=clip))
    for curve in std_curves:
        frame = pd.DataFrame({x_name: curve.x, _LOW: curve.y - curve.std,
                              _HIGH: curve.y + curve.std}).dropna()
        bands.append(_band(frame, x_name, x_enc, y_enc,
                           fill=theme.scale_color(curve.label), opacity=_STD_OPACITY,
                           clip=clip))
    first = next(i for i, layer in enumerate(chart.layer) if _mark(layer) != "rect")
    chart.layer[first:first] = bands + rule
    if bands:
        # The deviation band goes beyond the curves: the y axis must include it. Its domain is
        # fixed again with all the layers (core.static_domains)
        _unfreeze(chart, "y")
        static_domains(chart, channels=("y",), copy=False)
    return chart


# ---------------------------------------------------------------- input -> curves


def _parse_runs(history: Any) -> tuple[list[_Curve], str]:
    """Curves of all the trainings and the name of the x axis (the same in all of them)."""
    if _is_runs(history):
        curves, names = [], set()
        for run, value in history.items():
            found, x_name = _parse(value)
            names.add(x_name)
            for curve in found:
                curve.run = str(run)
            curves += found
        if len(names) > 1:
            raise ValueError(f"{_NAME}: the runs have different x axes "
                             f"({sorted(names)}); compare runs of the same kind.")
        return curves, names.pop() if names else _EPOCH
    return _parse(history)


def _is_runs(history: Any) -> bool:
    """A dict {name: history} (its values aren't lists of numbers)."""
    if not isinstance(history, Mapping) or not history:
        return False
    if any(_is_vector(v) for v in history.values()):
        return False  # a flat history: {"loss": [...], "val_loss": [...]}
    if all(isinstance(k, str) and _SPLIT_NAME.match(k) for k in history) and all(
            isinstance(v, Mapping) and all(_is_vector(m) for m in v.values())
            for v in history.values()):
        return False  # evals_result: {"validation_0": {"rmse": [...]}, ...}
    return True


def _parse(history: Any) -> tuple[list[_Curve], str]:
    """Curves of a training and the name of the x axis."""
    if hasattr(history, "steps"):  # Pipeline: the last step with a history
        for _, step in reversed(history.steps):
            if _has_history(step):
                return _parse(step)
        raise ValueError(f"{_NAME}: no step of the Pipeline has a training history "
                         "(loss_curve_, evals_result...).")
    if isinstance(history, pd.DataFrame):
        return _from_frame(history)
    if isinstance(history, (tuple, list)) and _is_learning_curve(history):
        return _from_learning_curve(history), _SIZE
    if isinstance(history, Mapping):
        if history and all(isinstance(v, Mapping) for v in history.values()):
            return _from_evals(history), _EPOCH
        return _from_mapping(history), _EPOCH
    keras = getattr(history, "history", None)
    if isinstance(keras, Mapping):  # Keras's History
        return _from_mapping(keras), _EPOCH
    if callable(getattr(history, "evals_result", None)):  # XGBoost
        return _from_evals(history.evals_result()), _EPOCH
    if isinstance(getattr(history, "evals_result_", None), Mapping):  # LightGBM
        return _from_evals(history.evals_result_), _EPOCH
    if getattr(history, "loss_curve_", None) is not None:  # scikit-learn's MLP
        found = {"loss": history.loss_curve_}
        scores = getattr(history, "validation_scores_", None)
        if scores is not None:
            found[f"val_{_SCORE}"] = scores
        return _from_mapping(found), _EPOCH
    raise TypeError(
        f"{_NAME}: history must be a Keras History, a dict of per-epoch values "
        "({'loss': [...], 'val_loss': [...]}), a DataFrame, a fitted model with its "
        "history (MLP, XGBoost, LightGBM), the output of "
        f"sklearn.model_selection.learning_curve or a dict of those; got "
        f"{type(history).__name__}. If it is a model, fit it first."
    )


def _has_history(step: Any) -> bool:
    return (getattr(step, "loss_curve_", None) is not None
            or callable(getattr(step, "evals_result", None))
            or isinstance(getattr(step, "evals_result_", None), Mapping))


def _is_vector(values: Any) -> bool:
    """A list of numbers (1-D, without nested lists)."""
    if isinstance(values, (str, bytes, Mapping)):
        return False
    if not isinstance(values, (Sequence, np.ndarray, pd.Series, pd.Index)):
        return False
    try:
        array = np.asarray(values, dtype=object)
    except ValueError:  # pieces of different shapes: the learning_curve tuple
        return False
    if array.ndim != 1:
        return False
    return not any(isinstance(v, (Sequence, np.ndarray, pd.Series)) and
                   not isinstance(v, (str, bytes)) for v in array)


def _numbers(values: Any) -> np.ndarray:
    """Floats: anything that isn't a number becomes NaN."""
    return pd.to_numeric(pd.Series(np.ravel(np.asarray(values, dtype=object))),
                         errors="coerce").to_numpy(dtype=float)


def _split_key(key: Any) -> tuple[Split, str]:
    """
    Set and metric of a key: "val_loss" -> ("validation", "loss"), "train/acc" -> ("train", "acc"),
    "loss" -> ("train", "loss").
    """
    name = str(key)
    if name.lower().endswith("_epoch") and len(name) > 6:  # PyTorch Lightning
        name = name[:-6]
    low = name.lower()
    for split, words in _SPLIT_WORDS.items():
        for word in words:
            for sep in _SEPARATORS:
                if low.startswith(word + sep) and len(low) > len(word) + 1:
                    return split, name[len(word) + 1:]
                if low.endswith(sep + word) and len(low) > len(word) + 1:
                    return split, name[:-len(word) - 1]
    return "train", name


def _from_mapping(history: Mapping, x: np.ndarray | None = None) -> list[_Curve]:
    """A flat dict {key: values}: one curve per key (if repeated, the first one)."""
    curves, seen = [], set()
    for key, values in history.items():
        if not _is_vector(values):
            continue  # e.g. a scalar ("best_loss") or something that isn't a curve
        split, metric = _split_key(key)
        if (split, metric) in seen:
            continue
        seen.add((split, metric))
        y = _numbers(values)
        curves.append(_Curve(None, _SPLIT_LABELS[split], split, metric,
                             np.arange(1, len(y) + 1) if x is None else x, y))
    return curves


def _from_evals(evals: Mapping) -> list[_Curve]:
    """
    evals_result of XGBoost / LightGBM: {set: {metric: values}}. Each set keeps its name
    ("validation_0", "training") and its type is inferred from it.
    """
    curves = []
    for name, metrics in evals.items():
        match = _SPLIT_NAME.match(str(name))
        word = match.group(1).lower() if match else "validation"
        split = next(s for s, words in _SPLIT_WORDS.items() if word in words)
        for metric, values in metrics.items():
            if _is_vector(values):
                y = _numbers(values)
                curves.append(_Curve(None, str(name), split, str(metric),
                                     np.arange(1, len(y) + 1), y))
    return curves


def _from_frame(df: pd.DataFrame) -> tuple[list[_Curve], str]:
    """A DataFrame: one column per key and, if there is one, that of the epochs on x."""
    by_lower = {str(c).lower(): c for c in df.columns}
    x_col = next((by_lower[n] for n in _X_COLUMNS if n in by_lower), None)
    numeric = df.drop(columns=[x_col] if x_col is not None else [])
    numeric = numeric.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.loc[:, numeric.notna().any() | (len(numeric) == 0)]
    if x_col is None:
        x_name = _EPOCH
        x = np.arange(1, len(numeric) + 1)
    else:
        # Rows of the same epoch are merged (mean without the NaN): loggers that write train and
        # validation in different rows end up with one per epoch
        x_name = str(x_col).replace("_", " ").capitalize()
        keys = pd.to_numeric(df[x_col], errors="coerce")
        numeric = numeric[keys.notna()].groupby(keys[keys.notna()]).mean()
        x = numeric.index.to_numpy(dtype=float)
    columns = {c: numeric[c].to_numpy() for c in numeric.columns}
    return _from_mapping(columns, x), x_name


def _is_learning_curve(values: Sequence) -> bool:
    """The output of sklearn's learning_curve: (sizes 1-D, train 2-D, test 2-D, ...)."""
    if len(values) not in (3, 5):
        return False
    try:
        arrays = [np.asarray(v, dtype=float) for v in values[:3]]
    except (TypeError, ValueError):
        return False
    return arrays[0].ndim == 1 and arrays[1].ndim == 2 and arrays[2].ndim == 2 and (
        len(arrays[0]) == len(arrays[1]) == len(arrays[2]))


def _from_learning_curve(values: Sequence) -> list[_Curve]:
    """Mean and deviation of the training and validation folds."""
    sizes = np.asarray(values[0], dtype=float)
    curves = []
    for split, scores in (("train", values[1]), ("validation", values[2])):
        scores = np.asarray(scores, dtype=float)
        with warnings.catch_warnings():  # row with only NaN: it stays NaN (it breaks the line)
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(scores, axis=1)
            std = np.nanstd(scores, axis=1)
        curves.append(_Curve(None, _SPLIT_LABELS[split], split, _SCORE, sizes, mean,
                             std))
    return curves


# ---------------------------------------------------------------- data


def _name_series(curves: list[_Curve]) -> None:
    """
    Name of each curve in the legend: the set ("Validation"); with several trainings,
    "Adam · Validation", or just "Adam" if that training has only one.
    """
    runs = list(dict.fromkeys(c.run for c in curves))
    if len(runs) <= 1:
        return
    counts = {run: sum(c.run == run for c in curves) for run in runs}
    for curve in curves:
        curve.label = curve.run if counts[curve.run] == 1 else f"{curve.run} · {curve.label}"


def _table(curves: list[_Curve], x_name: str, metric: str) -> pd.DataFrame:
    """Long format: one row per curve and x value."""
    frames = [pd.DataFrame({x_name: c.x, _SERIES: c.label, metric: c.y}) for c in curves]
    if not frames:
        return pd.DataFrame({x_name: pd.Series(dtype=float),
                             _SERIES: pd.Series(dtype=str),
                             metric: pd.Series(dtype=float)})
    return pd.concat(frames, ignore_index=True)


def _by_x(data: pd.DataFrame, x_name: str, values: dict) -> pd.Series:
    """Column with one value per x (the same in the rows of all the curves)."""
    return data[x_name].map(values).fillna("-")


def _gap_pair(curves: list[_Curve]) -> tuple[_Curve, _Curve] | None:
    """Training curve and the validation (or test) one for the gap, or None."""
    train = next((c for c in curves if c.split == "train"), None)
    other = next((c for c in curves if c.split == "validation"), None) or next(
        (c for c in curves if c.split == "test"), None)
    return (train, other) if train is not None and other is not None else None


def _gap_frame(pair: tuple[_Curve, _Curve], x_name: str) -> pd.DataFrame:
    """The two edges of the gap at each x that both curves have."""
    train, other = pair
    a = pd.Series(train.y, index=train.x).groupby(level=0).mean()
    b = pd.Series(other.y, index=other.x).groupby(level=0).mean()
    both = pd.concat([a.rename(_LOW), b.rename(_HIGH)], axis=1, join="inner").dropna()
    return both.rename_axis(x_name).reset_index()


def _gap_text(data: pd.DataFrame, pair: tuple[_Curve, _Curve], x_name: str,
              metric: str, value_format: str) -> pd.Series:
    """Formatted gap (validation - training), per x."""
    frame = _gap_frame(pair, x_name)
    gaps = {x: format_value(h - l, value_format)
            for x, l, h in zip(frame[x_name], frame[_LOW], frame[_HIGH])}
    return _by_x(data, x_name, gaps)


def _best_points(curves: list[_Curve], higher: bool) -> list[tuple[str, float, float]]:
    """
    (curve, x, value) of the best value of each validation curve; if a training has no validation,
    of the test ones.
    """
    points = []
    for run in dict.fromkeys(c.run for c in curves):
        own = [c for c in curves if c.run == run]
        chosen = [c for c in own if c.split == "validation"] or [
            c for c in own if c.split == "test"]
        for curve in chosen:
            valid = ~np.isnan(curve.y)
            if not valid.any():
                continue
            values = np.where(valid, curve.y, -np.inf if higher else np.inf)
            i = int(np.argmax(values) if higher else np.argmin(values))
            points.append((curve.label, float(curve.x[i]), float(curve.y[i])))
    return points


# ---------------------------------------------------------------- drawing


def _mark(layer: alt.Chart) -> str | None:
    mark = layer._kwds.get("mark", alt.Undefined)
    return mark if isinstance(mark, str) else getattr(mark, "_kwds", {}).get("type")


def _retarget(enc, field: str):
    """Copy of a line_chart encoding (axis and scale with their domain) on another field."""
    enc = enc.copy(deep=True)
    shorthand = enc._kwds.pop("shorthand", alt.Undefined)
    if isinstance(shorthand, str):  # "field:Q": the type is kept
        enc._kwds["type"] = alt.utils.parse_shorthand(shorthand)["type"]
    enc._kwds["field"] = field
    return enc


def _best_rule(best_x: float, xs: pd.Series, x_name: str, x_enc: alt.X,
               clip: bool, bottom: bool, top: float = 0) -> tuple[list[alt.Chart], alt.Chart]:
    """
    Dashed vertical rule at the best epoch and its text ("Best epoch: 12"): to its right, or to its
    left if the epoch is in the right half (otherwise, the text would leave the chart). At the top
    if lower is better (the curves end at the bottom) and at the bottom if higher is better
    (`bottom`: they end at the top), where it doesn't cover them. `top`: px already taken there by
    other texts.
    """
    label = f"Best {x_name.lower()}: {best_x:,g}"
    frame = pd.DataFrame({x_name: [best_x], _TEXT: [label]})
    base = alt.Chart(frame).encode(x=_retarget(x_enc, x_name))
    right_half = best_x > (float(xs.min()) + float(xs.max())) / 2
    rule = base.mark_rule(color=theme.NEUTRAL, strokeDash=theme.LINE_DASHES["dashed"],
                          strokeWidth=1.5, clip=clip)
    text = base.mark_text(
        color=theme.NEUTRAL, fontSize=_FONT_SIZE,
        **(dict(baseline="bottom", y="height", dy=-2) if bottom
           else dict(baseline="top", y=0, dy=2 + top)),
        align="right" if right_half else "left", dx=-4 if right_half else 4, clip=clip,
    ).encode(text=alt.Text(f"{_TEXT}:N"))
    return [rule], text


def _band(frame: pd.DataFrame, x_name: str, x_enc: alt.X, y_enc: alt.Y, *, fill,
          opacity: float, clip: bool) -> alt.Chart:
    """Area between _LOW and _HIGH, with the axes of line_chart."""
    return alt.Chart(frame).mark_area(
        fill=fill, fillOpacity=opacity, clip=clip,
    ).encode(x=_retarget(x_enc, x_name), y=_retarget(y_enc, _LOW), y2=alt.Y2(f"{_HIGH}:Q"))


def _unfreeze(chart: alt.LayerChart, channel: str) -> None:
    """Removes the domain fixed by line_chart in `channel` to compute it again."""
    for layer in chart.layer:
        encoding = layer._kwds.get("encoding", alt.Undefined)
        if encoding is alt.Undefined:
            continue
        enc = encoding._kwds.get(channel, alt.Undefined)
        scale = getattr(enc, "_kwds", {}).get("scale", alt.Undefined)
        if scale is not alt.Undefined and scale is not None:
            scale._kwds.pop("domain", None)
