"""
Confusion matrix: summarizes the performance of a classifier by comparing the actual class of each
sample (rows) with the one the model predicted (columns). The diagonal holds the hits; the other
cells, the errors, and they tell which class each one is confused with.

It works for binary and multiclass models. It is computed with pandas (without scikit-learn) and
drawn with heatmap_chart: square cells, the number in each cell and the axis of the predictions at
the top, like scikit-learn's matrix.
"""

from collections.abc import Sequence
from typing import Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import ChartWidth, ValueFormat, format_value
from grapharium.core.formatting import Palette
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.correlation.heatmap import AxisPosition, heatmap_chart

# Class labels: list, tuple, numpy array, or pandas Series or Index
ArrayLike = Sequence | np.ndarray | pd.Series | pd.Index
Normalize = Literal["true", "pred", "all"]

_NORMALIZE = ("true", "pred", "all")

# Columns of the table heatmap_chart receives. "actual" and "predicted" are the keys of the click
# event; the others title the tooltip.
_ACTUAL, _PREDICTED = "actual", "predicted"
_COUNT = "Count"
_SHARE = {"true": "% of actual", "pred": "% of predicted", "all": "% of total"}
_COUNT_FORMAT = ",.0f"
_SHARE_FORMAT = ".1%"  # % of the tooltip (also the normalized value, by default)
_SHARE_LABEL_FORMAT = ".0%"  # % written in the cells, by default (it fits in small cells)
_UNDEFINED = "n/a"  # % of a row or column without samples


def confusion_matrix_chart(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    labels: ArrayLike | None = None,
    display_labels: Sequence[str] | None = None,
    normalize: Normalize | None = None,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = "Predicted",
    y_title: str | None = "Actual",
    value_format: ValueFormat | str | None = None,
    label_format: ValueFormat | str | None = None,
    selection_name: str | None = None,
    show_labels: bool = True,
    show_legend: bool = True,
    legend_position: LegendPosition = "right",
    color_title: str | None = None,
    palette: Palette | None = None,
    reverse_palette: bool = False,
    square_cells: bool = True,
    cell_padding: float = 0.05,
    corner_radius: int = 0,
    x_axis_position: AxisPosition = "top",
    x_label_angle: int = 0,
) -> alt.LayerChart:
    """
    Confusion matrix of a classifier: one row per actual class, one column per predicted class and,
    in each cell, how many samples of that actual class received that prediction. The color goes
    from light (few) to dark (many); the diagonal holds the hits.

    The tooltip of each cell always gives the count, the % of its actual class (on the diagonal,
    the recall of the class) and the % of its predicted class (on the diagonal, the precision).

    Sample input (one label per sample, in the same order)::

        y_true = ["Cat", "Cat", "Dog", "Horse", "Dog"]
        y_pred = ["Cat", "Dog", "Dog", "Horse", "Cat"]

    With the probabilities of a model, pass the chosen class instead (e.g. model.predict(X) or
    y_score.argmax(axis=1)).

    Parameters
    ----------
    y_true : actual class of each sample (list, array, Series...). It is not modified.
    y_pred : predicted class of each sample, in the same order and with the same length as y_true.
        Samples without a class (NaN or None) in y_true or in y_pred are dropped.
    labels : classes of the matrix and their order (rows from top to bottom, columns from left to
        right). Samples with a class that isn't in the list are dropped (useful to see only some
        classes); a class in the list without samples leaves its row and its column at 0. None =
        all the classes of y_true and y_pred, from lowest to highest (in order of appearance if
        they can't be sorted).
    display_labels : name of each class on the axes, in the order of `labels` (or of the sorted
        classes), e.g. load_iris().target_names for classes 0, 1, 2. The click event returns these
        names. None = the class itself.
    normalize : divides each cell to compare classes with different numbers of samples (as in
        scikit-learn):
        None (default): the count;
        "true": by the total of its row (% of the actual class; the diagonal is the recall);
        "pred": by the total of its column (% of the predicted class; the diagonal is the
        precision);
        "all": by the total number of samples.
        A row or column without samples gives 0 in all its cells.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. With square_cells, the side of the matrix is the smaller of the
        available width and height.
    title : chart title (None = no title).
    x_title : title of the axis of the predictions. "Predicted" by default (without it there is no
        way to tell which axis is which); None = no title.
    y_title : title of the axis of the actual classes. "Actual" by default; None = no title.
    value_format : d3 format of the cell value in the tooltip (the count, or the % with normalize).
        None = ",.0f" for counts and ".1%" with normalize.
    label_format : d3 format of the value written in the cells. None = ",.0f" for counts and ".0%"
        with normalize (so it fits with many classes).
    selection_name : name of the click selection: it picks the cell (the others are dimmed;
        shift+click for several, double click clears). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as event.selection[selection_name] ->
        [{"predicted": class, "actual": class}], e.g. to list the samples of a specific error. None
        = no selection.
    show_labels : writes the value in each cell. The text color (light or dark) is chosen according
        to the color of the cell, so it is readable in dark mode too.
    show_legend : shows the color legend.
    legend_position : side of the chart for the legend: "right" (default), "top", "bottom" or
        "left". At the top and bottom it is centered like the matrix (with square_cells).
    color_title : title of the legend (and of the value in the tooltip). None = "Count", or
        "% of actual" / "% of predicted" / "% of total" with normalize; "" = no title.
    palette : custom colors instead of the theme's sequential palette: a Vega scheme ("blues",
        "greens", "viridis"...) or a list of CSS colors from lowest to highest. Unlike the theme's,
        it looks the same in light and dark modes. None = the theme's palette.
    reverse_palette : reverses the order of the colors.
    square_cells : square cells (default): the matrix is centered in the space, with margin left
        over on the sides. False = the cells fill the whole width and height.
    cell_padding : gap between cells, as a fraction of their size (0 = no gap).
    corner_radius : radius of the corners of the cells in px (0 = square corners).
    x_axis_position : "top" (default, as in scikit-learn) or "bottom".
    x_label_angle : angle of the x axis labels (-45 or -90 for long names).

    No zoom or pan (the axes are categories), no value axis (the value is the color) and no
    tooltip_fields: the input is labels, not a DataFrame with more columns.
    """
    check_legend_position("confusion_matrix_chart", legend_position)
    _validate(normalize)
    actual, predicted = _as_labels(y_true, "y_true"), _as_labels(y_pred, "y_pred")
    if len(actual) != len(predicted):
        raise ValueError(
            "confusion_matrix_chart: y_true and y_pred must have the same length; got "
            f"{len(actual)} and {len(predicted)}."
        )
    classes = _classes(actual, predicted, labels)
    names = _names(classes, display_labels)

    value_format = value_format or (_SHARE_FORMAT if normalize else _COUNT_FORMAT)
    label_format = label_format or (_SHARE_LABEL_FORMAT if normalize else _COUNT_FORMAT)
    data, value, extra = _matrix(actual, predicted, classes, names, normalize,
                                 value_format)
    if color_title is None:
        color_title = value

    return heatmap_chart(
        data, x=_PREDICTED, y=_ACTUAL, value=value,
        x_order=names, y_order=names,
        width=width, height=height, title=title, x_title=x_title, y_title=y_title,
        value_format=value_format, label_format=label_format,
        tooltip_fields=extra, selection_name=selection_name,
        color_scheme="sequential", palette=palette, reverse_palette=reverse_palette,
        color_domain=(0, 1) if normalize else (0, None),
        color_title=color_title, legend_format=".0%" if normalize else None,
        show_legend=show_legend, legend_position=legend_position,
        square_cells=square_cells, cell_padding=cell_padding,
        corner_radius=corner_radius, x_axis_position=x_axis_position,
        x_label_angle=x_label_angle, show_labels=show_labels,
    )


def _validate(normalize: str | None) -> None:
    """Parameter errors with a clear message."""
    if normalize is not None and normalize not in _NORMALIZE:
        raise ValueError(f"confusion_matrix_chart: normalize must be None or one of "
                         f"{list(_NORMALIZE)}; got {normalize!r}.")


def _as_labels(values: ArrayLike, name: str) -> pd.Series:
    """
    Class labels as a Series of objects (index 0..n-1, to pair y_true with y_pred by position and
    not by the index of a Series). One dimension only: a matrix of probabilities raises an error.
    """
    array = np.asarray(values, dtype=object)
    if array.ndim != 1:
        raise ValueError(
            f"confusion_matrix_chart: {name} must be one label per sample (1-D); got "
            f"shape {array.shape}. For probabilities, pass the predicted class "
            "(e.g. y_score.argmax(axis=1))."
        )
    return pd.Series([_native(v) for v in array], dtype=object)


def _native(v):
    """numpy scalar -> Python type (the Vega-Lite spec is JSON)."""
    return v.item() if isinstance(v, np.generic) else v


def _classes(actual: pd.Series, predicted: pd.Series, labels: ArrayLike | None) -> list:
    """
    Classes of the matrix, in order: those in `labels` or all those of y_true and y_pred, sorted
    (in order of appearance if they mix types that can't be compared).
    """
    if labels is not None:
        classes = list(dict.fromkeys(_native(v) for v in np.asarray(labels, dtype=object)))
        if not classes:
            raise ValueError("confusion_matrix_chart: labels can't be empty.")
        return classes
    seen = pd.concat([actual, predicted], ignore_index=True).dropna()
    classes = list(dict.fromkeys(seen))
    try:
        return sorted(classes)
    except TypeError:
        return classes


def _names(classes: list, display_labels: Sequence[str] | None) -> list:
    """Name of each class on the axes (display_labels or the class itself)."""
    if display_labels is None:
        return classes
    names = list(display_labels)
    if len(names) != len(classes):
        raise ValueError(
            f"confusion_matrix_chart: display_labels must have one name per class "
            f"({len(classes)}: {classes!r}); got {len(names)}."
        )
    if len(set(names)) != len(names):
        raise ValueError(f"confusion_matrix_chart: display_labels must be unique; "
                         f"got {names!r}.")
    return names


def _matrix(
    actual: pd.Series,
    predicted: pd.Series,
    classes: list,
    names: list,
    normalize: Normalize | None,
    value_format: str,
) -> tuple[pd.DataFrame, str, list[str]]:
    """
    One row per cell (all the combinations of classes, also those at 0) with the actual class, the
    predicted one, the value that gives the color and the extra tooltip columns (already formatted
    text). Returns the table, the value column and the extra ones.
    """
    pairs = pd.DataFrame({_ACTUAL: actual, _PREDICTED: predicted}).dropna()
    pairs = pairs[pairs[_ACTUAL].isin(classes) & pairs[_PREDICTED].isin(classes)]

    # Count per (actual, predicted) over the full grid of classes
    grid = pd.MultiIndex.from_product([classes, classes], names=[_ACTUAL, _PREDICTED])
    counts = pairs.groupby([_ACTUAL, _PREDICTED], sort=False).size()
    counts = counts.reindex(grid, fill_value=0).astype(float)
    data = counts.rename(_COUNT).reset_index()

    # Row totals (actual class), column totals (predicted class) and the grand total
    totals = {
        "true": data.groupby(_ACTUAL)[_COUNT].transform("sum"),
        "pred": data.groupby(_PREDICTED)[_COUNT].transform("sum"),
        "all": pd.Series(data[_COUNT].sum(), index=data.index),
    }
    # % of each cell; a row or column without samples has no % (NaN)
    shares = {key: data[_COUNT] / total.where(total > 0)
              for key, total in totals.items()}

    to_name = dict(zip(classes, names))
    data[_ACTUAL] = data[_ACTUAL].map(to_name)
    data[_PREDICTED] = data[_PREDICTED].map(to_name)

    share_format = value_format if normalize else _SHARE_FORMAT
    extra = []
    if normalize is None:
        value = _COUNT
    else:
        # The normalized value gives the color (0 if there are no samples, like scikit-learn) and
        # the count moves to the tooltip as text
        value = _SHARE[normalize]
        data[value] = shares[normalize].fillna(0.0)
        data[_COUNT] = [format_value(v, _COUNT_FORMAT) for v in data[_COUNT]]
        extra.append(_COUNT)
    for key in ("true", "pred"):
        if key == normalize:
            continue
        column = _SHARE[key]
        data[column] = [
            _UNDEFINED if pd.isna(v) else format_value(v, share_format)
            for v in shares[key]
        ]
        extra.append(column)
    return data, value, extra
