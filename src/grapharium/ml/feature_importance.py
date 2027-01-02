"""
Feature importance: how much each input variable weighs in a model.

It receives what you already have at hand and gets the importance from it, without intermediate
steps: a fitted model (feature_importances_ of trees and ensembles, coef_ of linear models; also
inside a Pipeline), the result of permutation_importance, or the bare values (dict, Series or
array). Each case is recognized by its attributes, so scikit-learn isn't needed.

It sorts from highest to lowest, keeps the most important ones (`top_n`), can merge the rest into
an "Other" row, express each one as a share of the total (`normalize`) and draw error bars when
there is something to draw them with (the standard deviation between repeats of
permutation_importance; that between the trees of a forest, only on request). It draws with
bar_chart.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import ChartWidth, Note, Orientation, RefBand, RefLine, ValueFormat, as_list
from grapharium.core.reference import REF_STATS
from grapharium.ranking.bar import BarStyle, SignColors, bar_chart

# Columns of the table bar_chart receives. "feature" is the key of the click event; the name of
# the value appears in the tooltip (see _Importance.label).
_FEATURE = "feature"
_ERROR = "std"

_VALUE_FORMAT = ",.3f"
_SHARE_FORMAT = ".1%"  # with normalize
_SHARE_LABEL = "Share of importance"


@dataclass
class _Importance:
    """Importance extracted from the input: one value per variable and its error, if any."""

    values: np.ndarray  # float, one per variable
    names: list[str] | None  # None = the input carries no names
    std: np.ndarray | None  # standard deviation of each value (None = no error)
    label: str  # name of the value (tooltip): "Importance", "Coefficient"...
    # The sign indicates a direction (coefficients): they are sorted by |value| and `absolute`
    # removes it. Bare values (dict, Series, array) count as such: if they are positive, the order
    # is the same.
    signed: bool
    show_std: bool = True  # draw `std` by default (show_error=None)


def feature_importance_chart(
    importances: Any,
    feature_names: Sequence[str] | None = None,
    *,
    class_label: str | int | bool | None = None,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str | None = None,
    axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = True,
    selection_name: str | None = None,
    top_n: int | None = 15,
    others: bool = False,
    absolute: bool = False,
    normalize: bool = False,
    show_error: bool | None = None,
    sign_colors: SignColors | None = "diverging",
    style: BarStyle = "bar",
    point_size: int = 80,
    category_gap: float | None = None,
    show_labels: bool = False,
    max_labels: int | None = None,
    orientation: Orientation = "horizontal",
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Importance of the variables of a model, from the most to the least important.

    Hovering over a variable highlights it and the tooltip gives its importance (and its standard
    deviation, if any). No zoom/pan (see bar_chart) or tooltip_fields: the function builds the
    table, there are no extra columns to show.

    Parameters
    ----------
    importances : where the importance comes from. It accepts:
        - A fitted model with feature_importances_ (trees, random forest, gradient boosting...):
          the impurity importance. In ensembles (with estimators_) it also gives the standard
          deviation between their trees.
        - A fitted model with coef_ (linear or logistic regression, linear SVM...): the
          coefficients, with their sign. They are only comparable with each other if the variables
          are on the same scale (e.g. standardized in a Pipeline).
        - A Pipeline: its last step is used, and the names come from the previous steps
          (get_feature_names_out; e.g. the columns of a one-hot encoding).
        - The result of permutation_importance (importances_mean and importances_std): the
          permutation importance, with its standard deviation. It carries no names: pass them in
          `feature_names`.
        - A dict {variable: value} or a Series (index = variables).
        - A list or array with one value per variable.
        NaN are dropped.
    feature_names : name of each variable, in the order of the values. None = those of the model
        (feature_names_in_, if it was fitted with a DataFrame), those of the Series or the dict, or
        "x0", "x1"... if there are none.
    class_label : with a coef_ of several rows (a multiclass model: one row per class; or several
        regression outputs), the class whose coefficients are drawn, by its value in classes_ (or
        its position, if the model has no classes_). None = the mean of |coefficient| over all the
        classes (always positive). In a binary model (one row, that of the positive class
        classes_[1]), asking for the other class reverses the signs.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. When horizontal, ~25 px per variable is comfortable.
    title : chart title (None = no title).
    x_title : title of the axis of the variables. None = no title.
    y_title : title of the value axis. None = no title. It also titles the value in the tooltip
        (otherwise, "Importance", "Coefficient", "Share of importance"... is used, depending on the
        input).
    value_format : d3 format of the values in the tooltip and the labels. None = ".1%" with
        normalize and ",.3f" otherwise.
    axis_format : d3 format of the value axis tick labels. None = automatic (".0%" with normalize).
    show_value_axis : shows the tick labels (numbers) of the value axis. False hides them along
        with its title; useful with show_labels.
    show_grid : shows the grid lines of the value axis.
    selection_name : name of the click selection (by variable). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{"feature": name}]. None = no selection.
    top_n : shows only the n most important variables. None = all of them.
    others : with top_n, adds at the end an "Other (k features)" row with the sum of the rest. It
        makes sense when importances add up (impurity, which adds up to 1, or with normalize); not
        with signed coefficients.
    absolute : draws the absolute value (|coefficient|): what matters is only how much each
        variable weighs, not which way it pushes. No effect on importances that are already
        positive.
    normalize : expresses each importance as a share of the total (of the |importances| of all the
        variables, also those left out of top_n): they add up to 100%.
    show_error : draws the standard deviation as an error bar (± one deviation), if the input
        carries it. None (default) = yes with permutation_importance (it is the uncertainty of the
        estimate between repeats) and no with ensembles: their deviation between trees measures how
        much the trees differ, not the uncertainty of the importance of the ensemble, and it
        usually crosses 0. True draws it in that case too; False never.
    sign_colors : with negative values (coefficients, or a permutation that got worse by chance),
        colors positives and negatives differently: "diverging" (default; only the direction) or
        "semantic" (green / red). None = a single color.
    style : "bar" (bars) or "lollipop" (thin line with a dot at the end; better with many
        variables).
    point_size : with style="lollipop", area of the dot in px².
    category_gap : gap between bars, as a fraction of the space of each category: 0 = touching,
        0.5 = as wide as the bar; it must be less than 1. None = 0.2 (in Streamlit it looks
        like 0.3, because its theme narrows the bars; with a value, the gap is the same
        everywhere). Only with style="bar".
    show_labels : writes the value at the end of each bar (after the error, if any).
    max_labels : with show_labels, labels only the n bars with the highest |value|.
    orientation : "horizontal" (default: long variable names) or "vertical".
    ref_lines : reference lines on the value axis (list of core.RefLine or dicts with its
        fields): a fixed value (e.g. the lowest importance worth keeping) or a statistic ("mean",
        "median", "min", "max") of all the variables, also those left out by top_n. With
        `normalize` the values are shares (0.05 = 5%). See bar_chart.
    ref_bands : shaded ranges behind the bars (list of core.RefBand or dicts with its fields), of
        values (axis="y", the default) or of variables by name (axis="x"). See bar_chart.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with the
        name of the variable in `x` and the value in `y`. See bar_chart.

    Order: from highest to lowest importance. With signed coefficients (and with bare values that
    include negatives), by the absolute value: a -2 weighs more than a +1. Permutation importance
    goes by its value (a negative one contributes nothing). The "Other" row always goes at the end.
    """
    if top_n is not None and top_n < 0:
        raise ValueError(f"feature_importance_chart: top_n must be >= 0 or None; "
                         f"got {top_n!r}.")
    found = _extract(importances, class_label)
    table = _table(found, feature_names)
    label = found.label

    if absolute and found.signed:
        table["value"] = table["value"].abs()
        label = f"|{label}|"
    signed = found.signed and not absolute
    if normalize:
        total = table["value"].abs().sum()
        if total > 0:
            table["value"] /= total
            table[_ERROR] /= total
        label = _SHARE_LABEL

    lines = _resolve_stats(as_list(ref_lines, RefLine), table["value"])

    key = table["value"].abs() if signed else table["value"]
    table = table.loc[key.sort_values(ascending=False, kind="stable").index]
    if top_n is not None and len(table) > top_n:
        rest = table.iloc[top_n:]
        table = table.iloc[:top_n]
        if others:
            other = pd.DataFrame({
                _FEATURE: [f"Other ({len(rest)} feature{'s' if len(rest) > 1 else ''})"],
                "value": [rest["value"].sum()], _ERROR: [np.nan],
            })
            table = pd.concat([table, other], ignore_index=True)
    table = table.rename(columns={"value": label}).reset_index(drop=True)

    wants_error = found.show_std if show_error is None else show_error
    has_error = wants_error and bool(table[_ERROR].notna().any())
    if value_format is None:
        value_format = _SHARE_FORMAT if normalize else _VALUE_FORMAT
    if axis_format is None and normalize:
        axis_format = ".0%"
    has_negatives = bool((table[label] < 0).any())
    return bar_chart(
        table, x=_FEATURE, y=label, width=width, height=height, title=title,
        x_title=x_title, y_title=y_title, value_format=value_format,
        axis_format=axis_format, show_value_axis=show_value_axis, show_grid=show_grid,
        selection_name=selection_name, error=_ERROR if has_error else None,
        sign_colors=sign_colors if has_negatives else None, style=style,
        point_size=point_size, category_gap=category_gap, show_labels=show_labels,
        max_labels=max_labels, orientation=orientation, ref_lines=lines, ref_bands=ref_bands,
        notes=notes,
    )


def _resolve_stats(lines: list[RefLine], values: pd.Series) -> list[RefLine]:
    """The lines with their statistics already computed over all the variables: bar_chart only
    receives the rows shown, and maybe the sum of the rest. Without data they aren't drawn."""
    found = [replace(line, value=float(getattr(values, line.value)()))
             if isinstance(line.value, str) and line.value in REF_STATS else line for line in lines]
    return [line for line in found if pd.notna(line.value)]


def _extract(importances: Any, class_label: str | int | bool | None) -> _Importance:
    """Values, names, standard deviation and type of importance of the input."""
    # permutation_importance returns a Bunch (a dict with attribute access): it goes before the
    # Mapping case
    if _has(importances, "importances_mean"):
        return _Importance(
            values=_vector(_get(importances, "importances_mean")),
            names=None,
            std=_vector(_get(importances, "importances_std"))
            if _has(importances, "importances_std") else None,
            label="Permutation importance",
            # It can be negative (permuting improved by chance), but that means "useless", not
            # "weighs a lot": it is sorted by the value, not by the absolute value
            signed=False,
        )
    if hasattr(importances, "steps"):  # Pipeline: the model is the last step
        found = _extract(importances.steps[-1][1], class_label)
        if found.names is None:
            found.names = _pipeline_names(importances)
        return found
    if hasattr(importances, "feature_importances_"):
        return _Importance(
            values=_vector(importances.feature_importances_),
            names=_model_names(importances),
            std=_ensemble_std(importances),
            label="Importance",
            signed=False,
            # It measures how much the trees differ, not the uncertainty of the importance of the
            # ensemble: it is usually larger than the importance itself and crosses 0
            show_std=False,
        )
    if hasattr(importances, "coef_"):
        return _coefficients(importances, class_label)
    if isinstance(importances, pd.Series):
        return _Importance(_vector(importances), [str(i) for i in importances.index],
                           None, "Importance", signed=True)
    if isinstance(importances, Mapping):
        return _Importance(_vector(list(importances.values())),
                           [str(k) for k in importances], None, "Importance",
                           signed=True)
    if isinstance(importances, (Sequence, np.ndarray, pd.Index)) and not isinstance(
            importances, str):
        return _Importance(_vector(importances), None, None, "Importance", signed=True)
    raise TypeError(
        "feature_importance_chart: importances must be a fitted model (with "
        "feature_importances_ or coef_), a Pipeline, the result of "
        "permutation_importance, a dict, a Series or an array; got "
        f"{type(importances).__name__}. If it is a model, fit it first."
    )


def _coefficients(model: Any, class_label: str | int | bool | None) -> _Importance:
    """Coefficients of a linear model: one row, or that of one class / the mean."""
    coef = np.asarray(model.coef_, dtype=float)
    names = _model_names(model)
    if coef.ndim == 1:
        return _Importance(coef, names, None, "Coefficient", signed=True)
    if coef.ndim != 2:
        raise ValueError(f"feature_importance_chart: coef_ must have 1 or 2 dimensions; "
                         f"got shape {coef.shape}.")

    classes = list(getattr(model, "classes_", []))
    if coef.shape[0] == 1:  # binary: the row is that of the positive class (classes_[1])
        row = coef[0]
        if class_label is not None and len(classes) == 2 and _same(class_label, classes[0]):
            row = -row
        return _Importance(row, names, None, "Coefficient", signed=True)
    if class_label is None:
        return _Importance(np.abs(coef).mean(axis=0), names, None, "Mean |Coefficient|",
                           signed=False)
    index = _class_index(class_label, classes, coef.shape[0])
    return _Importance(coef[index], names, None, "Coefficient", signed=True)


def _class_index(class_label: Any, classes: list, n_rows: int) -> int:
    """Row of coef_ of the requested class: by its value in classes_ or by its position."""
    for i, c in enumerate(classes):
        if _same(class_label, c):
            return i
    if not classes and isinstance(class_label, (int, np.integer)) and 0 <= class_label < n_rows:
        return int(class_label)
    raise ValueError(f"feature_importance_chart: class_label {class_label!r} not found; "
                     f"classes are {classes or list(range(n_rows))}.")


def _same(a: Any, b: Any) -> bool:
    """Class label equality that tolerates numpy types (np.int64(1) == 1)."""
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def _table(found: _Importance, feature_names: Sequence[str] | None) -> pd.DataFrame:
    """Variable / value / std table, without NaN, with the requested names or those found."""
    n = len(found.values)
    if feature_names is not None:
        names = [str(f) for f in feature_names]
        if len(names) != n:
            raise ValueError(f"feature_importance_chart: got {len(names)} feature_names "
                             f"for {n} importances.")
    else:
        names = found.names if found.names is not None else [f"x{i}" for i in range(n)]
    std = found.std if found.std is not None and len(found.std) == n else np.full(n, np.nan)
    table = pd.DataFrame({_FEATURE: names, "value": found.values, _ERROR: std})
    return table.dropna(subset=["value"]).reset_index(drop=True)


def _vector(values: Any) -> np.ndarray:
    """
    One value per variable, as floats (anything non-numeric becomes NaN). It accepts one row or one
    column (shape (1, n) or (n, 1)); a table with more raises ValueError.
    """
    array = np.asarray(values, dtype=object)
    if sum(size > 1 for size in array.shape) > 1:
        raise ValueError("feature_importance_chart: importances must have one value per "
                         f"feature (1 dimension); got shape {array.shape}.")
    return pd.to_numeric(pd.Series(array.ravel()), errors="coerce").to_numpy(dtype=float)


def _has(obj: Any, name: str) -> bool:
    """The object has `name` as an attribute or as a key (a Bunch has both)."""
    return hasattr(obj, name) or (isinstance(obj, Mapping) and name in obj)


def _get(obj: Any, name: str) -> Any:
    return obj[name] if isinstance(obj, Mapping) and name in obj else getattr(obj, name)


def _model_names(model: Any) -> list[str] | None:
    """Names the model was fitted with (if it was with a DataFrame)."""
    names = getattr(model, "feature_names_in_", None)
    return None if names is None else [str(n) for n in names]


def _pipeline_names(pipeline: Any) -> list[str] | None:
    """
    Names at the output of the steps before the model (e.g. the columns of a one-hot encoding), or
    the input ones of the Pipeline if the steps can't give theirs.
    """
    try:
        return [str(n) for n in pipeline[:-1].get_feature_names_out()]
    except (AttributeError, TypeError, ValueError):
        return _model_names(pipeline)


def _ensemble_std(model: Any) -> np.ndarray | None:
    """
    Standard deviation of the importance between the trees of an ensemble (random forest, extra
    trees, gradient boosting...). None if the model isn't an ensemble.
    """
    estimators = getattr(model, "estimators_", None)
    if estimators is None:
        return None
    trees = [e for e in np.ravel(np.asarray(estimators, dtype=object))
             if hasattr(e, "feature_importances_")]
    if len(trees) < 2:
        return None
    return np.std([t.feature_importances_ for t in trees], axis=0)
