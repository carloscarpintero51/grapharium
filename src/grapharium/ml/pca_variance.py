"""
Explained variance per component (scree plot): how many principal components are needed to keep
most of the information.

One bar per component with the share of the variance it explains and, on top, the line of the
cumulative variance. With `threshold` (90% by default) it draws that line and marks the first
component that reaches it: the number of components worth keeping.

It receives what you already have at hand: a fitted PCA (explained_variance_ratio_; also
TruncatedSVD or inside a Pipeline), the data (the PCA is computed with numpy, without scikit-learn,
as in cluster_chart) or the bare values (the share of each component or its variance).

Layers, from bottom to top: bars (they carry the value axis and the legend), threshold line and its
text, line and points of the cumulative variance, ring of the threshold component, labels, the
cumulative point under the cursor (or picked with a click) and the invisible hover strip, which
carries the hover, the click and the tooltip.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    ChartWidth,
    ValueFormat,
    click_selection,
    finalize,
    format_value,
    hover_selection,
)
from grapharium.core import theme
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.distribution import _bars as b

# Data columns. "component" and "n_components" are the keys of the click event.
_COMPONENT = "component"
_N = "n_components"
_RATIO = "explained"
_CUMULATIVE = "cumulative"
_VARIANCE = "variance"  # variance of the component (eigenvalue), if known
# Internal columns (prefixed so they don't clash with anything)
_BAR_KEY = "_gph_bar_key"  # name of the series of the bars in the legend
_LINE_KEY = "_gph_line_key"  # same, the cumulative one
_AT_THRESHOLD = "_gph_at_threshold"  # first component that reaches the threshold

_RATIO_LABEL = "Explained variance"
_CUMULATIVE_LABEL = "Cumulative"
_VARIANCE_FORMAT = ",.4~g"

_LINE_WIDTH = 2
_POINT_SIZE = 40
_FOCUS_SIZE = 110  # area (px²) of the cumulative point under the cursor
_RING_SIZE = 260  # area (px²) of the ring of the threshold component
_THRESHOLD_DASH = [6, 4]
_TOLERANCE = 1e-9  # rounding margin when comparing sums of proportions with 1


def pca_variance_chart(
    source: Any,
    features: Sequence[str] | None = None,
    *,
    standardize: bool = True,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ".1%",
    axis_format: ValueFormat | str | None = ".0%",
    show_value_axis: bool = True,
    show_grid: bool = True,
    selection_name: str | None = None,
    max_components: int | None = 20,
    show_cumulative: bool = True,
    threshold: float | None = 0.9,
    show_labels: bool = False,
    show_legend: bool = True,
    legend_position: LegendPosition = "top",
    corner_radius: float = 4,
    category_gap: float | None = None,
) -> alt.LayerChart:
    """
    Scree plot: the share of the variance each principal component explains (bars) and the
    cumulative one (line), to decide how many components to keep.

    Hovering over a component highlights it and the tooltip gives its explained variance, the
    cumulative one up to it and its variance (eigenvalue, if known). No zoom/pan (the x axis holds
    components, the value axis goes from 0 to 100%) or tooltip_fields (the function builds the
    table).

    Inputs::

        pca_variance_chart(PCA().fit(X))                 # a fitted PCA
        pca_variance_chart(make_pipeline(StandardScaler(), PCA()).fit(X))
        pca_variance_chart(df, features=["a", "b", "c"])  # the data: PCA with numpy
        pca_variance_chart(pca.explained_variance_ratio_)  # the bare values

    Parameters
    ----------
    source : where the variance comes from. It accepts:
        - A fitted model with explained_variance_ratio_ (PCA, IncrementalPCA, TruncatedSVD...).
          If it was fitted with fewer components than variables, the cumulative variance doesn't
          reach 100%: it is what those components keep.
        - A Pipeline: its last step with explained_variance_ratio_ is used (e.g. StandardScaler +
          PCA + a classifier).
        - A DataFrame or a 2-D array with the data (one row per sample): the PCA is computed with
          all the components. Rows with NaN are dropped.
        - A list, array or Series with one value per component, in order: its share of the variance
          (if all of them are between 0 and 1 and add up to 1 at most) or its variance
          (explained_variance_ or eigenvalues; they are divided by their sum). NaN are dropped.
    features : with a DataFrame, the numeric columns that go into the PCA. None = all the numeric
        ones. No effect with the other inputs.
    standardize : with data, standardizes each variable (mean 0, deviation 1) before the PCA, like
        a StandardScaler: otherwise, the variables with more variance (or in larger units) dominate
        the first components. No effect with the other inputs.
    width : "container" fits the container; an int sets the width in px.
    height : height in px.
    title : chart title (None = no title).
    x_title : title of the axis of the components. None = no title.
    y_title : title of the value axis. None = no title.
    value_format : d3 format of the explained and cumulative variance in the tooltip and the
        labels.
    axis_format : d3 format of the value axis tick labels. ".0%" by default; None = Vega's
        automatic format (0.0, 0.2...).
    show_value_axis : shows the tick labels (numbers) of the value axis. False hides them along
        with its title; useful with show_labels.
    show_grid : shows the grid lines of the value axis.
    selection_name : name of the click selection (by component). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{"component": "PC3", "n_components": 3}]: n_components
        is the number of components to keep to get up to it (e.g. PCA(n_components=3)). None = no
        selection.
    max_components : draws only the first n components (the cumulative variance still counts all of
        them: it isn't rescaled). None = all of them.
    show_cumulative : draws the line of the cumulative variance (and fixes the axis from 0 to
        100%). False = only the bars, with the axis fitted to them.
    threshold : with the cumulative variance, draws a dashed line at that proportion (0.9 = 90%)
        and marks with a ring the first component that reaches it. None = no threshold. It must be
        between 0 and 1.
    show_labels : writes the explained variance above each bar (with the cumulative variance,
        except on PC1: it is the same value as its point).
    show_legend : shows the legend (bars and cumulative variance). Only with the cumulative
        variance: without it there is a single series.
    legend_position : side of the chart for the legend: "top" (default), "bottom", "left" or
        "right".
    corner_radius : radius in px of the top corners of the bars (Vega caps it at half the width of
        the bar). 0 = square corners.
    category_gap : gap between bars, as a fraction of the space of each category: 0 = touching,
        0.5 = as wide as the bar; it must be less than 1. None = 0.2 (in Streamlit it looks
        like 0.3, because its theme narrows the bars; with a value, the gap is the same
        everywhere).

    Order: components go from highest to lowest variance (PC1, PC2...), as the PCA gives them; bare
    values are drawn in the order received.
    """
    check_legend_position("pca_variance_chart", legend_position)
    b.check_radius("pca_variance_chart", corner_radius)
    gap, size = b.gap_and_size("pca_variance_chart", category_gap, "vertical")
    if max_components is not None and max_components < 1:
        raise ValueError(f"pca_variance_chart: max_components must be >= 1 or None; "
                         f"got {max_components!r}.")
    if threshold is not None and not 0 < threshold <= 1:
        raise ValueError(f"pca_variance_chart: threshold must be in (0, 1]; "
                         f"got {threshold!r}.")
    ratio, variance = _extract(source, features, standardize)
    data = _table(ratio, variance, threshold)
    if max_components is not None:
        data = data.iloc[:max_components].reset_index(drop=True)
    has_variance = bool(data[_VARIANCE].notna().any())
    with_threshold = show_cumulative and threshold is not None
    order = data[_COMPONENT].tolist()
    data[_BAR_KEY] = _RATIO_LABEL
    data[_LINE_KEY] = _CUMULATIVE_LABEL
    # With the cumulative variance, the label of PC1 is redundant (same value) and covered its
    # point
    data[b.SHOW_LABEL] = ~((data.index == 0) & show_cumulative)

    # Value axis: from 0 to 100% with the cumulative variance (it goes up to the total); with only
    # the bars, their own range. The labels reserve room at the top (in px).
    scale = (b.label_scale("vertical", high_px=b.label_px(data[_RATIO], value_format,
                                                          "vertical"))
             if show_labels else None) or alt.Scale()
    if show_cumulative:
        scale.domain = [0, 1]
        scale.nice = False
    value = b.value_encoding(_RATIO, y_title, axis_format, "vertical", scale=scale,
                             show_axis=show_value_axis, show_grid=show_grid)
    category = b.category_encoding(_COMPONENT, order, x_title, "vertical", gap)
    category.scale.domain = order  # fixed: the layer filtered by the hover doesn't recompute it
    hover = hover_selection(_COMPONENT, nearest=False)  # nearest doesn't apply to bars
    click = click_selection(selection_name, [_COMPONENT, _N])
    opacity = b.bar_opacity(hover, click, None)

    domain = [_RATIO_LABEL, _CUMULATIVE_LABEL] if show_cumulative else [_RATIO_LABEL]
    legend = (alt.Legend(orient=legend_position, title=None, symbolType="circle")
              if show_legend and show_cumulative else None)

    def color(key: str) -> alt.Color:
        """Color of the series (bars or cumulative) on the scale of the theme's palette."""
        return alt.Color(f"{key}:N", title=None, legend=legend,
                         scale=alt.Scale(domain=domain))

    def y(field: str) -> alt.Y:
        return alt.Y(f"{field}:Q")  # it shares the scale and the axis of the bars

    # 1. Bars: they carry the value axis and the legend (the first layer with color)
    layers = [
        alt.Chart(data).mark_bar(**b.end_corners("vertical", positive=True,
                                                radius=corner_radius), **size)
        .encode(x=category, y=value, color=color(_BAR_KEY), opacity=opacity)
    ]

    if show_cumulative:
        # 2. Threshold line, with its value on the left: there neither the cumulative line nor the
        #    bars reach it yet (on the right, the line gets close and covers it).
        #    If PC1 already goes past it, its bar would cover it: then on the right.
        if with_threshold:
            left = not (len(data) and bool(data[_AT_THRESHOLD].iloc[0]))
            place = (dict(align="left", dx=3, x=0) if left
                     else dict(align="right", dx=-3, x="width"))
            line = pd.DataFrame({_CUMULATIVE: [threshold],
                                 "_gph_text": [format_value(threshold, ".0%")]})
            rule = alt.Chart(line).encode(y=y(_CUMULATIVE))
            layers += [
                rule.mark_rule(color=theme.NEUTRAL, strokeWidth=1,
                               strokeDash=_THRESHOLD_DASH),
                rule.mark_text(color=theme.NEUTRAL, fontSize=11, baseline="bottom",
                               dy=-3, **place)
                .encode(text="_gph_text:N"),
            ]
        # 3. Line and points of the cumulative variance
        cumulative = alt.Chart(data).encode(x=category, y=y(_CUMULATIVE),
                                            color=color(_LINE_KEY))
        layers += [
            cumulative.mark_line(strokeWidth=_LINE_WIDTH),
            cumulative.mark_point(filled=True, size=_POINT_SIZE, opacity=1),
        ]
        # 4. Ring on the first component that reaches the threshold
        if with_threshold and bool(data[_AT_THRESHOLD].any()):
            layers.append(
                cumulative.transform_filter(alt.datum[_AT_THRESHOLD])
                .mark_point(filled=False, size=_RING_SIZE, strokeWidth=2, opacity=1)
            )

    # 5. Labels above the bars
    if show_labels:
        layers.append(
            alt.Chart(data).transform_filter(alt.datum[b.SHOW_LABEL]).mark_text(fontSize=11, color=theme.NEUTRAL,
                                      **b.end_label("vertical", positive=True))
            .encode(x=category, y=y(_RATIO), opacity=opacity,
                    text=alt.Text(f"{_RATIO}:Q", format=value_format))
        )

    # 6. The cumulative point under the cursor (or picked), above the line
    if show_cumulative:
        focus = [{"param": hover.name, "empty": False}]
        if click is not None:
            focus.append({"param": click.name, "empty": False})
        layers.append(
            alt.Chart(data).transform_filter({"or": focus})
            .mark_point(filled=True, size=_FOCUS_SIZE, opacity=1, stroke=theme.NEUTRAL,
                        strokeWidth=1.5)
            .encode(x=category, y=y(_CUMULATIVE), color=color(_LINE_KEY))
        )

    # 7. Hover strip: the last one, to be on top and receive the cursor
    tooltip = [
        alt.Tooltip(f"{_COMPONENT}:N", title="Component"),
        alt.Tooltip(f"{_RATIO}:Q", title=_RATIO_LABEL, format=value_format),
        alt.Tooltip(f"{_CUMULATIVE}:Q", title=_CUMULATIVE_LABEL, format=value_format),
    ]
    if has_variance:
        tooltip.append(alt.Tooltip(f"{_VARIANCE}:Q", title="Variance",
                                   format=_VARIANCE_FORMAT))
    layers.append(b.hover_layer(data, category, tooltip, hover, click, "vertical",
                                full_span=True, gap=gap))

    return finalize(alt.layer(*layers), width=width, height=height, title=title)


# ---------------------------------------------------------------- input -> variance


def _extract(
    source: Any, features: Sequence[str] | None, standardize: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Share of the variance of each component and its variance (None if unknown)."""
    if hasattr(source, "steps"):  # Pipeline: the last step with the explained variance
        for _, step in reversed(source.steps):
            if hasattr(step, "explained_variance_ratio_"):
                return _extract(step, None, standardize)
        raise ValueError("pca_variance_chart: no step of the Pipeline has "
                         "explained_variance_ratio_ (add a PCA and fit it).")
    if hasattr(source, "explained_variance_ratio_"):
        ratio = _vector(source.explained_variance_ratio_)
        variance = getattr(source, "explained_variance_", None)
        return ratio, None if variance is None else _vector(variance)
    if isinstance(source, pd.DataFrame):
        return _from_data(_numeric(source, features), standardize)
    if isinstance(source, np.ndarray) and source.ndim == 2 and min(source.shape) > 1:
        return _from_data(np.asarray(source, dtype=float), standardize)
    if isinstance(source, Mapping) or isinstance(source, str):
        raise TypeError("pca_variance_chart: source must be a fitted PCA, a Pipeline, "
                        "the data (DataFrame or 2-D array) or one value per component; "
                        f"got {type(source).__name__}.")
    if isinstance(source, (Sequence, np.ndarray, pd.Series, pd.Index)):
        return _from_values(_vector(source))
    raise TypeError(
        "pca_variance_chart: source must be a fitted PCA (with "
        "explained_variance_ratio_), a Pipeline, the data (DataFrame or 2-D array) or "
        f"one value per component; got {type(source).__name__}. If it is a PCA, fit it "
        "first."
    )


def _numeric(df: pd.DataFrame, features: Sequence[str] | None) -> np.ndarray:
    """Columns of the PCA: the requested ones (they must exist) or all the numeric ones."""
    if features is not None:
        missing = [f for f in features if f not in df.columns]
        if missing:
            raise ValueError(f"pca_variance_chart: features {missing!r} not in the "
                             "DataFrame.")
        frame = df[list(features)]
    else:
        frame = df.select_dtypes("number")
    return frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def _from_data(values: np.ndarray, standardize: bool) -> tuple[np.ndarray, np.ndarray]:
    """
    PCA of the data (SVD of the centered matrix) with all the components: the share of the variance
    of each one and its variance (with n - 1, like scikit-learn).
    """
    values = values[~np.isnan(values).any(axis=1)] if values.size else values
    n = len(values)
    if n < 2 or values.shape[1] == 0:
        return np.zeros(0), np.zeros(0)
    centered = values - values.mean(axis=0)
    if standardize:
        std = centered.std(axis=0)
        centered = np.divide(centered, std, out=np.zeros_like(centered), where=std > 0)
    s = np.linalg.svd(centered, compute_uv=False)
    variance = s ** 2 / (n - 1)
    total = variance.sum()
    ratio = variance / total if total > 0 else np.zeros_like(variance)
    return ratio, variance


def _from_values(values: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Bare values: proportions if they are between 0 and 1 and add up to 1 at most; otherwise,
    variances (they are divided by their sum). NaN stay: the component keeps its number and doesn't
    add up.
    """
    valid = values[~np.isnan(values)]
    if (valid < 0).any():
        raise ValueError("pca_variance_chart: explained variances can't be negative.")
    if valid.sum() <= 1 + _TOLERANCE:
        return values, None
    return values / valid.sum(), values


def _vector(values: Any) -> np.ndarray:
    """One value per component, as floats (anything non-numeric becomes NaN)."""
    array = np.asarray(values, dtype=object)
    if sum(size > 1 for size in array.shape) > 1:
        raise ValueError("pca_variance_chart: expected one value per component "
                         f"(1 dimension); got shape {array.shape}.")
    return pd.to_numeric(pd.Series(array.ravel()), errors="coerce").to_numpy(dtype=float)


def _table(
    ratio: np.ndarray, variance: np.ndarray | None, threshold: float | None,
) -> pd.DataFrame:
    """One row per component: name, number, share, cumulative and variance."""
    n = len(ratio)
    if variance is None or len(variance) != n:
        variance = np.full(n, np.nan)
    data = pd.DataFrame({
        _COMPONENT: [f"PC{i + 1}" for i in range(n)],
        _N: np.arange(1, n + 1),
        _RATIO: ratio,
        _CUMULATIVE: np.nancumsum(ratio) if n else np.zeros(0),
        _VARIANCE: variance,
    })
    data = data[data[_RATIO].notna()].reset_index(drop=True)
    reached = (data[_CUMULATIVE] >= threshold - _TOLERANCE) if threshold is not None \
        else pd.Series(False, index=data.index)
    data[_AT_THRESHOLD] = False
    if reached.any():
        data.loc[reached.idxmax(), _AT_THRESHOLD] = True
    return data
