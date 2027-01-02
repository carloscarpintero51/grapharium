"""
Clusters: how the groups of a clustering (k-means, DBSCAN, Gaussian mixture...) are spread in the
space of the variables, one point per row colored by its cluster.

With more than two variables, the points are projected to 2D with PCA (principal components,
computed with numpy, without scikit-learn): the axes are the two directions in which the data
varies the most, with their percentage of the variance in the name. With two variables they are
drawn as they are.

It receives the variables and the labels as you have them at hand: a column of `df`, an array, or
the fitted model (labels_ or predict). It draws with scatter_chart and adds layers to it: the
centroids of each cluster and, optionally, the loadings (biplot: one arrow per variable with its
weight in the two components).

Layers, from bottom to top: those of scatter_chart (reference bands and lines; points, with the
hover, the click, the legend and the zoom/pan), loadings (arrow, tip and name), centroids, and the
rest of scatter_chart (the point under the cursor or selected, labels, texts of the bands and lines,
notes).
"""

import math
from collections.abc import Sequence
from dataclasses import replace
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
    build_tooltip,
    escape_field,
    note_layers,
)
from grapharium.core import theme
from grapharium.core.formatting import Palette
from grapharium.core.legend import LegendPosition, check_legend_position
from grapharium.correlation.scatter import scatter_chart

Projection = Literal["auto", "pca", "none"]
# Labels: list, tuple, numpy array, or pandas Series or Index
ArrayLike = Sequence | np.ndarray | pd.Series | pd.Index

_PROJECTIONS = ("auto", "pca", "none")

# Columns of the data scatter_chart receives. The cluster appears with its name in the tooltip;
# if df already has a "Cluster" column (in the tooltip), the internal one is used.
_CLUSTER, _CLUSTER_INTERNAL = "Cluster", "_gph_cluster"
_COUNT = "_gph_count"
# Columns of the loadings table
_FEATURE = "Feature"
_TIP_X, _TIP_Y = "_gph_tip_x", "_gph_tip_y"
_LABEL_X, _LABEL_Y = "_gph_label_x", "_gph_label_y"
_ANGLE = "_gph_angle"
_LEFT = "_gph_left"  # the arrow points left: the name is right-aligned

_NOISE = "Noise"  # name of the rows without a cluster (DBSCAN marks them with -1)
_LOADING_FORMAT = ",.3f"
_LOADING_REACH = 0.85  # the longest arrow reaches this fraction of the edge of the points
_LABEL_GAP = 1.08  # the name of the variable, a bit beyond the tip
_ARROW_SIZE = 70  # area of the arrow tip in px²
_CENTROID_STROKE = 1.5
_DIM = 0.15  # opacity of the centroids of the clusters that aren't highlighted (that of scatter)
_NEAR = 0.01  # a note this close to a centroid (share of the range) is on it: usually rounded


def cluster_chart(
    df: pd.DataFrame | np.ndarray,
    labels: str | ArrayLike | Any | None = "cluster",
    *,
    features: Sequence[str] | None = None,
    label: str | None = None,
    projection: Projection = "auto",
    standardize: bool = True,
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
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    palette: Palette | None = None,
    color_title: str | None = None,
    noise_label: Any = -1,
    point_shape: str = "circle",
    point_size: int = 60,
    filled: bool = True,
    opacity: float = 0.7,
    show_legend: bool = True,
    legend_position: LegendPosition = "right",
    legend_highlight: bool = True,
    show_centroids: bool = True,
    centroid_size: int = 320,
    show_loadings: bool = False,
    max_loadings: int | None = 8,
    show_labels: bool = False,
    max_labels: int | None = None,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    Clusters in 2D: one point per row, colored by its cluster, with the centroid of each one. With
    more than two variables, projected with PCA.

    Hovering highlights the closest point and the tooltip gives its cluster, its coordinates and
    the `tooltip_fields` columns (e.g. the original variables). Clicking the legend highlights a
    cluster.

    Sample data (one row per observation; the cluster can be passed separately)::

        | sepal_length | sepal_width | petal_length | petal_width | cluster |
        | 5.1          | 3.5         | 1.4          | 0.2         | 1       |
        | 7.0          | 3.2         | 4.7          | 1.4         | 0       |

    Parameters
    ----------
    df : the variables used for the clustering, one row per observation: a DataFrame (it is not
        modified) or a numpy array (columns "x0", "x1"...).
    labels : the cluster of each row. It accepts:
        - The name of a column of `df` ("cluster" by default).
        - A list, array or Series with one label per row, in the order of `df` (e.g. what
          fit_predict returns).
        - A fitted model: its labels_ (KMeans, DBSCAN, AgglomerativeClustering...; `df` must be
          what fit received) or, if it has none, predict(df[features]) (GaussianMixture, a
          Pipeline...).
        - None: no clusters (only the projection, in one color).
        Numeric labels are sorted from lowest to highest; text ones, by order of appearance.
        `noise_label` (DBSCAN's -1) is the noise: in gray, not in the legend. Rows without a label
        (NaN) are dropped.
    features : columns of `df` that are projected. None = all the numeric ones except that of
        `labels`, `label` and those in `tooltip_fields`. Rows with any NaN in them are dropped.
    label : column with the name of each point. It goes first in the tooltip and is the text of
        show_labels.
    projection : how the data is taken to 2D:
        "auto" (default): with two variables, as they are; with more (or one), PCA;
        "pca": always PCA (also with two: it rotates the axes to where they vary the most);
        "none": the variables as they are (there must be two).
        The PCA axes are named "PC1 (42.1%)", "PC2 (18.3%)": the percentage of the total variance
        each component captures (how much of the shape of the data is visible in the chart). That
        is how they appear in the tooltip; the axes have no title unless x_title / y_title are
        passed.
    standardize : with PCA, standardizes each variable (mean 0, deviation 1) before projecting.
        Recommended when the variables have different units or ranges: otherwise, the one with the
        largest range dominates the components. It must match what the clustering saw (if it was
        done on standardized data, True).
    width : "container" fits the container; an int sets the width in px.
    height : height in px.
    title : chart title (None = no title).
    x_title : title of the x axis. None = no title.
    y_title : title of the y axis. None = no title.
    value_format : d3 format of the coordinates in the tooltip.
    axis_format : d3 format of the y axis tick labels. None = automatic.
    x_axis_format : d3 format of the x axis tick labels. None = automatic.
    show_value_axis : shows the tick labels (numbers) of the y axis. In PCA the coordinates have no
        units: hiding them leaves the chart cleaner.
    show_grid : shows the y axis grid (horizontal lines).
    show_x_grid : shows the x axis grid (vertical lines).
    tooltip_fields : extra columns of `df` in the tooltip.
    selection_name : name of the click selection: it picks the closest point. Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{"index": value}], with the index of the row in `df`
        (df.loc[...] retrieves it; with an array, its position). None = no selection.
    zoom : mouse wheel zoom on both axes (double click resets it).
    pan : drag to move along both axes (double click resets it).
    palette : custom colors of the clusters instead of the theme's: a categorical Vega scheme
        ("tableau10", "set2"...) or a list of CSS colors, one per cluster in their order. None =
        the theme's palette.
        A dict {category: color} sets the color of each category, whatever their order (the missing
        ones, in gray; only with a categorical scale).
    color_title : legend title. None = "Cluster"; "" = no title.
    noise_label : label of the rows that don't belong to any cluster (-1 in DBSCAN and HDBSCAN):
        they are drawn in gray, below the clusters, without a legend entry, a centroid or a
        highlight on hover (they do have a tooltip, with cluster "Noise"); the click doesn't pick
        them either. None = none.
    point_shape : shape of the markers ("circle", "square", "diamond"...).
    point_size : area of the markers in px².
    filled : filled markers (True) or only the outline (False).
    opacity : opacity of the points (0-1).
    show_legend : shows the legend of the clusters.
    legend_position : side of the chart for the legend: "right" (default), "top", "bottom" or
        "left".
    legend_highlight : clicking the legend highlights that cluster and dims the others (shift+click
        for several; double click clears).
    show_centroids : draws the centroid of each cluster (the mean of its points in the chart) as a
        large cross with a dark border (it stands out from its points also in dark mode). Its
        tooltip gives the cluster and how many points it has. With KMeans it matches the projected
        cluster_centers_.
    centroid_size : area of the centroid cross in px².
    show_loadings : with PCA, draws one arrow per variable from the center (biplot): its direction
        and length tell how much the variable weighs in each component, and the arrows that point
        towards a cluster are the variables that are high in it. They are scaled to fit among the
        points (the length is relative, it isn't in the units of the axes); the tooltip gives the
        unscaled loadings.
    max_loadings : with show_loadings, draws only the n variables with the longest arrows. None =
        all of them.
    show_labels : writes the `label` of each point next to it (it requires `label`).
    max_labels : with show_labels, writes only the n points farthest from the center.
    ref_lines : reference lines (list of core.RefLine or dicts with its fields), horizontal or
        vertical (axis="x"), at a fixed value or at a statistic ("mean", "median", "min", "max") of
        that axis: with `series`, that of a cluster, by its label (RefLine("mean", axis="x",
        series=0) goes through its centroid); without it, that of all the points. See core.RefLine.
    ref_bands : shaded ranges of one of the axes, below the points (list of core.RefBand or dicts
        with its fields). See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), e.g. to
        name a cluster. On a centroid there is no ring: its cross marks the point. See core.Note.

    The positions of the lines, bands and notes are in the units of the chart: with PCA, those of
    the components, which the tooltip gives.

    No tooltip with the original variables by default: with many of them it doesn't fit;
    `tooltip_fields` picks which ones.
    """
    check_legend_position("cluster_chart", legend_position)
    if projection not in _PROJECTIONS:
        raise ValueError(f"cluster_chart: projection must be one of {list(_PROJECTIONS)}; "
                         f"got {projection!r}.")
    if max_loadings is not None and max_loadings < 0:
        raise ValueError(f"cluster_chart: max_loadings must be >= 0 or None; "
                         f"got {max_loadings!r}.")
    frame = _as_frame(df)
    label_column = labels if isinstance(labels, str) else None
    if label_column is not None and label_column not in frame.columns:
        raise ValueError(f"cluster_chart: labels column {label_column!r} not in df. "
                         "Pass the column name, the labels or the fitted model.")
    names = _features(frame, features, [label_column, label, *(tooltip_fields or [])])
    use_pca = projection == "pca" or (projection == "auto" and len(names) != 2)
    if not use_pca and len(names) != 2:
        raise ValueError(f"cluster_chart: projection='none' needs exactly 2 features; "
                         f"got {len(names)}: {names}.")
    if show_loadings and not use_pca:
        raise ValueError("cluster_chart: show_loadings needs a PCA projection.")

    cluster = _labels(labels, frame, names)
    cluster_col = _CLUSTER if _CLUSTER not in frame.columns else _CLUSTER_INTERNAL
    data, order = _prepare(frame, names, cluster, label, tooltip_fields, noise_label,
                           cluster_col)
    values = data[names].to_numpy(dtype=float)
    if use_pca:
        scores, components, ratio = _pca(values, standardize)
        x, y = (f"PC{i + 1} ({ratio[i]:.1%})" for i in range(2))
    else:
        scores, components, ratio = values, None, None
        x, y = names
    # The variables that also go in the tooltip (or are the label) are kept
    wanted = {label, *(tooltip_fields or [])}
    points = data.drop(columns=[n for n in names if n not in wanted])
    points[x], points[y] = scores[:, 0], scores[:, 1]
    color = cluster_col if cluster is not None else None
    lines, bands, notes = (
        [_with_series(item, noise_label) for item in as_list(items, cls)]
        for items, cls in ((ref_lines, RefLine), (ref_bands, RefBand), (notes, Note))
    )

    chart = scatter_chart(
        points, x=x, y=y, color=color, label=label, width=width, height=height,
        title=title, x_title=x_title, y_title=y_title, value_format=value_format,
        axis_format=axis_format, x_axis_format=x_axis_format,
        show_value_axis=show_value_axis, show_grid=show_grid, show_x_grid=show_x_grid,
        tooltip_fields=tooltip_fields, selection_name=selection_name, zoom=zoom,
        pan=pan, color_scheme="categorical", palette=palette,
        color_title="Cluster" if color_title is None else color_title, point_shape=point_shape, point_size=point_size,
        filled=filled, opacity=opacity, show_legend=show_legend,
        legend_position=legend_position, legend_highlight=legend_highlight, show_labels=show_labels,
        max_labels=max_labels, ref_lines=lines, ref_bands=bands, notes=notes,
    )

    # The new layers use the scales of the points layer (the first one after the bands and the
    # lines): same axes, with their domain already fixed, and the same color per cluster
    at = next(i for i, layer in enumerate(chart.layer) if layer.mark.type == "point")
    base = chart.layer[at]
    x_enc, y_enc = base.encoding.x, base.encoding.y
    extra = []
    noise = points[points[cluster_col] == _NOISE] if color else points.iloc[:0]
    if len(noise):
        # The noise isn't a cluster: in gray (semantic), below, without a palette color or a legend
        # entry. The axis domains already include it (they were fixed with all the points).
        chart.layer[at] = base.transform_filter(alt.datum[cluster_col] != _NOISE)
        _drop_from_color_domain(chart, _NOISE)
        chart.layer.insert(at, _noise_layer(noise, x, y, cluster_col, label, tooltip_fields,
                                            x_enc, y_enc, point_shape, point_size, filled,
                                            opacity, value_format))
        at += 1
        base = chart.layer[at]
    if show_loadings and len(points):
        extra += _loading_layers(points[x], points[y], components, names,
                                 max_loadings, x_enc, y_enc)
    if show_centroids and color and len(points):
        legend = _legend_param(chart)
        centers = _centers(points, x, y, cluster_col, order)
        extra.append(_centroid_layer(centers, x, y, cluster_col, x_enc, y_enc,
                                     base.encoding.color, legend, centroid_size,
                                     value_format))
        _notes_on_centroids(chart, notes, centers[[x, y]], points[[x, y]], x_enc, y_enc,
                            centroid_size, clip=zoom or pan)
    # Below the point under the cursor (the layer that follows the points one), which goes on top
    chart.layer[at + 1:at + 1] = extra
    return chart


def _with_series(item: RefLine | RefBand | Note, noise_label: Any) -> RefLine | RefBand | Note:
    """The annotation with the name of its cluster in the chart (the label as text; the noise, in
    gray)."""
    if item.series is None:
        return item
    if item.series == _NOISE or (noise_label is not None and _same(item.series, noise_label)):
        return replace(item, series=_NOISE, color=item.color or theme.NEUTRAL)
    return replace(item, series=str(item.series))


def _notes_on_centroids(
    chart: alt.LayerChart, notes: list[Note], centers: pd.DataFrame, points: pd.DataFrame,
    x_enc: alt.X, y_enc: alt.Y, size: int, clip: bool,
) -> None:
    """
    Draws again the notes of scatter_chart (its last layers) if any of them is on a centroid: there,
    without a ring and with the text after the cross.
    """
    near = (_NEAR * (points.max() - points.min())).to_numpy()
    placed, rooms = [], []
    for note in notes:
        at = pd.to_numeric(pd.Series([note.x, note.y], dtype=object), errors="coerce").to_numpy()
        on = bool((np.abs(centers.to_numpy() - at) <= near).all(axis=1).any())
        placed.append(replace(note, marker=False) if on else note)
        rooms.append(math.ceil(size ** 0.5 / 2) if on else 0)
    if not any(rooms):
        return
    channels = {"x_channel": lambda field: _retarget(x_enc, field),
                "y_channel": lambda field: _retarget(y_enc, field), "x_kind": "Q", "clip": clip,
                "series_colors": {note.series: theme.scale_color(note.series) for note in notes
                                  if note.series is not None}}
    drawn = len(note_layers(notes, **channels))
    chart.layer[len(chart.layer) - drawn:] = note_layers(placed, rooms=rooms, **channels)


def _retarget(enc: alt.X | alt.Y, field: str) -> alt.X | alt.Y:
    """Copy of an encoding of scatter_chart (axis and scale with their domain) on another
    field."""
    enc = enc.copy(deep=True)
    enc.field = field
    return enc


def _drop_from_color_domain(chart: alt.LayerChart, value: str) -> None:
    """
    Removes `value` from the color domain and order fixed by scatter_chart in each layer. It is
    read from _kwds: in the channels, getattr returns the chainable method with the same name
    (alt.Color.scale), not the value.
    """
    for layer in chart.layer:
        encoding = layer._kwds.get("encoding", alt.Undefined)
        color = encoding._kwds.get("color", alt.Undefined) if encoding is not alt.Undefined else alt.Undefined
        if not isinstance(color, alt.Color):
            continue
        sort = color._kwds.get("sort", alt.Undefined)
        if isinstance(sort, list):
            color._kwds["sort"] = [v for v in sort if v != value]
        scale = color._kwds.get("scale", alt.Undefined)
        if isinstance(scale, alt.Scale) and isinstance(scale._kwds.get("domain"), list):
            scale._kwds["domain"] = [v for v in scale._kwds["domain"] if v != value]


def _noise_layer(
    noise: pd.DataFrame,
    x: str,
    y: str,
    cluster_col: str,
    label: str | None,
    tooltip_fields: list[str] | None,
    x_enc: alt.X,
    y_enc: alt.Y,
    shape: str,
    size: int,
    filled: bool,
    opacity: float,
    value_format: str,
) -> alt.Chart:
    """The points without a cluster, in gray and without a hover of their own (only their
    tooltip)."""
    base = [alt.Tooltip(field=escape_field(label), type="nominal", title=str(label))] if label else []
    base += [
        alt.Tooltip(field=escape_field(x), type="quantitative", title=x, format=value_format),
        alt.Tooltip(field=escape_field(y), type="quantitative", title=y, format=value_format),
        alt.Tooltip(field=escape_field(cluster_col), type="nominal", title="Cluster"),
    ]
    extra = [f for f in (tooltip_fields or []) if f not in (label, x, y, cluster_col)]
    stroke = {} if filled else {"strokeWidth": 1.5}
    return alt.Chart(noise).mark_point(
        shape=shape, filled=filled, size=size, color=theme.NEUTRAL, opacity=opacity,
        **stroke,
    ).encode(x=x_enc, y=y_enc, tooltip=build_tooltip(base, extra))


def _as_frame(df: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """The input as a DataFrame: a 2D array becomes columns "x0", "x1"..."""
    if isinstance(df, pd.DataFrame):
        return df
    array = np.asarray(df)
    if array.ndim != 2:
        raise ValueError(f"cluster_chart: df must be a DataFrame or a 2D array; "
                         f"got shape {array.shape}.")
    return pd.DataFrame(array, columns=[f"x{i}" for i in range(array.shape[1])])


def _features(
    frame: pd.DataFrame, features: Sequence[str] | None, exclude: list[str | None],
) -> list[str]:
    """Columns to project: the requested ones or the numeric ones that have no other role."""
    if features is not None:
        names = list(dict.fromkeys(features))
        missing = [f for f in names if f not in frame.columns]
        if missing:
            raise ValueError(f"cluster_chart: features not in df: {missing}.")
        return names
    skip = {c for c in exclude if c is not None}
    names = [
        c for c in frame.columns
        if c not in skip and pd.api.types.is_numeric_dtype(frame[c])
        and not pd.api.types.is_bool_dtype(frame[c])
    ]
    if not names:
        raise ValueError("cluster_chart: df has no numeric feature columns; pass "
                         "`features`.")
    return names


def _labels(labels: Any, frame: pd.DataFrame, names: list[str]) -> np.ndarray | None:
    """One label per row of `frame` (array of objects), or None without clusters."""
    if labels is None:
        return None
    if isinstance(labels, str):
        found = frame[labels].to_numpy()
    elif hasattr(labels, "labels_") and (
            len(np.ravel(labels.labels_)) == len(frame) or not hasattr(labels, "predict")):
        found = np.ravel(labels.labels_)  # if the length doesn't match, error below
    elif hasattr(labels, "predict"):
        # Without the incomplete rows: a scikit-learn model doesn't accept NaN
        complete = frame[names].notna().all(axis=1).to_numpy()
        found = np.full(len(frame), np.nan, dtype=object)
        if complete.any():
            found[complete] = np.ravel(labels.predict(frame.loc[complete, names]))
    elif isinstance(labels, (Sequence, np.ndarray, pd.Series, pd.Index)):
        found = np.ravel(np.asarray(labels, dtype=object))
    else:
        raise TypeError(
            "cluster_chart: labels must be a column name, an array with one label per "
            "row or a fitted model (with labels_ or predict); got "
            f"{type(labels).__name__}. If it is a model, fit it first."
        )
    if len(found) != len(frame):
        raise ValueError(f"cluster_chart: got {len(found)} labels for {len(frame)} rows.")
    return np.asarray(found, dtype=object)


def _prepare(
    frame: pd.DataFrame,
    names: list[str],
    cluster: np.ndarray | None,
    label: str | None,
    tooltip_fields: list[str] | None,
    noise_label: Any,
    cluster_col: str,
) -> tuple[pd.DataFrame, list[str]]:
    """
    One row per point: numeric variables without NaN, cluster as sorted text (the noise at the
    end), index of `frame` kept (the click returns it). The rows are sorted by cluster:
    scatter_chart sorts the legend by order of appearance.
    """
    extra = [c for c in dict.fromkeys([label, *(tooltip_fields or [])])
             if c is not None and c not in names]
    data = frame[names + extra].copy()
    for c in names:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    keep = data[names].notna().all(axis=1)
    if cluster is None:
        return data[keep], []

    raw = pd.Series(cluster, index=data.index)
    keep &= raw.notna()
    data, raw = data[keep], raw[keep]
    noise = raw.map(lambda v: noise_label is not None and _same(v, noise_label))
    kept = pd.unique(raw[~noise])
    numeric = all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
                  for v in kept)
    ordered = sorted(kept) if numeric else list(kept)
    order = [str(v) for v in ordered] + ([_NOISE] if noise.any() else [])
    data[cluster_col] = np.where(noise, _NOISE, raw.astype(str))
    rank = data[cluster_col].map({name: i for i, name in enumerate(order)})
    data = data.loc[rank.sort_values(kind="stable").index]
    return data, order


def _same(a: Any, b: Any) -> bool:
    """Label equality that tolerates numpy types (np.int64(-1) == -1)."""
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def _pca(values: np.ndarray, standardize: bool) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """
    Projection on the first two principal components (SVD of the centered data). Returns the
    coordinates (n x 2), the loadings (2 x variables) and the share of the variance of each
    component. Fixed sign: the loading with the highest absolute value of each component is
    positive (the result doesn't change between runs).
    """
    n, k = values.shape
    scores = np.zeros((n, 2))
    components = np.zeros((2, k))
    ratio = [0.0, 0.0]
    if n == 0 or k == 0:
        return scores, components, ratio
    centered = values - values.mean(axis=0)
    if standardize:
        std = centered.std(axis=0)
        centered = np.divide(centered, std, out=np.zeros_like(centered), where=std > 0)
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    top = min(2, len(s))
    for i in range(top):
        if vt[i, np.argmax(np.abs(vt[i]))] < 0:
            u[:, i], vt[i] = -u[:, i], -vt[i]
    scores[:, :top] = u[:, :top] * s[:top]
    components[:top] = vt[:top]
    total = float((s ** 2).sum())
    if total > 0:
        ratio = [float(s[i] ** 2 / total) if i < top else 0.0 for i in range(2)]
    return scores, components, ratio


def _legend_param(chart: alt.LayerChart) -> str | None:
    """
    Name of the legend selection of scatter_chart (None if it has none). Altair moves the
    parameters of the layers up to the LayerChart (with the layer in `views`).
    """
    params = chart.params if chart.params is not alt.Undefined else []
    for layer in chart.layer:
        if layer.params is not alt.Undefined:
            params = [*params, *layer.params]
    for param in params:
        if getattr(param, "bind", alt.Undefined) == "legend":
            return param.name
    return None


def _centers(
    points: pd.DataFrame, x: str, y: str, cluster_col: str, order: list[str],
) -> pd.DataFrame:
    """One row per cluster (without the noise): the mean of its points and how many it has."""
    grouped = points[points[cluster_col] != _NOISE].groupby(cluster_col, sort=False)
    centers = grouped[[x, y]].mean()
    centers[_COUNT] = grouped.size()
    return centers.reindex([c for c in order if c in centers.index]).reset_index()


def _centroid_layer(
    centers: pd.DataFrame,
    x: str,
    y: str,
    cluster_col: str,
    x_enc: alt.X,
    y_enc: alt.Y,
    color_enc: alt.Color,
    legend: str | None,
    size: int,
    value_format: str,
) -> alt.Chart:
    """One cross per cluster at its centroid (see _centers)."""
    # Dimmed like its points when the legend highlights another cluster
    opacity = ({"condition": {"param": legend, "value": 1}, "value": _DIM}
               if legend else alt.value(1))
    color = color_enc.copy(deep=True)
    color.legend = None
    tooltip = build_tooltip([
        alt.Tooltip(field=escape_field(cluster_col), type="nominal", title="Centroid of"),
        alt.Tooltip(field=_COUNT, type="quantitative", title="Points", format=",d"),
        alt.Tooltip(field=escape_field(x), type="quantitative", title=x, format=value_format),
        alt.Tooltip(field=escape_field(y), type="quantitative", title=y, format=value_format),
    ], [])
    return alt.Chart(centers).mark_point(
        shape="cross", filled=True, size=size, stroke=theme.TEXT_ON_LIGHT_FILL,
        strokeWidth=_CENTROID_STROKE,
    ).encode(x=x_enc, y=y_enc, color=color, opacity=opacity, tooltip=tooltip)


def _loading_layers(
    px: pd.Series,
    py: pd.Series,
    components: np.ndarray,
    names: list[str],
    max_loadings: int | None,
    x_enc: alt.X,
    y_enc: alt.Y,
) -> list[alt.Chart]:
    """
    Biplot: one arrow per variable from (0, 0) to its loading, scaled to stay within the cloud of
    points (and the already fixed domain of the axes), its tip and its name.
    """
    table = pd.DataFrame({_FEATURE: [str(n) for n in names],
                          "PC1 loading": components[0], "PC2 loading": components[1]})
    length = np.hypot(table["PC1 loading"], table["PC2 loading"])
    table = table.loc[length.sort_values(ascending=False, kind="stable").index]
    if max_loadings is not None:
        table = table.head(max_loadings)
    table = table[np.hypot(table["PC1 loading"], table["PC2 loading"]) > 0]
    if table.empty:
        return []

    # Factor that leaves each tip (and its name, a bit beyond) within the range of the points on
    # its side of the axis
    factor = np.inf
    for loading, values in ((table["PC1 loading"], px), (table["PC2 loading"], py)):
        for sign, room in ((1, values.max()), (-1, -values.min())):
            side = (loading * sign)[loading * sign > 0]
            if len(side) and room > 0:
                factor = min(factor, room / (side.max() * _LABEL_GAP))
    if not np.isfinite(factor):
        return []
    factor *= _LOADING_REACH
    table[_TIP_X] = table["PC1 loading"] * factor
    table[_TIP_Y] = table["PC2 loading"] * factor
    table[_LABEL_X] = table[_TIP_X] * _LABEL_GAP
    table[_LABEL_Y] = table[_TIP_Y] * _LABEL_GAP
    # Vega angle: degrees clockwise from the top. Approximate: the aspect ratio of the chart isn't
    # 1:1, but the tip only shows the direction
    table[_ANGLE] = 90 - np.degrees(np.arctan2(table[_TIP_Y], table[_TIP_X]))
    table[_LEFT] = table[_TIP_X] < 0
    table["_gph_zero"] = 0.0

    tooltip = build_tooltip([
        alt.Tooltip(field=_FEATURE, type="nominal", title="Feature"),
        alt.Tooltip(field="PC1 loading", type="quantitative", format=_LOADING_FORMAT),
        alt.Tooltip(field="PC2 loading", type="quantitative", format=_LOADING_FORMAT),
    ], [])
    base = alt.Chart(table)
    arrows = base.mark_rule(color=theme.NEUTRAL, strokeWidth=1.5).encode(
        x=_retarget(x_enc, "_gph_zero"), y=_retarget(y_enc, "_gph_zero"),
        x2=alt.X2(field=_TIP_X), y2=alt.Y2(field=_TIP_Y), tooltip=tooltip,
    )
    heads = base.mark_point(shape="triangle-up", filled=True, size=_ARROW_SIZE,
                            color=theme.NEUTRAL, opacity=1).encode(
        x=_retarget(x_enc, _TIP_X), y=_retarget(y_enc, _TIP_Y),
        angle=alt.Angle(field=_ANGLE, type="quantitative", scale=None), tooltip=tooltip,
    )
    layers = [arrows, heads]
    for left in (False, True):
        side = alt.datum[_LEFT] if left else ~alt.datum[_LEFT]
        layers.append(
            base.transform_filter(side).mark_text(
                align="right" if left else "left", baseline="middle", fontSize=11,
                color=theme.NEUTRAL, dx=-3 if left else 3,
            ).encode(x=_retarget(x_enc, _LABEL_X), y=_retarget(y_enc, _LABEL_Y),
                     text=alt.Text(field=_FEATURE, type="nominal"), tooltip=tooltip)
        )
    return layers
