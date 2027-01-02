"""
ROC curve: how well a classifier separates the two classes at all the thresholds at once. Each
point is a threshold: the false positive rate (x) against the true positive rate (y) if positive is
predicted from that score up. The area under the curve (AUC) summarizes the model in one number: 1
separates perfectly, 0.5 is chance (the diagonal).

It receives what the model gives (the actual labels and the scores from predict_proba or
decision_function) and computes the curve with numpy, without scikit-learn. It doesn't reuse
line_chart: that one groups by x (the ROC curve has vertical stretches, several points with the
same x) and its tooltip is per x value, not per point.

Layers, from bottom to top: reference bands and lines, chance diagonal, fill below each curve,
curves (they carry the legend and the zoom/pan), marker of the best threshold, texts of the bands
and lines and notes, threshold points (they carry the hover, the click and the tooltip) and the
point under the cursor or selected.
"""

from collections.abc import Mapping, Sequence

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    ChartWidth,
    Note,
    RefBand,
    RefLine,
    ValueFormat,
    add_params,
    click_selection,
    finalize,
    format_value,
    hover_selection,
    legend_selection,
    scale_selection,
)
from grapharium.core import theme
from grapharium.core.legend import (
    LegendPosition,
    center_legend,
    check_legend_position,
    is_horizontal,
)
from grapharium.ml._binary import (
    ArrayLike,
    Curve,
    Square,
    legend as curve_legend,
    legend_label,
    parse_curves,
    position,
    ranked,
    rate_annotations,
    thresholds_columns,
)

_NAME = "roc_curve_chart"  # for the error messages

# Data columns. "curve" and "threshold" are the keys of the click event.
_CURVE, _THRESHOLD = "curve", "threshold"
_FPR, _TPR = "fpr", "tpr"
# Internal columns (prefixed so they don't clash with anything)
_LEGEND = "_gph_legend"  # name of the curve with its AUC (legend)
_ROW = "_gph_row"  # identifier of each point (hover)
_STEP = "_gph_step"  # order of the points within their curve (the line joins them this way)
_THRESHOLD_TEXT = "_gph_threshold_text"
_AUC_TEXT = "_gph_auc_text"
_BEST = "_gph_best"  # point with the highest TPR - FPR of its curve (Youden's index)

_FILL_ALPHA = 0.2  # opacity of the fill below the curve
_DIM_LEGEND = 0.2  # curves not chosen in the legend
_FOCUS_SIZE = 90  # area (px²) of the point under the cursor or selected
_FOCUS_OUTLINE = 1.5  # outline of the highlighted point
_BEST_SIZE = 110  # area (px²) of the marker of the best threshold
_CHANCE_DASH = [6, 4]

_LEGEND_PARAM = "gph_roc_legend"  # fixed name of the legend selection (see
# core.legend_selection)


def roc_curve_chart(
    y_true: ArrayLike,
    y_score: ArrayLike | Mapping[str, ArrayLike],
    *,
    pos_label: str | int | bool | None = None,
    labels: ArrayLike | None = None,
    display_labels: Sequence[str] | None = None,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = "False positive rate",
    y_title: str | None = "True positive rate",
    value_format: ValueFormat | str = ".3f",
    axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = True,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    threshold_format: str = ".4~g",
    auc_format: str = ".3f",
    show_auc: bool = True,
    show_chance: bool = True,
    show_best: bool = False,
    show_points: bool = False,
    area: bool | None = None,
    line_width: float = 2,
    drop_intermediate: bool = True,
    square: bool = True,
    show_legend: bool = True,
    legend_position: LegendPosition = "right",
    legend_highlight: bool = True,
    ref_lines: Sequence[RefLine | dict] | None = None,
    ref_bands: Sequence[RefBand | dict] | None = None,
    notes: Sequence[Note | dict] | None = None,
) -> alt.LayerChart:
    """
    ROC curve of a classifier: for each threshold of the score, the false positive rate (x: FP /
    negatives) against the true positive rate (y: TP / positives). The closer the curve gets to the
    top left corner, the better; the dashed diagonal is a random model. The AUC (area under the
    curve) goes in the legend.

    Hovering highlights the closest threshold and the tooltip gives its threshold, FPR, TPR and the
    AUC of the curve. A click picks a threshold (e.g. to see the confusion matrix with that
    cutoff).

    Inputs, just as the model gives them::

        # binary: the score of the positive class or the two columns of predict_proba
        roc_curve_chart(y_test, model.predict_proba(X_test))
        roc_curve_chart(y_test, model.decision_function(X_test))
        # several models (binary): one curve per model
        roc_curve_chart(y_test, {"Logistic": p1, "Naive Bayes": p2})
        # multiclass: predict_proba with one column per class -> one curve per class
        # (one against the rest)
        roc_curve_chart(y_test, model.predict_proba(X_test), labels=model.classes_)

    Parameters
    ----------
    y_true : actual class of each sample (list, array, Series...). It is not modified. Samples
        without a class (NaN or None) are dropped.
    y_score : scores of the model, in the same order and with the same length as y_true (higher =
        the positive class is more likely). Depending on their shape:
        1-D: score of the positive class (predict_proba(X)[:, 1], decision_function...);
        2-D with 2 columns: predict_proba of a binary model; the column of pos_label is used;
        2-D with more columns: multiclass, one curve per class (that class against the rest), with
        column i for class i of `labels`;
        dict {name: scores}: one curve per model (each one 1-D or with 2 columns, binary only), in
        the order of the dict.
        Samples with a NaN score are dropped (only in the curve of that score).
    pos_label : positive class of a binary problem. None = the highest of the two sorted classes (1
        with 0/1, True with booleans), which is that of predict_proba(X)[:, 1] (model.classes_[1]).
        It doesn't apply to multiclass.
    labels : classes in the order of the columns of y_score (model.classes_). None = the classes of
        y_true, sorted. In multiclass there must be one per column; in a binary problem with 2
        columns it tells which column is pos_label.
    display_labels : name of each class in the order of `labels` (or of the sorted classes), e.g.
        load_iris().target_names for classes 0, 1, 2. In multiclass it names the curves (legend,
        tooltip and click event). None = the class itself.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. With square, also the width of the plot (if it fits).
    title : chart title (None = no title).
    x_title : title of the x axis (and of the FPR in the tooltip). "False positive rate" by
        default; None = no title (the tooltip says "FPR").
    y_title : title of the y axis (and of the TPR in the tooltip). "True positive rate" by default;
        None = no title (the tooltip says "TPR").
    value_format : d3 format of the FPR and the TPR in the tooltip.
    axis_format : d3 format of the tick labels of both axes (e.g. ".0%" to see them as
        percentages). None = Vega's automatic format (0.0, 0.2...).
    show_value_axis : shows the tick labels (numbers) of both axes. False hides them along with
        their titles.
    show_grid : shows the grid of both axes (both are rates from 0 to 1).
    selection_name : name of the click selection: it picks the closest threshold (it stays marked;
        shift+click for several; another click on the only chosen one releases it). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{"curve": name, "threshold": threshold}]
        and positive is predicted with y_score >= threshold. The point (0, 0) returns threshold
        None (no positive sample). "curve" is the name of the model (dict), of the class
        (multiclass) or the positive class (binary). None = no selection.
    zoom : mouse wheel zoom on both axes (double click resets it). Useful to look closely at the
        corner of very good models.
    pan : drag to move along both axes (double click resets it).
    threshold_format : d3 format of the threshold in the tooltip. ".4~g" by default: 4 significant
        figures without trailing zeros (0.4321, 0.9996, 12.35), so the thresholds of predict_proba
        close to 0 or to 1 can be told apart.
    auc_format : d3 format of the AUC in the legend and the tooltip.
    show_auc : writes the AUC in the legend, e.g. "Logistic (AUC = 0.912)". With a single unnamed
        curve, the legend is just "AUC = 0.912". False = the legend only names the curves (no
        legend with a single curve); the tooltip still gives it.
    show_chance : draws the dashed diagonal of chance (AUC = 0.5).
    show_best : marks on each curve the threshold with the highest TPR - FPR (Youden's index): the
        point farthest from the diagonal, a reasonable cutoff if both errors cost the same.
    show_points : draws a point at each threshold. Without them, only the one under the cursor and
        the selected ones are visible.
    area : fills the area below each curve (the AUC) with its translucent color. None = only with
        one curve (with several they cover each other).
    line_width : thickness of the curves in px.
    drop_intermediate : removes the thresholds that fall in the middle of a straight stretch (they
        don't change the shape of the curve or the AUC), like scikit-learn. It makes the chart
        lighter with many samples. False = one point per distinct score.
    square : square plot (default): the two rates on the same scale, with the side equal to the
        height. The square and the legend (next to it) are centered in the width; if the
        width isn't enough, the plot comes out taller than wide. False = fills the whole width.
    show_legend : shows the legend, outside the data area. Very long texts are cut with "…".
    legend_position : side of the plot for the legend: "right" (default), "left", "top" or
        "bottom". With square, right next to the square at the sides and centered at the top and
        bottom, where it wraps into several rows if it doesn't fit.
    legend_highlight : clicking a curve in the legend highlights it and dims the others; clicking
        another one highlights only that one, and a second click on the same one releases it
        (shift+click for several). A click on an empty space (next to the legend) or inside the
        data area clears the selection. Only with several curves.
    ref_lines : reference lines (list of core.RefLine or dicts with its fields), at a rate from 0
        to 1: horizontal at a TPR (the lowest one you accept) or vertical (axis="x") at an FPR (the
        highest one). No statistics: the points of a curve are thresholds, not samples. See
        core.RefLine.
    ref_bands : shaded ranges below the curves (list of core.RefBand or dicts with its fields), of
        TPR (axis="y", the default) or of FPR (axis="x"), from 0 to 1, e.g. the region that meets a
        requirement. See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with the
        FPR in `x` and the TPR in `y`, e.g. the cutoff in use. Without `position`, the text goes to
        the right of the point or, if it doesn't fit, below it. On the threshold marked by
        show_best it has no ring of its own. See core.Note.

    The texts of the lines and bands go at the bottom and on the right, where there are no curves.
    `series` is the name of a curve (the model or the class) and only gives its color.

    A curve without positives or without negatives (e.g. a class without samples) has no ROC: it
    isn't drawn and its AUC is "n/a". No tooltip_fields: the input is arrays, not a DataFrame with
    more columns.
    """
    check_legend_position(_NAME, legend_position)
    curves, kind = parse_curves(y_true, y_score, pos_label, labels, display_labels, _NAME)
    data, aucs = _roc_table(curves, drop_intermediate, threshold_format, auc_format)
    names = [c.name for c in curves]
    unnamed = kind == "binary"  # a single curve, without a name of its own
    legend_labels = {
        n: legend_label(n, aucs[n], show_auc, unnamed, auc_format, "AUC") for n in names
    }
    data[_LEGEND] = data[_CURVE].map(legend_labels)
    legend_order = [legend_labels[n] for n in names]
    with_legend = show_legend and (len(names) > 1 or (show_auc and bool(names)))
    if area is None:
        area = len(names) == 1

    clip = zoom or pan  # with zoom/pan the marks leave the data area
    box = (Square.build(legend_order, legend_position if with_legend else None,
                        show_value_axis, y_title)
           if square else None)

    def x_channel(field: str) -> alt.X:
        return position("x", field, x_title, axis_format, show_value_axis, show_grid, box)

    def y_channel(field: str) -> alt.Y:
        return position("y", field, y_title, axis_format, show_value_axis, show_grid, box)

    x_enc, y_enc = x_channel(_FPR), y_channel(_TPR)
    best = data.loc[data[_BEST].astype(bool), [_FPR, _TPR]]
    below, above = rate_annotations(
        ref_lines, ref_bands, notes, x_channel=x_channel, y_channel=y_channel,
        colors={n: theme.scale_color(legend_labels[n]) for n in names},
        value_format=value_format, height=height, box=box, clip=clip,
        rings=list(best.itertuples(index=False, name=None)) if show_best else [],
        ring_size=_BEST_SIZE, beside="bottom", chart=_NAME,
    )

    hover = hover_selection(_ROW)  # nearest: the threshold closest to the cursor
    click = click_selection(selection_name, [_CURVE, _THRESHOLD], nearest=True)
    legend = (
        legend_selection(_LEGEND, _LEGEND_PARAM)
        if with_legend and legend_highlight and len(names) > 1 else None
    )
    scales = scale_selection(zoom, pan)

    color = alt.Color(
        f"{_LEGEND}:N", title=None,
        scale=alt.Scale(domain=legend_order),
        legend=(curve_legend(box, line_width, legend_position, legend_order)
                if with_legend else None),
    )

    def opacity():
        """Opacity of a layer per curve: dimmed if the legend picks others."""
        if legend is None:
            return alt.value(1)
        return alt.when(legend).then(alt.value(1)).otherwise(alt.value(_DIM_LEGEND))

    order = alt.Order(f"{_STEP}:Q")  # the line joins the points in threshold order
    layers = below

    # 1. Chance diagonal (from (0, 0) to (1, 1)), below the curves
    if show_chance:
        chance = pd.DataFrame({_FPR: [0.0, 1.0], _TPR: [0.0, 1.0]})
        layers.append(
            alt.Chart(chance).mark_line(color=theme.NEUTRAL, strokeWidth=1,
                                        strokeDash=_CHANCE_DASH, clip=clip)
            .encode(x=x_enc, y=y_enc)
        )

    # 2. Fill below each curve (one layer per curve, with the color of its curve that Vega reads
    #    from the scale: this way it follows Streamlit's palette). Without `order`: in an area it
    #    sorts the stacking, not the stroke. The area sorts by x (stable: vertical stretches keep
    #    the order of the data) and isn't stacked (stack=None on the y axis).
    if area:
        for name in names:
            layers.append(
                alt.Chart(data[data[_CURVE] == name])
                .mark_area(color=theme.scale_color(legend_labels[name]),
                           fillOpacity=_FILL_ALPHA, clip=clip)
                .encode(x=x_enc, y=y_enc, opacity=opacity())
            )

    # 3. Curves: they carry the legend and the zoom/pan
    lines = alt.Chart(data).mark_line(strokeWidth=line_width, clip=clip).encode(
        x=x_enc, y=y_enc, color=color, order=order, opacity=opacity(),
    )
    layers.append(add_params(lines, legend, scales))

    # 4. Best threshold of each curve (Youden's index): ring in the color of the curve
    if show_best:
        layers.append(
            alt.Chart(data).transform_filter(alt.datum[_BEST])
            .mark_point(filled=False, size=_BEST_SIZE, strokeWidth=2, clip=clip)
            .encode(x=x_enc, y=y_enc, color=color, opacity=opacity())
        )

    # 5. Texts of the reference lines and bands, and the notes
    layers += above

    # 6. Threshold points: they carry the hover, the click and the tooltip (nearest: the voronoi
    #    copies them). Invisible unless show_points.
    tooltip = _tooltip(kind, x_title, y_title, value_format)
    points = alt.Chart(data).mark_point(filled=True, size=30, clip=clip).encode(
        x=x_enc, y=y_enc, color=color, tooltip=tooltip,
        opacity=opacity() if show_points else alt.value(0),
    )
    layers.append(add_params(points, hover, click))

    # 7. The point under the cursor (and those picked with a click), on top of everything
    focus = [{"param": hover.name, "empty": False}]
    if click is not None:
        focus.append({"param": click.name, "empty": False})
    layers.append(
        alt.Chart(data).transform_filter({"or": focus})
        .mark_point(filled=True, size=_FOCUS_SIZE, opacity=1, stroke=theme.NEUTRAL,
                    strokeWidth=_FOCUS_OUTLINE, clip=clip)
        .encode(x=x_enc, y=y_enc, color=color)
    )

    chart = finalize(alt.layer(*layers), width=width, height=height, title=title)
    centered = square and with_legend and is_horizontal(legend_position)
    return center_legend(chart) if centered else chart


# ---------------------------------------------------------------- curves -> table


def _roc(curve: Curve, drop_intermediate: bool):
    """
    FPR, TPR and threshold of each point of the curve (from (0, 0) to (1, 1)) and its AUC, like
    sklearn.metrics.roc_curve: one point per distinct score, from highest to lowest; the first one,
    with an infinite threshold, is (0, 0). None if positives or negatives are missing.
    """
    truth, score, last = ranked(curve)
    if truth.all() or not truth.any():  # without negatives or without positives (or empty)
        return None
    tps = np.cumsum(truth)[last].astype(float)
    fps = (last + 1) - tps
    thresholds = score[last]
    if drop_intermediate and len(tps) > 2:
        # Points in the middle of a straight stretch: the second difference is 0 on both axes
        keep = np.r_[True, (np.diff(fps, 2) != 0) | (np.diff(tps, 2) != 0), True]
        tps, fps, thresholds = tps[keep], fps[keep], thresholds[keep]
    tpr = np.r_[0.0, tps] / tps[-1]
    fpr = np.r_[0.0, fps] / fps[-1]
    thresholds = np.r_[np.inf, thresholds]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))  # trapezoids
    return fpr, tpr, thresholds, auc


def _roc_table(
    curves: list[Curve], drop_intermediate: bool, threshold_format: str, auc_format: str,
) -> tuple[pd.DataFrame, dict[str, float | None]]:
    """One row per point of each curve, with the tooltip text, and the AUC of each one."""
    frames, aucs = [], {}
    for curve in curves:
        roc = _roc(curve, drop_intermediate)
        if roc is None:
            aucs[curve.name] = None
            continue
        fpr, tpr, thresholds, auc = roc
        aucs[curve.name] = auc
        threshold = thresholds_columns(thresholds, threshold_format)
        frames.append(pd.DataFrame({
            _CURVE: curve.name,
            _FPR: fpr,
            _TPR: tpr,
            _THRESHOLD: threshold["threshold"],
            _THRESHOLD_TEXT: threshold["text"],
            _AUC_TEXT: format_value(auc, auc_format),
            _STEP: np.arange(len(fpr)),
            _BEST: np.arange(len(fpr)) == int(np.argmax(tpr - fpr)),
        }))
    columns = [_CURVE, _FPR, _TPR, _THRESHOLD, _THRESHOLD_TEXT, _AUC_TEXT, _STEP, _BEST]
    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    data[_ROW] = np.arange(len(data))
    return data, aucs


# ---------------------------------------------------------------- encoding


def _tooltip(kind: str, x_title: str | None, y_title: str | None,
             value_format: str) -> list[alt.Tooltip]:
    """Tooltip of a threshold: curve (if there are several), threshold, FPR, TPR and AUC."""
    tips = []
    if kind != "binary":
        tips.append(alt.Tooltip(f"{_CURVE}:N", title="Model" if kind == "models" else "Class"))
    tips += [
        alt.Tooltip(f"{_THRESHOLD_TEXT}:N", title="Threshold"),
        alt.Tooltip(f"{_FPR}:Q", title=x_title or "FPR", format=value_format),
        alt.Tooltip(f"{_TPR}:Q", title=y_title or "TPR", format=value_format),
        alt.Tooltip(f"{_AUC_TEXT}:N", title="AUC"),
    ]
    return tips
