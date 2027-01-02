"""
Precision-recall curve: what precision a classifier keeps as it finds more positives, at all the
thresholds at once. Each point is a threshold: the recall (x: what share of the positives it finds)
against the precision (y: what share of what it marks as positive really is) if positive is
predicted from that score up. The average precision (AP) summarizes the model in one number; a
random model has a precision equal to the proportion of positives (the dashed horizontal line).

With imbalanced classes it tells more than the ROC curve: true negatives, which are plentiful,
don't enter either of the two rates, so a model that fills the rare class with false positives
looks bad here even if its ROC seems good.

It receives the same as roc_curve_chart (the actual labels and the scores from predict_proba or
decision_function, of one or several models or multiclass) and shares with it the reading of those
inputs, the square chart and the legend (ml._binary). The curve is computed with numpy, without
scikit-learn, and matches sklearn.metrics.precision_recall_curve.

Layers, from bottom to top: reference bands and lines, constant F1 curves (optional), chance line,
fill below each curve, curves (they carry the legend and the zoom/pan), marker of the best
threshold, texts of the bands and lines and notes, threshold points (they carry the hover, the click
and the tooltip) and the point under the cursor or selected.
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

_NAME = "precision_recall_chart"  # for the error messages

# Data columns. "curve" and "threshold" are the keys of the click event.
_CURVE, _THRESHOLD = "curve", "threshold"
_RECALL, _PRECISION = "recall", "precision"
# Internal columns (prefixed so they don't clash with anything)
_LEGEND = "_gph_legend"  # name of the curve with its AP (legend)
_ROW = "_gph_row"  # identifier of each point (hover)
_STEP = "_gph_step"  # order of the points within their curve (the line joins them this way)
_THRESHOLD_TEXT = "_gph_threshold_text"
_AP_TEXT = "_gph_ap_text"
_F1 = "_gph_f1"
_BEST = "_gph_best"  # point with the highest F1 of its curve
_LEVEL = "_gph_level"  # F1 of each constant F1 curve
_LEVEL_TEXT = "_gph_level_text"

_FILL_ALPHA = 0.2  # opacity of the fill below the curve
_DIM_LEGEND = 0.2  # curves not chosen in the legend
_FOCUS_SIZE = 90  # area (px²) of the point under the cursor or selected
_FOCUS_OUTLINE = 1.5  # outline of the highlighted point
_BEST_SIZE = 110  # area (px²) of the marker of the best threshold
_CHANCE_DASH = [6, 4]
_ISO_F1 = (0.2, 0.4, 0.6, 0.8)  # constant F1 curves
_ISO_DASH = [2, 3]
_ISO_OPACITY = 0.6
_ISO_POINTS = 60  # points per constant F1 curve (the curve is smooth)
_ISO_FONT_SIZE = 10

_LEGEND_PARAM = "gph_pr_legend"  # fixed name of the legend selection (see
# core.legend_selection)


def precision_recall_chart(
    y_true: ArrayLike,
    y_score: ArrayLike | Mapping[str, ArrayLike],
    *,
    pos_label: str | int | bool | None = None,
    labels: ArrayLike | None = None,
    display_labels: Sequence[str] | None = None,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    x_title: str | None = "Recall",
    y_title: str | None = "Precision",
    value_format: ValueFormat | str = ".3f",
    axis_format: ValueFormat | str | None = None,
    show_value_axis: bool = True,
    show_grid: bool = True,
    selection_name: str | None = None,
    zoom: bool = False,
    pan: bool = False,
    threshold_format: str = ".4~g",
    ap_format: str = ".3f",
    show_ap: bool = True,
    show_chance: bool = True,
    show_best: bool = False,
    show_iso_f1: bool = False,
    show_points: bool = False,
    area: bool | None = None,
    step: bool = True,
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
    Precision-recall curve of a classifier: for each threshold of the score, the recall (x: TP /
    positives) against the precision (y: TP / predicted positives). The closer the curve gets to
    the top right corner, the better; the dashed horizontal line is a random model (precision =
    proportion of positives). The average precision (AP, the area under the stepped curve) goes in
    the legend.

    Better than the ROC curve with imbalanced classes (fraud, rare diseases...): it doesn't look at
    true negatives, so it isn't inflated when they are plentiful.

    Hovering highlights the closest threshold and the tooltip gives its threshold, recall,
    precision, F1 and the AP of the curve. A click picks a threshold (e.g. to see the confusion
    matrix with that cutoff).

    Inputs, just as the model gives them (the same as roc_curve_chart)::

        # binary: the score of the positive class or the two columns of predict_proba
        precision_recall_chart(y_test, model.predict_proba(X_test))
        precision_recall_chart(y_test, model.decision_function(X_test))
        # several models (binary): one curve per model
        precision_recall_chart(y_test, {"Logistic": p1, "Naive Bayes": p2})
        # multiclass: predict_proba with one column per class -> one curve per class
        # (one against the rest)
        precision_recall_chart(y_test, model.predict_proba(X_test),
                               labels=model.classes_)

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
        With imbalanced classes it is usually the rare one (the one you want to find). It doesn't
        apply to multiclass.
    labels : classes in the order of the columns of y_score (model.classes_). None = the classes of
        y_true, sorted. In multiclass there must be one per column; in a binary problem with 2
        columns it tells which column is pos_label.
    display_labels : name of each class in the order of `labels` (or of the sorted classes), e.g.
        load_iris().target_names for classes 0, 1, 2. In multiclass it names the curves (legend,
        tooltip and click event). None = the class itself.
    width : "container" fits the container; an int sets the width in px.
    height : height in px. With square, also the width of the plot (if it fits).
    title : chart title (None = no title).
    x_title : title of the x axis (and of the recall in the tooltip). "Recall" by default; None =
        no title (the tooltip says "Recall").
    y_title : title of the y axis (and of the precision in the tooltip). "Precision" by default;
        None = no title (the tooltip says "Precision").
    value_format : d3 format of the recall, the precision and the F1 in the tooltip.
    axis_format : d3 format of the tick labels of both axes (e.g. ".0%" to see them as
        percentages). None = Vega's automatic format (0.0, 0.2...).
    show_value_axis : shows the tick labels (numbers) of both axes. False hides them along with
        their titles.
    show_grid : shows the grid of both axes (both are rates from 0 to 1).
    selection_name : name of the click selection: it picks the closest threshold (it stays marked;
        shift+click for several; another click on the only chosen one releases it). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{"curve": name, "threshold": threshold}]
        and positive is predicted with y_score >= threshold. The point at recall 0 (top left)
        returns threshold None (no positive sample). "curve" is the name of the model (dict), of
        the class (multiclass) or the positive class (binary). None = no selection.
    zoom : mouse wheel zoom on both axes (double click resets it).
    pan : drag to move along both axes (double click resets it).
    threshold_format : d3 format of the threshold in the tooltip. ".4~g" by default: 4 significant
        figures without trailing zeros (0.4321, 0.9996, 12.35).
    ap_format : d3 format of the AP in the legend and the tooltip.
    show_ap : writes the AP in the legend, e.g. "Logistic (AP = 0.912)". With a single unnamed
        curve, the legend is just "AP = 0.912". False = the legend only names the curves (no legend
        with a single curve); the tooltip still gives it.
    show_chance : draws the dashed horizontal line of chance: the proportion of positives, which is
        the precision (and the AP) of a model that scores at random. Gray if it is the same for all
        the curves (a binary problem or several models); in multiclass, one per class in the color
        of its curve.
    show_best : marks on each curve the threshold with the highest F1 (harmonic mean of precision
        and recall), a reasonable cutoff if both matter the same.
    show_iso_f1 : draws in gray the constant F1 curves (0.2, 0.4, 0.6 and 0.8), with their value at
        the top: they help to read the F1 of each point.
    show_points : draws a point at each threshold. Without them, only the one under the cursor and
        the selected ones are visible.
    area : fills the area below each curve (the AP) with its translucent color. None = only with
        one curve (with several they cover each other).
    step : draws the curve in steps, like scikit-learn (PrecisionRecallDisplay): the area below the
        steps is exactly the AP. False = joins the thresholds with straight lines, which
        overestimate the area (precision doesn't vary in a straight line between two thresholds).
    line_width : thickness of the curves in px.
    drop_intermediate : removes the thresholds that fall in the middle of a vertical stretch (they
        only add false positives and don't change the shape of the curve, the AP or the best F1).
        It makes the chart lighter with many samples. False = one point per distinct score, like
        sklearn.metrics.precision_recall_curve by default.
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
        to 1: horizontal at a precision or vertical (axis="x") at a recall (the lowest ones you
        accept). No statistics: the points of a curve are thresholds, not samples. See
        core.RefLine.
    ref_bands : shaded ranges below the curves (list of core.RefBand or dicts with its fields), of
        precision (axis="y", the default) or of recall (axis="x"), from 0 to 1, e.g. the region
        that meets a requirement. See core.RefBand.
    notes : short texts anchored to a point (list of core.Note or dicts with its fields), with the
        recall in `x` and the precision in `y`, e.g. the cutoff in use. Without `position`, the
        text goes to the right of the point or, if it doesn't fit, to its left. On the threshold
        marked by show_best it has no ring of its own. See core.Note.

    The texts of the lines and bands go at the bottom and on the right, where there are no curves.
    `series` is the name of a curve (the model or the class) and only gives its color.

    A curve without positives (e.g. a class without samples) has no recall: it isn't drawn and its
    AP is "n/a". No tooltip_fields: the input is arrays, not a DataFrame with more columns.
    """
    check_legend_position(_NAME, legend_position)
    curves, kind = parse_curves(y_true, y_score, pos_label, labels, display_labels, _NAME)
    data, aps, prevalence = _pr_table(curves, drop_intermediate, threshold_format,
                                      ap_format)
    names = [c.name for c in curves]
    unnamed = kind == "binary"  # a single curve, without a name of its own
    legend_labels = {
        n: legend_label(n, aps[n], show_ap, unnamed, ap_format, "AP") for n in names
    }
    data[_LEGEND] = data[_CURVE].map(legend_labels)
    legend_order = [legend_labels[n] for n in names]
    with_legend = show_legend and (len(names) > 1 or (show_ap and bool(names)))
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

    x_enc, y_enc = x_channel(_RECALL), y_channel(_PRECISION)
    best = data.loc[data[_BEST].astype(bool), [_RECALL, _PRECISION]]
    below, above = rate_annotations(
        ref_lines, ref_bands, notes, x_channel=x_channel, y_channel=y_channel,
        colors={n: theme.scale_color(legend_labels[n]) for n in names},
        value_format=value_format, height=height, box=box, clip=clip,
        rings=list(best.itertuples(index=False, name=None)) if show_best else [],
        ring_size=_BEST_SIZE, beside="left", chart=_NAME,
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

    def opacity(full: float = 1):
        """Opacity of a layer per curve: dimmed if the legend picks others."""
        if legend is None:
            return alt.value(full)
        return alt.when(legend).then(alt.value(full)).otherwise(alt.value(_DIM_LEGEND))

    interpolate = "step-before" if step else "linear"
    order = alt.Order(f"{_STEP}:Q")  # the line joins the points in threshold order
    layers = below

    # 1. Constant F1 curves, below the others, with their value at the top, where they start
    #    (at the end, at recall 1, it would collide with the end of the curves)
    if show_iso_f1:
        iso, iso_labels = _iso_f1()
        layers.append(
            alt.Chart(iso).mark_line(color=theme.NEUTRAL, strokeWidth=1,
                                     strokeDash=_ISO_DASH, opacity=_ISO_OPACITY,
                                     clip=clip)
            .encode(x=x_enc, y=y_enc, detail=f"{_LEVEL}:N")
        )
        layers.append(
            alt.Chart(iso_labels).mark_text(
                color=theme.NEUTRAL, fontSize=_ISO_FONT_SIZE, align="left",
                baseline="top", dx=3, dy=3, clip=clip,
            ).encode(x=x_enc, y=y_enc, text=f"{_LEVEL_TEXT}:N")
        )

    # 2. Chance line: the proportion of positives of each curve. Gray if it is the same in all of
    #    them; otherwise (multiclass), one per curve in the color Vega reads from its scale (this
    #    way it follows Streamlit's palette)
    if show_chance and prevalence:
        values = set(prevalence.values())
        if len(values) == 1:
            chance = pd.DataFrame({_RECALL: [0.0, 1.0], _PRECISION: [values.pop()] * 2})
            layers.append(
                alt.Chart(chance).mark_line(color=theme.NEUTRAL, strokeWidth=1,
                                            strokeDash=_CHANCE_DASH, clip=clip)
                .encode(x=x_enc, y=y_enc)
            )
        else:
            for name, value in prevalence.items():
                chance = pd.DataFrame({_RECALL: [0.0, 1.0], _PRECISION: [value] * 2,
                                       _LEGEND: legend_labels[name]})
                layers.append(
                    alt.Chart(chance)
                    .mark_line(color=theme.scale_color(legend_labels[name]),
                               strokeWidth=1, strokeDash=_CHANCE_DASH, clip=clip)
                    .encode(x=x_enc, y=y_enc, opacity=opacity())
                )

    # 3. Fill below each curve (one layer per curve, with the color of its curve read from the
    #    scale). The area sorts by x (stable: vertical stretches keep the order of the data) and
    #    isn't stacked (stack=None on the y axis)
    if area:
        for name in names:
            layers.append(
                alt.Chart(data[data[_CURVE] == name])
                .mark_area(color=theme.scale_color(legend_labels[name]),
                           fillOpacity=_FILL_ALPHA, interpolate=interpolate, clip=clip)
                .encode(x=x_enc, y=y_enc, opacity=opacity())
            )

    # 4. Curves: they carry the legend and the zoom/pan
    lines = alt.Chart(data).mark_line(
        strokeWidth=line_width, interpolate=interpolate, clip=clip,
    ).encode(x=x_enc, y=y_enc, color=color, order=order, opacity=opacity())
    layers.append(add_params(lines, legend, scales))

    # 5. Best threshold of each curve (highest F1): ring in the color of the curve
    if show_best:
        layers.append(
            alt.Chart(data).transform_filter(alt.datum[_BEST])
            .mark_point(filled=False, size=_BEST_SIZE, strokeWidth=2, clip=clip)
            .encode(x=x_enc, y=y_enc, color=color, opacity=opacity())
        )

    # 6. Texts of the reference lines and bands, and the notes
    layers += above

    # 7. Threshold points: they carry the hover, the click and the tooltip (nearest: the voronoi
    #    copies them). Invisible unless show_points.
    tooltip = _tooltip(kind, x_title, y_title, value_format)
    points = alt.Chart(data).mark_point(filled=True, size=30, clip=clip).encode(
        x=x_enc, y=y_enc, color=color, tooltip=tooltip,
        opacity=opacity() if show_points else alt.value(0),
    )
    layers.append(add_params(points, hover, click))

    # 8. The point under the cursor (and those picked with a click), on top of everything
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


def _pr(curve: Curve, drop_intermediate: bool):
    """
    Recall, precision and threshold of each point of the curve, from recall 0 to 1, its AP and the
    proportion of positives, like sklearn.metrics.precision_recall_curve (in reverse order): one
    point per distinct score, from highest to lowest; the first one, with an infinite threshold, is
    (recall 0, precision 1). None if there are no positives (or it is empty).
    """
    truth, score, last = ranked(curve)
    if not truth.any():
        return None
    tps = np.cumsum(truth)[last].astype(float)
    fps = (last + 1) - tps
    thresholds = score[last]
    if drop_intermediate and len(tps) > 2:
        # Within a vertical stretch (same TP: same recall) only the first point and the last one
        # count
        keep = np.r_[True, (np.diff(tps[:-1]) != 0) | (np.diff(tps[1:]) != 0), True]
        tps, fps, thresholds = tps[keep], fps[keep], thresholds[keep]
    precision = np.r_[1.0, tps / (tps + fps)]
    recall = np.r_[0.0, tps / tps[-1]]
    thresholds = np.r_[np.inf, thresholds]
    # AP: sum of (R_n - R_{n-1}) * P_n, the area below the steps
    ap = float(np.sum(np.diff(recall) * precision[1:]))
    return recall, precision, thresholds, ap, float(truth.mean())


def _pr_table(
    curves: list[Curve], drop_intermediate: bool, threshold_format: str, ap_format: str,
) -> tuple[pd.DataFrame, dict[str, float | None], dict[str, float]]:
    """
    One row per point of each curve, with the tooltip text; the AP of each curve and its proportion
    of positives (only those that are drawn).
    """
    frames, aps, prevalence = [], {}, {}
    for curve in curves:
        pr = _pr(curve, drop_intermediate)
        if pr is None:
            aps[curve.name] = None
            continue
        recall, precision, thresholds, ap, positives = pr
        aps[curve.name], prevalence[curve.name] = ap, positives
        threshold = thresholds_columns(thresholds, threshold_format)
        total = precision + recall
        f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total),
                       where=total > 0)
        frames.append(pd.DataFrame({
            _CURVE: curve.name,
            _RECALL: recall,
            _PRECISION: precision,
            _THRESHOLD: threshold["threshold"],
            _THRESHOLD_TEXT: threshold["text"],
            _AP_TEXT: format_value(ap, ap_format),
            _F1: f1,
            _STEP: np.arange(len(recall)),
            _BEST: np.arange(len(recall)) == int(np.argmax(f1)),
        }))
    columns = [_CURVE, _RECALL, _PRECISION, _THRESHOLD, _THRESHOLD_TEXT, _AP_TEXT, _F1,
               _STEP, _BEST]
    data = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
    data[_ROW] = np.arange(len(data))
    return data, aps, prevalence


def _iso_f1() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Constant F1 curves: precision = F1 * recall / (2 * recall - F1), from precision 1 (recall = F1
    / (2 - F1)) to recall 1; and the position of their text (at the start).
    """
    frames, ends = [], []
    for level in _ISO_F1:
        recall = np.linspace(level / (2 - level), 1, _ISO_POINTS)
        precision = level * recall / (2 * recall - level)
        frames.append(pd.DataFrame({_RECALL: recall, _PRECISION: precision,
                                    _LEVEL: level}))
        ends.append({_RECALL: level / (2 - level), _PRECISION: 1.0,
                     _LEVEL_TEXT: f"F1 = {level:g}"})
    return pd.concat(frames, ignore_index=True), pd.DataFrame(ends)


# ---------------------------------------------------------------- encoding


def _tooltip(kind: str, x_title: str | None, y_title: str | None,
             value_format: str) -> list[alt.Tooltip]:
    """Tooltip of a threshold: curve (if there are several), threshold, recall, precision, F1
    and AP."""
    tips = []
    if kind != "binary":
        tips.append(alt.Tooltip(f"{_CURVE}:N", title="Model" if kind == "models" else "Class"))
    tips += [
        alt.Tooltip(f"{_THRESHOLD_TEXT}:N", title="Threshold"),
        alt.Tooltip(f"{_RECALL}:Q", title=x_title or "Recall", format=value_format),
        alt.Tooltip(f"{_PRECISION}:Q", title=y_title or "Precision", format=value_format),
        alt.Tooltip(f"{_F1}:Q", title="F1", format=value_format),
        alt.Tooltip(f"{_AP_TEXT}:N", title="AP"),
    ]
    return tips
