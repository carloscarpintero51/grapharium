"""
Legend highlight (legend_highlight): the legend of each chart must respond to clicks. When adding
a chart with legend highlight, add it to CHARTS.

Vega-Lite merges the legends of all the layers and keeps that of the first layer with color: if
the legend selection is in another layer, the legend is drawn but doesn't respond, and to_dict()
doesn't catch it (it happened in boxplot and dual_axis). That's why the spec is compiled with
vl-convert and the legend is checked to be interactive.
"""

import json
import re

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import legend_selection

DF = pd.DataFrame({
    "month": ["Jan", "Jan", "Feb", "Feb", "Mar", "Mar"],
    "kind": ["A", "B", "A", "B", "A", "B"],
    "amount": [10.0, 5.0, 3.0, 8.0, 6.0, 7.0],
    "other": [1.0, 2.0, 3.0, 2.0, 1.0, 4.0],
})
_TASKS = pd.DataFrame({
    "task": ["a", "b", "c"], "start": ["2026-01-01", "2026-01-02", "2026-01-06"],
    "end": ["2026-01-05", "2026-01-08", "2026-01-09"], "owner": ["x", "x", "y"],
    "team": ["T1", "T2", "T1"], "progress": [1.0, 0.5, 0.0], "icon": ["star", None, "home"],
})
RNG = np.random.default_rng(0)
Y_TRUE = RNG.integers(0, 2, 60)
Y_SCORE = RNG.random(60) + Y_TRUE * 0.3

# Each chart built with legend highlight (on by default)
CHARTS = {
    "boxplot": lambda: gph.boxplot_chart(DF, x="month", y="amount", series="kind"),
    "boxplot_zoom": lambda: gph.boxplot_chart(DF, x="month", y="amount", series="kind",
                                              legend_zoom=True, show_points=True),
    "boxplot_points": lambda: gph.boxplot_chart(DF, x="month", y="amount", series="kind",
                                                show_points=True, show_mean=True),
    "dual_axis": lambda: gph.dual_axis_chart(DF, x="month", y="amount", y2="other"),
    "dual_axis_bar": lambda: gph.dual_axis_chart(DF, x="month", y="amount", y2="other",
                                                 y_mark="bar"),
    "dual_axis_zoom": lambda: gph.dual_axis_chart(
        DF.assign(day=range(len(DF))), x="day", y="amount", y2="other", zoom=True),
    "roc_curve": lambda: gph.roc_curve_chart(Y_TRUE, {"A": Y_SCORE, "B": Y_SCORE ** 2}),
    "precision_recall": lambda: gph.precision_recall_chart(
        Y_TRUE, {"A": Y_SCORE, "B": Y_SCORE ** 2}),
    "prediction_error": lambda: gph.prediction_error_chart(
        Y_SCORE, {"A": Y_SCORE * 0.9, "B": Y_SCORE ** 2}),
    "learning_curve": lambda: gph.learning_curve_chart(
        {"loss": [1.0, 0.6, 0.4], "val_loss": [1.1, 0.8, 0.9]}, show_gap=True),
    "learning_curve_std": lambda: gph.learning_curve_chart(
        ([10, 20, 30], Y_SCORE[:15].reshape(3, 5), Y_SCORE[15:30].reshape(3, 5))),
    "line": lambda: gph.line_chart(DF, x="month", y="amount", series="kind"),
    "line_zoom": lambda: gph.line_chart(DF, x="month", y="amount", series="kind",
                                        legend_zoom=True),
    "scatter": lambda: gph.scatter_chart(DF, x="amount", y="other", color="kind"),
    "cluster": lambda: gph.cluster_chart(DF, "kind", features=["amount", "other"]),
    "scatter_zoom": lambda: gph.scatter_chart(DF, x="amount", y="other", color="kind",
                                              legend_zoom=True),
    "stacked_bar": lambda: gph.stacked_bar_chart(DF, x="month", y="amount", series="kind"),
    "grouped_bar": lambda: gph.grouped_bar_chart(DF, x="month", y="amount", series="kind"),
    "grouped_bar_zoom": lambda: gph.grouped_bar_chart(DF, x="month", y="amount",
                                                      series="kind", legend_zoom=True),
    "stacked_bar_zoom": lambda: gph.stacked_bar_chart(DF, x="month", y="amount",
                                                      series="kind", legend_zoom=True,
                                                      show_labels=True,
                                                      show_segment_labels=True),
    "histogram": lambda: gph.histogram_chart(DF, x="amount", series="kind"),
    "radar": lambda: gph.radar_chart(DF, x="month", y="amount", series="kind"),
    "bump": lambda: gph.bump_chart(DF, x="month", y="amount", series="kind",
                                   ranking="descending", show_legend=True),
    "bump_highlight": lambda: gph.bump_chart(DF, x="month", y="amount", series="kind",
                                             ranking="descending", show_legend=True,
                                             highlight=["B"], zoom=True),
    "bubble_map": lambda: gph.bubble_map_chart(
        DF.assign(lon=[0, 10, 20, 30, 40, 50], lat=[0, 10, 20, 30, 40, 50]), "amount",
        color="kind", show_labels=True, selection_name="pick"),
    "connection_map": lambda: gph.connection_map_chart(
        DF.assign(lon=[0, 10, 20, 30, 40, 50], lat=[0, 10, 20, 30, 40, 50]),
        series="kind", stop="month", show_labels=True, selection_name="pick"),
    "point_map": lambda: gph.point_map_chart(
        DF.assign(lon=[0, 10, 20, 30, 40, 50], lat=[0, 10, 20, 30, 40, 50]),
        color="kind", label="kind", show_labels=True, selection_name="pick"),
    "gantt": lambda: gph.gantt_chart(_TASKS, color="team", progress="progress"),
    "gantt_zoom": lambda: gph.gantt_chart(_TASKS, color="team", row="owner", icon="icon",
                                          legend_zoom=True, today="2026-01-04",
                                          selection_name="pick", zoom=True),
    "donut": lambda: gph.donut_chart(DF, x="kind", y="amount"),
    "waterfall": lambda: gph.waterfall_chart(DF, x="kind", y="amount"),
    "treemap": lambda: gph.treemap_chart(DF, x="month", y="amount", series="kind"),
    "treemap_zoom": lambda: gph.treemap_chart(DF, x="month", y="amount", series="kind",
                                              legend_zoom=True),
}


def _is_legend(param: dict) -> bool:
    """Parameter bound to the legend (bind="legend" or {"legend": events})."""
    bind = param.get("bind")
    return bind == "legend" or (isinstance(bind, dict) and "legend" in bind)


def _legends(node: dict):
    """Legends of the compiled Vega spec (also those of nested groups)."""
    yield from node.get("legends", [])
    for mark in node.get("marks", []):
        yield from _legends(mark)


@pytest.mark.parametrize("name", CHARTS)
def test_legend_responds_to_clicks(name):
    vlc = pytest.importorskip("vl_convert")
    vega = vlc.vegalite_to_vega(CHARTS[name]().to_dict())
    legends = list(_legends(vega))
    assert legends, "the chart has no legend"
    assert any(part.get("interactive") for leg in legends
               for part in leg.get("encode", {}).values()), (
        "the legend is drawn but ignores clicks: put the legend selection on the first "
        "layer with color (see core.legend_selection)"
    )


@pytest.mark.parametrize("name", ["boxplot", "dual_axis", "dual_axis_bar", "roc_curve",
                                  "precision_recall", "line_zoom", "scatter_zoom", "grouped_bar_zoom",
                                  "stacked_bar_zoom", "boxplot_zoom"])
def test_legend_store_survives_streamlit_renaming(name):
    """
    The toggle of core.legend_selection names its store in an expression. Streamlit renames the
    automatic parameters but not the text of the expressions: each data('<name>_store') must still
    exist or the chart comes out empty.
    """
    vega_charts = pytest.importorskip("streamlit.elements.vega_charts")
    raw = json.dumps(CHARTS[name]().to_dict())
    spec = json.loads(vega_charts._stabilize_vega_json_spec(raw))
    names = {p["name"] for p in spec.get("params", [])}
    stores = set(re.findall(r"data\('([^']+)_store'\)", json.dumps(spec)))
    assert stores and stores <= names


@pytest.mark.parametrize("name", ["boxplot", "dual_axis"])
def test_legend_highlight_off(name):
    build = {
        "boxplot": lambda: gph.boxplot_chart(DF, x="month", y="amount", series="kind",
                                             legend_highlight=False),
        "dual_axis": lambda: gph.dual_axis_chart(DF, x="month", y="amount", y2="other",
                                                 legend_highlight=False),
    }[name]
    spec = build().to_dict()
    assert spec.get("params") and not any(_is_legend(p) for p in spec["params"])


def test_legend_selection_toggle():
    # It toggles only with shift or on the only series already chosen: a click on another one
    # selects only that one and a second click on the same one releases it
    param = legend_selection("_gph_series", "gph_test_legend")
    select = param.param.select.to_dict()
    assert param.name == "gph_test_legend"
    assert select["fields"] == ["_gph_series"]
    assert select["toggle"].startswith("event.shiftKey ||")
    assert "data('gph_test_legend_store')" in select["toggle"]


def test_legend_selection_clears_on_empty_click():
    param = legend_selection("_gph_series", "gph_test_legend")
    select = param.param.select.to_dict()
    # A click on an empty space (background, axes, hover voronoi) clears, except on the legend; and
    # no click outside the legend picks a series
    assert select["clear"].startswith("click[")
    assert "isVoronoi" in select["clear"] and "'legend') < 0" in select["clear"]
    assert select["on"] == "click[false]"
    # The legend only listens to clicks on itself: otherwise, a click on a shape applied the last
    # chosen value again
    legend_stream = param.param.bind["legend"]
    assert legend_stream.startswith("click[") and "'legend') >= 0" in legend_stream


# Charts with show_legend=False: no legend and no selection bound to it (there is no legend to
# click)
NO_LEGEND = {
    "grouped_bar": lambda: gph.grouped_bar_chart(DF, x="month", y="amount", series="kind",
                                                 show_legend=False),
    "stacked_bar": lambda: gph.stacked_bar_chart(DF, x="month", y="amount", series="kind",
                                                 show_legend=False, show_segment_labels=True),
    "percent_stacked_bar": lambda: gph.percent_stacked_bar_chart(
        DF, x="month", y="amount", series="kind", show_legend=False),
    "dumbbell": lambda: gph.dumbbell_chart(DF, x="month", y="amount", series="kind",
                                           show_legend=False, show_labels=True),
    "waterfall": lambda: gph.waterfall_chart(DF, x="kind", y="amount", show_legend=False),
    "target_bar": lambda: gph.target_bar_chart(
        DF.assign(goal=DF["amount"] + 1), x="month", y="amount", target="goal",
        show_legend=False),
}


@pytest.mark.parametrize("name", NO_LEGEND)
def test_show_legend_off(name):
    spec = NO_LEGEND[name]().to_dict()
    params = [p for layer in [spec, *spec.get("layer", [])] for p in layer.get("params", [])]
    assert not any(_is_legend(p) for p in params)
    vlc = pytest.importorskip("vl_convert")
    assert not list(_legends(vlc.vegalite_to_vega(spec)))
