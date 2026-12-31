"""
Legend highlight (legend_highlight): the legend of each chart must respond to clicks. When adding
a chart with legend highlight, add it to CHARTS.

Vega-Lite merges the legends of all the layers and keeps that of the first layer with color: if
the legend selection is in another layer, the legend is drawn but doesn't respond, and to_dict()
doesn't catch it (it happened in boxplot and dual_axis). That's why the spec is compiled with
vl-convert and the legend is checked to be interactive.
"""

import inspect
import json
import re

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import legend_selection
from grapharium.core.legend import LEGEND_POSITIONS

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


# ---------- legend_position ----------

# Charts with a figure (a ring, a square plot) centered in the width: they place the legend at its
# sides themselves (orient="none"), right next to it
SELF_PLACED = {"donut_chart", "precision_recall_chart", "prediction_error_chart",
               "roc_curve_chart"}

_BARS = dict(x="month", y="amount", series="kind")
_PLACES = DF.assign(lon=[0, 10, 20, 30, 40, 50], lat=[0, 10, 20, 30, 40, 50])
_SQUARE = {"type": "FeatureCollection", "features": [
    {"type": "Feature", "properties": {"name": name}, "geometry": {
        "type": "Polygon", "coordinates": [[[i, 0], [i, 1], [i + 1, 1], [i + 1, 0], [i, 0]]]}}
    for i, name in enumerate(["Jan", "Feb", "Mar"])
]}

# Every chart with legend_position: its arguments and the position by default
POSITIONS = {
    "boxplot_chart": ((DF,), _BARS, "right"),
    "bubble_map_chart": ((_PLACES, "amount"), dict(color="other", color_scheme="sequential"),
                         "right"),
    "bump_chart": ((DF,), dict(**_BARS, ranking="descending", show_legend=True), "top"),
    "choropleth_chart": ((DF.iloc[::2],), dict(region="month", value="amount",
                                               geography=_SQUARE), "bottom"),
    "cluster_chart": ((DF, "kind"), dict(features=["amount", "other"]), "right"),
    "confusion_matrix_chart": (([0, 1, 1, 0], [0, 1, 0, 0]), {}, "right"),
    "connection_map_chart": ((_PLACES,), dict(series="kind", stop="month"), "right"),
    "donut_chart": ((DF,), dict(x="kind", y="amount"), "right"),
    "dual_axis_chart": ((DF.iloc[::2],), dict(x="month", y="amount", y2="other"), "top"),
    "dumbbell_chart": ((DF,), _BARS, "top"),
    "forecast_chart": ((pd.DataFrame({"t": [1, 2, 3], "a": [1, 2, None], "f": [None, None, 3]}),),
                       dict(x="t", actual="a", forecast="f"), "top"),
    "gantt_chart": ((_TASKS,), dict(color="team"), "top"),
    "grouped_bar_chart": ((DF,), _BARS, "top"),
    "heatmap_chart": ((DF,), dict(x="month", y="kind", value="amount"), "right"),
    "histogram_chart": ((DF,), dict(x="amount", series="kind"), "right"),
    "isotype_chart": ((DF,), _BARS, "top"),
    "learning_curve_chart": (({"loss": [1.0, 0.6], "val_loss": [1.1, 0.8]},), {}, "top"),
    "line_chart": ((DF,), _BARS, "top"),
    "packed_bubble_chart": ((DF,), dict(x="kind", y="amount"), "top"),
    "pca_variance_chart": (([0.6, 0.3, 0.1],), {}, "top"),
    "percent_stacked_bar_chart": ((DF,), _BARS, "top"),
    "point_map_chart": ((_PLACES,), dict(color="kind"), "right"),
    "precision_recall_chart": ((Y_TRUE, {"A": Y_SCORE, "B": Y_SCORE ** 2}), {}, "right"),
    "prediction_error_chart": ((Y_SCORE, {"A": Y_SCORE * 0.9, "B": Y_SCORE ** 2}), {}, "right"),
    "radar_chart": ((DF,), _BARS, "top-left"),
    "roc_curve_chart": ((Y_TRUE, {"A": Y_SCORE, "B": Y_SCORE ** 2}), {}, "right"),
    "scatter_chart": ((DF,), dict(x="amount", y="other", color="kind", size="amount"), "right"),
    "stacked_bar_chart": ((DF,), _BARS, "top"),
    "surface_map_chart": ((_PLACES,), dict(value="amount"), "right"),
    "target_bar_chart": ((DF.iloc[::2].assign(goal=5),),
                         dict(x="month", y="amount", target="goal"), "top"),
    "treemap_chart": ((DF,), _BARS, "top"),
    "waterfall_chart": ((DF.iloc[:2],), dict(x="kind", y="amount"), "top"),
}


def _positioned(name: str, **options) -> list[dict]:
    """Legends of the chart compiled to Vega (with vl-convert)."""
    vlc = pytest.importorskip("vl_convert")
    args, kwargs, _ = POSITIONS[name]
    return list(_legends(vlc.vegalite_to_vega(
        getattr(gph, name)(*args, **kwargs, **options).to_dict())))


def test_every_chart_with_a_legend_has_legend_position():
    with_legend = {name for name in gph.__all__ if name.endswith("_chart")
                   and "show_legend" in inspect.signature(getattr(gph, name)).parameters}
    assert set(POSITIONS) == with_legend


@pytest.mark.parametrize("name", POSITIONS)
def test_legend_position(name):
    clicks = {}
    for position in (None, *LEGEND_POSITIONS):
        legends = _positioned(name, **({"legend_position": position} if position else {}))
        # Vega leaves out the orientation when it is its default one ("right")
        orients = {legend.get("orient", "right") for legend in legends}
        side = position or POSITIONS[name][2]
        assert orients == {"none" if name in SELF_PLACED and side in ("left", "right") else side}
        clicks[position] = any(part.get("interactive") for legend in legends
                               for part in legend.get("encode", {}).values())
    assert len(set(clicks.values())) == 1  # the legend responds the same in every position


@pytest.mark.parametrize("name", POSITIONS)
def test_legend_position_invalid(name):
    args, kwargs, _ = POSITIONS[name]
    with pytest.raises(ValueError, match=rf"^{name}: legend_position must be one of"):
        getattr(gph, name)(*args, **kwargs, legend_position="middle")


def test_automatic_legend_position():
    # bump: at the top with few series in color, on the right with many
    many = pd.DataFrame([(m, f"S{i}", float(i)) for m in (1, 2) for i in range(8)],
                        columns=["month", "kind", "amount"])
    legend = _color_legend(gph.bump_chart(many, **_BARS, ranking="descending", show_legend=True))
    assert legend["orient"] == "right"
    # histogram: at the top with a threshold
    assert _color_legend(gph.histogram_chart(DF, x="amount", threshold=6))["orient"] == "top"
    side = gph.histogram_chart(DF, x="amount", threshold=6, legend_position="left")
    assert _color_legend(side)["orient"] == "left"


def _color_legend(chart) -> dict:
    """First legend of the color channel in the layers of the chart."""
    return next(legend for layer in chart.to_dict()["layer"]
                if (legend := layer.get("encoding", {}).get("color", {}).get("legend")))


@pytest.mark.parametrize("build", [
    lambda df, **kw: gph.line_chart(df, x="other", y="amount", series="kind",
                                    end_labels="series", **kw),
    lambda df, **kw: gph.bump_chart(df, **_BARS, ranking="descending", show_legend=True, **kw),
])
def test_legend_on_the_right_leaves_room_for_the_end_labels(build):
    # Vega doesn't count the names at the end of the lines: the legend was drawn over them
    name = "A long series name"
    df = DF.assign(kind=DF["kind"].replace("A", name))
    legend = _color_legend(build(df, legend_position="right"))
    assert legend["offset"] > 6 * len(name)
    # At the top there is nothing to avoid; with zoom/pan the names go inside the data area
    assert "offset" not in _color_legend(build(df, legend_position="top"))
    assert "offset" not in _color_legend(build(df, legend_position="right", zoom=True))


def _at(expression, width: float, height: float) -> float:
    """Value of a Vega expression made only of numbers, max, min, width and height."""
    text = expression["expr"] if isinstance(expression, dict) else str(expression)
    return eval(text, {"__builtins__": {}}, {"max": max, "min": min, "width": width,
                                             "height": height})


@pytest.mark.parametrize("width", [320, 500, 1400])
@pytest.mark.parametrize("name", sorted(SELF_PLACED))
def test_legend_next_to_a_centered_figure(name, width):
    """At the sides: legend and figure inside the chart, without overlapping, and centered."""
    height = 300
    args, kwargs, _ = POSITIONS[name]
    edges = {}
    for side in ("left", "right"):
        spec = getattr(gph, name)(*args, **kwargs, legend_position=side).to_dict()
        legend_x = _at(_first_legend(spec)["legendX"], width, height)
        if name == "donut_chart":
            mark = spec["layer"][0]["mark"]
            center, radius = (_at(mark[k], width, height) for k in ("x", "radius"))
            start, end = center - radius, center + radius
        else:
            scale = next(layer["encoding"]["x"]["scale"] for layer in spec["layer"]
                         if "rangeMin" in layer["encoding"]["x"].get("scale", {}))
            start, end = (_at(scale[k], width, height) for k in ("rangeMin", "rangeMax"))
        assert 0 <= legend_x <= width and 0 <= start < end <= width + 1e-6
        assert legend_x < start if side == "left" else legend_x > end
        edges[side] = (legend_x, start, end)
    # The same block mirrored: the figure has the same size and moves away from the legend
    left, right = edges["left"], edges["right"]
    assert left[2] - left[1] == pytest.approx(right[2] - right[1])
    assert left[1] > right[1]


def _first_legend(spec: dict) -> dict:
    return next(legend for layer in spec["layer"]
                if (legend := layer.get("encoding", {}).get("color", {}).get("legend")))


@pytest.mark.parametrize("position", ["top", "bottom"])
def test_horizontal_legend_is_centered_and_wraps(position):
    names = [f"Category number {i}" for i in range(6)]
    df = pd.DataFrame({"category": names, "value": range(1, 7)})

    def legend(width):
        spec = gph.donut_chart(df, legend_position=position, width=width).to_dict()
        columns = _first_legend(spec)["columns"]["expr"]
        test, rest = columns.split(" ? ")
        one_row, wrapped = rest.split(" : ")
        fits = eval(test, {"__builtins__": {}}, {"width": width})
        return int(one_row) if fits else eval(
            wrapped, {"__builtins__": {}}, {"max": max, "floor": lambda v: v // 1, "width": width})

    assert legend(1200) == 6  # in a row
    assert 1 < legend(400) < 6  # in several
    assert legend(100) == 1
    config = gph.donut_chart(df, legend_position=position).to_dict()["config"]
    assert "middle" in config["legend"]["layout"]["expr"]
    # At the sides and without a legend, the chart has no config of its own
    for options in ({}, {"legend_position": "left"}, {"show_legend": False,
                                                      "legend_position": position}):
        spec = gph.donut_chart(df, **options).to_dict()
        assert "layout" not in spec.get("config", {}).get("legend", {})


@pytest.mark.parametrize("position", ["top", "bottom"])
@pytest.mark.parametrize("name, options", [
    ("heatmap_chart", {"square_cells": True}), ("confusion_matrix_chart", {}),
])
def test_horizontal_legend_is_centered_on_a_square_matrix(name, options, position):
    args, kwargs, _ = POSITIONS[name]

    def is_centered(**more):
        spec = getattr(gph, name)(*args, **{**kwargs, **options, **more}).to_dict()
        layout = spec.get("config", {}).get("legend", {}).get("layout", {})
        return "middle" in layout.get("expr", "")

    assert is_centered(legend_position=position)
    # Cells that fill the width, legend at a side or no legend: no config of its own
    assert not is_centered(legend_position=position, square_cells=False)
    assert not is_centered(legend_position=position, show_legend=False)
    assert not is_centered(legend_position="left")
    assert not is_centered()


def test_horizontal_legend_stays_inside_the_chart():
    vlc = pytest.importorskip("vl_convert")
    df = pd.DataFrame({"category": [f"Category number {i}" for i in range(6)], "value": 1.0})
    svg = vlc.vegalite_to_svg(
        gph.donut_chart(df, legend_position="bottom", width=300, height=200).to_dict())
    # Vega widens the drawing when something sticks out: 300 px plus the padding
    assert float(re.search(r'<svg[^>]* width="([\d.]+)"', svg)[1]) <= 320
