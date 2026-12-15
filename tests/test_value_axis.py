"""
Common value axis options (show_value_axis / show_grid) in all the charts that have one. When
adding a chart with a value axis, add it to CHARTS.
"""

import inspect

import altair as alt
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import value_axis

DF = pd.DataFrame({
    "month": ["Jan", "Jan", "Feb", "Feb"],
    "kind": ["A", "B", "A", "B"],
    "amount": [10.0, 5.0, 3.0, 8.0],  # no negatives: the 100% bar would warn
    "goal": [12.0, 4.0, 5.0, 6.0],  # target of target_bar
})


def _linear_gauge(df: pd.DataFrame, x: str, y: str, **kwargs) -> alt.LayerChart:
    """linear_gauge_chart receives a number, not a DataFrame: the total of `y` against 30."""
    return gph.linear_gauge_chart(df[y].sum(), 30, **kwargs)


def _histogram(df: pd.DataFrame, x: str, y: str, **kwargs) -> alt.LayerChart:
    """histogram_chart distributes a single numeric column: that of the values (`y`)."""
    return gph.histogram_chart(df, x=y, **kwargs)


def _histogram_boxplot(df: pd.DataFrame, x: str, y: str, **kwargs) -> alt.LayerChart:
    """histogram_boxplot_chart also distributes a single column: that of the values."""
    return gph.histogram_boxplot_chart(df, x=y, **kwargs)


def _roc_curve(df: pd.DataFrame, x: str, y: str, **kwargs) -> alt.LayerChart:
    """roc_curve_chart receives labels and scores: positive = amount > 6, score = amount."""
    return gph.roc_curve_chart(df[y] > 6, df[y], **kwargs)


def _feature_importance(
    df: pd.DataFrame, x: str, y: str, orientation: str = "horizontal", **kwargs,
) -> alt.LayerChart:
    """
    feature_importance_chart receives the importance: one value per row (the amounts). Explicit
    orientation so the test tries both (see _supported).
    """
    return gph.feature_importance_chart(df[y].to_numpy(), orientation=orientation,
                                        **kwargs)


def _cluster(df: pd.DataFrame, x: str, y: str, **kwargs) -> alt.LayerChart:
    """cluster_chart groups rows: cluster = `x`, variables = `y` and "goal" (two: no PCA)."""
    return gph.cluster_chart(df, df[x], features=[y, "goal"], **kwargs)


def _pca_variance(df: pd.DataFrame, x: str, y: str, **kwargs) -> alt.LayerChart:
    """pca_variance_chart receives the data: the PCA of `y` and "goal" (two components)."""
    return gph.pca_variance_chart(df[[y, "goal"]], **kwargs)


def _precision_recall(df: pd.DataFrame, x: str, y: str, **kwargs) -> alt.LayerChart:
    """precision_recall_chart, like roc_curve_chart: positive = amount > 6, score = amount."""
    return gph.precision_recall_chart(df[y] > 6, df[y], **kwargs)


def _prediction_error(df: pd.DataFrame, x: str, y: str, **kwargs) -> alt.LayerChart:
    """prediction_error_chart receives actual and predicted: actual = `y`, predicted =
    "goal"."""
    return gph.prediction_error_chart(df[y], df["goal"], **kwargs)


def _learning_curve(df: pd.DataFrame, x: str, y: str, **kwargs) -> alt.LayerChart:
    """learning_curve_chart receives a history: train = `y`, validation = "goal"."""
    return gph.learning_curve_chart({"loss": df[y], "val_loss": df["goal"]}, **kwargs)


def _forecast(df: pd.DataFrame, x: str, y: str, **kwargs) -> alt.LayerChart:
    """forecast_chart: actual = `y`, forecast = "goal" and an interval around it."""
    df = df.assign(low=df["goal"] - 1, high=df["goal"] + 1)
    return gph.forecast_chart(df, x=x, actual=y, forecast="goal",
                              intervals={"80%": ("low", "high")}, **kwargs)


# Each chart with the minimum arguments to build it with DF
CHARTS = {
    "stacked_bar": (gph.stacked_bar_chart, {"series": "kind"}),
    "grouped_bar": (gph.grouped_bar_chart, {"series": "kind"}),
    "percent_stacked_bar": (gph.percent_stacked_bar_chart, {"series": "kind"}),
    "boxplot": (gph.boxplot_chart, {"series": "kind"}),
    "histogram": (_histogram, {"series": "kind", "display": "both"}),
    "histogram_boxplot": (_histogram_boxplot, {"show_points": True}),
    "waterfall": (gph.waterfall_chart, {}),
    "target_bar": (gph.target_bar_chart, {"target": "goal"}),
    "dumbbell": (gph.dumbbell_chart, {"series": "kind"}),
    "bar": (gph.bar_chart, {}),
    "bar_lollipop": (gph.bar_chart, {"style": "lollipop"}),
    # The value axis is that of the ranks (computed from the amounts)
    "bump": (gph.bump_chart, {"series": "kind", "ranking": "descending"}),
    "line": (gph.line_chart, {"series": "kind"}),
    "extremes_line": (gph.extremes_line_chart, {}),
    "forecast": (_forecast, {}),
    "forecast_lines": (_forecast, {"interval_style": "lines"}),
    "dual_axis": (gph.dual_axis_chart, {"y2": "goal"}),
    "dual_axis_bar": (gph.dual_axis_chart, {"y2": "goal", "y_mark": "bar"}),
    # text x: no points, but with axes. label: test_options_compile asks for show_labels
    "scatter": (gph.scatter_chart, {"color": "kind", "label": "kind"}),
    # Poles = "kind" on both sides; domain that covers the amounts of DF
    "bipolar_bar": (gph.bipolar_bar_chart, {"left": "kind", "right": "kind",
                                            "domain": (0, 12)}),
    "linear_gauge": (_linear_gauge, {"thresholds": (10, 20)}),
    "roc_curve": (_roc_curve, {"show_best": True}),
    "feature_importance": (_feature_importance, {}),
    # label: test_options_compile asks for show_labels
    "cluster": (_cluster, {"label": "kind", "show_centroids": True}),
    "pca_variance": (_pca_variance, {"threshold": 0.5}),
    "precision_recall": (_precision_recall, {"show_best": True, "show_iso_f1": True}),
    "prediction_error": (_prediction_error, {}),
    "prediction_error_residuals": (_prediction_error, {"kind": "residuals"}),
    "learning_curve": (_learning_curve, {"show_gap": True}),
}
# Charts without an orientation parameter whose value axis is horizontal (the others without it
# are always vertical)
ALWAYS_HORIZONTAL = {"bipolar_bar", "linear_gauge"}
COMBOS = [(True, True), (False, True), (True, False), (False, False)]


def _supported(fn, **kwargs) -> dict:
    """Only the arguments the chart supports (not all of them have orientation...)."""
    params = inspect.signature(fn).parameters
    return {k: v for k, v in kwargs.items() if k in params}


def _layers(spec: dict) -> list[dict]:
    """Layers of the spec, also those of nested layers (e.g. one group per axis)."""
    out = []
    for layer in spec["layer"]:
        out += _layers(layer) if "layer" in layer else [layer]
    return out


def _value_axis_of(spec: dict, orientation: str) -> dict:
    """Value axis of the first layer that defines it (the bars)."""
    channel = "y" if orientation == "vertical" else "x"
    return next(
        layer["encoding"][channel]["axis"] for layer in _layers(spec)
        if "axis" in layer.get("encoding", {}).get(channel, {})
    )


def test_value_axis_helper():
    assert value_axis().to_dict() == {"grid": True}
    assert value_axis(".0%").to_dict() == {"grid": True, "format": ".0%"}
    hidden = value_axis(show_axis=False, show_grid=False).to_dict()
    assert hidden == {"grid": False, "labels": False, "ticks": False, "domain": False,
                      "title": None}
    assert isinstance(value_axis(show_axis=False, show_grid=False), alt.Axis)  # never None


@pytest.mark.parametrize(("style", "dash"), [("dashed", [6, 4]), ("dotted", [1, 3])])
def test_grid_style(style, dash):
    try:
        gph.set_grid_style(style)
        assert value_axis().to_dict()["gridDash"] == dash
        assert "gridDash" not in value_axis(show_grid=False).to_dict()  # no grid, nothing
        gph.set_grid_style("solid")
        assert "gridDash" not in value_axis().to_dict()
    finally:
        gph.set_grid_style("solid")  # don't contaminate the other tests


def test_grid_style_rejects_unknown():
    with pytest.raises(ValueError):
        gph.set_grid_style("wavy")


@pytest.mark.parametrize("name", CHARTS)
def test_grid_style_compiles_in_vega_lite(name):
    vlc = pytest.importorskip("vl_convert")
    fn, kwargs = CHARTS[name]
    try:
        gph.set_grid_style("dashed")
        spec = fn(DF, x="month", y="amount", **kwargs).to_dict()
    finally:
        gph.set_grid_style("solid")
    vlc.vegalite_to_vega(spec)


@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize(("show_value_axis", "show_grid"), COMBOS)
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_options_reach_the_value_axis(name, show_value_axis, show_grid, orientation):
    fn, kwargs = CHARTS[name]
    if not _supported(fn, orientation=orientation):
        native = "horizontal" if name in ALWAYS_HORIZONTAL else "vertical"
        if orientation != native:
            pytest.skip(f"{name} has no orientation (always {native})")
    spec = fn(
        DF, x="month", y="amount", y_title="Amount", show_value_axis=show_value_axis,
        show_grid=show_grid, **_supported(fn, orientation=orientation), **kwargs,
    ).to_dict()
    axis = _value_axis_of(spec, orientation)
    assert axis["grid"] is show_grid
    assert axis.get("labels", True) is show_value_axis
    assert axis.get("ticks", True) is show_value_axis
    if not show_value_axis:
        assert axis["title"] is None  # without tick labels there is no title either


@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize(("show_value_axis", "show_grid"), COMBOS)
def test_options_compile_in_vega_lite(name, show_value_axis, show_grid):
    # to_dict() only validates the schema; compiling catches Vega-Lite errors when merging the axes
    # of the layers (e.g. axis=None on one layer and the default one on others)
    vlc = pytest.importorskip("vl_convert")
    fn, kwargs = CHARTS[name]
    spec = fn(DF, x="month", y="amount", show_value_axis=show_value_axis,
              show_grid=show_grid, **_supported(fn, show_labels=True), **kwargs).to_dict()
    vlc.vegalite_to_vega(spec)
