"""
core.static_domains: sets the domain Vega-Lite would compute (so the layers filtered by the hover
don't recompute the scales) without changing what is drawn.
"""

import json
import re

import altair as alt
import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import Note, RefBand, RefLine, static_domains
from grapharium.correlation import scatter as scatter_module
from grapharium.custom import extremes_line as extremes_module
from grapharium.evolution import dual_axis as dual_axis_module
from grapharium.evolution import forecast as forecast_module
from grapharium.evolution import line as line_module
from grapharium.map import _geo
from grapharium.ml import learning_curve as learning_curve_module
from grapharium.map import bubble_map as bubble_map_module
from grapharium.map import point_map as point_map_module

vlc = pytest.importorskip("vl_convert")

RNG = np.random.default_rng(0)
POINTS = pd.DataFrame({
    "x": RNG.normal(5, 2, 120), "y": RNG.normal(50, 10, 120),
    "group": RNG.choice(list("ABC"), 120), "size": RNG.uniform(1, 9, 120),
    "name": [f"p{i}" for i in range(120)],
})
DATES = pd.date_range("2021-01-01", periods=60)
SERIES = pd.DataFrame({
    "date": np.tile(DATES, 2), "series": np.repeat(["A", "B"], 60),
    "value": RNG.normal(size=120).cumsum() + 30,
})
SERIES.loc[[10, 11, 80], "value"] = np.nan  # gaps and an isolated point
WIDE = SERIES.pivot(index="date", columns="series", values="value").reset_index()
PLACES = pd.DataFrame({
    "lon": RNG.uniform(-120, -75, 40), "lat": RNG.uniform(28, 47, 40),
    "value": RNG.normal(10, 6, 40), "kind": RNG.choice(["Store", "Online"], 40),
})
FOLDS = RNG.normal(0.8, 0.1, (6, 5))  # scores per fold of sklearn's learning_curve
COUNTRIES = pd.DataFrame({"country": ["Spain", "France", "Brazil", "Japan"],
                          "sales": [5.0, -2.0, 8.0, 3.0]})


def _domain(spec: dict, channel: str):
    """First explicit domain of a channel in the layers of the spec."""
    for layer in spec.get("layer", []):
        found = _domain(layer, channel)
        if found is not None:
            return found
    return spec.get("encoding", {}).get(channel, {}).get("scale", {}).get("domain")


def _svg(chart) -> str:
    with alt.data_transformers.disable_max_rows():
        spec = json.loads(json.dumps(chart.properties(width=400).to_dict(), default=str))
    # Ids and names that change without changing the drawing: those of gradients and clips come
    # from a global counter of vl-convert, and Altair names the views with a hash of the spec
    svg = vlc.vegalite_to_svg(spec)
    svg = re.sub(r"(gradient_|clip)\d+", r"\1", svg)
    return re.sub(r"view_[0-9a-f]{16}", "view", svg)


# (module or modules that call static_domains, chart)
CASES = {
    "scatter": (scatter_module, lambda: gph.scatter_chart(POINTS, color="group")),
    "scatter_size": (scatter_module, lambda: gph.scatter_chart(POINTS, color="group",
                                                               size="size")),
    "scatter_numeric_color": (scatter_module, lambda: gph.scatter_chart(POINTS, color="size")),
    "scatter_diverging": (scatter_module, lambda: gph.scatter_chart(
        POINTS, color="size", color_scheme="diverging", color_midpoint=5)),
    "scatter_log": (scatter_module, lambda: gph.scatter_chart(POINTS, log_x=True, log_y=True)),
    "scatter_ref_outside": (scatter_module, lambda: gph.scatter_chart(
        POINTS, ref_lines=[RefLine(200, axis="y"), RefLine(-10, axis="x")])),
    "scatter_bands_and_notes": (scatter_module, lambda: gph.scatter_chart(
        POINTS, ref_bands=[RefBand(150, 250), RefBand(end=-10, axis="x")],
        notes=[Note("far", 300, -40)])),
    "scatter_x_domain": (scatter_module, lambda: gph.scatter_chart(POINTS, x_domain=(0, None))),
    "scatter_labels": (scatter_module, lambda: gph.scatter_chart(
        POINTS, label="name", show_labels=True, max_labels=5)),
    # cluster_chart draws with scatter_chart and adds centroids and loadings
    "cluster_loadings": (scatter_module, lambda: gph.cluster_chart(
        POINTS, "group", features=["x", "y", "size"], show_loadings=True)),
    # prediction_error_chart draws with scatter_chart and adds the reference line
    "prediction_error": (scatter_module, lambda: gph.prediction_error_chart(
        POINTS["y"], {"A": POINTS["x"], "B": POINTS["size"]})),
    "prediction_error_residuals": (scatter_module, lambda: gph.prediction_error_chart(
        POINTS["y"], POINTS["x"], kind="residuals")),
    # learning_curve_chart draws with line_chart and, with bands, fixes the y axis again
    "learning_curve": ((line_module, learning_curve_module), lambda: gph.learning_curve_chart(
        {"loss": WIDE["A"], "val_loss": WIDE["B"]})),
    "learning_curve_gap": ((line_module, learning_curve_module), lambda: gph.learning_curve_chart(
        {"loss": WIDE["A"], "val_loss": WIDE["B"]}, show_gap=True)),
    "learning_curve_std": ((line_module, learning_curve_module), lambda: gph.learning_curve_chart(
        ([10, 20, 30], FOLDS[:3], FOLDS[3:]))),
    "line": (line_module, lambda: gph.line_chart(SERIES, series="series")),
    "line_auto_scale": (line_module, lambda: gph.line_chart(SERIES, series="series",
                                                            auto_scale_y=True)),
    "line_area_points": (line_module, lambda: gph.line_chart(
        SERIES, series="series", area="gradient", show_points=True)),
    "line_end_labels": (line_module, lambda: gph.line_chart(
        SERIES, series="series", end_labels="both", auto_scale_y=True)),
    "line_ref": (line_module, lambda: gph.line_chart(
        SERIES, series="series", ref_lines=[RefLine(100), RefLine("mean", series="A")])),
    "line_bands_and_notes": (line_module, lambda: gph.line_chart(
        SERIES, series="series", notes=[Note("far", "2030-01-01", 900)],
        ref_bands=[RefBand(start=1000), RefBand("2020-01-01", "2020-06-01", axis="x")])),
    "line_dash": (line_module, lambda: gph.line_chart(
        SERIES, series="series", line_dash={"B": "dashed"})),
    "line_numeric_x": (line_module, lambda: gph.line_chart(
        SERIES.assign(step=np.tile(np.arange(60), 2)), x="step", series="series")),
    "line_category_x": (line_module, lambda: gph.line_chart(
        pd.DataFrame({"month": ["Jan", "Feb", "Mar", "Apr"], "value": [3, 1, 4, 2]}),
        x="month")),
    "forecast": (forecast_module, lambda: gph.forecast_chart(
        WIDE.assign(A=WIDE["A"].where(WIDE.index < 40), B=WIDE["B"].where(WIDE.index >= 40),
                    lo=WIDE["B"] - 3, hi=WIDE["B"] + 3),
        actual="A", forecast="B", intervals={"80%": ("lo", "hi")})),
    "forecast_lines_auto_scale": (forecast_module, lambda: gph.forecast_chart(
        WIDE.assign(B=WIDE["B"].where(WIDE.index >= 40), lo=WIDE["B"] - 3,
                    hi=WIDE["B"] + 3),
        actual="A", forecast="B", intervals={"80%": ("lo", "hi")},
        interval_style="lines", auto_scale_y=True)),
    "forecast_bands_and_notes": (forecast_module, lambda: gph.forecast_chart(
        WIDE, actual="A", forecast="B", notes=[Note("far", "2030-01-01", 900)],
        ref_bands=[RefBand(start=1000), RefBand("2020-01-01", "2020-06-01", axis="x")])),
    "dual_axis": (dual_axis_module, lambda: gph.dual_axis_chart(WIDE, y="A", y2="B")),
    "dual_axis_bars": (dual_axis_module, lambda: gph.dual_axis_chart(
        WIDE, y="A", y2="B", y_mark="bar")),
    "dual_axis_ref": (dual_axis_module, lambda: gph.dual_axis_chart(
        WIDE, y="A", y2="B", ref_lines=[RefLine(500, series="B")])),
    "dual_axis_bands_and_notes": (dual_axis_module, lambda: gph.dual_axis_chart(
        WIDE, y="A", y2="B", notes=[Note("far", "2030-01-01", 900, series="B")],
        ref_bands=[RefBand(start=1000), RefBand(300, 400, series="B"),
                   RefBand("2020-01-01", "2020-06-01", axis="x")])),
    "extremes_line": (extremes_module, lambda: gph.extremes_line_chart(
        SERIES[SERIES.series == "A"], x="date", y="value", max_labels=5)),
    "extremes_line_zero_click": (extremes_module, lambda: gph.extremes_line_chart(
        SERIES[SERIES.series == "B"], x="date", y="value", auto_scale_y=False,
        selection_name="pick")),
    "extremes_line_numeric_x": (extremes_module, lambda: gph.extremes_line_chart(
        SERIES[SERIES.series == "A"].assign(step=np.arange(60)), x="step", y="value",
        zoom=True)),
    "point_map": (point_map_module, lambda: gph.point_map_chart(PLACES)),
    "point_map_us_color": (point_map_module, lambda: gph.point_map_chart(
        PLACES, color="kind", geography="us_states")),
    "point_map_numeric_color": (point_map_module, lambda: gph.point_map_chart(
        PLACES, color="value", show_labels=True, label="kind")),
    "point_map_no_base": (point_map_module, lambda: gph.point_map_chart(
        PLACES, geography=None)),
    "bubble_map": (bubble_map_module, lambda: gph.bubble_map_chart(PLACES, "value")),
    "bubble_map_regions": (bubble_map_module, lambda: gph.bubble_map_chart(
        COUNTRIES, "sales", region="country")),
    "bubble_map_color": (bubble_map_module, lambda: gph.bubble_map_chart(
        PLACES.assign(value=PLACES["value"].abs()), "value", color="kind",
        geography="us_states")),
    "bubble_map_globe": (bubble_map_module, lambda: gph.bubble_map_chart(
        PLACES, "value", projection="orthographic", show_sphere=True,
        show_graticule=True, center=(-90, 40))),
}


@pytest.mark.parametrize("name", list(CASES))
def test_static_domains_draw_the_same(name, monkeypatch):
    modules, build = CASES[name]
    fixed = _svg(build())
    for module in modules if isinstance(modules, tuple) else (modules,):
        monkeypatch.setattr(module, "static_domains", lambda chart, **_: chart)
    # Maps also fix the extent (without it, Vega-Lite frames the map with all the layers)
    monkeypatch.setattr(_geo, "points_fit", lambda **_: alt.Undefined)
    assert fixed == _svg(build())


@pytest.mark.parametrize("build", [
    lambda: gph.point_map_chart(PLACES, selection_name="pick"),
    lambda: gph.bubble_map_chart(PLACES, "value", geography="us_states"),
])
def test_map_fit_survives_streamlit_renaming(build):
    # The extent names the base map and the point layer inside an expression, which Streamlit
    # doesn't rewrite when renaming param_* / view_*
    from streamlit.elements.vega_charts import _stabilize_vega_json_spec

    spec = json.dumps(build().to_dict(), default=str)
    stable = json.loads(_stabilize_vega_json_spec(spec))
    assert stable["projection"]["fit"] == _geo.points_fit(has_base=True)
    assert vlc.vegalite_to_svg(stable).startswith("<svg")


def test_hover_layers_get_static_domains():
    spec = gph.line_chart(SERIES, series="series").to_dict()
    assert _domain(spec, "y") is not None and _domain(spec, "x") is not None
    assert _domain(spec, "color") == ["A", "B"]
    spec = gph.scatter_chart(POINTS, color="group").to_dict()
    assert _domain(spec, "x") is not None and _domain(spec, "y") is not None


@pytest.mark.parametrize("build", [
    lambda: gph.line_chart(SERIES, series="series", legend_zoom=True),
    lambda: gph.scatter_chart(POINTS, color="group", legend_zoom=True),
])
def test_legend_zoom_keeps_data_domains(build):
    # The axes must adjust to the series chosen in the legend
    spec = build().to_dict()
    assert _domain(spec, "x") is None and _domain(spec, "y") is None


def test_union_zero_and_nice_like_vega_lite():
    a = pd.DataFrame({"x": [1.0, 2.0], "y": [5.0, 7.0]})
    b = pd.DataFrame({"x": [3.0], "y": [9.0]})
    chart = static_domains(alt.layer(alt.Chart(a).mark_point().encode(x="x:Q", y="y:Q"),
                                     alt.Chart(b).mark_point().encode(x="x:Q", y="y:Q")))
    scale = chart.to_dict()["layer"][0]["encoding"]["y"]["scale"]
    assert scale == {"domain": [5.0, 9.0], "nice": True, "zero": True}
    kept = alt.Chart(a).mark_point().encode(x="x:Q", y=alt.Y("y:Q", scale=alt.Scale(zero=False)))
    scale = static_domains(alt.layer(kept)).to_dict()["layer"][0]["encoding"]["y"]["scale"]
    assert scale == {"domain": [5.0, 7.0], "nice": True, "zero": False}


def test_skips_what_it_cannot_replicate():
    df = pd.DataFrame({"c": ["a", "a", "b"], "s": ["u", "v", "u"], "v": [1.0, 2.0, 3.0],
                       "d": [0.5, 1.5, 2.5]})
    stacked = alt.Chart(df).mark_bar().encode(x="c:N", y="v:Q", color="s:N")
    aggregated = alt.Chart(df).mark_point().encode(x="c:N", y="sum(v):Q")
    fixed = alt.Chart(df).mark_point().encode(
        x="d:Q", y=alt.Y("v:Q", scale=alt.Scale(domain=[0, 10])))
    named = alt.Chart(alt.NamedData(name="source")).mark_point().encode(x="d:Q")
    for chart in (stacked, aggregated, named):
        assert _domain(static_domains(alt.layer(chart)).to_dict(), "y") is None
    assert _domain(static_domains(alt.layer(named)).to_dict(), "x") is None
    assert _domain(static_domains(alt.layer(fixed)).to_dict(), "y") == [0, 10]


def test_independent_scales_resolve_each_layer():
    a = pd.DataFrame({"t": [1.0, 2.0], "v": [1.0, 2.0]})
    b = pd.DataFrame({"t": [3.0, 4.0], "v": [100.0, 200.0]})
    chart = alt.layer(alt.Chart(a).mark_line().encode(x="t:Q", y="v:Q"),
                      alt.Chart(b).mark_line().encode(x="t:Q", y="v:Q")
                      ).resolve_scale(y="independent")
    spec = static_domains(chart).to_dict()
    assert spec["layer"][0]["encoding"]["y"]["scale"]["domain"] == [1.0, 2.0]
    assert spec["layer"][1]["encoding"]["y"]["scale"]["domain"] == [100.0, 200.0]
    assert spec["layer"][0]["encoding"]["x"]["scale"]["domain"] == [1.0, 4.0]


def test_does_not_modify_the_chart():
    chart = alt.layer(alt.Chart(POINTS).mark_point().encode(x="x:Q", y="y:Q"))
    before = chart.to_dict()
    static_domains(chart)
    assert chart.to_dict() == before
