"""Smoke tests for histogram_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium import RefLine
from grapharium.core import theme

RNG = np.random.default_rng(0)
DF = pd.DataFrame({
    "value": np.concatenate([RNG.normal(10, 2, 60), RNG.normal(16, 1.5, 40)]),
    "group": ["A"] * 60 + ["B"] * 40,
    "weight": RNG.integers(1, 4, 100),
})
KW = {"x": "value"}


def _layers(spec: dict) -> list[dict]:
    return spec["layer"]


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """Data of a layer (Altair moves it to spec["datasets"]; if all the layers use the same data,
    it moves it up to the top level)."""
    return pd.DataFrame(spec["datasets"][layer.get("data", spec.get("data"))["name"]])


def _bar_layer(spec: dict) -> dict:
    return next(layer for layer in _layers(spec) if layer["mark"]["type"] == "bar")


def _lines(spec: dict) -> list[dict]:
    return [layer for layer in _layers(spec) if layer["mark"]["type"] == "line"]


@pytest.mark.parametrize("kwargs", [
    {},
    {"series": "group"},
    {"series": "group", "series_mode": "overlay"},
    {"series": "group", "series_mode": "overlay", "opacity": 0.3},
    {"weight": "weight"},
    {"bins": 5},
    {"bin_width": 2.5},
    {"bin_spacing": 0},
    {"bin_spacing": 4.5, "series": "group"},
    {"corner_radius": 0},
    {"corner_radius": 8.5, "series": "group"},
    {"corner_radius": 6, "series": "group", "series_mode": "overlay"},
    {"stat": "percent"},
    {"stat": "density"},
    {"stat": "percent", "series": "group", "series_mode": "overlay"},
    {"display": "both"},
    {"display": "both", "curve": "normal", "curve_color": "#FF3621"},
    {"display": "curve"},
    {"display": "curve", "series": "group"},
    {"display": "curve", "series": "group", "zoom": True, "pan": True},
    {"display": "both", "series": "group"},
    {"display": "both", "series": "group", "series_mode": "overlay"},
    {"display": "both", "kde_bandwidth": 0.5, "stat": "density"},
    {"selection_name": "sel"},
    {"selection_name": "sel", "series": "group"},
    {"zoom": True, "pan": True},
    {"color_scheme": "sequential"},
    {"color_scheme": "diverging", "color_midpoint": 12},
    {"color_scheme": "sequential", "palette": "blues", "reverse_palette": True},
    {"series": "group", "palette": ["#111111", "#222222"]},
    {"series": "group", "show_legend": False},
    {"series": "group", "legend_highlight": False},
    {"show_labels": True},
    {"show_labels": True, "max_labels": 3},
    {"show_labels": True, "series": "group"},
    {"show_labels": True, "series": "group", "series_mode": "overlay"},
    {"ref_lines": [RefLine("mean", axis="x", label="Mean", show_value=True),
                   {"value": 14, "axis": "x", "label": "Goal"},
                   RefLine(5, label="Five"), RefLine("max", label="Tallest")]},
    {"series": "group", "ref_lines": [RefLine("median", axis="x", series="B")]},
    {"threshold": 12},
    {"threshold": 12, "over_threshold": "bad", "threshold_labels": ("Fast", "Slow")},
    {"threshold": 12, "display": "both", "show_labels": True, "selection_name": "sel"},
    {"threshold": 12, "show_legend": False},
    {"threshold": 12, "threshold_color": "#C2410C"},
    {"threshold": 12, "legend_highlight": False, "zoom": True},
    {"threshold": 12, "ref_lines": [RefLine(12, axis="x", label="Target")]},
    {"show_value_axis": False, "show_grid": False},
    {"width": 500, "height": 300, "title": "T", "x_title": "Value", "y_title": "Rows",
     "value_format": ",.1f", "x_value_format": ",.2f", "axis_format": ".2s",
     "x_axis_format": ",.0f"},
])
def test_builds_valid_spec(kwargs):
    spec = gph.histogram_chart(DF, **KW, **kwargs).to_dict()
    assert spec["layer"]


@pytest.mark.parametrize("kwargs", [
    {"display": "lines"},
    {"curve": "gamma"},
    {"stat": "frequency"},
    {"series_mode": "dodge", "series": "group"},
    {"color_scheme": "rainbow"},
    {"bins": 0},
    {"bins": 2.5},
    {"bin_width": 0},
    {"bins": 10, "bin_width": 1},
    {"bin_spacing": -1},
    {"corner_radius": -1},
    {"corner_radius": True},
    {"kde_bandwidth": -1},
    {"opacity": 1.5},
    {"max_labels": -1},
    {"color_scheme": "sequential", "series": "group"},  # a gradient has no series
    {"selection_name": "sel", "display": "curve"},  # without bars there is nothing to pick
    {"palette": ["#111111"]},  # a palette needs at least 2 colors
    {"threshold": 12, "series": "group"},  # the threshold already gives the color
    {"threshold": 12, "color_scheme": "diverging"},
    {"threshold": 12, "display": "curve"},
    {"threshold": float("nan")},
    {"threshold": 12, "over_threshold": "great"},
    {"threshold": 12, "threshold_labels": ("Same", "Same")},
    {"threshold": 12, "threshold_color": ""},
])
def test_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        gph.histogram_chart(DF, **KW, **kwargs)


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    pd.DataFrame({"value": [3.0] * 5, "group": ["A"] * 5, "weight": [1] * 5}),  # repeated
    pd.DataFrame({"value": [1.0, np.nan, "x", np.inf, 4.0], "group": ["A", "B", "A", None, "B"],
                  "weight": [1, 1, 1, 1, np.nan]}),  # NaN, text, infinity
])
@pytest.mark.parametrize("display", ["bars", "curve", "both"])
def test_robust_data(df, display):
    for kwargs in ({}, {"series": "group"}, {"weight": "weight", "show_labels": True}):
        spec = gph.histogram_chart(df, display=display, ref_lines=[RefLine("mean", axis="x")],
                                   **KW, **kwargs).to_dict()
        assert spec["layer"]


def test_does_not_modify_input():
    before = DF.copy()
    gph.histogram_chart(DF, series="group", display="both", show_labels=True, **KW)
    pd.testing.assert_frame_equal(DF, before)


def test_counts_match_numpy():
    spec = gph.histogram_chart(DF, bin_width=2, **KW).to_dict()
    bars = _data(spec, _bar_layer(spec)).sort_values("bin_start")
    edges = np.append(bars["bin_start"].to_numpy(), bars["bin_end"].iloc[-1])
    expected, _ = np.histogram(DF["value"], bins=edges)
    assert bars["_gph_count"].tolist() == expected.tolist()
    assert bars["_gph_count"].sum() == len(DF)
    assert np.allclose(np.diff(edges), 2)
    assert bars["bin_start"].iloc[0] % 2 == 0  # it starts at a multiple of the width


def test_weight_sums_instead_of_counting():
    spec = gph.histogram_chart(DF, weight="weight", **KW).to_dict()
    bars = _data(spec, _bar_layer(spec))
    assert bars["_gph_count"].sum() == DF["weight"].sum()


def test_bins_gives_round_edges():
    spec = gph.histogram_chart(DF, bins=8, **KW).to_dict()
    bars = _data(spec, _bar_layer(spec))
    width = (bars["bin_end"] - bars["bin_start"]).iloc[0]
    assert width in (1, 2, 5, 10)  # 1, 2 or 5 times a power of 10
    assert len(bars) <= 8


def test_integer_data_never_gets_half_bins():
    ints = pd.DataFrame({"value": RNG.integers(1, 6, 500)})
    spec = gph.histogram_chart(ints, **KW).to_dict()
    bars = _data(spec, _bar_layer(spec))
    assert ((bars["bin_end"] - bars["bin_start"]) >= 1).all()


@pytest.mark.parametrize("stat", ["percent", "density"])
def test_stat_normalizes(stat):
    spec = gph.histogram_chart(DF, bin_width=2, stat=stat, **KW).to_dict()
    bars = _data(spec, _bar_layer(spec))
    width = bars["bin_end"] - bars["bin_start"]
    area = (bars["_gph_y1"] * (width if stat == "density" else 1)).sum()
    assert area == pytest.approx(1)  # proportions add up to 1; the area of the density, 1


def test_overlay_percent_is_per_series():
    spec = gph.histogram_chart(DF, series="group", series_mode="overlay", stat="percent",
                               **KW).to_dict()
    bars = _data(spec, _bar_layer(spec))
    assert bars.groupby("_gph_series")["_gph_y1"].sum().tolist() == pytest.approx([1, 1])
    assert (bars["_gph_y0"] == 0).all()  # overlaid: all from 0


def test_stacked_segments_pile_up():
    spec = gph.histogram_chart(DF, series="group", **KW).to_dict()
    bars = _data(spec, _bar_layer(spec))
    for _, pile in bars.groupby("bin_start"):
        a, b = pile.set_index("_gph_series").loc[["A", "B"]].to_dict("records")
        assert a["_gph_y0"] == 0 and b["_gph_y0"] == a["_gph_y1"]
        assert b["_gph_y1"] == a["_gph_count"] + b["_gph_count"]


def test_curve_area_matches_the_bars():
    # The curve uses the units of the bars: with "count", its area is number of rows × width
    spec = gph.histogram_chart(DF, display="both", bin_width=2, **KW).to_dict()
    curve = _data(spec, _lines(spec)[0])
    area = np.trapezoid(curve["_gph_y"], curve["_gph_x"])
    assert area == pytest.approx(len(DF) * 2, rel=0.02)


def test_normal_curve_peaks_at_the_mean():
    spec = gph.histogram_chart(DF.iloc[:60], display="curve", curve="normal",
                               stat="density", **KW).to_dict()
    curve = _data(spec, _lines(spec)[0])
    peak = curve.loc[curve["_gph_y"].idxmax(), "_gph_x"]
    step = curve["_gph_x"].diff().iloc[1]
    assert abs(peak - DF["value"].iloc[:60].mean()) <= step


def test_curve_per_series_or_total():
    stacked = gph.histogram_chart(DF, series="group", display="both", **KW).to_dict()
    assert _data(stacked, _lines(stacked)[0])["_gph_series"].unique().tolist() == ["Total"]
    overlay = gph.histogram_chart(DF, series="group", series_mode="overlay",
                                  display="both", **KW).to_dict()
    assert set(_data(overlay, _lines(overlay)[0])["_gph_series"]) == {"A", "B"}
    curve_only = gph.histogram_chart(DF, series="group", display="curve", **KW).to_dict()
    assert set(_data(curve_only, _lines(curve_only)[0])["_gph_series"]) == {"A", "B"}


def test_curve_color():
    spec = gph.histogram_chart(DF, display="both", curve_color="#FF3621", **KW).to_dict()
    assert _lines(spec)[0]["encoding"]["color"] == {"value": "#FF3621"}


def test_display_bars_has_no_curve_and_curve_has_no_bars():
    bars_only = gph.histogram_chart(DF, **KW).to_dict()
    assert not _lines(bars_only)
    curve_only = gph.histogram_chart(DF, display="curve", **KW).to_dict()
    assert all(layer["mark"]["type"] != "bar" for layer in _layers(curve_only))


def test_click_returns_bin_limits_and_series():
    spec = gph.histogram_chart(DF, series="group", selection_name="sel", **KW).to_dict()
    params = spec.get("params", []) + _bar_layer(spec).get("params", [])  # Altair moves them up
    param = next(p for p in params if p["name"] == "sel")
    assert param["select"]["fields"] == ["bin_start", "bin_end", "group"]


def test_gradient_colors_by_bin_and_has_no_legend():
    spec = gph.histogram_chart(DF, color_scheme="diverging", color_midpoint=12,
                               **KW).to_dict()
    color = _bar_layer(spec)["encoding"]["color"]
    assert color["field"] == "_gph_mid" and color["legend"] is None
    assert color["scale"]["domainMid"] == 12


def test_labels_skip_empty_bins_and_respect_max_labels():
    gap = pd.DataFrame({"value": [1.0, 1.2, 1.4, 9.0]})  # empty intervals in the middle
    spec = gph.histogram_chart(gap, bin_width=1, show_labels=True, **KW).to_dict()
    labels = _data(spec, next(l for l in _layers(spec) if l["mark"]["type"] == "text"))
    assert labels["_gph_show_label"].sum() == 2  # only the two intervals with data
    spec = gph.histogram_chart(DF, show_labels=True, max_labels=2, **KW).to_dict()
    labels = _data(spec, next(l for l in _layers(spec) if l["mark"]["type"] == "text"))
    assert labels["_gph_show_label"].sum() == 2


def test_ref_line_mean_is_computed_on_x():
    spec = gph.histogram_chart(
        DF, ref_lines=[RefLine("mean", axis="x", label="Mean", show_value=True)], **KW,
    ).to_dict()
    rule = next(l for l in _layers(spec) if l["mark"]["type"] == "rule")
    assert _data(spec, rule)["_gph_ref"].iloc[0] == pytest.approx(DF["value"].mean())


def test_ref_lines_are_drawn_over_the_bars():
    spec = gph.histogram_chart(DF, ref_lines=[RefLine(12, axis="x")], **KW).to_dict()
    marks = [layer["mark"]["type"] for layer in _layers(spec)]
    assert marks.index("rule") > marks.index("bar")


def test_close_vertical_ref_lines_do_not_share_their_text_row():
    spec = gph.histogram_chart(DF, ref_lines=[
        RefLine("mean", axis="x", label="Mean"), RefLine("median", axis="x", label="Median"),
    ], **KW).to_dict()
    texts = [l for l in _layers(spec) if l["mark"]["type"] == "text"]
    assert len({layer["mark"]["dy"] for layer in texts}) == 2


@pytest.mark.parametrize("spacing", [0, 1, 4])
def test_bin_spacing_sets_gap_between_bars(spacing):
    spec = gph.histogram_chart(DF, **KW, bin_spacing=spacing).to_dict()
    bar = next(layer for layer in spec["layer"] if layer["mark"]["type"] == "bar")
    assert bar["mark"]["binSpacing"] == spacing


def test_corner_radius_rounds_top_corners():
    bar = _bar_layer(gph.histogram_chart(DF, **KW, corner_radius=4).to_dict())
    assert bar["mark"]["cornerRadiusTopLeft"] == bar["mark"]["cornerRadiusTopRight"] == 4
    assert "cornerRadiusBottomLeft" not in bar["mark"]
    # By default, square corners
    flat = _bar_layer(gph.histogram_chart(DF, **KW).to_dict())
    assert not any(key.startswith("cornerRadius") for key in flat["mark"])


def test_corner_radius_only_on_top_of_each_stack():
    # The B ones start at 12: in the low intervals the stack ends at A
    spec = gph.histogram_chart(DF, **KW, series="group", bin_width=1,
                               corner_radius=6).to_dict()
    bar = _bar_layer(spec)
    assert bar["mark"]["cornerRadiusTopLeft"] == {"expr": "datum._gph_top ? 6 : 0"}
    bars = _data(spec, bar)
    full = bars[bars["_gph_count"] > 0]
    tops = full.groupby("bin_start")["_gph_series"].last()
    marked = full[full["_gph_top"]].set_index("bin_start")["_gph_series"]
    assert marked.sort_index().equals(tops.sort_index())
    assert not bars.loc[bars["_gph_count"] == 0, "_gph_top"].any()


def test_threshold_colors_bars_by_side():
    spec = gph.histogram_chart(DF, threshold=12.3, bin_width=1, **KW).to_dict()
    bar = _bar_layer(spec)
    bars = _data(spec, bar)
    above = bars["_gph_side"] == "Above threshold"
    # The bar that contains the threshold (12-13) counts as above
    assert (above == (bars["bin_end"] > 12.3)).all()
    assert bars.loc[above, "bin_start"].min() == 12
    scale = bar["encoding"]["color"]["scale"]
    assert scale["domain"] == ["Below threshold", "Above threshold"]
    assert scale["range"] == [theme.NEUTRAL, theme.POSITIVE]
    bad = gph.histogram_chart(DF, threshold=12, over_threshold="bad", **KW).to_dict()
    assert _bar_layer(bad)["encoding"]["color"]["scale"]["range"][1] == theme.NEGATIVE
    custom = gph.histogram_chart(DF, threshold=12, over_threshold="bad",
                                 threshold_color="#C2410C", **KW).to_dict()
    assert _bar_layer(custom)["encoding"]["color"]["scale"]["range"][1] == "#C2410C"
