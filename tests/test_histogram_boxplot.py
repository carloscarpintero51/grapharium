"""Smoke tests for histogram_boxplot_chart."""

import re

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium import Note, RefBand, RefLine

RNG = np.random.default_rng(0)
DF = pd.DataFrame({
    # A normal distribution and two far values (outliers with Tukey)
    "value": np.concatenate([RNG.normal(12, 2, 98), [27.0, 30.0]]),
    "name": [f"row {i}" for i in range(100)],
})
KW = {"x": "value"}


def _groups(spec: dict) -> tuple[list[dict], list[dict]]:
    """Layers of the histogram and of the box (the two groups of the top layer)."""
    hist, box = spec["layer"]
    return hist["layer"], box["layer"]


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """
    Data of a layer. If all the layers of a group use the same data, Altair moves it up to the
    group (or to the top level): it is looked up in the layer, in its group and at the top.
    """
    groups = [g for g in spec.get("layer", []) if layer in g.get("layer", [])]
    for owner in (layer, *groups, spec):
        if "data" in owner:
            return pd.DataFrame(spec["datasets"][owner["data"]["name"]])
    raise KeyError("layer without data")


def _box_layer(spec: dict) -> dict:
    return next(layer for layer in _groups(spec)[1] if layer["mark"]["type"] == "rect")


@pytest.mark.parametrize("kwargs", [
    {},
    {"bins": 5},
    {"bin_width": 2.5},
    {"bin_spacing": 0},
    {"corner_radius": 0},
    {"stat": "percent"},
    {"show_labels": True},
    {"show_labels": True, "max_labels": 3, "stat": "percent"},
    {"whisker_range": "min-max"},
    {"iqr_factor": 3},
    {"show_outliers": False},
    {"show_points": True},
    {"show_points": True, "show_outliers": False, "jitter": 0, "point_size": 30,
     "point_opacity": 1},
    {"show_mean": True},
    {"show_box_labels": True},
    {"box_height": 40},
    {"color": "#00A972"},
    {"tooltip_fields": ["name"]},
    {"tooltip_fields": ["name", "value"], "show_points": True},
    {"selection_name": "sel"},
    {"zoom": True, "pan": True},
    {"ref_lines": [RefLine("mean", axis="x", label="Mean", show_value=True),
                   {"value": 14, "axis": "x", "label": "Goal"},
                   RefLine(5, label="Five"), RefLine("max", label="Tallest")]},
    {"show_value_axis": False, "show_grid": False},
    {"width": 500, "height": 300, "title": "T", "x_title": "Value", "y_title": "Rows",
     "value_format": ",.1f", "x_value_format": ",.2f", "axis_format": ".2s",
     "x_axis_format": ",.0f"},
])
def test_builds_valid_spec(kwargs):
    spec = gph.histogram_boxplot_chart(DF, **KW, **kwargs).to_dict()
    hist, box = _groups(spec)
    assert hist and box


@pytest.mark.parametrize("kwargs", [
    {"stat": "density"},
    {"whisker_range": "iqr"},
    {"bins": 0},
    {"bins": 2.5},
    {"bin_width": 0},
    {"bins": 10, "bin_width": 1},
    {"bin_spacing": -1},
    {"corner_radius": -1},
    {"iqr_factor": -1},
    {"jitter": 1.5},
    {"point_opacity": -0.1},
    {"box_height": 0},
    {"max_labels": -1},
])
def test_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        gph.histogram_boxplot_chart(DF, **KW, **kwargs)


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    pd.DataFrame({"value": [3.0] * 5, "name": list("abcde")}),  # repeated
    pd.DataFrame({"value": [1.0, np.nan, "x", np.inf, 4.0],
                  "name": list("abcde")}),  # NaN, text, infinity
])
def test_robust_data(df):
    for kwargs in ({}, {"show_points": True, "show_mean": True, "show_box_labels": True,
                        "show_labels": True, "tooltip_fields": ["name"]}):
        spec = gph.histogram_boxplot_chart(
            df, ref_lines=[RefLine("mean", axis="x")], **KW, **kwargs,
        ).to_dict()
        assert _groups(spec)


def test_does_not_modify_input():
    before = DF.copy()
    gph.histogram_boxplot_chart(DF, show_points=True, show_labels=True, **KW)
    pd.testing.assert_frame_equal(DF, before)


def test_bars_match_histogram_chart():
    # Same calculation functions: the bars come out identical to those of histogram_chart
    spec = gph.histogram_boxplot_chart(DF, bin_width=2, **KW).to_dict()
    ref = gph.histogram_chart(DF, bin_width=2, **KW).to_dict()
    bars = _data(spec, _groups(spec)[0][0])
    ref_bars = _data(ref, ref["layer"][0])
    pd.testing.assert_frame_equal(bars, ref_bars)


def test_box_stats_match_numpy():
    spec = gph.histogram_boxplot_chart(DF, **KW).to_dict()
    stats = _data(spec, _box_layer(spec)).iloc[0]
    q1, median, q3 = np.percentile(DF["value"], [25, 50, 75])
    assert stats["_gph_q1"] == pytest.approx(q1)
    assert stats["_gph_median"] == pytest.approx(median)
    assert stats["_gph_q3"] == pytest.approx(q3)
    assert stats["_gph_iqr"] == pytest.approx(q3 - q1)
    assert stats["_gph_count"] == len(DF)


def test_tukey_whiskers_leave_outliers_out():
    spec = gph.histogram_boxplot_chart(DF, **KW).to_dict()
    stats = _data(spec, _box_layer(spec)).iloc[0]
    assert stats["_gph_hi"] < 27  # the whisker doesn't reach the outliers
    points = [layer for layer in _groups(spec)[1] if layer["mark"]["type"] == "point"]
    assert sorted(_data(spec, points[-1])["value"]) == [27.0, 30.0]

    minmax = gph.histogram_boxplot_chart(DF, whisker_range="min-max", **KW).to_dict()
    stats = _data(minmax, _box_layer(minmax)).iloc[0]
    assert stats["_gph_hi"] == 30.0
    assert not [layer for layer in _groups(minmax)[1] if layer["mark"]["type"] == "point"]


def test_points_do_not_repeat_outliers_and_carry_tooltip_fields():
    spec = gph.histogram_boxplot_chart(DF, show_points=True, tooltip_fields=["name"],
                                       **KW).to_dict()
    cloud, outliers = [layer for layer in _groups(spec)[1]
                       if layer["mark"]["type"] == "point"]
    assert len(_data(spec, cloud)) + len(_data(spec, outliers)) == len(DF)
    assert "name" in [t["field"] for t in cloud["encoding"]["tooltip"]]


def test_zones_have_independent_y_scales():
    spec = gph.histogram_boxplot_chart(DF, box_height=60, **KW).to_dict()
    assert spec["resolve"] == {"scale": {"y": "independent"}}
    bars = _groups(spec)[0][0]
    # The bars start below the box: from the bottom (height) to 60 px + the gap
    assert bars["encoding"]["y"]["scale"]["range"] == [{"expr": "height"}, 72]
    assert _box_layer(spec)["encoding"]["y"]["scale"]["range"] == [60, 0]


def test_vertical_ref_text_starts_below_the_box():
    spec = gph.histogram_boxplot_chart(
        DF, box_height=60, ref_lines=[RefLine("median", axis="x", label="Median")], **KW,
    ).to_dict()
    text = next(layer for layer in _groups(spec)[0] if layer["mark"]["type"] == "text")
    assert text["mark"]["y"] == 72


def test_click_returns_bin_limits():
    spec = gph.histogram_boxplot_chart(DF, selection_name="sel", **KW).to_dict()
    param = next(p for p in spec["params"] if p["name"] == "sel")  # Altair moves them up
    assert param["select"]["fields"] == ["bin_start", "bin_end"]


def test_box_labels_point_outwards():
    spec = gph.histogram_boxplot_chart(DF, show_box_labels=True, **KW).to_dict()
    texts = [layer["mark"] for layer in _groups(spec)[1] if layer["mark"]["type"] == "text"]
    assert [t["align"] for t in texts] == ["center", "right", "left"]  # median, Q1, Q3


def test_compiles_in_vega_lite():
    vlc = pytest.importorskip("vl_convert")
    spec = gph.histogram_boxplot_chart(
        DF, show_points=True, show_mean=True, show_box_labels=True, show_labels=True,
        selection_name="sel", zoom=True, pan=True,
        ref_lines=[RefLine("mean", axis="x", label="Mean"), RefLine(5, label="Five")],
        **KW,
    ).to_dict()
    vlc.vegalite_to_vega(spec)


# ---------- Bands and notes ----------

SIZE = {"width": 400, "height": 300}
TOP = 72  # box_height=60 + the gap: the top edge of the histogram zone


def _svg(**kwargs) -> str:
    vlc = pytest.importorskip("vl_convert")
    chart = gph.histogram_boxplot_chart(DF, box_height=60, **KW, **SIZE, **kwargs)
    return vlc.vegalite_to_svg(chart.to_dict())


def _rects(svg: str) -> list[tuple[float, float, float, float]]:
    """(left, top, right, bottom) of each band of the drawing."""
    found = re.findall(r'<path d="M([-\d.]+),([-\d.]+)h([-\d.]+)v([-\d.]+)h[^>]*opacity="0.15"', svg)
    return [(x, y, x + w, y + h) for x, y, w, h in (map(float, rect) for rect in found)]


def _texts(svg: str) -> dict[str, tuple[float, float]]:
    found = re.findall(r'<text[^>]*transform="translate\(([-\d.]+),([-\d.]+)\)[^>]*>([^<]+)<', svg)
    return {text: (float(x), float(y)) for x, y, text in found}


@pytest.mark.parametrize("kwargs", [
    {}, {"show_labels": True, "stat": "percent"}, {"zoom": True, "pan": True},
    {"show_points": True, "show_mean": True, "show_box_labels": True, "color": "#123456"},
    {"ref_lines": [RefLine("mean", axis="x", label="Mean"), RefLine(0.1, label="Low")]},
])
def test_bands_and_notes_compile(kwargs):
    svg = _svg(ref_bands=[RefBand(10, 14, axis="x", label="Range"), {"start": 0.1, "end": 0.2}],
               notes=[Note("Peak", 12, 0.2), {"text": "Tail", "x": 27, "y": 0, "distance": 30}],
               **kwargs)
    assert len(_rects(svg)) == 2 and {"Range", "Peak", "Tail"} <= set(_texts(svg))


def test_annotations_go_with_the_histogram():
    """The bands, below the bars and the box; the notes, over the bars."""
    spec = gph.histogram_boxplot_chart(
        DF, ref_bands=[RefBand(10, 14, axis="x", label="Range")], ref_lines=[RefLine(5)],
        notes=[Note("n", 12, 10)], **KW).to_dict()
    hist, box = _groups(spec)
    assert [layer["mark"]["type"] for layer in hist] == ["rect", "bar", "rule", "text", "point",
                                                         "text"]
    assert len(box) == len(_groups(gph.histogram_boxplot_chart(DF, **KW).to_dict())[1])


def test_vertical_band_crosses_the_box_and_horizontal_one_does_not():
    vertical, = _rects(_svg(ref_bands=[RefBand(10, 14, axis="x")]))
    assert (vertical[1], vertical[3]) == (0, 300)
    above, = _rects(_svg(ref_bands=[RefBand(5)]))  # without an end: up to the histogram zone
    assert above[1] == TOP and above[3] < 300 and (above[0], above[2]) == (0, 400)
    below, = _rects(_svg(ref_bands=[RefBand(None, 5)]))
    assert below[1] > TOP and below[3] == 300


def test_texts_of_the_bands_start_below_the_box():
    at = _texts(_svg(ref_bands=[RefBand(10, 14, axis="x", label="Range"),
                                RefBand(5, label="Many")],
                     ref_lines=[RefLine(12, axis="x", label="Line")]))
    assert TOP < at["Range"][1] < at["Line"][1] - 10
    assert TOP < at["Many"][1] < TOP + 20


@pytest.mark.parametrize("height", [200, 300, 600])
def test_notes_do_not_reach_the_box(height):
    """Not even the one on the tallest bar, with the label of a band above and two lines."""
    vlc = pytest.importorskip("vl_convert")
    bars = _data(spec := gph.histogram_boxplot_chart(DF, **KW).to_dict(), _groups(spec)[0][0])
    tallest = bars.loc[bars["_gph_y1"].idxmax()]
    chart = gph.histogram_boxplot_chart(
        DF, box_height=60, width=400, height=height, **KW,
        ref_bands=[RefBand(10, 14, axis="x", label="Range")],
        notes=[Note("Peak", tallest["bin_start"], tallest["_gph_y1"])])
    at = _texts(vlc.vegalite_to_svg(chart.to_dict()))
    assert TOP < at["Range"][1] <= at["Peak"][1] - 12


def test_domain_includes_what_is_above_the_bars_with_labels():
    for kwargs in ({"ref_bands": [RefBand(90, 120)]}, {"notes": [Note("n", 12, 120)]},
                   {"ref_lines": [RefLine(120)]}):
        spec = gph.histogram_boxplot_chart(DF, show_labels=True, **KW, **kwargs).to_dict()
        bars = next(layer for layer in _groups(spec)[0] if layer["mark"]["type"] == "bar")
        assert bars["encoding"]["y"]["scale"]["domain"][1] >= 120


@pytest.mark.parametrize("kwargs", [
    {"ref_bands": [RefBand(1, 2, series="a")]}, {"notes": [Note("n", 12, 5, series="a")]},
    {"ref_bands": [RefBand()]}, {"notes": [Note("n", 12, "high")]},
])
def test_annotation_errors(kwargs):
    with pytest.raises(ValueError, match="RefBand|Note"):
        gph.histogram_boxplot_chart(DF, **KW, **kwargs)


def test_annotations_with_empty_data():
    vlc = pytest.importorskip("vl_convert")
    chart = gph.histogram_boxplot_chart(DF.iloc[:0], show_labels=True, **KW, notes=[Note("n", 2, 7)],
                                        ref_bands=[RefBand(6, 8, label="Range")])
    vlc.vegalite_to_vega(chart.to_dict())
