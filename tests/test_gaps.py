"""category_gap and bar_gap: they reach the scales, the bars and the hover strip, and are
validated."""

import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph

DF = pd.DataFrame({"category": list("AABBCC"), "series": ["s1", "s2"] * 3,
                   "value": [3.0, 2.0, 5.0, 1.0, 4.0, 4.0]})
CHARTS = {"grouped_bar": gph.grouped_bar_chart, "stacked_bar": gph.stacked_bar_chart,
          "percent_stacked_bar": gph.percent_stacked_bar_chart}
ORIENTATIONS = ["vertical", "horizontal"]


def _spec(name: str, orientation: str = "vertical", **kwargs) -> dict:
    return CHARTS[name](DF, series="series", orientation=orientation, **kwargs).to_dict()


def _layers(spec: dict, orientation: str) -> tuple[list, dict, str, str]:
    """Visible bars, hover strip, category channel and thickness property."""
    cat, size = ("x", "width") if orientation == "vertical" else ("y", "height")
    *layers, strip = spec["layer"]
    bars = [l for l in layers if l["mark"]["type"] == "bar"]
    assert strip["mark"]["opacity"] == 0
    return bars, strip, cat, size


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize("gap", [0, 0.05, 0.5])
@pytest.mark.parametrize("kwargs", [{}, {"show_labels": True}, {"legend_zoom": True}])
def test_category_gap(name, orientation, gap, kwargs):
    if name == "percent_stacked_bar" and "legend_zoom" in kwargs:
        pytest.skip("it has no legend_zoom")
    spec = _spec(name, orientation, category_gap=gap, **kwargs)
    bars, strip, cat, size = _layers(spec, orientation)
    # Every layer shares the scale: the same gap in all of them
    assert {l["encoding"][cat]["scale"]["paddingInner"] for l in spec["layer"]
            if cat in l["encoding"]} == {gap}
    # The bars fill the band (otherwise Streamlit's theme narrows them)
    assert bars and all(l["mark"][size] == {"band": 1} for l in bars)
    # The strip covers the bar and its gap
    assert strip["mark"][size]["band"] == pytest.approx(1 / (1 - gap))
    # Streamlit's theme would move the first and last labels off the center of their bars
    assert bars[0]["encoding"][cat]["axis"]["labelFlush"] is False
    assert vlc.vegalite_to_svg(spec).startswith("<svg")


@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_bar_gap(orientation):
    offset = "xOffset" if orientation == "vertical" else "yOffset"
    spec = _spec("grouped_bar", orientation, bar_gap=0, show_labels=True)
    assert {l["encoding"][offset]["scale"]["paddingInner"] for l in spec["layer"]
            if offset in l["encoding"]} == {0}
    # Without series there are no groups: it has no effect
    single = gph.grouped_bar_chart(DF, bar_gap=0.5).to_dict()
    assert offset not in single["layer"][0]["encoding"]


# The charts with one bar per category: gap, orientation -> chart
_ONE = pd.DataFrame({"category": list("ABC"), "value": [3.0, -2.0, 5.0],
                     "target": [4.0, 1.0, 5.0], "value2": [10.0, 20.0, 15.0]})
SINGLE = {
    "bar": lambda gap, o: gph.bar_chart(_ONE, category_gap=gap, orientation=o),
    "bar_labels": lambda gap, o: gph.bar_chart(_ONE, category_gap=gap, orientation=o,
                                               show_labels=True),
    "feature_importance": lambda gap, o: gph.feature_importance_chart(
        {"a": 0.5, "b": 0.3}, category_gap=gap, orientation=o),
    "waterfall": lambda gap, o: gph.waterfall_chart(_ONE, x="category", y="value",
                                                    category_gap=gap, orientation=o),
    "target_bar": lambda gap, o: gph.target_bar_chart(_ONE, category_gap=gap, orientation=o),
    "pca_variance": lambda gap, o: gph.pca_variance_chart([0.5, 0.3, 0.2],
                                                          category_gap=gap),
}


@pytest.mark.parametrize("name", SINGLE)
@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("gap", [0, 0.5])
def test_category_gap_with_one_bar_per_category(name, orientation, gap):
    if name == "pca_variance" and orientation == "horizontal":
        pytest.skip("it is always vertical")
    spec = SINGLE[name](gap, orientation).to_dict()
    bars, strip, cat, size = _layers(spec, orientation)
    assert {l["encoding"][cat]["scale"]["paddingInner"] for l in spec["layer"]
            if "scale" in l["encoding"].get(cat, {})} == {gap}
    # The widest bar (in target_bar, the background one) fills the band
    assert max(l["mark"][size]["band"] for l in bars) == 1
    assert strip["mark"][size]["band"] == pytest.approx(1 / (1 - gap))
    assert vlc.vegalite_to_svg(spec).startswith("<svg")


def test_target_bar_keeps_its_proportion():
    def sizes(gap):
        bars, *_ = _layers(gph.target_bar_chart(_ONE, category_gap=gap).to_dict(),
                           "horizontal")
        return sorted({l["mark"]["height"]["band"] for l in bars})

    thin, wide = sizes(None)
    assert sizes(0.1) == pytest.approx([thin / wide, 1])


def _marks(node) -> list[dict]:
    """Layers with a mark, at any depth (dual_axis nests them)."""
    if isinstance(node, list):
        return [m for item in node for m in _marks(item)]
    if not isinstance(node, dict):
        return []
    return ([node] if "mark" in node else []) + _marks(node.get("layer", []))


@pytest.mark.parametrize("gap", [0, 0.5])
def test_category_gap_in_dual_axis(gap):
    spec = gph.dual_axis_chart(_ONE, x="category", y="value", y2="value2", y_mark="bar",
                               category_gap=gap).to_dict()
    marks = _marks(spec)
    assert {m["encoding"]["x"]["scale"]["paddingInner"] for m in marks
            if "x" in m["encoding"]} == {gap}
    assert [m["mark"]["width"] for m in marks if m["mark"]["type"] == "bar"] == [{"band": 1}]
    assert vlc.vegalite_to_svg(spec).startswith("<svg")


def test_category_gap_without_bars_has_no_effect():
    def scales(chart):
        return [m["encoding"]["x"].get("scale") for m in _marks(chart.to_dict())
                if "x" in m["encoding"]]

    def lines(**kwargs):
        return gph.dual_axis_chart(_ONE, x="category", y="value", y2="value2", **kwargs)

    def lollipop(**kwargs):
        return gph.bar_chart(_ONE, style="lollipop", orientation="vertical", **kwargs)

    assert scales(lines(category_gap=0.5)) == scales(lines())
    assert scales(lollipop(category_gap=0.5)) == scales(lollipop())


@pytest.mark.parametrize("name", SINGLE)
def test_invalid_category_gap_raises(name):
    with pytest.raises(ValueError, match="category_gap"):
        SINGLE[name](1, "vertical")


@pytest.mark.parametrize("name", ["stacked_bar", "percent_stacked_bar"])
def test_default_gap_keeps_the_thickness_of_the_theme(name):
    bars, strip, cat, size = _layers(_spec(name), "vertical")
    assert bars[0]["encoding"][cat]["scale"]["paddingInner"] == 0.2
    assert all(size not in l["mark"] for l in bars)
    assert strip["mark"][size]["band"] == pytest.approx(1.25)


@pytest.mark.parametrize("name, param", [*((n, "category_gap") for n in CHARTS),
                                         ("grouped_bar", "bar_gap")])
@pytest.mark.parametrize("gap", [-0.1, 1, 1.5, True, "0.2", float("nan")])
def test_invalid_gap_raises(name, param, gap):
    with pytest.raises(ValueError, match=param):
        _spec(name, **{param: gap})
