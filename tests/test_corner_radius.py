"""corner_radius of the bar charts: it reaches the marks and is validated."""

import pandas as pd
import pytest

import grapharium as gph

BARS = pd.DataFrame({"category": ["A", "B", "C"], "value": [3.0, -2.0, 5.0],
                     "series": ["s1", "s1", "s2"], "target": [4.0, 1.0, 5.0]})
DUAL = pd.DataFrame({"date": ["Jan", "Feb", "Mar"], "value": [1.0, 2.0, 3.0],
                     "value2": [10.0, 20.0, 15.0]})

CASES = {
    "bar_chart": lambda r: gph.bar_chart(BARS, corner_radius=r),
    "bar_chart_vertical": lambda r: gph.bar_chart(BARS, orientation="vertical",
                                                  corner_radius=r),
    "grouped_bar_chart": lambda r: gph.grouped_bar_chart(BARS, series="series",
                                                         corner_radius=r),
    "stacked_bar_chart": lambda r: gph.stacked_bar_chart(BARS, series="series",
                                                         corner_radius=r),
    "stacked_bar_chart_zoom": lambda r: gph.stacked_bar_chart(
        BARS, series="series", legend_zoom=True, corner_radius=r),
    "percent_stacked_bar_chart": lambda r: gph.percent_stacked_bar_chart(
        BARS, series="series", corner_radius=r),
    "target_bar_chart": lambda r: gph.target_bar_chart(BARS, corner_radius=r),
    "dual_axis_chart": lambda r: gph.dual_axis_chart(DUAL, y_mark="bar", corner_radius=r),
    "pca_variance_chart": lambda r: gph.pca_variance_chart([0.5, 0.3, 0.2],
                                                           corner_radius=r),
    "waterfall_chart": lambda r: gph.waterfall_chart(BARS, corner_radius=r),
}


def _radii(chart) -> set:
    """Values of the cornerRadius* properties of the bar marks of the spec."""
    found = set()

    def walk(node):
        if isinstance(node, dict):
            mark = node.get("mark")
            if isinstance(mark, dict) and mark.get("type") == "bar":
                found.update(v for k, v in mark.items() if k.startswith("cornerRadius"))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(chart.to_dict())
    return found


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("radius", [0, 7, 2.5])
def test_radius_reaches_the_bars(name, radius):
    assert _radii(CASES[name](radius)) == {radius}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("radius", [-1, True, "4", float("nan")])
def test_invalid_radius_raises(name, radius):
    with pytest.raises(ValueError, match="corner_radius"):
        CASES[name](radius)


def test_defaults_keep_the_previous_look():
    assert _radii(gph.bar_chart(BARS)) == {4}
    assert _radii(gph.waterfall_chart(BARS)) == {2}
