"""
`palette` as a dict {category: color} in the charts with a categorical color scale.

It checks that each category gets its color even if the dict comes in a different order from the
data (explicit domain and colors), that the missing ones go in gray (theme.NEUTRAL), that
reverse_palette doesn't change the assignment and that an invalid dict fails before building
anything.
"""

import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import theme
from grapharium.core.theme import palette_scale

_RED, _BLUE = "#d62728", "#1f77b4"

_DF = pd.DataFrame({
    "category": ["a", "a", "b", "b", "c", "c"],
    "series": ["x", "y", "x", "y", "x", "y"],
    "value": [1.0, 2.0, 3.0, 1.5, 2.5, 4.0],
})
_DATES = _DF.assign(date=pd.to_datetime(["2024-01-01", "2024-01-01", "2024-02-01",
                                         "2024-02-01", "2024-03-01", "2024-03-01"]))
_SLICES = _DF.groupby("category", as_index=False)["value"].sum()
_DUAL = pd.DataFrame({
    "date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
    "value": [1.0, 2.0, 3.0],
    "value2": [100.0, 80.0, 120.0],
})
_POINTS = pd.DataFrame({
    "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    "y": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
    "group": ["x", "y", "x", "y", "x", "y"],
})
_RANKS = pd.DataFrame({
    "date": [2022, 2022, 2023, 2023, 2024, 2024],
    "rank": [1, 2, 2, 1, 1, 2],
    "series": ["x", "y", "x", "y", "x", "y"],
})
_FLOWS = pd.DataFrame({"source": ["x", "x", "y"], "target": ["z", "w", "z"],
                       "value": [3.0, 1.0, 2.0]})
_STORES = pd.DataFrame({"lon": [-100.0, -90.0, -80.0], "lat": [35.0, 40.0, 38.0],
                        "group": ["x", "y", "x"], "sales": [1.0, 2.0, 3.0]})
_ROUTES = pd.DataFrame({"lon": [-100.0, -90.0, -95.0, -85.0],
                        "lat": [35.0, 40.0, 30.0, 42.0],
                        "series": ["x", "x", "y", "y"]})

# (function, data, arguments) of charts whose categories are "x" and "y"
CHARTS = {
    "line": (gph.line_chart, _DATES, {"x": "date", "series": "series"}),
    "forecast": (gph.forecast_chart, _DUAL, {"actual": "value", "forecast": "value2",
                                             "actual_label": "x", "forecast_label": "y"}),
    "grouped_bar": (gph.grouped_bar_chart, _DF, {"series": "series"}),
    "stacked_bar": (gph.stacked_bar_chart, _DF, {"series": "series"}),
    "percent_stacked_bar": (gph.percent_stacked_bar_chart, _DF, {"series": "series"}),
    "treemap": (gph.treemap_chart, _DF, {"series": "series"}),
    "radar": (gph.radar_chart, _DF, {"series": "series"}),
    "dumbbell": (gph.dumbbell_chart, _DF, {"series": "series"}),
    "isotype": (gph.isotype_chart, _DF, {"series": "series"}),
    "bump": (gph.bump_chart, _RANKS, {}),
    "scatter": (gph.scatter_chart, _POINTS, {"color": "group"}),
    "histogram": (gph.histogram_chart, _POINTS, {"x": "x", "series": "group"}),
    "boxplot": (gph.boxplot_chart, _DF.rename(columns={"series": "group"}),
                {"series": "group", "color_scheme": "categorical"}),
    "point_map": (gph.point_map_chart, _STORES, {"color": "group",
                                                  "geography": "us_states"}),
    "bubble_map": (gph.bubble_map_chart, _STORES, {"value": "sales", "color": "group",
                                                    "geography": "us_states"}),
    "connection_map": (gph.connection_map_chart, _ROUTES, {"series": "series",
                                                           "geography": "us_states"}),
    "sankey": (gph.sankey_chart, _FLOWS, {}),
}

# Those that color by the category of the axis (a, b, c) instead of by series
_BY_CATEGORY = {
    "donut": (gph.donut_chart, _SLICES, {}),
    "packed_bubble": (gph.packed_bubble_chart, _SLICES, {}),
    "progress_bar": (gph.progress_bar_chart, _SLICES, {}),
}


def _color_scales(spec: dict) -> list[dict]:
    """Scales of the color encodings with a field (walking the whole spec)."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            color = node.get("encoding", {}).get("color")
            if isinstance(color, dict) and "field" in color and "scale" in color:
                found.append(color["scale"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(spec)
    return found


def _mapping(scales: list[dict]) -> dict:
    """{category: color} of the scales; all of them must give the same."""
    maps = [dict(zip(s["domain"], s["range"])) for s in scales if "domain" in s]
    assert maps and all(m == maps[0] for m in maps), scales
    return maps[0]


@pytest.mark.parametrize("name", CHARTS)
def test_each_category_gets_its_color(name):
    fn, df, kwargs = CHARTS[name]
    # In reverse of the data: the assignment doesn't depend on the order of the dict
    mapping = _mapping(_color_scales(fn(df, **kwargs, palette={"y": _RED, "x": _BLUE})
                                     .to_dict()))
    assert mapping["x"] == _BLUE and mapping["y"] == _RED


@pytest.mark.parametrize("name", CHARTS)
def test_missing_categories_are_neutral(name):
    fn, df, kwargs = CHARTS[name]
    mapping = _mapping(_color_scales(fn(df, **kwargs, palette={"y": _RED}).to_dict()))
    assert mapping["y"] == _RED
    assert {c for k, c in mapping.items() if k != "y"} == {theme.NEUTRAL}


@pytest.mark.parametrize("name", _BY_CATEGORY)
def test_by_category(name):
    fn, df, kwargs = _BY_CATEGORY[name]
    mapping = _mapping(_color_scales(fn(df, **kwargs, palette={"c": _RED, "a": _BLUE})
                                     .to_dict()))
    assert mapping == {"a": _BLUE, "b": theme.NEUTRAL, "c": _RED}


def test_dual_axis_maps_the_column_names():
    spec = gph.dual_axis_chart(_DUAL, palette={"value2": _RED, "value": _BLUE}).to_dict()
    assert _mapping(_color_scales(spec)) == {"value": _BLUE, "value2": _RED}


def test_reverse_does_not_change_the_mapping():
    spec = gph.line_chart(_DATES, x="date", series="series", reverse_palette=True,
                          palette={"x": _BLUE, "y": _RED}).to_dict()
    scales = _color_scales(spec)
    assert _mapping(scales) == {"x": _BLUE, "y": _RED}
    assert not any(s.get("reverse") for s in scales)


def test_keys_compare_as_text():
    """The keys of a hand-written dict (or from the URL) are text: they also work for
    numbers."""
    scale = palette_scale({"2024": _RED}, diverging=False, domain=[2023, 2024])
    assert scale == {"domain": [2023, 2024], "range": [theme.NEUTRAL, _RED]}


def test_without_domain_it_is_a_list():
    assert palette_scale({"a": _RED, "b": _BLUE}, diverging=False) == {
        "range": [_RED, _BLUE]}


@pytest.mark.parametrize("palette", [{}, {"x": 1}, {"x": ""}])
def test_invalid_dict(palette):
    with pytest.raises(ValueError):
        gph.line_chart(_DATES, x="date", series="series", palette=palette)
