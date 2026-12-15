"""
`palette` / `reverse_palette` in the charts with a categorical color scale (one series, slice or
bubble per color).

It checks that the palette reaches the color scale (Vega scheme or list of colors), that
reverse_palette also applies without a custom palette, that the fixed domain (legend_zoom,
line_dash) is kept along with the palette and that an invalid palette fails before building
anything. Charts that join the palette API are added to CHARTS.
"""

import pandas as pd
import pytest

import grapharium as gph

_DF = pd.DataFrame({
    "category": ["a", "a", "b", "b", "c", "c"],
    "series": ["x", "y", "x", "y", "x", "y"],
    "value": [1.0, 2.0, 3.0, -1.0, 2.5, 4.0],
})
_POSITIVE = _DF.assign(value=_DF["value"].abs())
_DATES = _DF.assign(date=pd.to_datetime(["2024-01-01", "2024-01-01", "2024-02-01",
                                         "2024-02-01", "2024-03-01", "2024-03-01"]))
_DUAL = pd.DataFrame({
    "date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
    "value": [1.0, 2.0, 3.0],
    "value2": [100.0, 80.0, 120.0],
})
_SLICES = _POSITIVE.groupby("category", as_index=False)["value"].sum()

_SERIES = {"series": "series"}

# (function, data, column arguments)
CHARTS = {
    "line": (gph.line_chart, _DATES, {"x": "date", **_SERIES}),
    "grouped_bar": (gph.grouped_bar_chart, _DF, _SERIES),
    "stacked_bar": (gph.stacked_bar_chart, _DF, _SERIES),
    "percent_stacked_bar": (gph.percent_stacked_bar_chart, _POSITIVE, _SERIES),
    "dual_axis": (gph.dual_axis_chart, _DUAL, {}),
    "donut": (gph.donut_chart, _SLICES, {}),
    "treemap": (gph.treemap_chart, _POSITIVE, _SERIES),
    "packed_bubble": (gph.packed_bubble_chart, _SLICES, {}),
    "radar": (gph.radar_chart, _POSITIVE, _SERIES),
    "dumbbell": (gph.dumbbell_chart, _DF, _SERIES),
    "progress_bar": (gph.progress_bar_chart, _SLICES, {}),
}

# Charts with an optional `series`: without it, the palette colors the only series
_OPTIONAL_SERIES = ["line", "grouped_bar", "stacked_bar", "percent_stacked_bar",
                    "treemap", "radar"]

# Arguments that fix the domain of the color scale, per chart
_FIXED_DOMAIN = {
    "line": {"line_dash": {"x": "dashed"}},
    "grouped_bar": {"legend_zoom": True},
    "stacked_bar": {"legend_zoom": True},
    "treemap": {"legend_zoom": True},
    "dual_axis": {},  # always with a fixed domain (the two columns)
    "progress_bar": {},  # always with a fixed domain (the rows)
}


def _color_scales(spec: dict) -> list[dict]:
    """Scales of the color encodings of all the layers (walking the spec)."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            color = node.get("encoding", {}).get("color")
            if isinstance(color, dict) and "field" in color:
                found.append(color.get("scale", {}))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(spec)
    return found


def _build(name: str, **kwargs) -> dict:
    fn, df, cols = CHARTS[name]
    return fn(df, **{**cols, **kwargs}).to_dict()


@pytest.mark.parametrize("name", CHARTS)
def test_scheme_name(name):
    scales = _color_scales(_build(name, palette="dark2"))
    assert scales and all(s.get("scheme") == "dark2" for s in scales)


@pytest.mark.parametrize("name", CHARTS)
def test_color_list_reversed(name):
    colors = ["#264653", "#e76f51"]
    scales = _color_scales(_build(name, palette=colors, reverse_palette=True))
    assert scales and all(s.get("range") == colors and s.get("reverse") for s in scales)


@pytest.mark.parametrize("name", CHARTS)
def test_reverse_theme_palette(name):
    scales = _color_scales(_build(name, reverse_palette=True))
    assert scales and all(s.get("reverse") and "range" not in s and "scheme" not in s
                          for s in scales)


@pytest.mark.parametrize("name", CHARTS)
def test_default_has_no_palette(name):
    for scale in _color_scales(_build(name)):
        assert not {"scheme", "range", "reverse"} & set(scale)


@pytest.mark.parametrize("name", _OPTIONAL_SERIES)
def test_without_series(name):
    """Without series, the custom palette colors the only series (its first color)."""
    scales = _color_scales(_build(name, series=None, palette=["#264653", "#e76f51"]))
    assert scales and all(s.get("range") == ["#264653", "#e76f51"] for s in scales)


@pytest.mark.parametrize("name", _FIXED_DOMAIN)
def test_fixed_domain_keeps_palette(name):
    scales = _color_scales(_build(name, palette="set2", **_FIXED_DOMAIN[name]))
    assert scales and all(s.get("scheme") == "set2" and s.get("domain") for s in scales)


@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize("palette", ["nope", ["#000000"], [1, 2]])
def test_invalid_palette(name, palette):
    with pytest.raises(ValueError):
        _build(name, palette=palette)


@pytest.mark.parametrize("name", CHARTS)
def test_empty_df(name):
    fn, df, cols = CHARTS[name]
    fn(df.iloc[:0], **cols, palette="set2").to_dict()
