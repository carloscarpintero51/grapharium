"""Reference lines in the charts with a category axis: bars, boxplot, waterfall and target
bar."""

import re

import altair as alt
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph

DF = pd.DataFrame({
    "category": ["a", "a", "b", "b", "c", "c"],
    "kind": ["x", "y"] * 3,
    "value": [10.0, 20.0, 30.0, 40.0, 50.0, 90.0],
})
TOTALS = DF.groupby("category", as_index=False)["value"].sum()  # 30, 70, 140
KW = {"width": 400, "height": 300}
ORIENTATIONS = ["vertical", "horizontal"]

CHARTS = {
    "bar": lambda **kw: gph.bar_chart(TOTALS, **KW, **kw),
    "grouped_bar": lambda **kw: gph.grouped_bar_chart(DF, series="kind", **KW, **kw),
    "stacked_bar": lambda **kw: gph.stacked_bar_chart(DF, series="kind", **KW, **kw),
    "percent_stacked_bar": lambda **kw: gph.percent_stacked_bar_chart(DF, series="kind",
                                                                      **KW, **kw),
    "boxplot": lambda **kw: gph.boxplot_chart(DF, series="kind", **KW, **kw),
    "waterfall": lambda **kw: gph.waterfall_chart(TOTALS, **KW, **kw),
    "target_bar": lambda **kw: gph.target_bar_chart(TOTALS.assign(target=[40.0, 60.0, 100.0]),
                                                    **KW, **kw),
}
# Percentages only take a share as value
VALUES = {name: 0.5 if name == "percent_stacked_bar" else 60 for name in CHARTS}


def _rows(spec: dict, layer: dict) -> list[dict]:
    source = layer.get("data", spec.get("data"))
    return spec["datasets"][source["name"]]


def _refs(spec: dict, mark: str) -> list[tuple[dict, dict]]:
    """(layer, row) of the rules or texts of the reference lines."""
    return [(layer, row) for layer in spec["layer"] if layer["mark"]["type"] == mark
            for row in _rows(spec, layer)[:1] if "_gph_ref" in row]


def _values(chart) -> list[float]:
    return [row["_gph_ref"] for _, row in _refs(chart.to_dict(), "rule")]


def _svg_texts(chart) -> dict[str, tuple[float, float]]:
    """Position of each text of the drawing (the first of those repeated)."""
    svg = vlc.vegalite_to_svg(chart.to_dict())
    found = re.findall(r'<text[^>]*transform="translate\(([-\d.]+),([-\d.]+)\)[^>]*>([^<]+)<', svg)
    return {text: (float(x), float(y)) for x, y, text in reversed(found)}


@pytest.mark.parametrize("orientation", ORIENTATIONS)
@pytest.mark.parametrize("name", CHARTS)
def test_lines_go_on_the_value_axis_whatever_their_axis(name, orientation):
    lines = [gph.RefLine(VALUES[name], axis=axis, label="Target") for axis in ("x", "y")]
    chart = CHARTS[name](orientation=orientation, ref_lines=lines)
    rules = _refs(chart.to_dict(), "rule")
    channel, other = ("y", "x") if orientation == "vertical" else ("x", "y")
    assert len(rules) == 2
    for layer, row in rules:
        assert row["_gph_ref"] == VALUES[name]
        assert layer["encoding"][channel]["field"] == "_gph_ref"
        assert "field" not in layer["encoding"].get(other, {})
    vlc.vegalite_to_vega(chart.to_dict())


@pytest.mark.parametrize("name", [n for n in CHARTS if n != "boxplot"])
def test_lines_are_over_the_bars_and_below_the_hover_strip(name):
    spec = CHARTS[name](ref_lines=[gph.RefLine(VALUES[name], label="T")]).to_dict()
    marks = [layer["mark"]["type"] for layer in spec["layer"]]
    at = spec["layer"].index(_refs(spec, "rule")[0][0])
    assert "bar" in marks[:at]
    # The last one is still the invisible strip, which receives the cursor
    assert marks[-1] == "bar" and spec["layer"][-1]["mark"]["opacity"] == 0


def test_lines_are_below_the_boxes():
    spec = CHARTS["boxplot"](ref_lines=[gph.RefLine("mean", label="Mean")]).to_dict()
    assert spec["layer"][0] == _refs(spec, "rule")[0][0]
    assert spec["layer"][-1] == _refs(spec, "text")[0][0]


def test_statistics():
    stats = [gph.RefLine(stat) for stat in ("mean", "median", "min", "max")]
    assert _values(CHARTS["bar"](ref_lines=stats)) == [80, 70, 30, 140]
    assert _values(CHARTS["stacked_bar"](ref_lines=stats)) == [80, 70, 30, 140]  # of the totals
    assert _values(CHARTS["grouped_bar"](ref_lines=stats)) == [40, 35, 10, 90]
    assert _values(CHARTS["boxplot"](ref_lines=stats)) == [40, 35, 10, 90]
    assert _values(CHARTS["target_bar"](ref_lines=stats)) == [80, 70, 30, 140]  # not the targets
    # Running total: 30, 100, 240 (the final bar repeats it and doesn't count)
    assert _values(CHARTS["waterfall"](ref_lines=stats)) == pytest.approx([370 / 3, 100, 30, 240])


def test_bar_statistics_use_the_bars_shown():
    chart = CHARTS["bar"](sort="descending", max_bars=2, ref_lines=[{"value": "mean"}])
    assert _values(chart) == [105]


@pytest.mark.parametrize("name", ["grouped_bar", "boxplot"])
def test_line_of_a_series_takes_its_color(name):
    spec = CHARTS[name](ref_lines=[gph.RefLine("mean", series="y")]).to_dict()
    layer, row = _refs(spec, "rule")[0]
    assert row["_gph_ref"] == 50
    assert layer["mark"]["color"] == gph.core.theme.scale_color("y").to_dict()


def test_boxplot_line_of_a_series_is_gray_with_a_continuous_scale():
    spec = CHARTS["boxplot"](color_scheme="sequential",
                             ref_lines=[gph.RefLine("mean", series="y")]).to_dict()
    assert _refs(spec, "rule")[0][0]["mark"]["color"] == gph.core.theme.NEUTRAL


@pytest.mark.parametrize("name", ["bar", "stacked_bar", "percent_stacked_bar", "waterfall",
                                  "target_bar"])
def test_series_is_not_available_without_bars_per_series(name):
    with pytest.raises(ValueError, match=f"{name}_chart: RefLine.series"):
        CHARTS[name](ref_lines=[gph.RefLine(VALUES[name], series="x")])


@pytest.mark.parametrize("value", [50, -0.1, "mean", True, None])
def test_percent_lines_must_be_a_share(value):
    with pytest.raises(ValueError, match="from 0 to 1"):
        CHARTS["percent_stacked_bar"](ref_lines=[{"value": value}])


@pytest.mark.parametrize("name", CHARTS)
def test_empty_data(name):
    fn = getattr(gph, f"{name}_chart")
    lines = [gph.RefLine(0.5, label="T")]
    if name != "percent_stacked_bar":
        lines.append(gph.RefLine("mean", label="Mean"))  # no data: it isn't drawn
    target = {"target": "value"} if name == "target_bar" else {}  # no such column by default
    chart = fn(DF.iloc[:0], **target, ref_lines=lines)
    assert _values(chart) == [0.5]
    vlc.vegalite_to_vega(chart.to_dict())


@pytest.mark.parametrize("name", CHARTS)
def test_texts_are_outside_the_data_area(name):
    line = [gph.RefLine(VALUES[name], label="Target")]
    x, _ = _svg_texts(CHARTS[name](orientation="vertical", ref_lines=line))["Target"]
    assert x > KW["width"]
    _, y = _svg_texts(CHARTS[name](orientation="horizontal", ref_lines=line))["Target"]
    assert y < 0


def test_texts_of_close_lines_do_not_overlap():
    lines = [gph.RefLine(v, label=f"line {v}") for v in (60, 61, 59.5, 120)]
    at = _svg_texts(CHARTS["bar"](orientation="vertical", ref_lines=lines))
    heights = [at[f"line {v}"][1] for v in (120, 61, 60, 59.5)]  # from top to bottom
    assert all(b - a >= 13.9 for a, b in zip(heights, heights[1:]))

    at = _svg_texts(CHARTS["bar"](orientation="horizontal", ref_lines=lines))
    heights = [at[f"line {v}"][1] for v in (59.5, 60, 61, 120)]
    assert all(b - a >= 13.9 for a, b in zip(heights, heights[1:]))  # the last one, the lowest


def test_close_lines_in_combined_charts():
    chart = CHARTS["bar"](orientation="vertical", ref_lines=[
        gph.RefLine(60, label="one"), gph.RefLine(61, label="two"),
    ])
    chart.padding = alt.Undefined  # Altair only accepts it on the combined chart
    svg = vlc.vegalite_to_svg((chart | chart).to_dict())
    assert "NaN" not in svg and svg.count(">two<") == 2


@pytest.mark.parametrize(("orientation", "position"), [("vertical", "right"),
                                                       ("horizontal", "top")])
@pytest.mark.parametrize("name", [n for n in CHARTS if n != "bar"])
def test_legend_leaves_room_for_the_texts(name, orientation, position):
    def offset(legend_position, **kwargs):
        spec = CHARTS[name](orientation=orientation, legend_position=legend_position,
                            **kwargs).to_dict()
        legends = [layer["encoding"]["color"].get("legend") for layer in spec["layer"]
                   if "color" in layer.get("encoding", {})]
        return next(legend for legend in legends if legend).get("offset")

    lines = [gph.RefLine(VALUES[name], label="A rather long label")]
    assert offset(position, ref_lines=lines) > 18  # Vega's default
    assert offset("bottom", ref_lines=lines) is None
    assert offset(position, ref_lines=[gph.RefLine(VALUES[name])]) is None  # no text
    assert offset(position) is None


def test_boxplot_with_zoom_keeps_the_text_inside():
    chart = CHARTS["boxplot"](zoom=True, ref_lines=[gph.RefLine(60, label="Target")])
    x, _ = _svg_texts(chart)["Target"]
    assert x <= KW["width"]


def test_legend_zoom_hides_the_lines_of_the_totals():
    spec = CHARTS["stacked_bar"](legend_zoom=True,
                                 ref_lines=[gph.RefLine("mean", label="Mean")]).to_dict()
    for mark in ("rule", "text"):
        assert "transform" in _refs(spec, mark)[0][0]
    spec = CHARTS["grouped_bar"](legend_zoom=True, ref_lines=[gph.RefLine(60)]).to_dict()
    assert "transform" not in _refs(spec, "rule")[0][0]


def test_input_is_not_modified():
    line = {"value": "mean", "label": "Mean"}
    df = DF.copy()
    gph.grouped_bar_chart(df, series="kind", ref_lines=[line])
    pd.testing.assert_frame_equal(df, DF)
    assert line == {"value": "mean", "label": "Mean"}
