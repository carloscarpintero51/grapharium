"""Smoke tests for dual_axis_chart."""

import re

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph

DF = pd.DataFrame({
    "date": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01", "2026-04-01"]),
    "rain": [120.0, 80.0, 60.0, 30.0],
    "temp": [8.0, 10.5, 13.0, 16.5],
    "note": list("abcd"),
})
KW = {"x": "date", "y": "rain", "y2": "temp"}


def _flat(spec: dict) -> list[dict]:
    """All the layers, also those of nested layers (one group per axis)."""
    out = []
    for layer in spec["layer"]:
        out += _flat(layer) if "layer" in layer else [layer]
    return out


def _marks(spec: dict, mark: str) -> list[dict]:
    return [l for l in _flat(spec) if l["mark"]["type"] == mark]


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    return pd.DataFrame(spec["datasets"][layer["data"]["name"]])


def _side(spec: dict, i: int) -> list[dict]:
    """Layers of the group of one axis (0 = left, 1 = right)."""
    return _flat(spec["layer"][i])


@pytest.mark.parametrize("kwargs", [
    {},
    {"y_mark": "bar"},
    {"y_mark": "bar", "date_format": "%b", "selection_name": "sel"},
    {"selection_name": "sel", "zoom": True, "pan": True, "show_points": True},
    {"auto_scale_y": True, "auto_scale_y2": True, "interpolate": "monotone"},
    {"line_dash": {"temp": "dotted"}, "line_width": 3},
    {"line_dash": {"rain": "dashed"}, "y_mark": "bar"},  # the key of the bars is ignored
    {"show_legend": False, "show_grid": False, "show_value_axis": False},
    {"legend_highlight": False, "tooltip_fields": ["note"]},
    {"ref_lines": [gph.RefLine("mean", series="temp", label="Mean", show_value=True),
                   gph.RefLine(50, label="Target"),
                   gph.RefLine("2026-02-15", axis="x", label="Event")]},
    {"width": 500, "height": 300, "title": "T", "x_title": "Month", "y_title": "Rain",
     "y2_title": "Temp", "value_format": ",.0f", "y2_value_format": ".1f",
     "axis_format": "~s", "y2_axis_format": ".0f", "x_axis_format": "%b",
     "show_x_grid": True},
])
def test_builds_and_compiles(kwargs):
    vlc = pytest.importorskip("vl_convert")
    spec = gph.dual_axis_chart(DF, **KW, **kwargs).to_dict()
    assert spec["resolve"]["scale"]["y"] == "independent"
    vega = vlc.vegalite_to_vega(spec)
    if kwargs.get("show_legend", True):
        assert len(vega["legends"]) == 1  # color and dash merged


def test_one_group_per_axis_with_its_own_axis():
    spec = gph.dual_axis_chart(DF, **KW).to_dict()
    left = _marks({"layer": [spec["layer"][0]]}, "line")[0]["encoding"]["y"]
    right = _marks({"layer": [spec["layer"][1]]}, "line")[0]["encoding"]["y"]
    assert left["axis"]["orient"] == "left" and right["axis"]["orient"] == "right"
    assert left["axis"]["grid"] is True and right["axis"]["grid"] is False
    # Default titles: the name of the column
    assert left["title"] == "rain" and right["title"] == "temp"


def test_titles_name_the_series():
    spec = gph.dual_axis_chart(DF, y_title="Rain (mm)", y2_title="", **KW).to_dict()
    right = _marks({"layer": [spec["layer"][1]]}, "line")[0]
    assert right["encoding"]["y"]["title"] is None  # "" = axis without a title
    assert right["encoding"]["color"]["scale"]["domain"] == ["Rain (mm)", "temp"]
    tooltip = _flat(spec)[-1]["encoding"]["tooltip"]
    assert [t["title"] for t in tooltip][1:] == ["Rain (mm)", "temp"]


def test_tooltip_formats_each_axis():
    spec = gph.dual_axis_chart(DF, value_format=",.0f", y2_value_format=".2f",
                               **KW).to_dict()
    cols = _data(spec, _flat(spec)[-1])
    assert cols["_gph_v0"].tolist() == ["120", "80", "60", "30"]
    assert cols["_gph_v1"].tolist() == ["8.00", "10.50", "13.00", "16.50"]


def test_bars_on_the_left_with_category_x():
    spec = gph.dual_axis_chart(DF, y_mark="bar", date_format="%b", zoom=True,
                               **KW).to_dict()
    bars = _marks({"layer": [spec["layer"][0]]}, "bar")
    assert len(bars) == 1 and not _marks({"layer": [spec["layer"][0]]}, "line")
    assert bars[0]["encoding"]["x"]["type"] == "nominal"
    assert bars[0]["encoding"]["x"]["sort"] == ["Jan", "Feb", "Mar", "Apr"]
    assert "zero" not in str(bars[0]["encoding"]["y"].get("scale", {}))
    assert not any(p.get("bind") == "scales" for p in spec.get("params", []))
    assert not _marks(spec, "rule")  # no cursor rule: the bar is highlighted


def test_bars_ignore_auto_scale_y():
    spec = gph.dual_axis_chart(DF, y_mark="bar", auto_scale_y=True, **KW).to_dict()
    bar = _marks(spec, "bar")[0]
    assert "scale" not in bar["encoding"]["y"]


def test_bars_sort_dates_before_formatting():
    df = DF.iloc[::-1]  # dates in reverse: the bars still go from lowest to highest
    spec = gph.dual_axis_chart(df, y_mark="bar", date_format="%b", **KW).to_dict()
    assert _marks(spec, "bar")[0]["encoding"]["x"]["sort"] == ["Jan", "Feb", "Mar", "Apr"]


def test_ref_lines_go_to_their_axis_with_its_color():
    lines = [gph.RefLine("mean", series="temp"), gph.RefLine("max", series="Rain"),
             gph.RefLine(70)]
    spec = gph.dual_axis_chart(DF, y_title="Rain", ref_lines=lines, **KW).to_dict()

    def refs(i):
        return [l for l in _side(spec, i) if l["mark"]["type"] == "rule"]

    right, left = refs(1), refs(0)
    assert [_data(spec, r)["_gph_ref"].iloc[0] for r in right] == [12.0]
    # Vega reads the color of its series from the scale (it follows Streamlit's palette)
    assert right[0]["mark"]["color"] == {"expr": "scale('color', \"temp\")"}
    # By title ("Rain") or by column; without a series, to the left axis and in gray
    assert [_data(spec, r)["_gph_ref"].iloc[0] for r in left] == [120.0, 70.0]
    assert left[0]["mark"]["color"] == {"expr": "scale('color', \"Rain\")"}
    assert left[1]["mark"]["color"] == gph.core.theme.NEUTRAL


def test_colors_follow_the_theme_palette():
    # No colors written: with another palette (the one Streamlit sets from config.toml), the series
    # and their reference lines take theirs
    lines = [gph.RefLine("mean", series="temp"), gph.RefLine("max", series="Rain")]
    spec = gph.dual_axis_chart(DF, y_title="Rain", ref_lines=lines, **KW).to_dict()
    spec["config"] = {"range": {"category": ["#FF0000", "#0000FF"]}}
    svg = vlc.vegalite_to_svg(spec)
    colors = set(re.findall(r'(?:fill|stroke)="(#[0-9A-Fa-f]{6})"', svg))
    assert {"#FF0000", "#0000FF"} <= colors
    assert not {c.upper() for c in gph.core.theme.CATEGORICAL[:2]} & {c.upper() for c in colors}


def test_line_dash_by_column_or_title():
    spec = gph.dual_axis_chart(DF, y2_title="Temp", line_dash={"Temp": "dotted"},
                               **KW).to_dict()
    dash = _marks(spec, "line")[0]["encoding"]["strokeDash"]
    assert dash["scale"]["range"] == [[1.0, 0.0], [2.0, 3.0]]
    assert dash["legend"]["symbolType"] == "stroke"


def test_params_are_not_duplicated():
    spec = gph.dual_axis_chart(DF, selection_name="sel", zoom=True, **KW).to_dict()
    # Altair moves the parameters up to the top level, with the view (layer) that carries them
    names = [p["name"] for p in spec["params"]]
    assert len(names) == len(set(names)) == 4  # hover, click, legend, zoom
    assert all(len(p["views"]) == 1 for p in spec["params"])


def test_click_returns_iso_dates():
    spec = gph.dual_axis_chart(DF, selection_name="sel", **KW).to_dict()
    cols = _data(spec, _flat(spec)[-1])
    assert cols["date"].iloc[0] == "2026-01-01T00:00:00"


@pytest.mark.parametrize("kwargs", [
    {"y2": "rain"},  # same column on both axes
    {"y_mark": "area"},
    {"y_title": "temp"},  # both axes with the same name
    {"ref_lines": [gph.RefLine("mean", series="wind")]},
    {"line_dash": {"temp": "wavy"}},
])
def test_invalid_options_raise(kwargs):
    with pytest.raises(ValueError):
        gph.dual_axis_chart(DF, **{**KW, **kwargs})


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    DF.assign(rain=np.nan),  # one axis all NaN
    DF.assign(temp=[8.0, np.nan, 13.0, np.nan]),  # gaps
    pd.concat([DF, DF]),  # repeated rows
    DF.assign(rain=5.0, temp=5.0),  # all equal
    DF.assign(rain=-DF["rain"]),  # negatives
    DF.assign(date=DF["date"].dt.strftime("%b")),  # text x
    DF.assign(date=[2001, 2002, 2003, 2004]),  # numeric x
])
@pytest.mark.parametrize("y_mark", ["line", "bar"])
def test_edge_cases(df, y_mark):
    vlc = pytest.importorskip("vl_convert")
    spec = gph.dual_axis_chart(
        df, y_mark=y_mark, show_points=True, tooltip_fields=["note"],
        selection_name="sel", zoom=True, line_dash={"temp": "dashed"},
        ref_lines=[gph.RefLine("mean", series="temp", show_value=True)], **KW,
    ).to_dict()
    vlc.vegalite_to_vega(spec)


def test_does_not_modify_input():
    before = DF.copy()
    gph.dual_axis_chart(DF, y_mark="bar", tooltip_fields=["note"], **KW)
    pd.testing.assert_frame_equal(DF, before)
