"""Smoke tests for bar_chart."""

import re

import numpy as np
import pandas as pd
import pytest
import vl_convert as vlc

import grapharium as gph
from grapharium.core import theme

DF = pd.DataFrame({
    "feature": ["age", "income", "debt", "tenure", "region"],
    "weight": [0.8, -1.4, 2.1, -0.3, 0.5],
    "std": [0.1, 0.2, 0.3, np.nan, 0.05],
    "low": [0.6, -1.8, 1.5, -0.5, 0.4],
    "high": [1.0, -1.0, 2.7, -0.1, 0.6],
    "note": ["a", "b", "c", "d", "e"],
})
KW = {"x": "feature", "y": "weight"}


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    """
    Data of a layer. Altair moves it to spec["datasets"] and, if all the layers use the same data,
    names it only once in spec["data"].
    """
    source = layer.get("data", spec.get("data"))
    return pd.DataFrame(spec["datasets"][source["name"]])


def _marks(spec: dict, kind: str) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == kind]


def _order(spec: dict) -> list:
    """Order of the categories (the sort of the axis, the same in all the layers)."""
    return spec["layer"][0]["encoding"]["y"]["sort"]


@pytest.mark.parametrize("kwargs", [
    {},
    {"selection_name": "sel"},
    {"sort": "descending", "max_bars": 3},
    {"sort": "absolute", "sign_colors": "diverging"},
    {"sort": "ascending", "sign_colors": "semantic", "show_labels": True},
    {"error": "std", "show_labels": True},
    {"error": ("low", "high"), "style": "lollipop", "show_labels": True},
    {"style": "lollipop", "point_size": 120, "sign_colors": "diverging"},
    {"show_labels": True, "max_labels": 2, "show_value_axis": False, "show_grid": False},
    {"tooltip_fields": ["note"]},
    {"width": 500, "height": 300, "title": "T", "x_title": "Feature", "y_title": "Weight",
     "value_format": ".3f", "axis_format": ".1f"},
])
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_builds_valid_spec(kwargs, orientation):
    spec = gph.bar_chart(DF, orientation=orientation, **KW, **kwargs).to_dict()
    assert spec["layer"]


@pytest.mark.parametrize("df", [
    DF.iloc[:0],  # empty
    DF.iloc[:1],  # one row
    DF.assign(weight=np.nan),  # all NaN
    DF.assign(weight=1.0),  # repeated values
])
@pytest.mark.parametrize("style", ["bar", "lollipop"])
def test_robust_data(df, style):
    spec = gph.bar_chart(df, style=style, error="std", show_labels=True, **KW).to_dict()
    assert spec["layer"]


def test_does_not_modify_df():
    before = DF.copy()
    gph.bar_chart(DF, sort="descending", error="std", **KW)
    pd.testing.assert_frame_equal(DF, before)


@pytest.mark.parametrize(("sort", "expected"), [
    ("input", ["age", "income", "debt", "tenure", "region"]),
    ("descending", ["debt", "age", "region", "tenure", "income"]),
    ("ascending", ["income", "tenure", "region", "age", "debt"]),
    ("absolute", ["debt", "income", "age", "region", "tenure"]),
])
def test_sort(sort, expected):
    assert _order(gph.bar_chart(DF, sort=sort, **KW).to_dict()) == expected


def test_max_bars_keeps_the_first_after_sorting():
    spec = gph.bar_chart(DF, sort="descending", max_bars=2, **KW).to_dict()
    assert _order(spec) == ["debt", "age"]
    assert len(_data(spec, spec["layer"][-1])) == 2  # the data too, not only the axis


def test_repeated_categories_are_summed():
    df = pd.DataFrame({"feature": ["a", "b", "a"], "weight": [1.0, 2.0, 3.0]})
    spec = gph.bar_chart(df, **KW).to_dict()
    rows = _data(spec, spec["layer"][-1]).set_index("feature")
    assert rows["weight"].to_dict() == {"a": 4.0, "b": 2.0}


def test_repeated_categories_with_error_raise():
    df = pd.DataFrame({"feature": ["a", "a"], "weight": [1.0, 2.0], "std": [0.1, 0.1]})
    with pytest.raises(ValueError, match="once"):
        gph.bar_chart(df, error="std", **KW)


def test_symmetric_error():
    spec = gph.bar_chart(DF, error="std", **KW).to_dict()
    rows = _data(spec, spec["layer"][-1]).set_index("feature")
    assert rows.loc["debt", "_gph_lo"] == pytest.approx(1.8)
    assert rows.loc["debt", "_gph_hi"] == pytest.approx(2.4)
    assert pd.isna(rows.loc["tenure", "_gph_lo"])  # NaN error: no error bar
    rule = next(l for l in _marks(spec, "rule") if "x2" in l["encoding"])
    assert "isValid" in rule["transform"][0]["filter"]
    assert len(_marks(spec, "tick")) == 2  # a cap at each end


def test_interval_error_and_tooltip():
    spec = gph.bar_chart(DF, error=("low", "high"), **KW).to_dict()
    rows = _data(spec, spec["layer"][-1]).set_index("feature")
    assert rows.loc["income", "_gph_lo"] == -1.8 and rows.loc["income", "_gph_hi"] == -1.0
    titles = [t["title"] for t in spec["layer"][-1]["encoding"]["tooltip"]]
    assert titles == ["feature", "weight", "Low", "High"]
    titles = [t["title"] for t in gph.bar_chart(DF, error="std", y_title="Weight", **KW)
              .to_dict()["layer"][-1]["encoding"]["tooltip"]]
    assert titles == ["feature", "Weight", "± Error"]


def test_labels_go_past_the_error():
    spec = gph.bar_chart(DF, error="std", show_labels=True, **KW).to_dict()
    rows = _data(spec, spec["layer"][-1]).set_index("feature")
    assert rows.loc["debt", "_gph_label_at"] == pytest.approx(2.4)  # end of the error
    assert rows.loc["income", "_gph_label_at"] == pytest.approx(-1.6)  # negative: the minimum
    assert rows.loc["tenure", "_gph_label_at"] == pytest.approx(-0.3)  # no error: the bar


def test_value_range_covers_errors_and_zero():
    spec = gph.bar_chart(DF, error=("low", "high"), **KW).to_dict()
    strip = _data(spec, spec["layer"][-1])
    assert strip["_gph_ymin"].iloc[0] == -1.8 and strip["_gph_ymax"].iloc[0] == 2.7
    positive = gph.bar_chart(DF.assign(weight=DF["weight"].abs() + 1), **KW).to_dict()
    assert _data(positive, positive["layer"][-1])["_gph_ymin"].iloc[0] == 0


def test_zero_line_only_with_negatives():
    has_zero = lambda spec: any(  # noqa: E731
        l["encoding"].get("x", {}).get("field") == "_gph_zero" and "x2" not in l["encoding"]
        for l in _marks(spec, "rule")
    )
    assert has_zero(gph.bar_chart(DF, **KW).to_dict())
    assert not has_zero(gph.bar_chart(DF.assign(weight=1.0), **KW).to_dict())


@pytest.mark.parametrize("style", ["bar", "lollipop"])
def test_single_color_by_default(style):
    # The first color of the theme's palette, through a scale (in Streamlit, the one in
    # config.toml), not written in the mark
    spec = gph.bar_chart(DF, style=style, **KW).to_dict()
    for layer in spec["layer"][:2]:  # bars (+ and -) or stem and dot
        assert layer["encoding"]["color"]["field"] == theme.THEME_COLOR


def test_semantic_sign_colors():
    color = gph.bar_chart(DF, sign_colors="semantic", **KW).to_dict()["layer"][0][
        "encoding"]["color"]
    assert color["condition"][0]["value"] == theme.POSITIVE
    assert color["value"] == theme.NEGATIVE


def test_diverging_sign_colors_are_the_palette_ends():
    # Continuous scale from -1 to 1 over the theme's diverging palette: it is drawn with its ends,
    # also with a 10-color palette like Streamlit's
    spec = gph.bar_chart(DF, sign_colors="diverging", **KW).to_dict()
    assert spec["layer"][0]["encoding"]["color"]["scale"]["range"] == "diverging"
    palette = ["#0000FF"] + ["#888888"] * 8 + ["#FF0000"]
    spec["config"] = {"range": {"diverging": palette}}
    fills = set(re.findall(r'fill="(rgb\([^"]+\)|#[0-9a-fA-F]+)"', vlc.vegalite_to_svg(spec)))
    assert {"rgb(0, 0, 255)", "rgb(255, 0, 0)"} <= fills


def test_lollipop_layers():
    spec = gph.bar_chart(DF, style="lollipop", **KW).to_dict()
    assert not _marks(spec, "bar")[:-1]  # only the hover strip is a bar
    stem = spec["layer"][0]
    assert stem["mark"]["type"] == "rule" and stem["encoding"]["x2"]["field"] == "_gph_zero"
    assert "axis" in stem["encoding"]["x"]  # the stem carries the value axis
    assert len(_marks(spec, "point")) == 1


def test_horizontal_swaps_channels():
    enc = gph.bar_chart(DF, **KW).to_dict()["layer"][0]["encoding"]
    assert enc["y"]["field"] == "feature" and enc["x"]["type"] == "quantitative"
    enc = gph.bar_chart(DF, orientation="vertical", **KW).to_dict()["layer"][0]["encoding"]
    assert enc["x"]["field"] == "feature" and enc["y"]["type"] == "quantitative"


def test_dates_become_text():
    df = pd.DataFrame({"month": pd.date_range("2026-01-01", periods=3, freq="MS"),
                       "rain": [1.0, 2.0, 3.0]})
    spec = gph.bar_chart(df, x="month", y="rain", date_format="%b").to_dict()
    assert _order(spec) == ["Jan", "Feb", "Mar"]


def test_params_are_not_duplicated():
    spec = gph.bar_chart(DF, selection_name="sel", error="std", show_labels=True,
                         **KW).to_dict()
    names = [p["name"] for p in spec["params"]]
    assert len(names) == len(set(names)) == 2  # hover and click
    assert all(len(p["views"]) == 1 for p in spec["params"])


@pytest.mark.parametrize("kwargs", [
    {"sort": "alphabetical"},
    {"style": "pie"},
    {"sign_colors": "rainbow"},
    {"orientation": "diagonal"},
    {"max_bars": -1},
    {"error": ("low", "high", "std")},
])
def test_invalid_options_raise(kwargs):
    with pytest.raises(ValueError):
        gph.bar_chart(DF, **KW, **kwargs)


@pytest.mark.parametrize("kwargs", [
    {"error": "std", "show_labels": True},
    {"style": "lollipop", "error": ("low", "high"), "sign_colors": "semantic",
     "show_labels": True, "selection_name": "sel"},
])
@pytest.mark.parametrize("orientation", ["horizontal", "vertical"])
def test_compiles_in_vega_lite(kwargs, orientation):
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(gph.bar_chart(DF, orientation=orientation, **KW, **kwargs).to_dict())
