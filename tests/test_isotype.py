"""Smoke tests for isotype_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core.icons import icon_path

DF = pd.DataFrame({
    "country": ["GB", "GB", "GB", "US", "US", "US"],
    "animal": ["cattle", "pigs", "sheep"] * 2,
    "count": [3.0, 2.0, 10.0, 9.0, 6.0, 7.0],
    "note": list("uvwxyz"),
})
KW = {"x": "country", "y": "count", "series": "animal", "unit": 1}
SIMPLE = pd.DataFrame({"weather": ["sun", "rain", "fog"], "days": [180.0, 121.0, 26.0]})


def _spec(df=DF, **kwargs) -> dict:
    base = KW if df is DF else {"x": "weather", "y": "days"}
    return gph.isotype_chart(df, **{**base, **kwargs}).to_dict()


def _layer(spec: dict, mark: str, filled: bool | None = None) -> dict:
    """First layer with that mark (and, for the icon ones, the filter of the track or not)."""
    for layer in spec["layer"]:
        if layer["mark"]["type"] != mark:
            continue
        if filled is not None:
            test = layer["transform"][0]["filter"]
            if test.startswith("!") == filled:
                continue
        return layer
    raise KeyError(mark)


def _data(spec: dict, layer: dict) -> pd.DataFrame:
    return pd.DataFrame(spec["datasets"][layer["data"]["name"]])


def _icons(spec: dict) -> pd.DataFrame:
    """Icons of the value (one row per icon)."""
    data = _data(spec, _layer(spec, "point", filled=True))
    return data[data["_gph_filled"]]


def _params(spec: dict) -> dict:
    """Parameters by name: Altair moves them up to the top level of the spec."""
    params = spec.get("params", [])
    for layer in spec["layer"]:
        params = params + layer.get("params", [])
    return {p["name"]: p for p in params}


def _compile(spec: dict) -> dict:
    """to_dict() only validates the schema; compiling catches Vega-Lite errors."""
    vlc = pytest.importorskip("vl_convert")
    return vlc.vegalite_to_vega(spec)


@pytest.mark.parametrize("kwargs", [
    {},
    {"series": None},
    {"unit": None},
    {"unit": None, "max_icons": 5},
    {"rounding": "ceil"},
    {"rounding": "floor"},
    {"max_value": 12, "show_track": True},
    {"show_track": True},
    {"show_labels": False},
    {"icons": "pets"},
    {"icons": ["pets", ":material/eco:"]},
    {"icons": {"cattle": "pets", "sheep": "raven"}},
    {"palette": "tableau10", "reverse_palette": True},
    {"palette": ["#000000", "#ff0000", "#00ff00"]},
    {"show_legend": False},
    {"legend_highlight": False},
    {"selection_name": "sel"},
    {"selection_name": "sel", "series": None},
    {"tooltip_fields": ["note", "count"]},
    {"gap": 0},
    {"width": 400, "height": 200, "title": "T", "x_title": "Country", "y_title": "Head"},
])
def test_builds_and_compiles(kwargs):
    _compile(_spec(**kwargs))


def test_does_not_modify_df():
    before = DF.copy()
    gph.isotype_chart(DF, **KW, tooltip_fields=["note"], show_track=True)
    pd.testing.assert_frame_equal(DF, before)


def test_one_icon_per_unit_in_its_row():
    icons = _icons(_spec(unit=0.5))
    counts = icons.groupby(["country", "animal"], sort=False).size()
    assert counts.tolist() == [6, 4, 20, 18, 12, 14]
    first = icons[(icons["country"] == "GB") & (icons["animal"] == "cattle")]
    assert first["_gph_col"].tolist() == list(range(6))


@pytest.mark.parametrize(("rounding", "expected"), [
    ("round", [1, 2, 2, 0]), ("ceil", [2, 2, 3, 1]), ("floor", [1, 2, 2, 0]),
])
def test_rounding(rounding, expected):
    df = pd.DataFrame({"weather": list("abcd"), "days": [1.4, 2.0, 2.5, 0.2]})
    icons = _icons(_spec(df, unit=1, rounding=rounding))
    counts = icons.groupby("weather").size().reindex(list("abcd"), fill_value=0)
    assert counts.tolist() == expected


@pytest.mark.parametrize(("top", "max_icons", "unit"), [
    (180, 20, 10), (100, 20, 5), (7, 20, 0.5), (1_234_567, 10, 200_000), (25, 10, 2.5),
])
def test_auto_unit_is_round(top, max_icons, unit):
    df = pd.DataFrame({"weather": ["a"], "days": [float(top)]})
    icons = _icons(_spec(df, max_icons=max_icons))
    assert len(icons) == round(top / unit)
    assert len(icons) <= max_icons


def test_track_fills_rows_up_to_max_value():
    spec = _spec(max_value=12, show_track=True)
    track = _data(spec, _layer(spec, "point", filled=False))
    assert track.groupby("_gph_id").size().eq(12).all()
    assert (~track["_gph_filled"]).sum() == 12 * 6 - DF["count"].sum()
    track_layer = _layer(spec, "point", filled=False)
    assert track_layer["mark"]["opacity"] < 1
    assert track_layer["encoding"]["shape"]["legend"] is None


def test_too_many_icons_ask_for_a_larger_unit():
    with pytest.raises(ValueError, match="larger unit"):
        _spec(unit=0.001)


def test_icons_by_series_and_legend_with_icons():
    spec = _spec(icons={"cattle": "pets", "sheep": "raven"})
    enc = _layer(spec, "point", filled=True)["encoding"]
    assert enc["shape"]["scale"]["domain"] == ["cattle", "pigs", "sheep"]
    assert enc["shape"]["scale"]["range"] == [
        icon_path("pets"), icon_path("circle"), icon_path("raven"),
    ]
    assert enc["color"]["legend"]["orient"] == "top"
    assert enc["shape"]["legend"] == enc["color"]["legend"]  # a single legend
    vega = _compile(spec)
    assert len(vega["legends"]) == 1 and "shape" in vega["legends"][0]


def test_without_series_rows_are_categories_and_no_legend():
    spec = _spec(SIMPLE, icons=["sunny", "rainy"])
    enc = _layer(spec, "point", filled=True)["encoding"]
    assert enc["y"]["scale"]["domain"] == ["sun", "rain", "fog"]
    assert "yOffset" not in enc
    assert enc["color"]["legend"] is None
    assert enc["shape"]["scale"]["range"] == [
        icon_path("sunny"), icon_path("rainy"), icon_path("sunny"),
    ]
    assert "legends" not in _compile(spec)


def test_series_go_in_blocks_with_y_offset():
    enc = _layer(_spec(), "point", filled=True)["encoding"]
    assert enc["y"]["field"] == "country"
    assert enc["yOffset"]["scale"]["domain"] == ["cattle", "pigs", "sheep"]


@pytest.mark.parametrize(("palette", "key"), [
    (None, None), ("tableau10", "scheme"), (["#000000", "#ffffff"], "range"),
])
def test_palette(palette, key):
    scale = _layer(_spec(palette=palette), "point", filled=True)["encoding"]["color"]["scale"]
    if key:
        assert key in scale
    else:
        assert set(scale) == {"domain"}  # the theme's categorical palette


def test_icon_size_fits_row_and_width():
    mark = _layer(_spec(gap=6), "point", filled=True)["mark"]
    assert "bandwidth('yOffset')" in mark["size"]["expr"]
    assert "+ 6) / 10 - 6" in mark["size"]["expr"]  # 10 columns with a 6 px gap
    assert "bandwidth('y')" in _layer(_spec(SIMPLE), "point", filled=True)["mark"]["size"]["expr"]


def test_labels_are_formatted_after_the_row():
    spec = _spec(value_format=",.1f")
    text = _layer(spec, "text")
    assert _data(spec, text)["_gph_text"].tolist() == ["3.0", "2.0", "10.0", "9.0", "6.0", "7.0"]
    assert "_gph_end" in text["mark"]["x"]["expr"]
    assert all(l["mark"]["type"] != "text" for l in _spec(show_labels=False)["layer"])


def test_strip_has_tooltip_hover_and_click():
    spec = _spec(selection_name="sel", tooltip_fields=["note"])
    strip = _layer(spec, "rect")
    fields = [t["field"] for t in strip["encoding"]["tooltip"]]
    assert fields == ["country", "animal", "count", "_gph_icons", "note"]
    assert strip["encoding"]["tooltip"][3]["title"] == "Icons (1 = 1)"
    params = _params(spec)
    assert params["sel"]["select"]["fields"] == ["country", "animal"]
    hover = [p for p in params.values() if p["select"].get("on") == "pointerover"]
    assert hover[0]["select"]["fields"] == ["_gph_id"]
    legend = [p for p in params.values() if p.get("bind") == "legend"]
    assert legend[0]["select"]["fields"] == ["_gph_series"]
    assert not [p for p in _params(_spec(series=None)).values() if p.get("bind") == "legend"]


def test_repeated_rows_are_summed_and_negatives_dropped():
    df = pd.DataFrame({"weather": ["a", "a", "b", "c", "d"],
                       "days": [1.0, 2.0, -1.0, 0.0, np.nan]})
    spec = _spec(df, unit=1)
    rows = _data(spec, _layer(spec, "rect"))
    assert rows["weather"].tolist() == ["a", "c"] and rows["days"].tolist() == [3.0, 0.0]


@pytest.mark.parametrize("df", [
    DF.iloc[:0],
    DF.iloc[:1],
    DF.assign(count=np.nan),
    DF.assign(count=0.0),
    DF.assign(count=-1.0),
    DF.assign(count=["1", "x", None, "4", "5", "6"]),
    DF.assign(country=pd.to_datetime(["2024-01-01"] * 3 + ["2024-02-01"] * 3)),
    DF.astype({"count": "Float64"}).assign(
        animal=pd.array(["cattle", None, "sheep", "cattle", "pigs", "sheep"], dtype="string")),
])
@pytest.mark.parametrize("kwargs", [{}, {"unit": None, "show_track": True,
                                         "selection_name": "sel"}])
def test_robust_data(df, kwargs):
    _compile(gph.isotype_chart(df, **{**KW, **kwargs}).to_dict())


def test_columns_with_dots_and_brackets():
    df = DF.rename(columns={"country": "c.name", "count": "v[0]", "animal": "a.b"})
    spec = gph.isotype_chart(df, x="c.name", y="v[0]", series="a.b", show_track=True,
                             selection_name="sel", tooltip_fields=["note"]).to_dict()
    _compile(spec)


@pytest.mark.parametrize("kwargs", [
    {"rounding": "up"},
    {"gap": -1},
    {"unit": 0},
    {"unit": -2},
    {"max_value": 0},
    {"max_icons": 0},
    {"icons": "not_an_icon"},
    {"icons": []},
    {"icons": {"cattle": "nope"}},
    {"palette": "not_a_scheme"},
    {"palette": ["#000000"]},
])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        gph.isotype_chart(DF, **{**KW, **kwargs})
