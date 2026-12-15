"""Smoke tests for treemap_chart."""

import re
import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.part_of_whole.treemap import _squarify, _worst

DF = pd.DataFrame({
    "group": ["A", "A", "A", "B", "B", "C"],
    "item": ["a1", "a2", "a3", "b1", "b2", "c1"],
    "value": [10.0, 6.0, 4.0, 12.0, 3.0, 5.0],
    "note": list("uvwxyz"),
})
KW = {"x": "item", "y": "value"}
BOUNDS = ["_gph_x0", "_gph_y0", "_gph_x1", "_gph_y1"]


def _spec(**kwargs) -> dict:
    return gph.treemap_chart(DF, **{**KW, **kwargs}).to_dict()


def _rects(spec: dict) -> dict:
    """The rectangle layer (the one that carries the tooltip and the selections)."""
    return spec["layer"][0]


def _params(spec: dict) -> dict:
    """Parameters (selections) by name: Altair moves them up to the top level of the spec."""
    params = spec.get("params", []) + _rects(spec).get("params", [])
    return {p["name"]: p for p in params}


def _data(spec: dict) -> pd.DataFrame:
    """Data of the chart (Altair moves it to spec["datasets"])."""
    layer = _rects(spec)
    return pd.DataFrame(spec["datasets"][layer.get("data", spec.get("data"))["name"]])


def _compile(spec: dict) -> None:
    """to_dict() only validates the schema; compiling catches Vega-Lite errors."""
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(spec)


def _area(d: pd.DataFrame) -> pd.Series:
    return (d["_gph_x1"] - d["_gph_x0"]) * (d["_gph_y1"] - d["_gph_y0"])


@pytest.mark.parametrize("kwargs", [
    {},
    {"series": "group"},
    {"series": "group", "layout": "slice_dice"},
    {"layout": "slice_dice"},
    {"series": "group", "sort": False},
    {"series": "group", "show_labels": False},
    {"series": "group", "show_values": False},
    {"series": "group", "show_legend": False},
    {"series": "group", "legend_highlight": False},
    {"series": "group", "legend_zoom": True},
    {"series": "group", "legend_zoom": True, "layout": "slice_dice", "selection_name": "sel",
     "tooltip_fields": ["note"]},
    {"series": "group", "legend_zoom": True, "show_legend": False},
    {"legend_zoom": True},  # without series: no effect
    {"series": "group", "selection_name": "sel"},
    {"selection_name": "sel"},
    {"series": "group", "tooltip_fields": ["note", "value", "item"]},
    {"gap": 0, "corner_radius": 0},
    {"width": 300, "height": 200, "title": "T", "x_title": "Item", "y_title": "Value",
     "value_format": ",.0f"},
])
def test_builds_and_compiles(kwargs):
    spec = _spec(**kwargs)
    assert spec["layer"]
    _compile(spec)


def test_does_not_modify_df():
    before = DF.copy()
    gph.treemap_chart(DF, **KW, series="group", tooltip_fields=["note"])
    pd.testing.assert_frame_equal(DF, before)


@pytest.mark.parametrize("layout", ["squarify", "slice_dice"])
@pytest.mark.parametrize("series", [None, "group"])
def test_areas_are_proportional_and_fill_the_canvas(layout, series):
    data = _data(_spec(series=series, layout=layout, width=600, height=300))
    area = _area(data)
    assert area.sum() == pytest.approx(600 * 300)
    assert (area / area.sum()).to_numpy() == pytest.approx(data["_gph_share"].to_numpy())
    assert data["_gph_x0"].min() >= -1e-9 and data["_gph_x1"].max() <= 600 + 1e-9
    assert data["_gph_y0"].min() >= -1e-9 and data["_gph_y1"].max() <= 300 + 1e-9
    # No overlaps: the area of each pair of intersecting rectangles is 0
    r = data[BOUNDS].to_numpy()
    for i in range(len(r)):
        for j in range(i + 1, len(r)):
            dx = min(r[i, 2], r[j, 2]) - max(r[i, 0], r[j, 0])
            dy = min(r[i, 3], r[j, 3]) - max(r[i, 1], r[j, 1])
            assert dx <= 1e-6 or dy <= 1e-6


def test_groups_are_contiguous_blocks():
    data = _data(_spec(series="group", width=600, height=300))
    for _, g in data.groupby("_gph_series"):
        box = (g["_gph_x1"].max() - g["_gph_x0"].min()) * (g["_gph_y1"].max() - g["_gph_y0"].min())
        assert _area(g).sum() == pytest.approx(box)  # they fill their block, without gaps
        assert g["_gph_group_share"].sum() == pytest.approx(1)


def test_slice_dice_groups_in_columns_items_in_rows():
    data = _data(_spec(series="group", layout="slice_dice", width=600, height=300))
    for _, g in data.groupby("_gph_series"):
        assert g["_gph_x0"].nunique() == 1 and g["_gph_x1"].nunique() == 1
        assert g["_gph_y0"].min() == pytest.approx(0) and g["_gph_y1"].max() == pytest.approx(300)
    flat = _data(_spec(layout="slice_dice", width=600, height=300))
    assert (flat["_gph_y0"] == 0).all() and (flat["_gph_y1"] == 300).all()


def test_sort_by_value_and_legend_follows_layout():
    spec = _spec(series="group")
    data = _data(spec)
    assert data["item"].tolist() == ["a1", "a2", "a3", "b1", "b2", "c1"]  # A=20, B=15, C=5
    assert _rects(spec)["encoding"]["color"]["sort"] == ["A", "B", "C"]
    df = DF.assign(value=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])  # A=6, B=9, C=6
    data = _data(gph.treemap_chart(df, **KW, series="group").to_dict())
    assert data["item"].tolist() == ["b2", "b1", "a3", "a2", "a1", "c1"]
    data = _data(gph.treemap_chart(df, **KW, series="group", sort=False).to_dict())
    assert data["item"].tolist() == DF["item"].tolist()


def test_squarify_aspect_ratios():
    rects = _squarify([6, 6, 4, 3, 2, 2, 1], (0, 0, 6, 4))  # the example from the paper
    assert sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in rects) == pytest.approx(24)
    worst = max(max((x1 - x0) / (y1 - y0), (y1 - y0) / (x1 - x0)) for x0, y0, x1, y1 in rects)
    assert worst < 3
    assert _worst([4.0], 2.0) == pytest.approx(1)


def test_legend_on_top_only_with_series():
    color = _rects(_spec(series="group"))["encoding"]["color"]
    assert color["legend"]["orient"] == "top"
    assert _rects(_spec())["encoding"]["color"]["legend"] is None
    assert _rects(_spec(series="group", show_legend=False))["encoding"]["color"]["legend"] is None
    assert "_gph_series" in [p["select"]["fields"][0] for p in _params(_spec(series="group"))
                             .values() if p.get("bind") == "legend"]


def test_click_selection_returns_series_and_x():
    assert _params(_spec(series="group", selection_name="sel"))["sel"]["select"]["fields"] \
        == ["group", "item"]
    assert _params(_spec(selection_name="sel"))["sel"]["select"]["fields"] == ["item"]


def test_labels_name_and_value_with_text_color_from_the_fill():
    spec = _spec(series="group")
    name, value = spec["layer"][1], spec["layer"][2]
    assert name["encoding"]["text"]["field"] == "item"
    assert value["encoding"]["text"]["format"] == ",.2f"
    test = name["encoding"]["color"]["condition"][0]["test"]
    assert "scale('color'" in test and "luminance(" in test
    assert "scale('x'" in name["mark"]["limit"]["expr"]
    assert len(_spec(show_labels=False)["layer"]) == 1


def _texts(spec: dict) -> list[str]:
    """Labels Vega actually draws (<text> nodes of the rendered SVG)."""
    vlc = pytest.importorskip("vl_convert")
    return re.findall(r"<text[^>]*>([^<]*)</text>", vlc.vegalite_to_svg(spec))


def test_labels_only_where_they_fit():
    df = pd.DataFrame({"item": ["big", "tiny"], "value": [1000.0, 1.0]})
    texts = _texts(gph.treemap_chart(df, **KW, width=400, height=300).to_dict())
    assert texts == ["big", "1,000.00"]
    spec = gph.treemap_chart(df, **KW, show_values=False).to_dict()
    assert len(spec["layer"]) == 2


def test_label_fit_uses_the_rendered_size():
    # Streamlit (st.altair_chart(..., height=...)) changes the height of the spec: what fits is
    # decided with the real height, not with the one passed to the function
    df = pd.DataFrame({"item": ["big"], "value": [1000.0]})
    spec = gph.treemap_chart(df, **KW, width=400, height=300).to_dict()
    spec["height"] = 30
    assert _texts(spec) == ["big"]


def test_tooltip():
    fields = [t["field"] for t in _rects(_spec(series="group", tooltip_fields=["note"]))
              ["encoding"]["tooltip"]]
    assert fields == ["group", "item", "value", "_gph_share", "_gph_group_share", "note"]
    fields = [t["field"] for t in _rects(_spec())["encoding"]["tooltip"]]
    assert fields == ["item", "value", "_gph_share"]


def test_repeated_rows_are_summed_and_non_positive_dropped():
    df = pd.DataFrame({"item": ["a", "a", "b", "c", "d"],
                       "value": [1.0, 2.0, -1.0, 0.0, np.nan]})
    data = _data(gph.treemap_chart(df, **KW).to_dict())
    assert data["item"].tolist() == ["a"] and data["value"].tolist() == [3.0]


LEGEND = "gph_treemap_legend"


def _zoomed(spec: dict, group: str) -> dict:
    """The spec with `group` already chosen in the legend (initial value of the selection)."""
    for param in spec["params"]:
        if param["name"] == LEGEND:
            param["value"] = [{"_gph_series": group}]
    return spec


@pytest.mark.parametrize("layout", ["squarify", "slice_dice"])
def test_legend_zoom_lays_out_each_group_alone(layout):
    spec = _spec(series="group", layout=layout, legend_zoom=True, width=600, height=300)
    data = _data(spec)
    full, zoom = data[~data["_gph_zoom"]], data[data["_gph_zoom"]]
    assert full.drop(columns="_gph_zoom").reset_index(drop=True).equals(
        _data(_spec(series="group", layout=layout, width=600, height=300)))
    for _, g in zoom.groupby("_gph_series"):
        area = _area(g)
        assert area.sum() == pytest.approx(600 * 300)  # each group fills the canvas
        assert (area / area.sum()).to_numpy() == pytest.approx(g["_gph_group_share"].to_numpy())
    # All the layers choose between the two copies and the legend leaves only one group
    for layer in spec["layer"]:
        flt = [t["filter"] for t in layer["transform"]]
        assert {"param": LEGEND} in flt and any("_gph_zoom" in str(f) for f in flt)
    legend = {p["name"]: p for p in spec["params"]}[LEGEND]
    assert "shiftKey" not in legend["select"]["toggle"]
    assert _rects(spec)["encoding"]["color"]["scale"]["domain"] == ["A", "B", "C"]
    assert LEGEND not in str(_rects(spec)["encoding"]["opacity"])


def test_legend_zoom_shows_only_the_chosen_group():
    df = pd.DataFrame({"group": ["big"] * 2 + ["small"] * 3,
                       "item": ["b1", "b2", "s1", "s2", "s3"],
                       "value": [500.0, 400.0, 3.0, 2.0, 1.0]})
    kw = {**KW, "series": "group", "legend_zoom": True, "width": 400, "height": 300,
          "value_format": ",.0f"}
    full = _texts(gph.treemap_chart(df, **kw).to_dict())
    assert "b1" in full and "s3" not in full  # no room in the full treemap
    zoom = _texts(_zoomed(gph.treemap_chart(df, **kw).to_dict(), "small"))
    assert {"s1", "s2", "s3", "3", "1"} <= set(zoom) and "b1" not in zoom


def test_legend_zoom_needs_series_and_legend():
    for kwargs in ({}, {"series": "group", "show_legend": False}):
        spec = _spec(legend_zoom=True, **kwargs)
        assert "_gph_zoom" not in _data(spec)
        assert LEGEND not in str(spec)


@pytest.mark.parametrize("df", [
    DF.iloc[:0],
    DF.iloc[:1],
    DF.assign(value=np.nan),
    DF.assign(value=-1.0),
    DF.assign(value=5.0),
    DF.assign(value=["1", "x", None, "4", "5", "6"]),
    DF.assign(item=[1, 2, 3, 4, 5, 6], group=pd.to_datetime(["2024-01-01"] * 6)),
    DF.astype({"value": "Float64"}).assign(group=pd.array(["a", None, "c", "a", "b", "c"],
                                                          dtype="string")),
])
@pytest.mark.parametrize("kwargs", [{}, {"series": "group"},
                                    {"series": "group", "layout": "slice_dice"},
                                    {"series": "group", "legend_zoom": True}])
def test_robust_data(df, kwargs):
    _compile(gph.treemap_chart(df, **KW, **kwargs).to_dict())


def test_columns_with_dots_and_brackets():
    df = DF.rename(columns={"item": "item.name", "group": "group[0]", "value": "v.al"})
    spec = gph.treemap_chart(df, x="item.name", y="v.al", series="group[0]",
                             selection_name="sel", tooltip_fields=["note"]).to_dict()
    _compile(spec)


@pytest.mark.parametrize("kwargs", [
    {"layout": "circle"},
    {"gap": -1},
    {"corner_radius": -2},
])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        gph.treemap_chart(DF, **{**KW, **kwargs})
