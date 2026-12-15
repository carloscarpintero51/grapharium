"""Smoke tests for packed_bubble_chart."""

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.part_of_whole.packed_bubble import _place_circles

DF = pd.DataFrame({
    "item": ["a", "b", "c", "d", "e", "f"],
    "value": [10.0, 48.0, 32.0, 13.0, 7.0, 4.0],
    "note": list("uvwxyz"),
})
KW = {"x": "item", "y": "value"}


def _spec(**kwargs) -> dict:
    return gph.packed_bubble_chart(DF, **{**KW, **kwargs}).to_dict()


def _key(spec: dict) -> dict:
    """Invisible layer with the color scale and the legend."""
    return spec["layer"][0]


def _circles(spec: dict) -> dict:
    """Circle layer (tooltip, hover and click)."""
    return spec["layer"][1]


def _texts(spec: dict) -> list[dict]:
    return [l for l in spec["layer"] if l["mark"]["type"] == "text"]


def _params(spec: dict) -> dict:
    """Parameters by name: Altair moves them up to the top level of the spec."""
    params = spec.get("params", [])
    for layer in spec["layer"]:
        params = params + layer.get("params", [])
    return {p["name"]: p for p in params}


def _data(spec: dict) -> pd.DataFrame:
    layer = _circles(spec)
    return pd.DataFrame(spec["datasets"][layer.get("data", spec.get("data"))["name"]])


def _compile(spec: dict) -> dict:
    """to_dict() only validates the schema; compiling catches Vega-Lite errors."""
    vlc = pytest.importorskip("vl_convert")
    return vlc.vegalite_to_vega(spec)


def _overlaps(c: np.ndarray, r: np.ndarray) -> bool:
    d = np.linalg.norm(c[:, None] - c[None, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return bool((d < r[:, None] + r[None, :] - 1e-9).any())


@pytest.mark.parametrize("kwargs", [
    {},
    {"label": "value", "value_format": ",.0f"},
    {"label": "name"},
    {"label": "name_share"},
    {"label": "name_value"},
    {"label": None},
    {"style": "solid"},
    {"style": "solid", "label": "name_share"},
    {"show_legend": False},
    {"legend_highlight": False},
    {"selection_name": "sel"},
    {"selection_name": "sel", "show_legend": False, "label": "name"},
    {"tooltip_fields": ["note", "value", "item"]},
    {"gap": 0},
    {"share_format": ".1%"},
    {"width": 300, "height": 200, "title": "T", "x_title": "Item", "y_title": "Value"},
])
def test_builds_and_compiles(kwargs):
    spec = _spec(**kwargs)
    assert spec["layer"]
    _compile(spec)


def test_does_not_modify_df():
    before = DF.copy()
    gph.packed_bubble_chart(DF, **KW, tooltip_fields=["note"])
    pd.testing.assert_frame_equal(DF, before)


def test_areas_are_proportional_without_overlaps_and_centered():
    data = _data(_spec())
    r, c = data["_gph_r"].to_numpy(), data[["_gph_cx", "_gph_cy"]].to_numpy()
    assert (r**2 / (r**2).sum()) == pytest.approx(data["_gph_share"].to_numpy())
    assert not _overlaps(c, r)
    low, high = (c - r[:, None]).min(axis=0), (c + r[:, None]).max(axis=0)
    assert low == pytest.approx(-high)  # the group is centered at (0, 0)


def test_largest_first_and_every_circle_touches_another():
    data = _data(_spec())
    assert data["item"].tolist() == ["b", "c", "d", "a", "e", "f"]
    r, c = data["_gph_r"].to_numpy(), data[["_gph_cx", "_gph_cy"]].to_numpy()
    d = np.linalg.norm(c[:, None] - c[None, :], axis=2)
    gap = d - (r[:, None] + r[None, :])
    np.fill_diagonal(gap, np.inf)
    assert gap.min(axis=1) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("n", [1, 2, 3, 12, 40])
@pytest.mark.parametrize("aspect", [0.5, 1.0, 2.5])
def test_place_circles_never_overlap(n, aspect):
    radii = np.sort(np.random.default_rng(n).uniform(0.2, 3, n))[::-1]
    assert not _overlaps(_place_circles(radii, aspect), radii)


def test_wide_charts_get_wide_groups():
    radii = np.full(9, 1.0)
    wide = _place_circles(radii, aspect=3.0)
    span = wide.max(axis=0) - wide.min(axis=0)
    assert span[0] > span[1]


def test_size_and_position_from_the_same_px_per_unit():
    circles = _circles(_spec())["mark"]
    assert circles["size"]["expr"].startswith("pow(2 * ")  # area of the square: (2r)²
    k = "min((width - 4) / "
    assert k in circles["x"]["expr"] and k in circles["y"]["expr"]
    assert k in circles["size"]["expr"]


def test_colors_in_input_order_and_legend_on_top():
    color = _key(_spec())["encoding"]["color"]
    assert color["sort"] == DF["item"].tolist()
    assert color["legend"]["orient"] == "top"
    assert color["legend"]["symbolOpacity"] == 1  # the layer is invisible, the legend isn't
    assert _key(_spec(show_legend=False))["encoding"]["color"]["legend"] is None
    legend = [p for p in _params(_spec()).values() if p.get("bind") == "legend"]
    assert legend[0]["select"]["fields"] == ["_gph_series"]


@pytest.mark.parametrize(("style", "fn"), [("soft", "rgb("), ("solid", "scale('color'")])
def test_fill_reads_the_color_scale(style, fn):
    fill = _circles(_spec(style=style))["encoding"]["fill"]["value"]["expr"]
    assert fn in fill and "scale('color'" in fill
    vega = _compile(_spec(style=style))
    assert "color" in [s["name"] for s in vega["scales"]]


def test_text_color_by_style():
    soft = _texts(_spec())[0]["encoding"]["color"]["value"]["expr"]
    assert "hcl(" in soft
    solid = _texts(_spec(style="solid"))[0]["encoding"]["color"]["condition"][0]["test"]
    assert "luminance(" in solid


@pytest.mark.parametrize(("label", "texts", "first"), [
    ("share", 1, "_gph_text"),
    ("value", 1, "_gph_text"),
    ("name", 1, "item"),
    ("name_share", 2, "_gph_text"),
    ("name_value", 2, "_gph_text"),
    (None, 0, None),
])
def test_labels(label, texts, first):
    layers = _texts(_spec(label=label))
    assert len(layers) == texts
    if texts:
        assert layers[0]["encoding"]["text"]["field"] == first


def test_label_text_is_formatted():
    data = _data(_spec(label="value", value_format=",.0f"))
    assert data.set_index("item").loc["b", "_gph_text"] == "48"
    data = _data(_spec())
    assert data.set_index("item").loc["b", "_gph_text"] == "42%"  # 48 / 114


def test_click_selection_returns_x():
    assert _params(_spec(selection_name="sel"))["sel"]["select"]["fields"] == ["item"]


def test_tooltip():
    fields = [t["field"] for t in
              _circles(_spec(tooltip_fields=["note"]))["encoding"]["tooltip"]]
    assert fields == ["item", "value", "_gph_share", "note"]


def test_repeated_rows_are_summed_and_non_positive_dropped():
    df = pd.DataFrame({"item": ["a", "a", "b", "c", "d"],
                       "value": [1.0, 2.0, -1.0, 0.0, np.nan]})
    data = _data(gph.packed_bubble_chart(df, **KW).to_dict())
    assert data["item"].tolist() == ["a"] and data["value"].tolist() == [3.0]


@pytest.mark.parametrize("df", [
    DF.iloc[:0],
    DF.iloc[:1],
    DF.iloc[:2],
    DF.assign(value=np.nan),
    DF.assign(value=-1.0),
    DF.assign(value=5.0),
    DF.assign(value=["1", "x", None, "4", "5", "6"]),
    DF.assign(item=pd.to_datetime(["2024-01-01"] * 3 + ["2024-02-01"] * 3)),
    DF.astype({"value": "Float64"}).assign(item=pd.array(["a", None, "c", "a", "b", "c"],
                                                         dtype="string")),
])
@pytest.mark.parametrize("kwargs", [{}, {"label": "name_value", "style": "solid"}])
def test_robust_data(df, kwargs):
    _compile(gph.packed_bubble_chart(df, **KW, **kwargs).to_dict())


def test_columns_with_dots_and_brackets():
    df = DF.rename(columns={"item": "item.name", "value": "v[0]"})
    spec = gph.packed_bubble_chart(df, x="item.name", y="v[0]", label="name_value",
                                   selection_name="sel", tooltip_fields=["note"]).to_dict()
    _compile(spec)


@pytest.mark.parametrize("kwargs", [
    {"label": "percent"},
    {"style": "outline"},
    {"gap": -1},
])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        gph.packed_bubble_chart(DF, **{**KW, **kwargs})
