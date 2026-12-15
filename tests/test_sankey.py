"""Smoke tests for sankey_chart."""

import re

import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.flow import sankey as sk

# Flows between two steps with the same names on both sides (like migrations)
DF = pd.DataFrame({
    "origin": ["A", "A", "B", "B", "C", "C"],
    "destination": ["A", "B", "A", "C", "B", "C"],
    "flow": [10.0, 6.0, 4.0, 12.0, 3.0, 5.0],
    "note": list("uvwxyz"),
})
KW = {"steps": ["origin", "destination"], "value": "flow"}
# Observations with three steps (value=None: rows are counted)
OBS = pd.DataFrame({
    "island": ["x", "x", "y", "y", "y", "z", "z", "x"],
    "species": ["p", "q", "p", "p", "r", "q", "r", "p"],
    "sex": ["m", "f", "f", "m", "m", "f", "m", "f"],
})
OBS_KW = {"steps": ["island", "species", "sex"], "value": None}


def _spec(df=DF, **kwargs) -> dict:
    base = KW if df is DF else OBS_KW
    return sk.sankey_chart(df, **{**base, **kwargs}).to_dict()


def _layer_data(spec: dict, i: int) -> pd.DataFrame:
    """Data of layer i (Altair moves it to spec["datasets"])."""
    return pd.DataFrame(spec["datasets"][spec["layer"][i]["data"]["name"]])


def _params(spec: dict) -> dict:
    """Parameters (selections) by name: Altair moves them up to the top level of the spec."""
    params = spec.get("params", [])
    for layer in spec["layer"]:
        params = params + layer.get("params", [])
    return {p["name"]: p for p in params}


def _compile(spec: dict) -> None:
    """to_dict() only validates the schema; compiling catches Vega-Lite errors."""
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(spec)


def _layout(df, steps, value=None, order="auto", height=400, gap=10, max_nodes=None):
    """Nodes and ribbons laid out, without building the chart."""
    rows, input_orders = sk._prepare(df, steps, value, max_nodes, [])
    nodes, links = sk._graph(rows, steps, [])
    sk._order_nodes(nodes, links, order, input_orders)
    sk._place_nodes(nodes, len(steps), 700, 0, height, 12, gap)
    sk._place_links(nodes, links)
    return nodes, links


@pytest.mark.parametrize("kwargs", [
    {},
    {"selection_name": "sel"},
    {"selection_name": "sel", "selection_target": "node"},
    {"node_order": "value"},
    {"node_order": "input"},
    {"max_nodes": 2},
    {"max_nodes": 1},
    {"link_color": "target"},
    {"link_color": "neutral"},
    {"link_opacity": 1},
    {"palette": "set2"},
    {"palette": ["#112233", "#445566"]},
    {"show_labels": False},
    {"show_values": False},
    {"show_step_titles": False},
    {"tooltip_fields": ["note", "flow", "origin"]},
    {"node_width": 1, "node_gap": 0, "corner_radius": 0},
    {"width": 300, "height": 200, "title": "T", "value_title": "People",
     "value_format": ",.0f"},
])
def test_builds_and_compiles(kwargs):
    spec = _spec(**kwargs)
    assert spec["layer"]
    _compile(spec)


@pytest.mark.parametrize("kwargs", [
    {}, {"selection_name": "sel", "selection_target": "node"}, {"node_order": "input"},
    {"max_nodes": 2, "link_color": "neutral"},
])
def test_multi_step_builds_and_compiles(kwargs):
    _compile(_spec(OBS, **kwargs))


def test_does_not_modify_df():
    before = DF.copy()
    gph.sankey_chart(DF, **KW, tooltip_fields=["note"], max_nodes=2)
    pd.testing.assert_frame_equal(DF, before)


def test_layers():
    assert len(_spec()["layer"]) == 5  # ribbons, nodes, name, value, titles
    assert len(_spec(show_labels=False)["layer"]) == 3
    assert len(_spec(show_labels=False, show_step_titles=False)["layer"]) == 2


def test_same_name_in_two_steps_are_two_nodes_with_one_color():
    nodes = _layer_data(_spec(), 1)
    assert len(nodes) == 6
    assert sorted(nodes["step"].unique()) == ["destination", "origin"]
    color = _spec()["layer"][1]["encoding"]["color"]
    assert sorted(color["scale"]["domain"]) == ["A", "B", "C"]  # one color per name


def test_counts_rows_without_value():
    nodes = _layer_data(_spec(OBS), 1)
    assert nodes.groupby("step")["_gph_value"].sum().tolist() == [8, 8, 8]
    links = _layer_data(_spec(OBS), 0).drop_duplicates("_gph_link")
    assert links["_gph_value"].sum() == 16  # 8 between each pair of steps


@pytest.mark.parametrize("order", ["auto", "value", "input"])
@pytest.mark.parametrize("case", ["two", "three"])
def test_layout_geometry(order, case):
    df, steps, value = (DF, KW["steps"], "flow") if case == "two" else (
        OBS, OBS_KW["steps"], None)
    nodes, links = _layout(df, steps, value, order=order)
    # Nodes within the canvas, without overlapping within their step
    assert nodes["_gph_y0"].min() >= -1e-9 and nodes["_gph_y1"].max() <= 400 + 1e-9
    for _, g in nodes.sort_values("_gph_y0").groupby("_gph_step"):
        assert (g["_gph_y0"].to_numpy()[1:] >= g["_gph_y1"].to_numpy()[:-1] - 1e-9).all()
        assert g["_gph_rank"].tolist() == list(range(len(g)))
    # A single px/value scale: the thickness is the same at both ends of a ribbon
    ky = (nodes["_gph_y1"] - nodes["_gph_y0"]) / nodes["_gph_value"]
    assert ky.to_numpy() == pytest.approx(ky.iloc[0])
    # The ribbons fill each node without overlapping, when leaving and when entering
    by_id = nodes.set_index("_gph_id")
    for own, start in (("_gph_src", "_gph_sy"), ("_gph_tgt", "_gph_ty")):
        for node_id, g in links.sort_values(start).groupby(own):
            ends = g[start] + g["_gph_thick"]
            assert g[start].iloc[0] == pytest.approx(by_id.loc[node_id, "_gph_y0"])
            assert ends.iloc[-1] == pytest.approx(by_id.loc[node_id, "_gph_y1"])
            assert g[start].to_numpy()[1:] == pytest.approx(ends.to_numpy()[:-1])


def test_ribbons_start_and_end_on_their_nodes():
    spec = _spec(width=700, height=400, show_step_titles=False)
    ribbons, nodes = _layer_data(spec, 0), _layer_data(spec, 1).set_index("_gph_id")
    for _, g in ribbons.groupby("_gph_link"):
        first, last = g.iloc[0], g.iloc[-1]
        assert first["_gph_x"] == pytest.approx(nodes.loc[first["_gph_src"], "_gph_x1"])
        assert last["_gph_x"] == pytest.approx(nodes.loc[first["_gph_tgt"], "_gph_x0"])
        thick = (g["_gph_y1"] - g["_gph_y0"]).to_numpy()
        assert thick == pytest.approx(thick[0])  # constant thickness
        assert g["_gph_x"].is_monotonic_increasing


def test_auto_order_never_has_more_crossings_than_by_value():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.choice(list("ABCDEF"), 300),
                       "b": rng.choice(list("UVWXYZ"), 300),
                       "c": rng.choice(list("KLMN"), 300)})
    steps = ["a", "b", "c"]
    by_value = sk._crossings(*_layout(df, steps, order="value"))
    auto = sk._crossings(*_layout(df, steps, order="auto"))
    assert auto <= by_value
    # No possible crossings (parallel flows): "auto" leaves them at 0
    parallel = pd.DataFrame({"a": list("ABC"), "b": list("XYZ"), "v": [1.0, 5.0, 3.0]})
    assert sk._crossings(*_layout(parallel, ["a", "b"], "v")) == 0


def test_node_order_value_and_input():
    nodes, _ = _layout(DF, KW["steps"], "flow", order="value")
    origin = nodes[nodes["step"] == "origin"].sort_values("_gph_rank")
    assert origin["node"].tolist() == ["A", "B", "C"]  # 16, 16 (tie: stable), 8
    nodes, _ = _layout(DF.iloc[::-1], KW["steps"], "flow", order="input")
    origin = nodes[nodes["step"] == "origin"].sort_values("_gph_rank")
    assert origin["node"].tolist() == ["C", "B", "A"]
    df = DF.assign(origin=pd.Categorical(DF["origin"], categories=["C", "A", "B"]))
    nodes, _ = _layout(df, KW["steps"], "flow", order="input")
    assert nodes[nodes["step"] == "origin"].sort_values("_gph_rank")["node"].tolist() \
        == ["C", "A", "B"]


def test_max_nodes_groups_the_rest_into_other():
    nodes, links = _layout(DF, KW["steps"], "flow", order="value", max_nodes=2)
    origin = nodes[nodes["step"] == "origin"].sort_values("_gph_rank")
    assert origin["node"].tolist() == ["A", "Other"]  # A=16 and B=16: the first one wins
    assert origin["_gph_value"].sum() == DF["flow"].sum()
    assert links["_gph_value"].sum() == DF["flow"].sum()


def test_single_node_step_is_centered():
    df = pd.DataFrame({"a": ["X", "X"], "b": ["P", "Q"], "v": [1.0, 1.0]})
    nodes, _ = _layout(df, ["a", "b"], "v", height=400, gap=100)
    x = nodes[nodes["step"] == "a"].iloc[0]
    assert (x["_gph_y0"] + x["_gph_y1"]) / 2 == pytest.approx(200)


def test_gap_shrinks_when_nodes_do_not_fit():
    df = pd.DataFrame({"a": [f"n{i}" for i in range(40)], "b": ["t"] * 40, "v": 1.0})
    nodes, _ = _layout(df, ["a", "b"], "v", height=200, gap=20)
    assert (nodes["_gph_y1"] - nodes["_gph_y0"]).min() > 0
    assert nodes["_gph_y1"].max() <= 200 + 1e-9


def test_click_selection_fields():
    params = _params(_spec(selection_name="sel"))
    assert params["sel"]["select"]["fields"] == [
        "source_step", "source", "target_step", "target"]
    assert params["sel"]["select"]["on"].startswith("click[")
    params = _params(_spec(selection_name="sel", selection_target="node"))
    assert params["sel"]["select"]["fields"] == ["step", "node"]
    spec = _spec(selection_name="sel", selection_target="node")
    assert "params" in spec["layer"][1] or "sel" in {p["name"] for p in spec["params"]}


def test_hover_highlights_links_of_the_hovered_node():
    spec = _spec()
    tests = [c["test"] for c in spec["layer"][0]["encoding"]["opacity"]["condition"]]
    assert "vlSelectionTest" in tests[0] and "datum['_gph_src']" in tests[0]
    hovers = [p for p in _params(spec).values() if p["select"].get("on") == "pointerover"]
    assert sorted(p["select"]["fields"][0] for p in hovers) == ["_gph_id", "_gph_link"]


@pytest.mark.parametrize("kwargs", [
    {}, {"selection_name": "sel"}, {"selection_name": "sel", "selection_target": "node"},
])
def test_expression_stores_survive_streamlit_renaming(kwargs):
    """
    Streamlit renames the automatic parameters ("param_<hash>" -> "param_1") but not the text of
    the expressions: each data('<name>_store') must still exist. Otherwise, Vega fails when drawing
    ("Undefined data set name") and the chart comes out empty.
    """
    import json
    import re

    vega_charts = pytest.importorskip("streamlit.elements.vega_charts")
    spec = json.loads(vega_charts._stabilize_vega_json_spec(json.dumps(_spec(**kwargs))))
    names = set(_params(spec))
    stores = set(re.findall(r"data\('([^']+)_store'\)", json.dumps(spec)))
    assert stores and stores <= names


def test_link_colors():
    color = _spec()["layer"][0]["encoding"]["color"]
    assert color["field"] == "_gph_color"
    ribbons = _layer_data(_spec(link_color="target"), 0)
    assert (ribbons["_gph_color"] == ribbons["target"]).all()
    assert _spec(link_color="neutral")["layer"][0]["encoding"]["color"] == {
        "value": gph.core.theme.NEUTRAL}


def _texts(spec: dict) -> list[str]:
    """Labels Vega actually draws (<text> nodes of the rendered SVG)."""
    vlc = pytest.importorskip("vl_convert")
    return re.findall(r"<text[^>]*>([^<]*)</text>", vlc.vegalite_to_svg(spec))


def test_labels_only_where_they_fit():
    df = pd.DataFrame({"a": ["big", "tiny"], "b": ["t", "t"], "v": [1000.0, 1.0]})
    spec = sk.sankey_chart(df, steps=["a", "b"], value="v", node_gap=0,
                           show_step_titles=False, width=400).to_dict()
    assert sorted(_texts(spec)) == sorted(["big", "1,000.00", "t", "1,001.00"])
    nodes = _layer_data(spec, 1).set_index("node")
    assert nodes.loc["t", "_gph_align"] == "right"  # last step: to the left of the node
    assert nodes.loc["big", "_gph_align"] == "left"
    spec = sk.sankey_chart(df, steps=["a", "b"], value="v", show_values=False).to_dict()
    assert len(spec["layer"]) == 4  # ribbons, nodes, name and titles of the steps


def test_label_fit_uses_the_rendered_size():
    # Streamlit (st.altair_chart(..., height=...)) changes the height of the spec: what fits is
    # decided with the real height, not with the one passed to the function
    df = pd.DataFrame({"a": ["big"], "b": ["t"], "v": [1000.0]})
    spec = sk.sankey_chart(df, steps=["a", "b"], value="v", show_step_titles=False,
                           width=400, height=400).to_dict()
    spec["height"] = 20
    assert _texts(spec) == ["big", "t"]


def test_tooltips():
    spec = _spec(tooltip_fields=["note"])
    fields = [t["field"] for t in spec["layer"][0]["encoding"]["tooltip"]]
    assert fields == ["source", "target", "_gph_value", "_gph_share_src", "_gph_share_tgt",
                      "note"]
    titles = [t.get("title") for t in spec["layer"][0]["encoding"]["tooltip"]]
    assert titles[:3] == ["origin", "destination", "flow"]
    fields = [t["field"] for t in _spec(OBS)["layer"][0]["encoding"]["tooltip"]]
    assert fields[0] == "source_step"
    assert _spec(OBS)["layer"][0]["encoding"]["tooltip"][3]["title"] == "Count"
    node_fields = [t["field"] for t in spec["layer"][1]["encoding"]["tooltip"]]
    assert node_fields == ["step", "node", "_gph_value", "_gph_share"]


def test_shares():
    spec = _spec()
    links = _layer_data(spec, 0).drop_duplicates("_gph_link")
    assert links.groupby("_gph_src")["_gph_share_src"].sum().to_numpy() == pytest.approx(1)
    assert links.groupby("_gph_tgt")["_gph_share_tgt"].sum().to_numpy() == pytest.approx(1)
    nodes = _layer_data(spec, 1)
    assert nodes.groupby("step")["_gph_share"].sum().to_numpy() == pytest.approx(1)


def test_repeated_rows_are_summed_and_bad_rows_dropped():
    df = pd.DataFrame({"origin": ["A", "A", "B", "C", "D", None],
                       "destination": ["X", "X", "X", "X", "X", "X"],
                       "flow": [1.0, 2.0, -1.0, 0.0, np.nan, 5.0]})
    links = _layer_data(gph.sankey_chart(df, **KW).to_dict(), 0).drop_duplicates("_gph_link")
    assert links["source"].tolist() == ["A"] and links["_gph_value"].tolist() == [3.0]


def test_many_links_stay_under_altair_row_limit():
    df = pd.DataFrame({"a": np.repeat([f"a{i}" for i in range(25)], 20),
                       "b": np.tile([f"b{i}" for i in range(20)], 25), "v": 1.0})
    spec = gph.sankey_chart(df, steps=["a", "b"], value="v").to_dict()  # 500 ribbons
    assert len(_layer_data(spec, 0)) <= 5000


@pytest.mark.parametrize("df", [
    DF.iloc[:0],
    DF.iloc[:1],
    DF.assign(flow=np.nan),
    DF.assign(flow=-1.0),
    DF.assign(flow=5.0),
    DF.assign(flow=["1", "x", None, "4", "5", "6"]),
    DF.assign(origin=[1, 2, 3, 1, 2, 3], destination=pd.to_datetime(["2024-01-01"] * 6)),
    DF.astype({"flow": "Float64"}).assign(
        origin=pd.array(["a", None, "c", "a", "b", "c"], dtype="string")),
])
@pytest.mark.parametrize("kwargs", [{}, {"node_order": "input"},
                                    {"selection_name": "sel", "max_nodes": 2}])
def test_robust_data(df, kwargs):
    _compile(gph.sankey_chart(df, **KW, **kwargs).to_dict())


def test_columns_with_dots_and_brackets():
    df = DF.rename(columns={"origin": "from.region", "destination": "to[0]",
                            "flow": "f.low", "note": "n.ote"})
    spec = gph.sankey_chart(df, steps=["from.region", "to[0]"], value="f.low",
                            selection_name="sel", tooltip_fields=["n.ote"]).to_dict()
    _compile(spec)


@pytest.mark.parametrize("kwargs", [
    {"steps": ["origin"]},
    {"steps": ["origin", "origin"]},
    {"selection_target": "edge"},
    {"node_order": "random"},
    {"link_color": "gradient"},
    {"max_nodes": 0},
    {"link_opacity": 1.5},
    {"node_width": 0},
    {"node_gap": -1},
    {"corner_radius": -2},
    {"palette": "not-a-scheme"},
])
def test_invalid_params(kwargs):
    with pytest.raises(ValueError):
        gph.sankey_chart(DF, **{**KW, **kwargs})
