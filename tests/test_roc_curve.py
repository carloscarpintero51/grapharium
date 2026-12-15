"""Smoke tests for roc_curve_chart."""

import re

import numpy as np
import pandas as pd
import pytest

import grapharium as gph

RNG = np.random.default_rng(0)
Y_TRUE = RNG.integers(0, 2, 120)
Y_SCORE = np.round(RNG.random(120) * 0.7 + Y_TRUE * 0.3, 2)  # with ties
PROBA = np.c_[1 - Y_SCORE, Y_SCORE]  # like predict_proba of a binary model
Y_MULTI = RNG.integers(0, 3, 90)
PROBA_MULTI = RNG.dirichlet([1, 1, 1], 90)


def _spec(y_true=Y_TRUE, y_score=Y_SCORE, **kwargs) -> dict:
    return gph.roc_curve_chart(y_true, y_score, **kwargs).to_dict()


def _layers(spec: dict) -> list[dict]:
    return spec["layer"]


def _data(spec: dict) -> pd.DataFrame:
    """Data of the curves layer (the one that carries the color)."""
    layer = next(l for l in _layers(spec)
                 if l["mark"]["type"] == "line" and "color" in l["encoding"])
    return pd.DataFrame(spec["datasets"][layer["data"]["name"]])


def _legend_domain(spec: dict) -> list[str]:
    layer = next(l for l in _layers(spec) if "color" in l.get("encoding", {}))
    return layer["encoding"]["color"]["scale"]["domain"]


def _compile(spec: dict) -> None:
    """to_dict() only validates the schema; compiling catches Vega-Lite errors."""
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(spec)


@pytest.mark.parametrize("kwargs", [
    {},
    {"y_score": PROBA},
    {"y_score": {"A": Y_SCORE, "B": PROBA}},
    {"y_score": {"A": Y_SCORE, "B": PROBA}, "show_best": True, "show_points": True},
    {"y_true": Y_MULTI, "y_score": PROBA_MULTI, "display_labels": ["a", "b", "c"]},
    {"selection_name": "sel"},
    {"selection_name": "sel", "y_score": {"A": Y_SCORE, "B": PROBA}},
    {"zoom": True, "pan": True},
    {"square": False, "area": False, "show_chance": False, "show_legend": False},
    {"show_auc": False, "y_score": {"A": Y_SCORE}},
    {"axis_format": ".0%", "value_format": ".1%", "threshold_format": ".2f",
     "auc_format": ".2f", "line_width": 3},
    {"x_title": None, "y_title": None, "title": "Model", "width": 400, "height": 400},
    {"drop_intermediate": False, "legend_highlight": False},
])
def test_builds(kwargs):
    _compile(_spec(**kwargs))


def test_matches_scikit_learn():
    metrics = pytest.importorskip("sklearn.metrics")
    for drop in (True, False):
        fpr, tpr, thresholds = metrics.roc_curve(Y_TRUE, Y_SCORE, drop_intermediate=drop)
        data = _data(_spec(drop_intermediate=drop))
        assert np.allclose(data["fpr"], fpr) and np.allclose(data["tpr"], tpr)
        assert pd.isna(data["threshold"].iloc[0])  # the infinite threshold arrives as null
        assert np.allclose(data["threshold"].iloc[1:].astype(float), thresholds[1:])
    auc = metrics.roc_auc_score(Y_TRUE, Y_SCORE)
    assert _legend_domain(_spec()) == [f"AUC = {auc:.3f}"]


def test_curve_order_and_tooltip_text():
    data = _data(_spec())
    assert data["_gph_step"].tolist() == list(range(len(data)))
    assert data["_gph_threshold_text"].iloc[0] == "∞"
    assert (data["fpr"].iloc[0], data["tpr"].iloc[0]) == (0, 0)
    assert (data["fpr"].iloc[-1], data["tpr"].iloc[-1]) == (1, 1)


def test_two_column_proba_uses_positive_column():
    one, two = _data(_spec()), _data(_spec(y_score=PROBA))
    assert np.allclose(one["tpr"], two["tpr"])
    # pos_label=0 uses column 0: the curve of the other class
    flipped = _data(_spec(y_score=PROBA, pos_label=0))
    assert flipped["curve"].iloc[0] == "0"
    assert not np.allclose(flipped["tpr"].iloc[:5], one["tpr"].iloc[:5])


def test_string_classes_with_labels():
    y = np.where(Y_TRUE == 1, "spam", "ham")
    data = _data(_spec(y, PROBA, labels=["ham", "spam"]))
    assert data["curve"].iloc[0] == "spam"  # the highest when sorted = column 1


def test_models_legend_and_tooltip():
    spec = _spec(y_score={"Logistic": Y_SCORE, "Tree": PROBA})
    assert [d.split(" (")[0] for d in _legend_domain(spec)] == ["Logistic", "Tree"]
    points = next(l for l in _layers(spec) if "tooltip" in l["encoding"])
    assert points["encoding"]["tooltip"][0]["title"] == "Model"


def test_multiclass_one_curve_per_class():
    spec = _spec(Y_MULTI, PROBA_MULTI, display_labels=["a", "b", "c"])
    assert set(_data(spec)["curve"]) == {"a", "b", "c"}
    points = next(l for l in _layers(spec) if "tooltip" in l["encoding"])
    assert points["encoding"]["tooltip"][0]["title"] == "Class"


def test_show_auc_false_only_names():
    assert _legend_domain(_spec(y_score={"A": Y_SCORE}, show_auc=False)) == ["A"]


def test_best_threshold_is_youden():
    data = _data(_spec(show_best=True))
    best = data[data["_gph_best"]]
    assert len(best) == 1
    assert np.isclose((best["tpr"] - best["fpr"]).iloc[0], (data["tpr"] - data["fpr"]).max())


def test_area_default_only_with_one_curve():
    def areas(spec):
        return sum(l["mark"]["type"] == "area" for l in _layers(spec))
    assert areas(_spec()) == 1
    assert areas(_spec(y_score={"A": Y_SCORE, "B": PROBA})) == 0
    assert areas(_spec(y_score={"A": Y_SCORE, "B": PROBA}, area=True)) == 2


def test_area_takes_its_curve_color_from_the_theme_palette():
    # The fill reads the color of its curve from the scale when drawing: with another palette (the
    # one Streamlit sets from config.toml) it changes with it
    vlc = pytest.importorskip("vl_convert")
    spec = _spec(y_score={"A": Y_SCORE, "B": PROBA}, area=True)
    spec["config"] = {"range": {"category": ["#FF0000", "#0000FF"]}}
    svg = vlc.vegalite_to_svg(spec)
    areas = re.findall(r'<path[^>]*fill="([^"]+)"[^>]*fill-opacity="0.2"', svg)
    assert areas == ["#FF0000", "#0000FF"]


def test_selection_keys():
    spec = _spec(selection_name="sel")
    # Altair moves the parameters up to the top level of the spec
    params = spec.get("params", []) + [p for l in _layers(spec) for p in l.get("params", [])]
    sel = next(p for p in params if p["name"] == "sel")
    assert sel["select"]["fields"] == ["curve", "threshold"]


def test_curve_without_both_classes_is_na():
    data_spec = _spec(Y_MULTI, PROBA_MULTI, labels=[0, 1, 5])  # class 5 has no samples
    assert any("n/a" in d for d in _legend_domain(data_spec))
    assert "5" not in set(_data(data_spec)["curve"])


def test_missing_values_dropped():
    y = [0, 1, None, 1, 0, np.nan]
    s = [0.1, 0.8, 0.5, np.nan, 0.4, 0.9]
    data = _data(_spec(y, s))
    assert data["fpr"].iloc[-1] == 1 and data["tpr"].iloc[-1] == 1
    assert len(data) == 3  # (0, 0) + the 2 valid scores (0.8, 0.4/0.1 in one stretch)


def test_series_matched_by_position_not_index():
    y = pd.Series([0, 1, 1], index=[10, 11, 12])
    s = pd.Series([0.2, 0.9, 0.6], index=[0, 1, 2])
    assert _legend_domain(_spec(y, s)) == ["AUC = 1.000"]


def test_does_not_modify_inputs():
    y, s = pd.Series([0, 1, 1, 0]), pd.Series([0.3, 0.7, 0.2, 0.1])
    _spec(y, s)
    assert y.tolist() == [0, 1, 1, 0] and s.tolist() == [0.3, 0.7, 0.2, 0.1]


@pytest.mark.parametrize("y_true, y_score", [
    ([], []),
    ([1], [0.3]),
    ([1, 1], [0.3, 0.3]),
    ([0, 1], [0.5, 0.5]),
    ([True, False, True], [0.9, 0.1, 0.4]),
    ([None, np.nan], [0.1, 0.2]),
])
def test_edge_cases(y_true, y_score):
    _compile(_spec(y_true, y_score))


@pytest.mark.parametrize("kwargs, message", [
    ({"y_score": Y_SCORE[:10]}, "same length"),
    ({"y_score": np.zeros((len(Y_TRUE), 2, 2))}, "1-D or 2-D"),
    ({"y_score": ["a"] * len(Y_TRUE)}, "numeric"),
    ({"y_score": {}}, "empty"),
    ({"y_true": Y_MULTI, "y_score": PROBA_MULTI[:, 0]}, "pos_label"),
    ({"y_true": Y_MULTI, "y_score": PROBA_MULTI, "pos_label": 1}, "only for binary"),
    ({"y_true": Y_MULTI, "y_score": PROBA_MULTI, "labels": [0, 1]}, "columns"),
    ({"y_true": Y_MULTI, "y_score": {"A": PROBA_MULTI}}, "binary"),
    ({"y_score": PROBA, "pos_label": 7}, "positive"),
    ({"display_labels": ["a"]}, "one name per class"),
    ({"labels": []}, "empty"),
    ({"y_true": np.zeros((4, 2)), "y_score": np.zeros(4)}, "1-D"),
])
def test_invalid(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _spec(**kwargs)


def _legend(spec: dict) -> dict:
    layer = next(l for l in _layers(spec) if l.get("encoding", {}).get("color", {}).get("legend"))
    return layer["encoding"]["color"]["legend"]


def test_legend_outside_top_right():
    # With the square: right next to it, at the top (within the reserved space)
    legend = _legend(_spec(y_score={"A": Y_SCORE, "B": PROBA}))
    assert legend["orient"] == "none" and legend["legendY"] == 0
    assert "width" in legend["legendX"]["expr"]
    # Without the square: Vega's, on the right and outside the data area
    assert _legend(_spec(y_score={"A": Y_SCORE, "B": PROBA}, square=False))["orient"] == "right"


def test_legend_click_selects_one_and_releases():
    # It toggles (instead of replacing) only with shift or on the only curve already chosen: a
    # click on another one selects only that one; a second click on the same one releases it
    spec = _spec(y_score={"A": Y_SCORE, "B": PROBA})
    legend = next(p for p in spec["params"] if p["name"] == "gph_roc_legend")
    toggle = legend["select"]["toggle"]
    assert toggle.startswith("event.shiftKey ||")
    assert f"data('{legend['name']}_store')" in toggle
    assert "datum.value" in toggle


def test_legend_store_survives_streamlit_renaming():
    """
    The toggle names the store of the legend inside an expression. Streamlit renames the automatic
    parameters ("param_<hash>") but not the text of the expressions: if the name weren't fixed,
    Vega would fail ("Undefined data set name") and the chart would come out empty.
    """
    import json
    import re

    vega_charts = pytest.importorskip("streamlit.elements.vega_charts")
    raw = json.dumps(_spec(y_score={"A": Y_SCORE, "B": PROBA}, selection_name="sel"))
    spec = json.loads(vega_charts._stabilize_vega_json_spec(raw))
    names = {p["name"] for p in spec.get("params", [])}
    names |= {p["name"] for l in _layers(spec) for p in l.get("params", [])}
    stores = set(re.findall(r"data\('([^']+)_store'\)", json.dumps(spec)))
    assert stores and stores <= names
