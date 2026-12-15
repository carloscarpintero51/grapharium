"""Smoke tests for precision_recall_chart."""

import re

import numpy as np
import pandas as pd
import pytest

import grapharium as gph

RNG = np.random.default_rng(0)
Y_TRUE = (RNG.random(200) < 0.15).astype(int)  # imbalanced: 15% positives
Y_SCORE = np.round(RNG.random(200) * 0.7 + Y_TRUE * 0.3, 2)  # with ties
PROBA = np.c_[1 - Y_SCORE, Y_SCORE]  # like predict_proba of a binary model
Y_MULTI = RNG.integers(0, 3, 90)
PROBA_MULTI = RNG.dirichlet([1, 1, 1], 90)


def _spec(y_true=Y_TRUE, y_score=Y_SCORE, **kwargs) -> dict:
    return gph.precision_recall_chart(y_true, y_score, **kwargs).to_dict()


def _layers(spec: dict) -> list[dict]:
    return spec["layer"]


def _data(spec: dict) -> pd.DataFrame:
    """Data of the curves layer (the one that carries the color)."""
    layer = next(l for l in _layers(spec)
                 if l["mark"]["type"] == "line" and "color" in l["encoding"])
    return pd.DataFrame(spec["datasets"][layer["data"]["name"]])


def _curve_layer(spec: dict) -> dict:
    return next(l for l in _layers(spec)
                if l["mark"]["type"] == "line" and "color" in l["encoding"])


def _legend_domain(spec: dict) -> list[str]:
    return _curve_layer(spec)["encoding"]["color"]["scale"]["domain"]


def _chance_layers(spec: dict) -> list[dict]:
    return [l for l in _layers(spec)
            if l["mark"].get("strokeDash") == [6, 4]]


def _compile(spec: dict) -> None:
    """to_dict() only validates the schema; compiling catches Vega-Lite errors."""
    vlc = pytest.importorskip("vl_convert")
    vlc.vegalite_to_vega(spec)


@pytest.mark.parametrize("kwargs", [
    {},
    {"y_score": PROBA},
    {"y_score": {"A": Y_SCORE, "B": PROBA}},
    {"y_score": {"A": Y_SCORE, "B": PROBA}, "show_best": True, "show_points": True,
     "show_iso_f1": True},
    {"y_true": Y_MULTI, "y_score": PROBA_MULTI, "display_labels": ["a", "b", "c"]},
    {"selection_name": "sel"},
    {"selection_name": "sel", "y_score": {"A": Y_SCORE, "B": PROBA}},
    {"zoom": True, "pan": True, "show_iso_f1": True},
    {"square": False, "area": False, "show_chance": False, "show_legend": False},
    {"show_ap": False, "y_score": {"A": Y_SCORE}},
    {"axis_format": ".0%", "value_format": ".1%", "threshold_format": ".2f",
     "ap_format": ".2f", "line_width": 3, "step": False},
    {"x_title": None, "y_title": None, "title": "Model", "width": 400, "height": 400},
    {"drop_intermediate": False, "legend_highlight": False},
])
def test_builds(kwargs):
    _compile(_spec(**kwargs))


def test_matches_scikit_learn():
    metrics = pytest.importorskip("sklearn.metrics")
    for drop in (True, False):
        precision, recall, thresholds = metrics.precision_recall_curve(
            Y_TRUE, Y_SCORE, drop_intermediate=drop)
        data = _data(_spec(drop_intermediate=drop))
        # scikit-learn gives them from recall 1 to 0; the chart, from 0 to 1 (drawing order)
        assert np.allclose(data["precision"], precision[::-1])
        assert np.allclose(data["recall"], recall[::-1])
        assert pd.isna(data["threshold"].iloc[0])  # the infinite threshold arrives as null
        assert np.allclose(data["threshold"].iloc[1:].astype(float), thresholds[::-1])
    ap = metrics.average_precision_score(Y_TRUE, Y_SCORE)
    assert _legend_domain(_spec()) == [f"AP = {ap:.3f}"]
    assert _legend_domain(_spec(drop_intermediate=False)) == [f"AP = {ap:.3f}"]


def test_curve_order_and_tooltip_text():
    data = _data(_spec())
    assert data["_gph_step"].tolist() == list(range(len(data)))
    assert data["_gph_threshold_text"].iloc[0] == "∞"
    assert (data["recall"].iloc[0], data["precision"].iloc[0]) == (0, 1)
    assert data["recall"].iloc[-1] == 1
    assert np.isclose(data["precision"].iloc[-1], Y_TRUE.mean())  # all positive


def test_step_interpolation():
    assert _curve_layer(_spec())["mark"]["interpolate"] == "step-before"
    assert _curve_layer(_spec(step=False))["mark"]["interpolate"] == "linear"


def test_best_threshold_is_max_f1():
    data = _data(_spec(show_best=True))
    best = data[data["_gph_best"]]
    assert len(best) == 1
    f1 = 2 * data["precision"] * data["recall"] / (data["precision"] + data["recall"])
    assert np.isclose(best["_gph_f1"].iloc[0], f1.max())


def test_chance_is_prevalence():
    chance = _chance_layers(_spec())
    assert len(chance) == 1 and chance[0]["mark"]["color"] != {}
    # Several models with the same truth: a single gray line
    assert len(_chance_layers(_spec(y_score={"A": Y_SCORE, "B": PROBA}))) == 1
    # Multiclass: one per class, in the color of its curve (read from the scale)
    multi = _chance_layers(_spec(Y_MULTI, PROBA_MULTI))
    assert len(multi) == 3
    assert all("expr" in l["mark"]["color"] for l in multi)
    assert _chance_layers(_spec(show_chance=False)) == []


def test_chance_value():
    spec = _spec()
    layer = _chance_layers(spec)[0]
    values = pd.DataFrame(spec["datasets"][layer["data"]["name"]])["precision"]
    assert np.allclose(values, Y_TRUE.mean())


def test_iso_f1_curves():
    spec = _spec(show_iso_f1=True)
    texts = next(l for l in _layers(spec) if l["mark"]["type"] == "text")
    labels = pd.DataFrame(spec["datasets"][texts["data"]["name"]])["_gph_level_text"]
    assert labels.tolist() == ["F1 = 0.2", "F1 = 0.4", "F1 = 0.6", "F1 = 0.8"]
    iso = next(l for l in _layers(spec) if l["mark"].get("strokeDash") == [2, 3])
    curves = pd.DataFrame(spec["datasets"][iso["data"]["name"]])
    p, r, f = curves["precision"], curves["recall"], curves["_gph_level"]
    assert np.allclose(2 * p * r / (p + r), f)
    assert p.max() <= 1 + 1e-9


def test_two_column_proba_uses_positive_column():
    one, two = _data(_spec()), _data(_spec(y_score=PROBA))
    assert np.allclose(one["precision"], two["precision"])
    flipped = _data(_spec(y_score=PROBA, pos_label=0))
    assert flipped["curve"].iloc[0] == "0"


def test_models_legend_and_tooltip():
    spec = _spec(y_score={"Logistic": Y_SCORE, "Tree": PROBA})
    assert [d.split(" (")[0] for d in _legend_domain(spec)] == ["Logistic", "Tree"]
    points = next(l for l in _layers(spec) if "tooltip" in l["encoding"])
    titles = [t["title"] for t in points["encoding"]["tooltip"]]
    assert titles == ["Model", "Threshold", "Recall", "Precision", "F1", "AP"]


def test_multiclass_one_curve_per_class():
    spec = _spec(Y_MULTI, PROBA_MULTI, display_labels=["a", "b", "c"])
    assert set(_data(spec)["curve"]) == {"a", "b", "c"}
    points = next(l for l in _layers(spec) if "tooltip" in l["encoding"])
    assert points["encoding"]["tooltip"][0]["title"] == "Class"


def test_show_ap_false_only_names():
    assert _legend_domain(_spec(y_score={"A": Y_SCORE}, show_ap=False)) == ["A"]


def test_area_default_only_with_one_curve():
    def areas(spec):
        return sum(l["mark"]["type"] == "area" for l in _layers(spec))
    assert areas(_spec()) == 1
    assert areas(_spec(y_score={"A": Y_SCORE, "B": PROBA})) == 0
    assert areas(_spec(y_score={"A": Y_SCORE, "B": PROBA}, area=True)) == 2


def test_area_takes_its_curve_color_from_the_theme_palette():
    vlc = pytest.importorskip("vl_convert")
    spec = _spec(y_score={"A": Y_SCORE, "B": PROBA}, area=True)
    spec["config"] = {"range": {"category": ["#FF0000", "#0000FF"]}}
    svg = vlc.vegalite_to_svg(spec)
    areas = re.findall(r'<path[^>]*fill="([^"]+)"[^>]*fill-opacity="0.2"', svg)
    assert areas == ["#FF0000", "#0000FF"]


def test_selection_keys():
    spec = _spec(selection_name="sel")
    params = spec.get("params", []) + [p for l in _layers(spec) for p in l.get("params", [])]
    sel = next(p for p in params if p["name"] == "sel")
    assert sel["select"]["fields"] == ["curve", "threshold"]


def test_curve_without_positives_is_na():
    spec = _spec(Y_MULTI, PROBA_MULTI, labels=[0, 1, 5])  # class 5 has no samples
    assert any("n/a" in d for d in _legend_domain(spec))
    assert "5" not in set(_data(spec)["curve"])


def test_no_negatives_is_precision_one():
    data = _data(_spec([1, 1, 1], [0.2, 0.5, 0.9]))
    assert (data["precision"] == 1).all()
    assert _legend_domain(_spec([1, 1, 1], [0.2, 0.5, 0.9])) == ["AP = 1.000"]


def test_missing_values_dropped():
    y = [0, 1, None, 1, 0, np.nan]
    s = [0.1, 0.8, 0.5, np.nan, 0.4, 0.9]
    data = _data(_spec(y, s, drop_intermediate=False))
    assert data["recall"].iloc[-1] == 1
    assert len(data) == 4  # the initial point + the 3 valid scores


def test_does_not_modify_inputs():
    y, s = pd.Series([0, 1, 1, 0]), pd.Series([0.3, 0.7, 0.2, 0.1])
    _spec(y, s)
    assert y.tolist() == [0, 1, 1, 0] and s.tolist() == [0.3, 0.7, 0.2, 0.1]


@pytest.mark.parametrize("y_true, y_score", [
    ([], []),
    ([1], [0.3]),
    ([0], [0.3]),
    ([1, 1], [0.3, 0.3]),
    ([0, 1], [0.5, 0.5]),
    ([True, False, True], [0.9, 0.1, 0.4]),
    ([None, np.nan], [0.1, 0.2]),
])
def test_edge_cases(y_true, y_score):
    _compile(_spec(y_true, y_score))
    _compile(_spec(y_true, y_score, show_best=True, show_iso_f1=True))


@pytest.mark.parametrize("kwargs, message", [
    ({"y_score": Y_SCORE[:10]}, "precision_recall_chart: .*same length"),
    ({"y_score": np.zeros((len(Y_TRUE), 2, 2))}, "1-D or 2-D"),
    ({"y_score": ["a"] * len(Y_TRUE)}, "numeric"),
    ({"y_score": {}}, "empty"),
    ({"y_true": Y_MULTI, "y_score": PROBA_MULTI[:, 0]}, "pos_label"),
    ({"y_true": Y_MULTI, "y_score": PROBA_MULTI, "pos_label": 1}, "only for binary"),
    ({"y_true": Y_MULTI, "y_score": PROBA_MULTI, "labels": [0, 1]}, "columns"),
    ({"y_true": Y_MULTI, "y_score": {"A": PROBA_MULTI}}, "binary"),
    ({"y_score": PROBA, "pos_label": 7}, "positive"),
    ({"display_labels": ["a"]}, "one name per class"),
])
def test_invalid(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _spec(**kwargs)


def test_legend_store_survives_streamlit_renaming():
    import json

    vega_charts = pytest.importorskip("streamlit.elements.vega_charts")
    raw = json.dumps(_spec(y_score={"A": Y_SCORE, "B": PROBA}, selection_name="sel"))
    spec = json.loads(vega_charts._stabilize_vega_json_spec(raw))
    names = {p["name"] for p in spec.get("params", [])}
    names |= {p["name"] for l in _layers(spec) for p in l.get("params", [])}
    stores = set(re.findall(r"data\('([^']+)_store'\)", json.dumps(spec)))
    assert stores and stores <= names
