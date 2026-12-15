"""
Custom semantic colors per chart: the `<role>_color` parameters (increase_color, positive_color,
over_color, max_color, today_color...).

It checks that None gives exactly the theme's semantic color (the spec is the same as passing it
by hand, also with those that are inverted: invert_colors, over_target), that a custom color
reaches the spec and that an invalid value fails with the name of the parameter.
"""

import json

import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import theme

_OWN = "#123456"

_STEPS = pd.DataFrame({"category": ["Start", "Up", "Down"], "value": [100.0, 30.0, -20.0]})
_SIGNED = pd.DataFrame({"category": ["a", "b", "c"], "value": [3.0, -2.0, 1.0]})
_TARGETS = pd.DataFrame({"category": ["a", "b"], "value": [90.0, 120.0],
                         "target": [100.0, 100.0]})
_SERIES = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=5, freq="MS"),
                        "value": [3.0, 5.0, 1.0, 4.0, 2.0]})
_TASKS = pd.DataFrame({"task": ["a", "b"], "start": ["2024-01-01", "2024-02-01"],
                       "end": ["2024-03-01", "2024-04-01"]})

# (chart, function that builds it with **kwargs, parameter, its default according to the rest)
CASES = [
    ("waterfall", lambda **k: gph.waterfall_chart(_STEPS, **k), "increase_color",
     lambda k: theme.NEGATIVE if k.get("invert_colors") else theme.POSITIVE),
    ("waterfall", lambda **k: gph.waterfall_chart(_STEPS, **k), "decrease_color",
     lambda k: theme.POSITIVE if k.get("invert_colors") else theme.NEGATIVE),
    ("waterfall", lambda **k: gph.waterfall_chart(_STEPS, **k), "total_color",
     lambda k: theme.NEUTRAL),
    ("bar", lambda **k: gph.bar_chart(_SIGNED, sign_colors="semantic", **k),
     "positive_color", lambda k: theme.POSITIVE),
    ("bar", lambda **k: gph.bar_chart(_SIGNED, sign_colors="semantic", **k),
     "negative_color", lambda k: theme.NEGATIVE),
    ("target_bar", lambda **k: gph.target_bar_chart(_TARGETS, **k), "below_color",
     lambda k: theme.NEUTRAL),
    ("target_bar", lambda **k: gph.target_bar_chart(_TARGETS, **k), "over_color",
     lambda k: theme.POSITIVE if k.get("over_target") == "good" else theme.NEGATIVE),
    ("extremes_line", lambda **k: gph.extremes_line_chart(_SERIES, x="date", **k),
     "max_color", lambda k: theme.POSITIVE),
    ("extremes_line", lambda **k: gph.extremes_line_chart(_SERIES, x="date", **k),
     "min_color", lambda k: theme.NEGATIVE),
    ("gantt", lambda **k: gph.gantt_chart(_TASKS, today="2024-02-15", **k), "today_color",
     lambda k: theme.NEGATIVE),
]

# Options that change the default semantic color
_FLIPS = {"waterfall": {"invert_colors": True}, "target_bar": {"over_target": "good"}}


def _spec(chart) -> str:
    return json.dumps(chart.to_dict(), sort_keys=True)


def _ids(case) -> str:
    return f"{case[0]}-{case[2]}"


@pytest.mark.parametrize("case", CASES, ids=_ids)
@pytest.mark.parametrize("flipped", [False, True])
def test_none_is_the_theme_color(case, flipped):
    name, build, param, default = case
    extra = _FLIPS.get(name, {}) if flipped else {}
    assert _spec(build(**extra)) == _spec(build(**extra, **{param: default(extra)}))


@pytest.mark.parametrize("case", CASES, ids=_ids)
def test_own_color_reaches_the_spec(case):
    _, build, param, _ = case
    assert _OWN not in _spec(build())
    assert _OWN in _spec(build(**{param: _OWN}))


def test_own_colors_are_not_inverted():
    spec = _spec(gph.waterfall_chart(_STEPS, invert_colors=True, increase_color=_OWN))
    scale = next(l["encoding"]["color"]["scale"] for l in json.loads(spec)["layer"]
                 if "color" in l.get("encoding", {}))
    assert dict(zip(scale["domain"], scale["range"]))["Increase"] == _OWN


def test_today_label_reads_on_a_light_color():
    spec = json.loads(_spec(gph.gantt_chart(_TASKS, today="2024-02-15",
                                            today_color="#ffeb3b")))
    texts = [l["mark"]["color"] for l in spec["layer"]
             if l["mark"]["type"] == "text" and l["encoding"].get("text") == {"value": "Today"}]
    assert texts == [theme.TEXT_ON_LIGHT_FILL]


@pytest.mark.parametrize("case", CASES, ids=_ids)
@pytest.mark.parametrize("bad", ["", "  ", 1])
def test_invalid_color(case, bad):
    _, build, param, _ = case
    with pytest.raises(ValueError, match=param):
        build(**{param: bad})
