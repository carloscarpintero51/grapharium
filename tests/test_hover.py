"""
set_hover: with the hover off no chart listens to the cursor to highlight, but the spec is still
valid (the conditions and layers that name the hover stay) and the tooltip is still in place.
"""

import pytest

import grapharium as gph
from grapharium.core import hover_selection
from grapharium.core.interaction import HOVER_OFF
from test_export import CHARTS


@pytest.fixture
def hover_off():
    gph.set_hover(False)
    try:
        yield
    finally:
        gph.set_hover(True)  # don't contaminate the other tests


def _events(node) -> list[str]:
    """`on` events of all the selections of the spec (in any layer or subchart)."""
    found = []
    if isinstance(node, dict):
        select = node.get("select")
        if isinstance(select, dict) and isinstance(select.get("on"), str):
            found.append(select["on"])
        for value in node.values():
            found += _events(value)
    elif isinstance(node, list):
        for value in node:
            found += _events(value)
    return found


def _has_tooltip(node) -> bool:
    if isinstance(node, dict):
        return "tooltip" in node or any(_has_tooltip(v) for v in node.values())
    if isinstance(node, list):
        return any(_has_tooltip(v) for v in node)
    return False


def test_hover_selection_follows_set_hover(hover_off):
    assert hover_selection("x").param.to_dict()["select"]["on"] == HOVER_OFF
    gph.set_hover(True)
    assert hover_selection("x").param.to_dict()["select"]["on"] == "pointerover"


def test_set_hover_rejects_non_bool():
    with pytest.raises(TypeError):
        gph.set_hover("no")


@pytest.mark.parametrize("name", CHARTS)
def test_hover_off_in_every_chart(name, hover_off):
    vlc = pytest.importorskip("vl_convert")
    spec = CHARTS[name]().to_dict()
    events = _events(spec)
    assert "pointerover" not in events
    gph.set_hover(True)
    spec_on = CHARTS[name]().to_dict()
    # The same parameters, only the hover one doesn't fire: nothing is left undeclared for the
    # conditions and layers that name it
    assert events.count(HOVER_OFF) == _events(spec_on).count("pointerover")
    assert _has_tooltip(spec) == _has_tooltip(spec_on)
    vlc.vegalite_to_vega(spec)
