"""
Room for the labels at the end of the bars (_bars.label_px / label_scale).

The room is reserved in px over the range of the value axis, with an expression on the real width
(or height) of the data area: a margin in data units wasn't enough in narrow charts (the label of
the longest bar was cut).
"""

import pandas as pd
import pytest

import grapharium as gph
from grapharium.distribution import _bars as b

DF = pd.DataFrame({
    "item": ["A", "B", "C"],
    "kind": ["x", "y", "x"],
    "value": [357.0, -12.0, 40.0],
})


def test_label_px():
    assert b.label_px([], ",.0f", "horizontal") == 0
    assert b.label_px([float("nan")], ",.0f", "horizontal") == 0
    assert b.label_px([1.0, 357.0], ",.0f", "horizontal") == (
        3 * b.LABEL_CHAR_PX + b.LABEL_MARGIN_PX
    )
    assert b.label_px([1234567.0], ",.0f", "horizontal", gap=5) == (
        9 * b.LABEL_CHAR_PX + b.LABEL_MARGIN_PX + 5
    )
    assert b.label_px([1234567.0], ",.0f", "vertical") == b.LABEL_LINE_PX


def test_label_scale():
    assert b.label_scale("horizontal") is None
    h = b.label_scale("horizontal", high_px=31, low_px=20).to_dict()
    assert h["rangeMax"] == {"expr": f"width - min(31, width * {b.LABEL_MAX_FRACTION})"}
    assert h["rangeMin"] == {"expr": f"min(20, width * {b.LABEL_MAX_FRACTION})"}
    v = b.label_scale("vertical", high_px=16).to_dict()
    assert v == {"rangeMax": {"expr": f"min(16, height * {b.LABEL_MAX_FRACTION})"}}


def _value_channel(spec: dict, channel: str) -> dict:
    """Channel of the value axis: that of the layer that carries the axis."""
    for layer in spec["layer"]:
        enc = layer.get("encoding", {}).get(channel, {})
        if "axis" in enc:
            return enc
    raise AssertionError("no value axis")


def _value_scale(spec: dict, channel: str) -> dict:
    return _value_channel(spec, channel).get("scale", {})


@pytest.mark.parametrize("build", [
    lambda **kw: gph.bar_chart(DF, x="item", y="value", **kw),
    lambda **kw: gph.grouped_bar_chart(DF, x="item", y="value", series="kind", **kw),
    lambda **kw: gph.stacked_bar_chart(DF, x="item", y="value", series="kind", **kw),
    lambda **kw: gph.waterfall_chart(DF, x="item", y="value", **kw),
])
@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_label_room_is_in_pixels(build, orientation):
    channel = "y" if orientation == "vertical" else "x"
    size = "height" if orientation == "vertical" else "width"
    spec = build(show_labels=True, orientation=orientation).to_dict()
    scale = _value_scale(spec, channel)
    assert size in scale["rangeMax"]["expr"]
    # The axis ends before the edge: its end labels aren't aligned inwards
    assert _value_channel(spec, channel)["axis"]["labelFlush"] is False
    # The domain still comes from the data (no margin in data units)
    assert "domain" not in scale and "domainMax" not in scale
    # The hover strip also covers the room of the labels
    hover = spec["layer"][-1]["encoding"]
    assert hover[channel] == {"value": 0}
    # Without labels, the range doesn't change
    plain = build(show_labels=False, orientation=orientation).to_dict()
    assert "rangeMax" not in _value_scale(plain, channel)
    assert "labelFlush" not in _value_channel(plain, channel)["axis"]


def test_label_room_ignores_hidden_labels():
    """With max_labels, only the labels that are written count."""
    df = pd.DataFrame({"item": ["A", "B"], "value": [1_000_000.0, 2_000_000.0]})
    spec = gph.bar_chart(df, x="item", y="value", show_labels=True, max_labels=1,
                         value_format=",.0f").to_dict()
    px = b.label_px([2_000_000.0], ",.0f", "horizontal")
    assert f"min({px:g}," in _value_scale(spec, "x")["rangeMax"]["expr"]
