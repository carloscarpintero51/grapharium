"""
Exporting charts as images (core/export.py): all the charts of the package are drawn with
vl-convert as SVG, PNG and JPEG. When adding a chart, add it to CHARTS.
"""

import io
import re

import altair as alt
import pandas as pd
import pytest
from PIL import Image, ImageChops

import grapharium as gph
from grapharium.core.export import EXPORT_WIDTH, _export_spec
from test_value_axis import CHARTS as VALUE_AXIS_CHARTS
from test_value_axis import DF

# Charts without a value axis (those that have one come from test_value_axis.CHARTS)
OTHER = {
    "donut": lambda: gph.donut_chart(DF, x="kind", y="amount"),
    "kpi_donut": lambda: gph.kpi_donut_chart(0.72),
    "gauge": lambda: gph.gauge_chart(0.6),
    "treemap": lambda: gph.treemap_chart(DF, x="month", y="amount", series="kind"),
    "packed_bubble": lambda: gph.packed_bubble_chart(DF, x="month", y="amount"),
    "progress_bar": lambda: gph.progress_bar_chart(
        pd.DataFrame({"category": ["A", "B"], "value": [0.4, 0.9]})),
    "isotype": lambda: gph.isotype_chart(DF, x="month", y="amount", series="kind"),
    "radar": lambda: gph.radar_chart(
        pd.DataFrame({"category": ["a", "b", "c"] * 2, "value": [1, 3, 2, 2, 1, 3],
                      "kind": ["A"] * 3 + ["B"] * 3}), series="kind"),
    "heatmap": lambda: gph.heatmap_chart(DF, x="month", y="kind", value="amount"),
    "sankey": lambda: gph.sankey_chart(
        pd.DataFrame({"source": ["a", "a", "b"], "target": ["x", "y", "y"],
                      "value": [3, 1, 2]})),
    "confusion_matrix": lambda: gph.confusion_matrix_chart([0, 1, 1, 0], [0, 1, 0, 0]),
    "choropleth": lambda: gph.choropleth_chart(
        pd.DataFrame({"region": ["Spain", "France", "Brazil"], "value": [1, 2, 3]}),
        show_labels=True),
    "bubble_map": lambda: gph.bubble_map_chart(
        pd.DataFrame({"lon": [-3.7, 2.35, 13.4], "lat": [40.4, 48.9, 52.5],
                      "value": [3, 2, 4], "city": ["Madrid", "Paris", "Berlin"]}),
        label="city", show_labels=True, extent="data"),
    "connection_map": lambda: gph.connection_map_chart(
        pd.DataFrame({"route": ["a", "a", "a", "b", "b"],
                      "city": ["Madrid", "Paris", "Berlin", "Madrid", "Rome"],
                      "lon": [-3.7, 2.35, 13.4, -3.7, 12.5],
                      "lat": [40.4, 48.9, 52.5, 40.4, 41.9]}),
        path="route", series="route", stop="city", show_labels=True, extent="data"),
    "point_map": lambda: gph.point_map_chart(
        pd.DataFrame({"lon": [-3.7, 2.35, 13.4], "lat": [40.4, 48.9, 52.5],
                      "city": ["Madrid", "Paris", "Berlin"], "kind": ["a", "b", "a"]}),
        label="city", color="kind", marker="pin", show_labels=True, extent="data"),
    "surface_map": lambda: gph.surface_map_chart(
        pd.DataFrame({"lon": [-3.7, 2.35, 13.4, 4.9], "lat": [40.4, 48.9, 52.5, 52.4],
                      "value": [3.0, 2.0, 4.0, 1.0]}),
        geography="world", extent="data", show_points=True, show_labels=True),
    "gantt": lambda: gph.gantt_chart(
        pd.DataFrame({"task": ["Design", "Build"], "start": ["2026-01-01", "2026-01-05"],
                      "end": ["2026-01-10", "2026-01-20"], "progress": [1.0, 0.4],
                      "team": ["a", "b"], "icon": ["star", "home"]}),
        color="team", progress="progress", icon="icon", today="2026-01-08"),
}
CHARTS = {
    **{name: (lambda fn=fn, kw=kw: fn(DF, "month", "amount", **kw))
       for name, (fn, kw) in VALUE_AXIS_CHARTS.items()},
    **OTHER,
}


def _built_functions() -> set[str]:
    """*_chart functions that appear in CHARTS (by the names used in the builders)."""
    names = {fn.__name__ for fn, _ in VALUE_AXIS_CHARTS.values()}
    names |= {f"{name}_chart" for name in OTHER}
    names |= {"histogram_chart", "histogram_boxplot_chart", "linear_gauge_chart",
              "roc_curve_chart", "feature_importance_chart",
              "cluster_chart", "pca_variance_chart",
              "precision_recall_chart", "prediction_error_chart",
              "learning_curve_chart", "forecast_chart"}  # wrapped in test_value_axis
    return names


def test_every_chart_is_exported():
    charts = {name for name in gph.__all__ if name.endswith("_chart")}
    missing = charts - _built_functions()
    assert not missing, f"add these charts to CHARTS in tests/test_export.py: {missing}"


def _png_size(image: bytes) -> tuple[int, int]:
    """Width and height of a PNG read from its header (without depending on Pillow)."""
    assert image[:8] == b"\x89PNG\r\n\x1a\n"
    return int.from_bytes(image[16:20], "big"), int.from_bytes(image[20:24], "big")


def _svg_width(image: bytes) -> float:
    return float(re.search(rb'<svg[^>]* width="([\d.]+)"', image).group(1))


@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize("fmt", ["svg", "png", "jpeg"])
def test_export_every_chart(name, fmt):
    image = gph.to_image(CHARTS[name](), fmt, scale=1)
    signature = {"svg": b"<svg", "png": b"\x89PNG", "jpeg": b"\xff\xd8\xff"}[fmt]
    assert image.startswith(signature)
    assert len(image) > 500  # it isn't an empty image


def test_container_width_becomes_fixed():
    chart = gph.bar_chart(DF, x="month", y="amount")  # width="container"
    spec = _export_spec(chart, width=None, height=None, background="white", theme=True)
    assert spec["width"] == EXPORT_WIDTH
    assert "container" not in str(spec)
    # With an explicit width, that width (the image adds axes and padding around it)
    assert EXPORT_WIDTH < _svg_width(gph.to_image(chart, "svg")) < EXPORT_WIDTH + 100
    assert 400 < _svg_width(gph.to_image(chart, "svg", width=400)) < 500


def test_fixed_width_is_kept_unless_overridden():
    chart = gph.bar_chart(DF, x="month", y="amount", width=320)
    assert _export_spec(chart, width=None, height=None, background=None,
                        theme=True)["width"] == 320
    assert _export_spec(chart, width=500, height=250, background=None,
                        theme=True)["height"] == 250


def test_nested_container_width_in_composite_chart():
    # The charts of the package aren't concatenated (they carry padding): an Altair concat
    bar = alt.Chart(DF).mark_bar().encode(x="month", y="amount").properties(
        width="container")
    spec = _export_spec(alt.hconcat(bar, bar), width=300, height=None,
                        background="white", theme=True)
    assert "width" not in spec  # a concat has no width of its own
    assert [part["width"] for part in spec["hconcat"]] == [300, 300]
    gph.to_image(alt.hconcat(bar, bar), "svg")  # and it is drawn


def test_scale_multiplies_png_pixels():
    chart = gph.bar_chart(DF, x="month", y="amount", width=300, height=200)
    w1, h1 = _png_size(gph.to_image(chart, "png", scale=1))
    w2, h2 = _png_size(gph.to_image(chart, "png", scale=2))
    assert (w2, h2) == (2 * w1, 2 * h1)


def test_background_and_theme():
    chart = gph.bar_chart(DF, x="month", y="amount")
    spec = _export_spec(chart, width=None, height=None, background=None, theme=True)
    assert spec["background"] == "transparent"
    assert spec["config"]["range"]["category"][0] == gph.core.theme.CATEGORICAL[0]
    plain = _export_spec(chart, width=None, height=None, background="#000000",
                         theme=False)
    assert plain["background"] == "#000000"
    assert "range" not in plain.get("config", {})  # theme=False: the active theme (default)
    assert alt.theme.active == "default"  # exporting doesn't change the theme of the notebook


@pytest.mark.parametrize("name", ["gantt", "line", "bubble_map"])
def test_transparent_png_keeps_the_colors(name):
    # Placed on white, the transparent image must look like the one exported on white
    chart = CHARTS[name]()
    image = Image.open(io.BytesIO(gph.to_image(chart, "png", background=None)))
    white = Image.open(io.BytesIO(gph.to_image(chart, "png")))
    white_dpi, white = white.info["dpi"], white.convert("RGB")
    assert image.mode == "RGBA"
    assert image.getpixel((0, 0))[3] == 0
    assert image.info["dpi"] == pytest.approx(white_dpi, abs=0.1)
    placed = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    difference = ImageChops.difference(placed.convert("RGB"), white)
    assert max(high for _, high in difference.getextrema()) <= 3  # only rounding


def test_save_image_writes_files(tmp_path):
    chart = gph.bar_chart(DF, x="month", y="amount")
    for name, signature in [("a.svg", b"<svg"), ("b.png", b"\x89PNG"),
                            ("c.jpg", b"\xff\xd8\xff"), ("d.JPEG", b"\xff\xd8\xff")]:
        path = gph.save_image(chart, tmp_path / "figures" / name)  # creates the folder
        assert path.read_bytes().startswith(signature)
    # format wins over the extension
    path = gph.save_image(chart, tmp_path / "chart.img", format="png")
    assert path.read_bytes().startswith(b"\x89PNG")
    # File opened in memory
    buffer = io.BytesIO()
    assert gph.save_image(chart, buffer, format="svg") is None
    assert buffer.getvalue().startswith(b"<svg")


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"format": "gif"}, "format must be"),
    ({"format": "jpeg", "background": None}, "transparency"),
    ({"format": "png", "scale": 0}, "scale"),
    ({"format": "jpeg", "quality": 0}, "quality"),
])
def test_invalid_arguments(kwargs, message):
    chart = gph.bar_chart(DF, x="month", y="amount")
    with pytest.raises(ValueError, match=message):
        gph.to_image(chart, **kwargs)


def test_save_image_needs_a_format(tmp_path):
    chart = gph.bar_chart(DF, x="month", y="amount")
    with pytest.raises(ValueError, match="pass format"):
        gph.save_image(chart, tmp_path / "chart")
    with pytest.raises(ValueError, match="pass format"):
        gph.save_image(chart, io.BytesIO())
