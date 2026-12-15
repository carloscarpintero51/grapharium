"""The palettes of core/theme.py must be the same as those of the Streamlit theme."""

import importlib.util
import json
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import theme

tomllib = pytest.importorskip("tomllib")  # Python >= 3.11; skipped on 3.10

CONFIG = Path(__file__).parents[1] / "gallery" / ".streamlit" / "config.toml"
_DEFAULT_NEGATIVE = theme.NEGATIVE


def _lower(colors: list[str]) -> list[str]:
    return [c.lower() for c in colors]


def test_palettes_match_streamlit_config():
    # Those of [theme.light] (what is seen in light mode); if a palette isn't there, Streamlit uses
    # the one in [theme]
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["theme"]
    light = {**cfg, **cfg.get("light", {})}
    assert _lower(theme.CATEGORICAL) == _lower(light["chartCategoricalColors"])
    assert _lower(theme.DIVERGING) == _lower(light["chartDivergingColors"])
    assert _lower(theme.SEQUENTIAL) == _lower(light["chartSequentialColors"])
    # The background of the charts in notebooks is that of the app in light mode
    assert theme.NOTEBOOK_BACKGROUND.lower() == light["backgroundColor"].lower()


def test_apca_reference_values():
    # Reference values of APCA 0.0.98G-4g
    assert theme.apca_contrast("#000000", "#ffffff") == pytest.approx(106.04, abs=0.1)
    assert theme.apca_contrast("#ffffff", "#000000") == pytest.approx(-107.88, abs=0.1)
    assert theme.apca_contrast("#888888", "#ffffff") == pytest.approx(63.06, abs=0.1)
    assert theme.apca_contrast("#6b819c", "#6b819c") == 0


@pytest.mark.parametrize("fill, text", [
    # Saturated mid tones: WCAG 2 would pick dark, APCA (and the eye) white
    ("#FF5E00", "light"), ("#86AF25", "light"), ("#5074EF", "light"),
    # Dark and muted mid tones
    ("#6b819c", "light"), ("#b9486f", "light"), ("#998B7A", "light"),
    # Practical tie (53.8 dark vs 52.8 light): light wins because of the margin
    ("#9D9CFF", "light"),
    # Closest case where dark really wins (57.4 vs 49.0)
    ("#78b7c2", "dark"),
    # Light ones
    ("#FFCC00", "dark"), ("#ffec93", "dark"), ("#76c1e3", "dark"), ("#C6D1E1", "dark"),
])
def test_text_color_on(fill, text):
    expected = theme.TEXT_ON_DARK_FILL if text == "light" else theme.TEXT_ON_LIGHT_FILL
    assert theme.text_color_on(fill) == expected


def test_text_color_on_is_always_readable():
    # With any palette of the theme: the chosen text has at least Lc 45 (APCA's minimum for large
    # or bold text, like the bar labels)
    for fill in theme.CATEGORICAL:
        assert abs(theme.apca_contrast(theme.text_color_on(fill), fill)) >= 45


def test_categorical_color_cycles():
    n = len(theme.CATEGORICAL)
    assert theme.categorical_color(n) == theme.categorical_color(0)


def _luminance(fill: str) -> float:
    # WCAG luminance written separately on purpose: this way the test doesn't check
    # theme.wcag_luminance against itself
    def channel(c: int) -> float:
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (int(fill[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


@pytest.mark.parametrize("color, luminance", [
    ("#000000", 0.0), ("#FFFFFF", 1.0), ("#808080", 0.2159), ("#FF5E00", 0.2927),
])
def test_wcag_luminance(color, luminance):
    assert theme.wcag_luminance(color) == pytest.approx(luminance, abs=1e-4)
    assert theme.wcag_luminance(color) == pytest.approx(_luminance(color))


@pytest.mark.parametrize("fill", theme.SEQUENTIAL + theme.DIVERGING + theme.CATEGORICAL)
def test_dark_text_threshold_matches_text_color_on(fill):
    # Vega's luminance threshold (heatmap, treemap) must pick the same as text_color_on (APCA) for
    # the colors of the theme's palettes
    dark_text = theme.text_color_on(fill) != theme.TEXT_ON_DARK_FILL
    assert (_luminance(fill) > theme.DARK_TEXT_LUMINANCE) is dark_text


def test_dark_text_threshold_is_centered_in_the_gap():
    # The threshold falls in the gap between the lightest color that still wants white text and the
    # darkest one that already wants dark text, and not right next to either of them: an
    # intermediate color that isn't in the palettes falls on the reasonable side
    light = [_luminance(c) for c in theme.SEQUENTIAL + theme.DIVERGING + theme.CATEGORICAL
             if theme.text_color_on(c) == theme.TEXT_ON_DARK_FILL]
    dark = [_luminance(c) for c in theme.SEQUENTIAL + theme.DIVERGING + theme.CATEGORICAL
            if theme.text_color_on(c) == theme.TEXT_ON_LIGHT_FILL]
    # abs: the threshold is rounded to 4 decimals so the Vega spec stays readable
    assert theme.DARK_TEXT_LUMINANCE == pytest.approx((max(light) + min(dark)) / 2, abs=5e-5)
    assert max(light) < theme.DARK_TEXT_LUMINANCE <= min(dark)


def test_dark_text_threshold_survives_a_contradictory_palette():
    # Palette with no luminance cutoff that gets all three colors right: the threshold can't raise
    # an error, only be wrong as little as possible
    threshold = theme.dark_text_threshold(["#000000", "#78b7c2", "#FFFFFF", "#9D9CFF"])
    assert 0 < threshold < 1


# ---------- set_palette / reset_palette ----------

@pytest.fixture(autouse=True)
def _restore_palette():
    # The palettes are global state of the module: if a test changes them, they must be restored
    # before the next one (and before the other test files)
    yield
    theme.reset_palette()


def test_set_palette_changes_only_what_is_passed():
    categorical = list(theme.CATEGORICAL)
    theme.set_palette(positive="#86AF25", sequential=["#000000", "#FFFFFF"])
    assert theme.POSITIVE == "#86AF25"
    assert theme.SEQUENTIAL == ["#000000", "#FFFFFF"]
    assert theme.CATEGORICAL == categorical  # it wasn't passed: intact
    assert theme.NEGATIVE == _DEFAULT_NEGATIVE


def test_set_palette_recomputes_the_dark_text_threshold():
    # Black and white: the threshold must fall between the two, not at the 0.3961 of the original
    # palettes
    theme.set_palette(sequential=["#000000", "#FFFFFF"], diverging=["#000000", "#FFFFFF"],
                      categorical=["#000000", "#FFFFFF"])
    assert 0 < theme.DARK_TEXT_LUMINANCE < 1
    assert theme.text_color_on("#000000") == theme.TEXT_ON_DARK_FILL
    assert _luminance("#FFFFFF") > theme.DARK_TEXT_LUMINANCE


@pytest.mark.parametrize("kwargs, message", [
    ({"positive": "rojo"}, "positive"),
    ({"positive": "#FFF"}, "positive"),  # only #rrggbb
    ({"neutral": 123}, "neutral"),
    ({"categorical": ["#000000"]}, "categorical"),  # at least 2
    ({"sequential": "#000000"}, "sequential"),  # a text isn't a palette
    ({"diverging": ["#000000", "azul"]}, r"diverging\[1\]"),
])
def test_set_palette_rejects_bad_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        theme.set_palette(**kwargs)


def test_set_palette_is_atomic():
    # The first one is valid and the second one isn't: neither of them must change
    before = list(theme.CATEGORICAL), theme.POSITIVE
    with pytest.raises(ValueError):
        theme.set_palette(categorical=["#000000", "#FFFFFF"], positive="verde")
    assert (list(theme.CATEGORICAL), theme.POSITIVE) == before


def test_reset_palette_undoes_set_palette():
    before = (list(theme.CATEGORICAL), list(theme.SEQUENTIAL), list(theme.DIVERGING),
              theme.POSITIVE, theme.NEGATIVE, theme.WARNING,
              theme.NEUTRAL, theme.DARK_TEXT_LUMINANCE)
    theme.set_palette(categorical=["#000000", "#FFFFFF"], sequential=["#000000", "#FFFFFF"],
                      diverging=["#000000", "#FFFFFF"],
                      positive="#222222", negative="#333333", warning="#444444",
                      neutral="#555555")
    theme.reset_palette()
    assert (list(theme.CATEGORICAL), list(theme.SEQUENTIAL), list(theme.DIVERGING),
            theme.POSITIVE, theme.NEGATIVE, theme.WARNING,
            theme.NEUTRAL, theme.DARK_TEXT_LUMINANCE) == before


# Charts that write theme colors in the mark, with minimal data to build them and the theme colors
# their spec must carry
_POSITIVE, _NEGATIVE, _NEUTRAL = "#86AF25", "#E0262F", "#778899"
_CHARTS = {
    "waterfall": (
        lambda: gph.waterfall_chart(pd.DataFrame({"step": ["A", "B"],
                                                    "amount": [10.0, -5.0]}),
                                    x="step", y="amount"),
        [_POSITIVE, _NEGATIVE, _NEUTRAL],  # increase, decrease and total
    ),
    "target_bar": (
        lambda: gph.target_bar_chart(
            pd.DataFrame({"category": ["A", "B"], "spent": [9.0, 11.0],
                          "limit": [10.0, 10.0]}),
            x="category", y="spent", target="limit"),
        [_NEGATIVE, _NEUTRAL],  # over_target="bad" by default: it doesn't use the green
    ),
    "target_bar_good": (
        lambda: gph.target_bar_chart(
            pd.DataFrame({"category": ["A", "B"], "spent": [9.0, 11.0],
                          "limit": [10.0, 10.0]}),
            x="category", y="spent", target="limit", over_target="good"),
        [_POSITIVE, _NEUTRAL],
    ),
    "extremes_line": (
        lambda: gph.extremes_line_chart(
            pd.DataFrame({"date": pd.date_range("2026-01-01", periods=3, freq="MS"),
                          "balance": [1.0, 3.0, 2.0]}), x="date", y="balance"),
        [_POSITIVE, _NEGATIVE],  # maximum and minimum
    ),
    "gantt": (
        lambda: gph.gantt_chart(_TASKS, today="2026-01-03"),
        [_NEGATIVE],  # today line and label
    ),
    "gauge": (
        lambda: gph.gauge_chart(0.5, style="zones", thresholds=(0.3, 0.7)),
        [_POSITIVE, _NEGATIVE],  # traffic light: green, amber (unchanged) and red
    ),
    "linear_gauge": (
        lambda: gph.linear_gauge_chart(0.5, style="zones", thresholds=(0.3, 0.7)),
        [_POSITIVE, _NEGATIVE],
    ),
}


@pytest.mark.parametrize("name", list(_CHARTS))
def test_set_palette_reaches_the_marks(name):
    # The chart writes the semantic colors in the mark (Streamlit doesn't override them), so
    # set_palette must reach the spec: if a chart copied them on import instead of reading them
    # from the module, it would show here
    build, expected = _CHARTS[name]
    theme.set_palette(positive=_POSITIVE, negative=_NEGATIVE, neutral=_NEUTRAL)
    spec = json.dumps(build().to_dict())
    assert [color for color in expected if color not in spec] == []


def test_set_palette_reaches_the_single_color_charts():
    # Single-color charts (gauge, bar...) use the first one of the categorical palette, which in
    # the notebook comes through the theme config (in Streamlit, through chartCategoricalColors):
    # the default color of the marks and the scale
    theme.set_palette(categorical=["#123456", "#654321"])
    gph.enable_theme()
    try:
        config = gph.gauge_chart(0.5).to_dict()["config"]
        assert config["mark"]["color"] == "#123456"
        assert config["range"]["category"] == ["#123456", "#654321"]
    finally:
        alt.theme.enable("default")


_PEOPLE = pd.DataFrame({"name": list("ABCD"), "score": [3.0, -1.0, 2.0, 5.0],
                        "group": ["x", "y", "x", "y"], "other": [1.0, 4.0, 2.0, 3.0]})
_TWO_SERIES = pd.DataFrame({"t": [1, 2, 3, 1, 2, 3], "v": [1.0, 3.0, 2.0, 2.0, 1.0, 4.0],
                            "s": list("aaabbb")})
_TASKS = pd.DataFrame({"task": ["a", "b"], "start": ["2026-01-01", "2026-01-02"],
                       "end": ["2026-01-05", "2026-01-08"], "progress": [1.0, 0.5],
                       "team": ["x", "y"], "icon": ["star", "home"]})
_SCORES = np.array([0.1, 0.4, 0.35, 0.8, 0.7, 0.2])
_LABELS = np.array([0, 0, 1, 1, 1, 0])

# Charts that used to write colors of the categorical palette in the mark, with their default
# options or those that use these colors (fill, reference lines of a series, labels on segments)
_THEMED = {
    "bar": lambda: gph.bar_chart(_PEOPLE, x="name", y="score"),
    "lollipop": lambda: gph.bar_chart(_PEOPLE, x="name", y="score", style="lollipop"),
    "bar_diverging": lambda: gph.bar_chart(_PEOPLE, x="name", y="score",
                                           sign_colors="diverging"),
    "gauge": lambda: gph.gauge_chart(0.5, label_type="icon", icon="savings"),
    "gauge_zones": lambda: gph.gauge_chart(0.5, style="zones"),
    "linear_gauge": lambda: gph.linear_gauge_chart(0.5),
    "kpi_donut": lambda: gph.kpi_donut_chart(0.5),
    "dual_axis": lambda: gph.dual_axis_chart(
        _PEOPLE, x="name", y="score", y2="other",
        ref_lines=[gph.RefLine("mean", series="score")]),
    "line_gradient": lambda: gph.line_chart(
        _TWO_SERIES, x="t", y="v", series="s", area="gradient",
        ref_lines=[gph.RefLine("max", series="b")]),
    "line_solid": lambda: gph.line_chart(_TWO_SERIES, x="t", y="v", series="s",
                                         area="solid"),
    # Intervals in the color of the forecast, read from the scale
    "forecast": lambda: gph.forecast_chart(
        _PEOPLE.assign(low=_PEOPLE["other"] - 1, high=_PEOPLE["other"] + 1),
        x="name", actual="score", forecast="other", intervals={"80%": ("low", "high")},
        ref_lines=[gph.RefLine("max", series="Forecast")]),
    "forecast_lines": lambda: gph.forecast_chart(
        _PEOPLE.assign(low=_PEOPLE["other"] - 1, high=_PEOPLE["other"] + 1),
        x="name", actual="score", forecast="other", intervals={"80%": ("low", "high")},
        interval_style="lines"),
    "roc_area": lambda: gph.roc_curve_chart(_LABELS, {"A": _SCORES, "B": _SCORES[::-1]},
                                            area=True),
    "scatter": lambda: gph.scatter_chart(_PEOPLE, x="score", y="other"),
    "cluster": lambda: gph.cluster_chart(_PEOPLE, "group", features=["score", "other"],
                                         projection="pca", show_loadings=True),
    "precision_recall": lambda: gph.precision_recall_chart(
        _LABELS, {"A": _SCORES, "B": _SCORES[::-1]}, area=True, show_iso_f1=True),
    # Multiclass: one chance line per class, in the color of its curve
    "precision_recall_multiclass": lambda: gph.precision_recall_chart(
        [0, 1, 2, 0, 1, 2, 0, 0], np.eye(3)[[0, 1, 2, 1, 1, 2, 0, 2]] * 0.8 + 0.1),
    "pca_variance": lambda: gph.pca_variance_chart([0.6, 0.3, 0.1], show_labels=True),
    "learning_curve": lambda: gph.learning_curve_chart(
        {"loss": [1.0, 0.6, 0.4], "val_loss": [1.1, 0.8, 0.9]}, show_gap=True),
    "learning_curve_runs": lambda: gph.learning_curve_chart(
        {"A": {"loss": [1.0, 0.5], "val_loss": [1.2, 0.7]},
         "B": {"loss": [0.9, 0.4], "val_loss": [1.0, 0.8]}}),
    "learning_curve_std": lambda: gph.learning_curve_chart(
        ([10, 20], [[0.9, 0.8], [0.95, 0.9]], [[0.6, 0.7], [0.8, 0.75]])),
    "prediction_error": lambda: gph.prediction_error_chart(
        _SCORES, {"A": _SCORES[::-1], "B": _SCORES * 0.5}),
    "prediction_error_single": lambda: gph.prediction_error_chart(_SCORES, _SCORES[::-1]),
    "choropleth": lambda: gph.choropleth_chart(
        pd.DataFrame({"region": ["Spain", "France"], "value": [1.0, 2.0]}),
        show_labels=True, color_bins=3),
    "bubble_map": lambda: gph.bubble_map_chart(
        pd.DataFrame({"region": ["Spain", "France"], "value": [1.0, 2.0]}),
        region="region", color_scheme="single", show_labels=True),
    "bubble_map_merged": lambda: gph.bubble_map_chart(
        pd.DataFrame({"lon": [0.0, 10.0], "lat": [40.0, 50.0], "value": [1.0, 2.0]})),
    "bubble_map_categorical": lambda: gph.bubble_map_chart(
        pd.DataFrame({"lon": [0.0, 10.0], "lat": [40.0, 50.0], "value": [1.0, 2.0],
                      "group": ["a", "b"]}), color="group", show_labels=True),
    "connection_map": lambda: gph.connection_map_chart(
        pd.DataFrame({"region": ["Spain", "France", "Italy"]}), region="region",
        show_labels=True),
    "connection_map_series": lambda: gph.connection_map_chart(
        pd.DataFrame({"source": ["Spain", "France"], "target": ["Brazil", "Japan"],
                      "group": ["a", "b"]}), source="source", target="target",
        series="group", show_labels=True),
    "point_map": lambda: gph.point_map_chart(
        pd.DataFrame({"region": ["Spain", "France"]}), region="region",
        show_labels=True),
    "point_map_categorical": lambda: gph.point_map_chart(
        pd.DataFrame({"lon": [0.0, 10.0], "lat": [40.0, 50.0], "name": ["a", "b"],
                      "group": ["a", "b"]}), color="group", label="name",
        show_labels=True, filled=False),
    "bump": lambda: gph.bump_chart(_TWO_SERIES, x="t", y="v", series="s",
                                   ranking="descending", highlight=["a"],
                                   icons={"a": "star"}, end_labels="both"),
    "scatter_ref": lambda: gph.scatter_chart(
        _PEOPLE, x="score", y="other", color="group",
        ref_lines=[gph.RefLine("mean", series="x")]),
    "histogram_ref": lambda: gph.histogram_chart(
        _PEOPLE, x="score", series="group", ref_lines=[gph.RefLine("mean", series="x")]),
    "percent_stacked_bar": lambda: gph.percent_stacked_bar_chart(
        _PEOPLE, x="name", y="other", series="group", show_labels=True),
    "stacked_bar": lambda: gph.stacked_bar_chart(
        _PEOPLE, x="name", y="other", series="group", show_segment_labels=True),
    "gantt": lambda: gph.gantt_chart(_TASKS, progress="progress", icon="icon"),
    "gantt_color": lambda: gph.gantt_chart(_TASKS, color="team", progress="progress",
                                           icon="icon", row="team"),
    "surface_map": lambda: gph.surface_map_chart(
        pd.DataFrame({"lon": [0.0, 1.0, 0.5], "lat": [0.0, 0.0, 1.0],
                      "value": [1.0, 2.0, 3.0]}), show_points=True),
}


@pytest.mark.parametrize("name", list(_THEMED))
def test_charts_do_not_write_the_categorical_palette(name):
    # Streamlit only changes the scales and the default color of the marks: a palette color written
    # in the mark would stay as the package's with any theme. These charts read it from a scale
    # (core.theme.theme_color, scale_color...). Without enable_theme(), the spec doesn't carry the
    # theme config.
    spec = json.dumps(_THEMED[name]().to_dict()).upper()
    assert [c for c in theme.CATEGORICAL if c.upper() in spec] == []


def test_set_palette_reaches_the_notebook_theme():
    # The color scales come through the config of the Altair theme (what is seen in the notebook;
    # in Streamlit, config.toml rules)
    blue = ["#F0F0F0", "#DEE2F0", "#CCD4F0", "#BBC7F0", "#A9B9F0",
            "#97ABEF", "#859DEF", "#7490EF", "#6282EF", "#5074EF"]
    theme.set_palette(sequential=blue)
    gph.enable_theme()
    try:
        df = pd.DataFrame({"x": ["a", "b"], "y": ["c", "d"], "v": [1.0, 2.0]})
        spec = gph.heatmap_chart(df, x="x", y="y", value="v").to_dict()
        assert spec["config"]["range"]["heatmap"] == blue
        assert spec["config"]["range"]["ramp"] == blue
    finally:
        alt.theme.enable("default")


# ---------- Vega-Lite of the notebooks (enable_theme) ----------



@pytest.fixture
def renderer_state():
    """Leaves the Altair renderer (the registered ones, the active one) and the theme as they
    were."""
    active, options = alt.renderers.active, dict(alt.renderers.options)
    plugins = dict(alt.renderers._plugins)
    yield
    alt.renderers._plugins.clear()
    alt.renderers._plugins.update(plugins)
    alt.renderers.enable(active, **options)
    alt.theme.enable("default")


def _html(chart) -> str:
    bundle = chart._repr_mimebundle_()
    return (bundle[0] if isinstance(bundle, tuple) else bundle)["text/html"]


def test_enable_theme_loads_streamlit_vegalite_in_notebooks(renderer_state):
    # With Altair's VL (6.4.1) the tooltip of the nearest hover comes out "undefined"
    alt.renderers.enable("default")
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=3), "value": [1, 2, 3]})
    chart = gph.line_chart(df, x="date", y="value")
    gph.enable_theme()
    html = _html(chart)
    assert f"vega-lite@{theme.NOTEBOOK_VEGALITE_VERSION}" in html
    assert f"vega-lite@{alt.VEGALITE_VERSION}" not in html


def test_enable_theme_keeps_renderer_options(renderer_state):
    alt.renderers.enable("default", embed_options={"actions": False})
    gph.enable_theme()
    assert alt.renderers.options["embed_options"] == {"actions": False}
    assert alt.renderers.options["vegalite_version"] == theme.NOTEBOOK_VEGALITE_VERSION


def test_enable_theme_respects_a_pinned_vegalite(renderer_state):
    alt.renderers.enable("html", vegalite_version="6.1.0")
    gph.enable_theme()
    assert alt.renderers.options == {"vegalite_version": "6.1.0"}


@pytest.mark.parametrize("name", ["jupyterlab", "png", "json"])
def test_enable_theme_leaves_other_renderers_alone(renderer_state, name):
    alt.renderers.enable(name)
    gph.enable_theme()
    assert alt.renderers.active == name
    assert alt.renderers.options == {}


# ---------- CSS background behind the canvas (enable_theme) ----------
# With a non-integer screen zoom, the partial redraw of the hover leaves the edge of the redrawn
# area semi-transparent: without the background behind the canvas, a dark notebook shows gray
# frames around the points.


def _canvas_rules(html: str) -> list[str]:
    return re.findall(r"<style>#[^ ]+ canvas \{ background-color: ([^;]+); \}</style>",
                      html)


def _point_chart():
    return gph.bar_chart(pd.DataFrame({"category": ["a"], "value": [1.0]}))


def test_enable_theme_paints_the_background_behind_the_canvas(renderer_state, theme_state):
    alt.renderers.enable("default")
    gph.enable_theme()
    html = _html(_point_chart())
    assert _canvas_rules(html) == [theme.NOTEBOOK_BACKGROUND]
    # The rule points to the div of the chart
    div = re.search(r'<div id="([^"]+)"', html).group(1)
    assert f"#{div} canvas" in html


def test_enable_theme_wraps_the_renderer_once(renderer_state, theme_state):
    alt.renderers.enable("html", embed_options={"actions": False})
    gph.enable_theme()
    gph.enable_theme(background="#f7f7f7")
    assert _canvas_rules(_html(_point_chart())) == ["#f7f7f7"]
    assert alt.renderers.options["embed_options"] == {"actions": False}


def test_transparent_charts_get_no_canvas_background(renderer_state, theme_state):
    alt.renderers.enable("default")
    gph.enable_theme(background=None)
    assert _canvas_rules(_html(_point_chart())) == []


@pytest.mark.parametrize("background, expected", [
    ("#123456", ["#123456"]),
    ("transparent", []),
    ({"expr": "'red'"}, []),
    ("red; } body { color: red", []),  # it doesn't escape the CSS rule
])
def test_canvas_background_follows_the_chart(renderer_state, theme_state, background,
                                             expected):
    alt.renderers.enable("default")
    gph.enable_theme()
    chart = _point_chart().properties(background=background)
    assert _canvas_rules(_html(chart)) == expected


def test_notebook_vegalite_matches_streamlit():
    # If Streamlit changes its Vega-Lite, NOTEBOOK_VEGALITE_VERSION must follow
    spec = importlib.util.find_spec("streamlit")
    js_dir = Path(spec.origin).parent / "static" / "static" / "js" if spec else None
    bundles = sorted(js_dir.glob("embed.*.js")) if js_dir else []
    if not bundles:
        pytest.skip("Streamlit's frontend bundle not found")
    js = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in bundles)
    assert f"version:`{theme.NOTEBOOK_VEGALITE_VERSION}`" in js


# ---------- Background of the charts in notebooks (enable_theme) ----------


def _background_of(chart) -> str:
    return chart.to_dict()["config"]["background"]


@pytest.fixture
def theme_state():
    """Leaves the theme and the background as they came."""
    yield
    gph.enable_theme()
    alt.theme.enable("default")


def test_enable_theme_paints_a_light_background(theme_state):
    # With the notebook in dark mode, the light theme over a transparent background isn't readable
    gph.enable_theme()
    chart = gph.bar_chart(pd.DataFrame({"category": ["a"], "value": [1.0]}))
    assert _background_of(chart) == theme.NOTEBOOK_BACKGROUND


@pytest.mark.parametrize("background, expected",
                         [("#f7f7f7", "#f7f7f7"), ("white", "white"),
                          (None, "transparent")])
def test_enable_theme_background_option(theme_state, background, expected):
    gph.enable_theme(background=background)
    chart = gph.bar_chart(pd.DataFrame({"category": ["a"], "value": [1.0]}))
    assert _background_of(chart) == expected


@pytest.mark.parametrize("background", ["", "  ", 0])
def test_enable_theme_rejects_bad_backgrounds(theme_state, background):
    with pytest.raises(ValueError, match="background"):
        gph.enable_theme(background=background)


def test_export_background_wins_over_the_notebook_one(theme_state):
    # save_image/to_image decide their background (white by default) even if the theme has another
    # one
    from grapharium.core.export import _export_spec
    gph.enable_theme(background="#f7f7f7")
    chart = gph.bar_chart(pd.DataFrame({"category": ["a"], "value": [1.0]}))
    spec = _export_spec(chart, width=None, height=None, background=None, theme=True)
    assert spec["background"] == "transparent"
