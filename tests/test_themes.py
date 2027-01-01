"""
Themes: what every file of grapharium/themes/ must meet, set_theme and its use in a `with`.

The rules (contrast, palettes, font) run on their own for each theme in the folder, and for the
JSON files of notebooks/custom_themes/.
"""

import importlib.util
import json
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pytest

import grapharium as gph
from grapharium.core import theme
from grapharium.themes import load_theme
from grapharium.themes._base import Theme

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "gallery" / ".streamlit" / "config.toml"
THEMES = gph.available_themes()
# Examples of JSON files: they follow the same rules, except being in the docs
CUSTOM = sorted((ROOT / "notebooks" / "custom_themes" / "themes").glob("*.json"))
_DF = pd.DataFrame({"category": ["a", "b"], "value": [1.0, 2.0]})
_COLORS = {"background": "#101010", "grid": "#303030", "categorical": ["#ff0000", "#00ff00"],
           "sequential": ["#202020", "#f0f0f0"], "diverging": ["#0000ff", "#ff0000"]}


@pytest.fixture(autouse=True)
def _restore():
    """The theme, Altair's and its renderer are global: they are left as they were."""
    active, options = alt.renderers.active, dict(alt.renderers.options)
    plugins = dict(alt.renderers._plugins)
    with gph.set_theme("light"):
        yield
    alt.renderers._plugins.clear()
    alt.renderers._plugins.update(plugins)
    alt.renderers.enable(active, **options)


# For the rules that the themes of the package and the examples share
_every_theme = pytest.mark.parametrize(
    "name", [*THEMES, *CUSTOM], ids=lambda name: getattr(name, "name", name))


def _contrast(a: str, b: str) -> float:
    """WCAG 2 contrast between two colors, from 1 to 21."""
    low, high = sorted([theme.wcag_luminance(a), theme.wcag_luminance(b)])
    return (high + 0.05) / (low + 0.05)


def _config(chart=None) -> dict:
    return (chart or gph.bar_chart(_DF)).to_dict()["config"]


# ---------- Rules of every theme ----------


def test_available_themes():
    assert {"light", "dark", "nord", "solarized_light", "colorblind"} <= set(THEMES)
    assert THEMES == sorted(THEMES)
    assert not [name for name in THEMES if name.startswith("_")]


@pytest.mark.parametrize("name", ["light", "dark"])
def test_theme_matches_streamlit_config(name):
    tomllib = pytest.importorskip("tomllib")  # Python >= 3.11; skipped on 3.10
    # If a color isn't in [theme.<name>], Streamlit uses the one in [theme]
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))["theme"]
    cfg = {**cfg, **cfg[name]}
    ours = load_theme(name)

    def lower(colors):
        return [c.lower() for c in colors]

    assert lower(ours.categorical) == lower(cfg["chartCategoricalColors"])
    assert lower(ours.sequential) == lower(cfg["chartSequentialColors"])
    assert lower(ours.diverging) == lower(cfg["chartDivergingColors"])
    assert ours.background.lower() == cfg["backgroundColor"].lower()
    if name == "dark":
        assert ours.grid.lower() == cfg["borderColor"].lower()


@_every_theme
def test_theme_is_readable(name):
    ours = load_theme(name)
    assert len(ours.categorical) >= 8
    # Marks: 1.8 and not the usual 3 because the amber of the light theme is at 1.9
    assert {c for c in ours.categorical if _contrast(c, ours.background) < 1.8} == set()
    # Semantic colors and text
    colors = {ours.positive, ours.negative, ours.warning, ours.neutral,
              ours.text or ours.neutral}
    assert {c for c in colors if _contrast(c, ours.background) < 3} == set()
    # Grid: visible, but behind the data
    assert 1.1 <= _contrast(ours.grid, ours.background) <= 2.5


@_every_theme
def test_text_on_fills_is_readable(name):
    ours = load_theme(name)
    # APCA: 45 is the minimum for large or bold text, like the labels on bars
    for fill in ours.categorical:
        assert abs(theme.apca_contrast(theme.text_color_on(fill), fill)) >= 45, fill
    # The threshold written in the spec picks the same text as text_color_on in every color
    with gph.set_theme(name):
        for fill in [*ours.categorical, *ours.sequential, *ours.diverging]:
            dark_text = theme.text_color_on(fill) == theme.TEXT_ON_LIGHT_FILL
            assert (theme.wcag_luminance(fill) > theme.DARK_TEXT_LUMINANCE) is dark_text, fill


@_every_theme
def test_sequential_palette_goes_away_from_the_background(name):
    ours = load_theme(name)
    luminance = [theme.wcag_luminance(c) for c in ours.sequential]
    assert luminance in (sorted(luminance), sorted(luminance, reverse=True))
    assert (_contrast(ours.sequential[0], ours.background)
            < _contrast(ours.sequential[-1], ours.background))


@_every_theme
def test_font_ends_in_a_generic_one(name):
    # Without it, save_image draws no text where the font isn't installed
    last = load_theme(name).font.split(",")[-1].strip()
    assert last in {"sans-serif", "serif", "monospace"}


@pytest.mark.parametrize("name", THEMES)
def test_theme_is_in_the_docs(name):
    # Drawn with: python scripts/preview_theme.py <name>
    assert (ROOT / "docs" / "themes" / f"{name}.png").is_file()
    assert f"(themes/{name}.png)" in (ROOT / "docs" / "themes.md").read_text(encoding="utf-8")
    assert f"| `{name}`" in (ROOT / "docs" / "theme.md").read_text(encoding="utf-8")


def test_preview_script():
    spec = importlib.util.spec_from_file_location("preview_theme",
                                                  ROOT / "scripts" / "preview_theme.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    image = script.preview("dark")
    assert image.width > image.height > 0
    assert "#{:02x}{:02x}{:02x}".format(*image.getpixel((0, 0))) == load_theme("dark").background
    assert theme.active_background() == "#FFFFFF"  # it leaves the theme as it was


# Severe color blindness, on linear RGB: Machado, Oliveira and Fernandes (2009), severity 1
_VISIONS = {
    "normal": np.eye(3),
    "protanopia": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216],
                   [-0.003882, -0.048116, 1.051998]],
    "deuteranopia": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413],
                     [-0.011820, 0.042940, 0.968881]],
    "tritanopia": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602],
                   [0.004733, 0.691367, 0.303900]],
}


def _seen(color: str, vision: str) -> np.ndarray:
    """`color` as it is seen with `vision`, in Oklab x 100: distances are perceptual."""
    rgb = np.array([int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                    [0.2119034982, 0.6806995451, 0.1073969566],
                    [0.0883024619, 0.2817188376, 0.6299787005]])
    lab = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                    [1.9779984951, -2.4285922050, 0.4505937099],
                    [0.0259040371, 0.7827717662, -0.8086757660]])
    return 100 * lab @ np.cbrt(lms @ np.clip(np.array(_VISIONS[vision]) @ linear, 0, 1))


@pytest.mark.parametrize("vision", list(_VISIONS))
def test_colorblind_theme_keeps_its_colors_apart(vision):
    ours = load_theme("colorblind")

    def closest(colors):
        return min(np.linalg.norm(_seen(a, vision) - _seen(b, vision))
                   for a, b in combinations(colors, 2))

    # For comparison: in the light theme, 2.0 and 0.8 with deuteranopia
    assert closest(ours.categorical) >= 7
    assert closest([ours.positive, ours.negative, ours.warning]) >= 15


# ---------- Theme ----------


def test_theme_defaults_and_immutability():
    ours = Theme(**_COLORS)
    assert ours.neutral == load_theme("light").neutral
    assert ours.categorical == ("#ff0000", "#00ff00")
    with pytest.raises(AttributeError):
        ours.grid = "#000000"


@pytest.mark.parametrize("change", [
    {"background": "white"}, {"grid": "#FFF"}, {"text": "red"}, {"neutral": None},
    {"categorical": ["#000000"]}, {"diverging": ["#000000", "blue"]}, {"font": " "},
])
def test_theme_rejects_bad_values(change):
    with pytest.raises(ValueError, match=next(iter(change))):
        Theme(**{**_COLORS, **change})


# ---------- set_theme ----------


def test_set_theme_changes_the_whole_config():
    gph.set_theme("dark")
    dark = load_theme("dark")
    config = _config()
    assert config["background"] == dark.background
    assert config["axis"]["gridColor"] == dark.grid
    assert config["mark"]["color"] == dark.categorical[0]
    assert tuple(config["range"]["category"]) == dark.categorical
    assert tuple(config["range"]["heatmap"]) == dark.sequential
    assert tuple(config["range"]["diverging"]) == dark.diverging


def test_set_theme_rejects_unknown_names():
    before = _config()
    with pytest.raises(ValueError, match=r"'dark'.*'light'.*got 'drak'"):
        gph.set_theme("drak")
    with pytest.raises(ValueError):
        gph.set_theme("_base")  # not a theme
    assert _config() == before


def test_font_text_and_semantic_colors(monkeypatch):
    custom = Theme(**_COLORS, text="#eeeeee", neutral="#999999", positive="#00ee00",
                   font="Georgia, serif")
    monkeypatch.setattr(theme, "load_theme", lambda name: custom)
    gph.set_theme("custom")
    steps = pd.DataFrame({"step": ["A", "B"], "amount": [10.0, 5.0]})
    spec = gph.waterfall_chart(steps, x="step", y="amount").to_dict()
    config = spec.pop("config")
    assert config["font"] == "Georgia, serif"
    assert {config["title"]["color"], config["axis"]["labelColor"],
            config["axis"]["titleColor"], config["legend"]["labelColor"]} == {"#eeeeee"}
    marks = json.dumps(spec)
    assert "#00ee00" in marks and "#999999" in marks  # the marks use the semantic ones
    assert "#eeeeee" not in marks


def test_text_follows_neutral_by_default():
    gph.set_palette(neutral="#777777")
    assert _config()["axis"]["labelColor"] == "#777777"


def test_set_palette_adjusts_the_active_theme():
    gph.set_theme("dark")
    gph.set_palette(positive="#123456")
    assert theme.POSITIVE == "#123456"
    gph.reset_palette()  # back to dark, not to light
    assert tuple(theme.CATEGORICAL) == load_theme("dark").categorical
    gph.set_palette(categorical=["#000000", "#ffffff"])
    gph.set_theme("dark")  # a theme undoes set_palette
    assert tuple(theme.CATEGORICAL) == load_theme("dark").categorical


def test_set_theme_without_a_name_is_the_default_one():
    gph.set_theme("dark")
    gph.set_theme()
    assert _config()["background"] == load_theme("light").background
    assert tuple(theme.CATEGORICAL) == load_theme("light").categorical


@pytest.mark.parametrize("background, expected",
                         [(None, "transparent"), ("#f7f7f7", "#f7f7f7"),
                          ("theme", load_theme("dark").background)])
def test_set_theme_background_option(background, expected):
    gph.set_theme("dark", background=background)
    config = _config()
    assert config["background"] == expected
    assert config["axis"]["gridColor"] == load_theme("dark").grid  # the rest is the theme's


def test_set_theme_background_does_not_carry_over():
    gph.set_theme("dark", background=None)
    gph.set_theme("dark")
    assert _config()["background"] == load_theme("dark").background


@pytest.mark.parametrize("background", ["", "  ", 0])
def test_set_theme_rejects_bad_backgrounds(background):
    before = _config()
    with pytest.raises(ValueError, match="background"):
        gph.set_theme("dark", background=background)
    assert _config() == before  # the theme doesn't change halfway


def test_with_restores_the_background():
    gph.set_theme("dark")
    with gph.set_theme("nord", background=None):
        assert _config()["background"] == "transparent"
    assert _config()["background"] == load_theme("dark").background


def test_with_restores_what_was_there():
    gph.set_theme(background="#f7f7f7")
    gph.set_palette(categorical=["#000000", "#ffffff"], neutral="#777777")
    before, palette = _config(), theme.CATEGORICAL
    with gph.set_theme("dark"):
        with gph.set_theme("light"):
            assert _config()["background"] == "#FFFFFF"
        assert _config()["background"] == load_theme("dark").background
    assert _config() == before
    assert theme.CATEGORICAL is palette  # the same list: who imported it sees the change


def test_with_restores_the_altair_theme_after_an_error():
    alt.theme.enable("default")
    with pytest.raises(RuntimeError), gph.set_theme("dark"):
        raise RuntimeError
    assert alt.theme.active == "default"
    assert theme.active_background() == "#FFFFFF"


def test_set_theme_shows_nothing_in_a_notebook(capsys):
    # As the last line of a cell, IPython calls _ipython_display_ instead of writing the repr
    assert gph.set_theme("dark")._ipython_display_() is None
    assert capsys.readouterr().out == ""


# ---------- Theme in a JSON file ----------


def _theme_file(tmp_path, content, name="brand.json") -> Path:
    path = tmp_path / name
    path.write_text(content if isinstance(content, str) else json.dumps(content),
                    encoding="utf-8")
    return path


def test_theme_file(tmp_path):
    path = _theme_file(tmp_path, {**_COLORS, "text": "#eeeeee", "font": "Georgia, serif"})
    gph.set_theme(path)
    config = _config()
    assert config["background"] == "#101010"
    assert config["axis"]["gridColor"] == "#303030"
    assert config["axis"]["labelColor"] == "#eeeeee"
    assert config["font"] == "Georgia, serif"
    assert list(config["range"]["category"]) == _COLORS["categorical"]
    assert _exported_background() == "#101010"


@pytest.mark.parametrize("base", [None, "dark"])
def test_theme_file_inherits_from_its_base(tmp_path, base):
    values = {"grid": "#303030"} if base is None else {"base": base, "grid": "#303030"}
    ours, parent = load_theme(_theme_file(tmp_path, values)), load_theme(base or "light")
    assert ours == replace(parent, grid="#303030")
    assert parent.grid != "#303030"  # the theme of the package doesn't change


def test_theme_file_as_text(tmp_path, monkeypatch):
    _theme_file(tmp_path, _COLORS, name="Brand.JSON")
    monkeypatch.chdir(tmp_path)
    gph.set_theme("Brand.JSON")
    assert _config()["background"] == "#101010"


def test_theme_file_in_a_with_and_with_background(tmp_path):
    path = _theme_file(tmp_path, _COLORS)
    before = _config()
    with gph.set_theme(path, background=None):
        assert _config()["background"] == "transparent"
        assert _config()["axis"]["gridColor"] == "#303030"
    assert _config() == before


def test_theme_file_is_read_on_each_call(tmp_path):
    gph.set_theme(_theme_file(tmp_path, _COLORS))
    gph.set_theme(_theme_file(tmp_path, {**_COLORS, "background": "#202020"}))
    assert _config()["background"] == "#202020"


def test_theme_file_with_bom(tmp_path):
    path = tmp_path / "brand.json"
    path.write_text(json.dumps(_COLORS), encoding="utf-8-sig")  # as some Windows editors do
    assert load_theme(path).background == "#101010"


@pytest.mark.parametrize("content, message", [
    ({"backgroud": "#101010"}, r"unknown fields \['backgroud'\].*'background'"),
    ({"grid": "gray"}, "grid must be a color"),
    ({"grid": None}, "grid must be a color"),
    ({"categorical": "#101010"}, "categorical must be a list"),
    ({"base": "drak"}, "base must be one of .*'dark'.*got 'drak'"),
    ({"base": ["dark"]}, "base must be one of"),
    ({"base": "other.json"}, "base must be one of"),  # only themes of the package
    ("{'grid': '#303030'}", "isn't a valid JSON file"),
    ("", "isn't a valid JSON file"),
    ("[]", "must be a JSON object"),
])
def test_theme_file_rejects_bad_content(tmp_path, content, message):
    path, before = _theme_file(tmp_path, content), _config()
    with pytest.raises(ValueError, match=message) as error:
        gph.set_theme(path)
    assert "brand.json" in str(error.value)
    assert _config() == before


def test_theme_file_not_found(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = _config()
    with pytest.raises(FileNotFoundError) as error:
        gph.set_theme("brand.json")
    assert str(tmp_path / "brand.json") in str(error.value)
    assert _config() == before


def test_theme_file_of_the_docs(tmp_path):
    text = (ROOT / "docs" / "theme.md").read_text(encoding="utf-8")
    example = text.split("```json\n")[1].split("```")[0]
    assert load_theme(_theme_file(tmp_path, example)).font == "Georgia, serif"


# ---------- Exported images ----------


def _exported_background(**kwargs) -> str:
    from grapharium.core.export import _export_spec
    options = {"width": None, "height": None, "background": "theme", "theme": True, **kwargs}
    return _export_spec(gph.bar_chart(_DF), **options)["background"]


def test_export_uses_the_background_of_the_theme():
    assert _exported_background() == "#FFFFFF"
    gph.set_theme("dark")
    assert _exported_background() == load_theme("dark").background
    assert _exported_background(background="white") == "white"
    assert _exported_background(background=None) == "transparent"
    gph.set_theme("dark", background=None)  # only for the notebook
    assert _exported_background() == load_theme("dark").background
    # theme=False: whichever Altair theme is active, ours or another one
    assert _exported_background(theme=False) == load_theme("dark").background
    alt.theme.enable("default")
    assert _exported_background(theme=False) == "white"
