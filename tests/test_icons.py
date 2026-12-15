"""Tests for core.icons: Material Symbols icons as Vega paths."""

import re

import pytest

from grapharium.core.icons import ICON_NAMES, _MATERIAL, icon_path, normalize_path

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def test_names_match_paths():
    assert set(ICON_NAMES) == set(_MATERIAL)


@pytest.mark.parametrize("name", ICON_NAMES)
def test_every_icon_fits_the_unit_square(name):
    path = icon_path(name)
    assert path.startswith("M") and not re.search(r"[a-z]", path)  # all absolute
    numbers = [float(v) for v in _NUMBER.findall(path)]
    assert all(-1 <= v <= 1 for v in numbers)


def test_streamlit_syntax_is_accepted():
    assert icon_path(":material/person:") == icon_path("person")


def test_relative_and_absolute_commands_give_the_same_shape():
    box = (0, 0, 10, 10)
    absolute = normalize_path("M0 0L10 0L10 10H0V0Z", box)
    relative = normalize_path("m0 0l10 0 0 10h-10v-10z", box)
    assert absolute == relative == "M-1 -1L1 -1L1 1H-1V-1Z"


def test_implicit_lineto_and_compact_numbers():
    box = (0, 0, 2, 2)
    assert normalize_path("M0 0 1 1.5.5.5", box) == "M-1 -1L0 0.5L-0.5 -0.5"


def test_arcs_with_packed_flags():
    box = (0, 0, 24, 24)
    assert normalize_path("M12 2a10 10 0 100 20", box) == (
        "M0 -0.8333A0.8333 0.8333 0 1 0 0 0.8333"
    )


def test_material_symbols_viewbox_is_centered():
    # Square that fills the whole Material Symbols viewBox (0 -960 960 960)
    assert icon_path("M0-960h960v960H0Z") == "M-1 -1H1V1H-1Z"


def test_svg_file_uses_its_viewbox_and_every_path():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
           '<path d="M0 0h12v12H0z"/><path fill="red" d="M12 12h12v12H12z"/></svg>')
    assert icon_path(svg) == "M-1 -1H0V0H-1ZM0 0H1V1H0Z"


@pytest.mark.parametrize("icon", [
    "", "  ", "not_an_icon", "<svg></svg>", '<svg viewBox="0 0 0 0"><path d="M0 0"/></svg>',
    "M0 0 L", "M0 0 X1 1", "M0 0a1 1 0 2 0 1 1",
])
def test_invalid_icons(icon):
    with pytest.raises(ValueError):
        icon_path(icon)
