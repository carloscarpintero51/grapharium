"""
Themes of the package: one file per theme.

The name of the file is the name of the theme (dark.py -> gph.set_theme("dark")) and its THEME
variable, the theme (themes._base.Theme). They are found by looking in this folder: there is no
list to add them to. Files that start with "_" aren't themes.
"""

from importlib import import_module
from pkgutil import iter_modules

from grapharium.themes._base import Theme

DEFAULT_THEME = "light"


def available_themes() -> list[str]:
    """Names of the themes that set_theme accepts, in alphabetical order."""
    return sorted(m.name for m in iter_modules(__path__) if not m.name.startswith("_"))


def load_theme(name: str) -> Theme:
    """The theme called `name`; ValueError with the available ones if it doesn't exist."""
    if name not in available_themes():
        raise ValueError(f"theme must be one of {available_themes()}, got {name!r}")
    return import_module(f"{__name__}.{name}").THEME
