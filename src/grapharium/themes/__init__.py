"""
Themes of the package: one file per theme.

The name of the file is the name of the theme (dark.py -> gph.set_theme("dark")) and its THEME
variable, the theme (themes._base.Theme). They are found by looking in this folder: there is no
list to add them to. Files that start with "_" aren't themes.

A theme can also be a JSON file of the user, outside the package: gph.set_theme("brand.json").
"""

import json
from dataclasses import fields, replace
from importlib import import_module
from os import PathLike
from pathlib import Path
from pkgutil import iter_modules

from grapharium.themes._base import Theme

DEFAULT_THEME = "light"


def available_themes() -> list[str]:
    """Names of the themes that set_theme accepts, in alphabetical order."""
    return sorted(m.name for m in iter_modules(__path__) if not m.name.startswith("_"))


def load_theme(name: str | PathLike[str]) -> Theme:
    """
    The theme called `name`, or that of a file if it is a path (a Path, or a text ending in
    ".json"). ValueError with the available ones if the name doesn't exist.
    """
    if isinstance(name, PathLike) or (isinstance(name, str) and name.lower().endswith(".json")):
        return _read_theme(Path(name).expanduser())
    if name not in available_themes():
        raise ValueError(f"theme must be one of {available_themes()} or the path of a .json "
                         f"file, got {name!r}")
    return import_module(f"{__name__}.{name}").THEME


def _read_theme(path: Path) -> Theme:
    """
    The theme of a JSON file: an object with the fields of Theme. What it doesn't set comes from
    `base`, the name of a theme of the package (DEFAULT_THEME if it isn't there).
    """
    if not path.is_file():
        # With the full path: a relative one starts at the folder where Python runs
        raise FileNotFoundError(f"theme file not found: {path.absolute()}")
    try:
        values = json.loads(path.read_text(encoding="utf-8-sig"))  # -sig: Windows may add a BOM
    except ValueError as error:  # also the one of a file that isn't UTF-8
        raise ValueError(f"{path} isn't a valid JSON file: {error}") from error
    if not isinstance(values, dict):
        raise ValueError(f'{path} must be a JSON object ({{"background": "#RRGGBB", ...}})')
    base = values.pop("base", DEFAULT_THEME)
    if base not in available_themes():
        raise ValueError(f"{path}: base must be one of {available_themes()}, got {base!r}")
    valid = [field.name for field in fields(Theme)]
    unknown = [key for key in values if key not in valid]
    if unknown:
        raise ValueError(f"{path}: unknown fields {unknown}; the valid ones are "
                         f"{['base', *valid]}")
    try:
        return replace(load_theme(base), **values)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
