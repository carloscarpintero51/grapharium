"""
The Theme class: what a theme of the package can set.

It doesn't import anything from grapharium.core: core.theme loads the light theme when it is
imported, so an import the other way would be circular.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, fields

_HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")
_PALETTES = ("categorical", "sequential", "diverging")


def as_color(value: object, name: str) -> str:
    """Validates a single color: only "#rrggbb" (the format APCA can read)."""
    if not isinstance(value, str) or not _HEX_COLOR.match(value):
        raise ValueError(f'{name} must be a color like "#RRGGBB", got {value!r}')
    return value


def as_palette(value: object, name: str) -> list[str]:
    """Validates a palette: at least 2 "#rrggbb" colors."""
    colors = [] if isinstance(value, str) or not isinstance(value, Sequence) else list(value)
    if len(colors) < 2:
        raise ValueError(f"{name} must be a list of at least 2 colors, got {value!r}")
    return [as_color(color, f"{name}[{i}]") for i, color in enumerate(colors)]


@dataclass(frozen=True, kw_only=True)
class Theme:
    """
    Colors and font of a theme. Each file of grapharium/themes/ defines one, called THEME.

    Colors are written as "#rrggbb"; an invalid one raises a ValueError.

    background : background of the charts.
    grid : grid lines: visible, but behind the data.
    categorical : palette of the series. Its first color is also that of single-color charts.
    sequential : palette from low to high values. The low end is the one close to the
        background, so that low values blend into it.
    diverging : palette of the scales with a center: the middle is close to the background.
    positive, negative, warning, neutral : semantic colors (increases, decreases, the middle of
        the traffic light, and the gray of value labels, tracks and reference lines). The
        default ones are mid tones: contrast >= 3:1 on the light (#ffffff) and the dark
        (#11171c) background.
    text : title, axes and legend. None = `neutral`.
    font : CSS font family. It has to be installed on the system; it must end in a generic one
        ("Georgia, serif"), because without it save_image draws no text at all, and gives no
        error, where the font is missing.
    """

    background: str
    grid: str
    categorical: Sequence[str]
    sequential: Sequence[str]
    diverging: Sequence[str]
    positive: str = "#00A972"  # greenColor of config.toml
    negative: str = "#FF3621"  # redColor
    # The yellowColor of config.toml (#ffc107) doesn't reach 3:1 on a light background; this is
    # the lightest yellow that does.
    warning: str = "#C28800"
    neutral: str = "#838C93"
    text: str | None = None
    font: str = "sans-serif"

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in _PALETTES:
                # As a tuple, so that a theme can't be changed by accident
                object.__setattr__(self, field.name, tuple(as_palette(value, field.name)))
            elif field.name == "font":
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"font must be a CSS font family, got {value!r}")
            elif field.name != "text" or value is not None:
                as_color(value, field.name)
