"""
Solarized light: the accents of Solarized on its warm cream background.

Palette of Solarized (https://ethanschoonover.com/solarized, MIT), with three changes: the
eighth color is its gray, because its red is too close to its orange; the semantic green and
yellow are a bit darker, to reach a contrast of 3:1; and so is the grid (base2 is hard to see).
"""

from grapharium.themes._base import Theme

THEME = Theme(
    background="#FDF6E3",  # base3
    grid="#E6DFCB",
    # blue, orange, yellow, violet, green, magenta, cyan and base01
    categorical=[
        "#268BD2", "#CB4B16", "#B58900", "#6C71C4",
        "#859900", "#D33682", "#2AA198", "#586E75",
    ],
    # base2 -> blue
    sequential=[
        "#EEE8D5", "#D8DED5", "#C2D3D4", "#ABC9D4", "#95BFD4",
        "#7FB4D3", "#69AAD3", "#52A0D3", "#3C95D2", "#268BD2",
    ],
    # blue (low values) -> orange (high values)
    diverging=[
        "#268BD2", "#56A1D4", "#85B8D6", "#B4CED8", "#E4E4DA",
        "#F0E4D2", "#E7BEA3", "#DE9874", "#D47145", "#CB4B16",
    ],
    positive="#7F9200",
    negative="#DC322F",  # red
    warning="#B08500",
    neutral="#657B83",  # base00
    text="#586E75",  # base01
)
