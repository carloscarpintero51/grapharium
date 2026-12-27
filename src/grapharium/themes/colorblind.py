"""
Colorblind: colors that can be told apart with any of the usual types of color blindness.

Categorical palette of Okabe and Ito (https://jfly.uni-koeln.de/color), with a dark red instead
of its yellow, which can't be seen on white. Increases and decreases are blue and dark orange,
not green and red. tests/test_themes.py simulates the three types and checks the distance
between the colors.
"""

from grapharium.themes._base import Theme

THEME = Theme(
    background="#FFFFFF",
    grid="#E4E8EC",
    categorical=[
        "#0072B2", "#D55E00", "#009E73", "#CC79A7",
        "#E69F00", "#56B4E9", "#661100", "#000000",
    ],
    # A single hue: the order is read from the lightness
    sequential=[
        "#EEF3F7", "#D4E5EF", "#B9D6E8", "#9FC8E0", "#84BAD8",
        "#6AABD1", "#4F9DC9", "#358FC1", "#1A80BA", "#0072B2",
    ],
    # blue (low values) -> orange (high values)
    diverging=[
        "#0072B2", "#3990C1", "#72AED0", "#AACBDE", "#E3E9ED",
        "#F2EAE5", "#EBC7AC", "#E3A472", "#DC8139", "#D55E00",
    ],
    positive="#0072B2",
    negative="#A83C00",  # darker than the orange of the palette, so as not to look like warning
    warning="#C08A00",
    neutral="#767676",
)
