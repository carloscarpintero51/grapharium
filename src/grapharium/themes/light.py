"""
Light: the default theme, the look of the gallery in light mode.

Copy of [theme.light] in gallery/.streamlit/config.toml: if you change one, change the other
(tests/test_themes.py checks it).
"""

from grapharium.themes._base import Theme

THEME = Theme(
    background="#FFFFFF",  # backgroundColor
    grid="#E4E8EC",
    # chartCategoricalColors
    categorical=[
        "#2272b4", "#ff725c", "#efb118", "#a463f2",
        "#3ca951", "#ff8ab7", "#6cc5b0", "#97bbf5",
    ],
    # chartSequentialColors: light gray -> blue
    sequential=[
        "#F0F0F0", "#D9E2E9", "#C2D4E3", "#ABC6DC", "#94B8D5",
        "#7EAACF", "#679CC8", "#508EC1", "#3980BB", "#2272B4",
    ],
    # chartDivergingColors: blue (low values) -> salmon (high values)
    diverging=[
        "#2272B4", "#508EC1", "#7EAACF", "#ABC6DC", "#D9E2E9",
        "#F2E2E0", "#F5C6BF", "#F8AA9E", "#FC8E7D", "#FF725C",
    ],
)
