"""
Dark: the look of the gallery in dark mode.

Copy of [theme.dark] in gallery/.streamlit/config.toml: if you change one, change the other
(tests/test_themes.py checks it).
"""

from grapharium.themes._base import Theme

THEME = Theme(
    background="#11171c",  # backgroundColor
    grid="#3b4954",  # borderColor
    # chartCategoricalColors
    categorical=[
        "#9ecae9", "#fb8072", "#fdb462", "#c5b0d5",
        "#b3de69", "#ff8ab7", "#6cc5b0", "#97bbf5",
    ],
    # chartSequentialColors: almost black -> light blue, so that low values blend into the
    # background
    sequential=[
        "#292929", "#363B3E", "#434D54", "#505F69", "#5D717E",
        "#6A8294", "#7794A9", "#84A6BE", "#91B8D4", "#9ECAE9",
    ],
    # chartDivergingColors: light blue (low values) -> salmon (high values)
    diverging=[
        "#9ECAE9", "#84A6BE", "#6A8294", "#505F69", "#363B3E",
        "#403331", "#6F4641", "#9E5952", "#CC6D62", "#FB8072",
    ],
)
