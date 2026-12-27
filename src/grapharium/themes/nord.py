"""
Nord: muted, cool colors on a dark blue-gray background, softer than dark.

Palette of Nord (https://www.nordtheme.com, MIT). The gray of the labels is a mid tone between
its Polar Night and its Snow Storm: none of the two reads as secondary text.
"""

from grapharium.themes._base import Theme

THEME = Theme(
    background="#2E3440",  # nord0
    grid="#434C5E",  # nord2
    # Frost, Aurora and, at the end, the dark blue of Frost and Snow Storm
    categorical=[
        "#88C0D0", "#D08770", "#EBCB8B", "#B48EAD",
        "#A3BE8C", "#BF616A", "#5E81AC", "#D8DEE9",
    ],
    # nord1 -> nord8: low values blend into the background
    sequential=[
        "#3B4252", "#445060", "#4C5E6E", "#556C7C", "#5D7A8A",
        "#668898", "#6E96A6", "#77A4B4", "#7FB2C2", "#88C0D0",
    ],
    # nord8 (low values) -> nord12 (high values)
    diverging=[
        "#88C0D0", "#7AA9B9", "#6C92A2", "#5F7A8C", "#516375",
        "#594F59", "#775D5F", "#946B64", "#B2796A", "#D08770",
    ],
    positive="#A3BE8C",  # nord14
    negative="#BF616A",  # nord11
    warning="#EBCB8B",  # nord13
    neutral="#8F9AAE",
    text="#D8DEE9",  # nord4
)
