"""Position of the legend: the values every chart accepts and what changes with each one."""

from typing import Literal, get_args

# Side of the chart where the legend goes, outside the data area. At the top and bottom the
# entries go in a row, which Vega doesn't wrap: with many, better at a side.
LegendPosition = Literal["top", "bottom", "left", "right"]
LEGEND_POSITIONS = get_args(LegendPosition)

# Length of a horizontal gradient, as a fraction of the width of the data area
GRADIENT_WIDTH_SHARE = 0.35
# Horizontal gradient: Vega only hides the numbers that overlap, so the ones that barely fit
# ("$100,000" every 68 px) would touch. This hides the ones that leave a smaller gap (px).
SPACED_LABELS = {"labelOverlap": "greedy", "labelSeparation": 10}


def check_legend_position(chart: str, position: object, extra: tuple[str, ...] = ()) -> None:
    """
    Clear error if `position` isn't a valid one (Vega-Lite's names the schema, not the chart).

    extra : values that only this chart accepts (e.g. "inline" in dumbbell_chart).
    """
    options = (*LEGEND_POSITIONS, *extra)
    if position not in options:
        raise ValueError(f"{chart}: legend_position must be one of {list(options)}; "
                         f"got {position!r}.")


def is_horizontal(position: LegendPosition) -> bool:
    """True if the legend is laid out in a row (at the top or bottom)."""
    return position in ("top", "bottom")


def legend_direction(position: LegendPosition) -> str:
    """Direction of the legend (alt.Legend) that suits its position."""
    return "horizontal" if is_horizontal(position) else "vertical"
