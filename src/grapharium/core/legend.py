"""Position of the legend: the values every chart accepts and what changes with each one."""

from collections.abc import Sequence
from typing import Literal, get_args

import altair as alt

# Side of the chart where the legend goes, outside the data area. At the top and bottom the
# entries go in a row, which Vega doesn't wrap (legend_columns does): with many, better at a side.
LegendPosition = Literal["top", "bottom", "left", "right"]
LEGEND_POSITIONS = get_args(LegendPosition)

# Length of a horizontal gradient, as a fraction of the width of the data area
GRADIENT_WIDTH_SHARE = 0.35
# Horizontal gradient: Vega only hides the numbers that overlap, so the ones that barely fit
# ("$100,000" every 68 px) would touch. This hides the ones that leave a smaller gap (px).
SPACED_LABELS = {"labelOverlap": "greedy", "labelSeparation": 10}
# Horizontal legend: gap (px) between its entries when estimating its width. Generous (Vega's is
# 10 and Streamlit's, larger)
_COLUMN_GAP = 16
# Vega's default distance (px) to the data area: setting the layout removes it
_OFFSET = 18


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


def legend_columns(
    texts: Sequence[str], char_width: float, symbol: float, limit: float,
) -> alt.ExprRef:
    """
    Columns of a horizontal legend, so it wraps into several rows instead of leaving the chart:
    all the entries in a row if they fit in the width of the data area; otherwise, as many columns
    as the longest entry allows. In Vega (`width` signal), because with width="container" the width
    isn't known until it is drawn; the width of the texts is estimated.

    char_width : px per character. symbol : px of the symbol and its separation from the text.
    limit : maximum px of a text (the labelLimit of the legend).
    """
    widths = [symbol + min(limit, char_width * len(text)) + _COLUMN_GAP for text in texts] or [1]
    return alt.expr(f"width + {_COLUMN_GAP} >= {sum(widths)} ? {len(widths)} : "
                    f"max(1, floor((width + {_COLUMN_GAP}) / {max(widths)}))")


def center_legend(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    """
    Centers the legends at the top or bottom over the data area (Vega aligns them to its left
    edge), for charts with a figure centered in the width. Vega measures the legend: nothing to
    estimate. It is only available in the config of the chart, and Altair only accepts it as an
    expression.
    """
    layout = alt.expr(f"{{anchor: 'middle', offset: {_OFFSET}}}")
    return chart.properties(config=alt.Config(legend=alt.LegendConfig(layout=layout)))
