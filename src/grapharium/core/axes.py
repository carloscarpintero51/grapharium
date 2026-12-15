"""
Axes: the value axis, with its parts shown or hidden according to the parameters, and the
grid of any axis in the theme's style.
"""

import altair as alt

from grapharium.core.theme import grid_dash


def value_axis(
    axis_format: str | None = None,
    show_axis: bool = True,
    show_grid: bool = True,
) -> alt.Axis:
    """
    Value axis (the quantitative one) for the shared parameters `axis_format`,
    `show_value_axis` and `show_grid`.

    axis_format : d3 format of the tick labels (None = Vega's automatic one).
    show_axis : shows the tick labels (numbers), the ticks and the axis title. When hidden,
        the title goes too: a lone title without numbers is confusing.
    show_grid : shows the grid lines (they are part of the axis). Their style (solid,
        dashed or dotted) comes from core.theme (GRID_STYLE / set_grid_style).

    Never returns None (axis=None): in layered charts the other layers share the scale with
    their default axis, and Vega-Lite fails when merging a null axis with them. So, to hide
    the axis, its parts are turned off one by one.
    """
    kwargs = grid_kwargs(show_grid)
    if axis_format:
        kwargs["format"] = axis_format
    if not show_axis:
        kwargs.update(labels=False, ticks=False, domain=False, title=None)
    return alt.Axis(**kwargs)


def grid_kwargs(show_grid: bool) -> dict:
    """
    alt.Axis properties that show or hide an axis grid in the theme's style (GRID_STYLE).
    `grid` is always written: on date or number axes Vega shows it by default, so hiding it
    has to be requested too.
    """
    kwargs = {"grid": show_grid}
    dash = grid_dash()
    if show_grid and dash:  # solid is Vega's default: no need to write it
        kwargs["gridDash"] = dash
    return kwargs
