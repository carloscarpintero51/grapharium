"""
Donut: how a total is split among categories, as a ring of slices with rounded ends, gaps
between them and an optional measure at the center.

The radius, the thickness of the ring and the gap between slices are computed with Vega
expressions from the width and height of the chart, so the ring adapts to the container
(and to the room left by the legend) without knowing its size in Python.
"""

import warnings

import altair as alt
import pandas as pd

from grapharium.core import (
    ChartWidth,
    Palette,
    ValueFormat,
    add_params,
    approx_text_len,
    build_tooltip,
    click_selection,
    finalize,
    hover_selection,
)
from grapharium.core import theme
from grapharium.core.legend import (
    LegendPosition,
    center_legend,
    check_legend_position,
    is_horizontal,
    legend_columns,
)
from grapharium.core.theme import palette_scale
from grapharium.distribution import _bars as b

# Internal columns (prefixed so they don't clash with the user's)
_SHARE = "_gph_share"  # share of each slice in the total
_T0, _T1 = "_gph_t0", "_gph_t1"  # start and end of each slice (fraction of the turn)
_CENTER = "_gph_center"  # center value
_CENTER_LABEL = "_gph_center_label"  # text below the center value

# Legend next to the ring (px). Vega decides its real size; here it is estimated to center
# the ring + legend block (an error of a few px only shifts it slightly).
_LEGEND_GAP = 24  # between the ring and the legend
_LEGEND_LABEL_LIMIT = 160  # maximum width of the labels (they are cut with "…")
_LEGEND_SYMBOL = 18  # symbol + separation from the text
_LEGEND_CHAR = 7  # average width of a character at 12 px
_LEGEND_ROW = 16  # height of each row
_LEGEND_TITLE = 18  # height of the title (if any)


def donut_chart(
    df: pd.DataFrame,
    x: str = "category",
    y: str = "value",
    *,
    width: ChartWidth = "container",
    height: int = 300,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    percent_format: str = ".1%",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    center_value: float | str | None = None,
    center_label: str | None = None,
    center_format: ValueFormat | str | None = None,
    show_legend: bool = True,
    legend_position: LegendPosition = "right",
    legend_highlight: bool = True,
    max_slices: int | None = None,
    other_label: str = "Other",
    thickness: float = 0.15,
    gap: float = 4,
    rounded: bool = True,
    palette: Palette | None = None,
    reverse_palette: bool = False,
) -> alt.LayerChart:
    """
    Donut: a ring divided into slices, one per category, proportional to their value.

    It answers how a total is split among categories. Hovering over a slice highlights it and
    the tooltip shows its value and its percentage of the total. No zoom/pan and no value axis
    (there are no Cartesian scales), so it doesn't expose `axis_format`, `show_value_axis` or
    `show_grid` either.

    Parameters
    ----------
    df : DataFrame with one row per category. It is not modified.
    x : column with the categories (one slice and one color per value). The order of the
        slices (clockwise from the top) and of the legend is the order of appearance in `df`:
        to sort them from largest to smallest, sort `df` first.
    y : numeric column (integers or decimals) with the size of each slice. Repeated rows (same
        category) are added up. NaN and zeros are dropped (they have no slice); so are
        negatives, with a warning: they don't fit in a donut.
    width : "container" fits the container; an int sets the width in px. The ring takes the
        shortest side of the area left by the legend.
    height : height in px.
    title : chart title (None = no title).
    x_title : title of the legend and name of the category in the tooltip. None = legend
        without a title and the category is named after the `x` column in the tooltip.
    y_title : name of the value in the tooltip. None = the name of the `y` column.
    value_format : d3 format of the values in the tooltip.
    percent_format : d3 format of the percentage of the total in the tooltip.
    tooltip_fields : extra columns in the tooltip (the first value of each category is taken;
        the "Other" slice of `max_slices` has none).
    selection_name : name of the click selection (per slice, field `x`). Use it with
        st.altair_chart(on_select="rerun"); the event arrives as
        event.selection[selection_name] -> [{x: value}]. None = no selection.
    center_value : measure written in large text at the center of the ring. It doesn't come
        from `df`: it is passed already computed (e.g. the total, or any KPI). A number is
        formatted with `center_format`; a text is written as is. None = empty center.
    center_label : small text below `center_value` (e.g. "Total"). It can be used on its own,
        without `center_value`.
    center_format : d3 format of `center_value` when it is a number. None = the same as
        `value_format`.
    show_legend : shows the legend next to the ring.
    legend_position : side of the ring for the legend: "right" (default), "left", "top" or
        "bottom". At the top and bottom it is centered and wraps into several rows if it doesn't
        fit.
    legend_highlight : clicking the legend highlights that category and dims the others
        (shift+click for several; double click clears). Only with `show_legend`.
    max_slices : maximum number of slices. If there are more categories, the max_slices - 1
        largest ones are kept (in their order) and the rest are added up in a final
        `other_label` slice. Useful because the categorical palette has 8 colors. None = all
        of them.
    other_label : name of the slice that groups the rest with `max_slices`.
    thickness : thickness of the ring as a fraction of the radius (0 < thickness <= 1; 1 = pie
        chart, no hole).
    gap : gap between slices, in px (0 = no gap).
    rounded : rounds the ends of each slice (True, the default) or leaves them straight
        (False).
    palette : custom colors instead of the theme's categorical palette: a Vega scheme by name
        ("tableau10", "set2", "dark2"...) or a list of CSS colors, one per slice in the order
        of `x` (cycling if there are more). A custom palette looks the same in Streamlit's
        light and dark modes. None = the theme's (in Streamlit, the one in config.toml).
        A dict {category: color} sets the color of each category, whatever their order (the
        missing ones, in gray; only with a categorical scale).
    reverse_palette : reverses the order of the colors (of the custom palette or the
        theme's).
    """
    check_legend_position("donut_chart", legend_position)
    palette_scale(palette, diverging=False)  # validates the palette before preparing data
    if not 0 < thickness <= 1:
        raise ValueError(f"thickness must be in (0, 1], got {thickness!r}")
    if max_slices is not None and max_slices < 1:
        raise ValueError(f"max_slices must be >= 1, got {max_slices!r}")

    data, order = _prepare_slices(df, x, y, max_slices, other_label)
    palette_kwargs = palette_scale(palette, diverging=False, reverse=reverse_palette,
                                   domain=order)
    if tooltip_fields:
        data = b.merge_tooltip_fields(data, df, x, tooltip_fields, date_format="%Y-%m-%d")

    hover = hover_selection(x, nearest=False)  # nearest doesn't apply to arcs
    click = click_selection(selection_name, x)
    legend = (
        alt.selection_point(fields=[x], bind="legend")
        if show_legend and legend_highlight else None
    )

    tooltip = build_tooltip([
        alt.Tooltip(f"{x}:N", title=x_title or x),
        alt.Tooltip(f"{y}:Q", title=y_title or y, format=value_format),
        alt.Tooltip(f"{_SHARE}:Q", title="Share", format=percent_format),
    ], tooltip_fields)

    geo = _geometry(order, x_title, legend_position if show_legend else None)
    inner = f"({geo['radius']} * {1 - thickness})"
    arcs = alt.Chart(data).mark_arc(
        x=alt.ExprRef(geo["cx"]),
        y=alt.ExprRef("height / 2"),
        radius=alt.ExprRef(geo["radius"]),
        innerRadius=alt.ExprRef(inner),
        # d3 limits the radius of the corners to half the thickness: a large value gives
        # semicircular ends at any size
        cornerRadius=999 if rounded else 0,
        # padAngle is measured at d3's radius sqrt(r0² + r1²): it is divided so the gap is `gap` px
        padAngle=alt.ExprRef(f"{gap} / sqrt(pow({geo['radius']}, 2) + pow({inner}, 2))"),
    ).encode(
        theta=alt.Theta(f"{_T0}:Q", scale=alt.Scale(domain=[0, 1]), stack=None),
        theta2=f"{_T1}:Q",
        color=alt.Color(f"{x}:N", sort=order, title=x_title, legend=geo["legend"],
                        scale=alt.Scale(**palette_kwargs) if palette_kwargs
                        else alt.Undefined),
        opacity=b.bar_opacity(hover, click, legend),
        tooltip=tooltip,
    )
    layers = [add_params(arcs, hover, click, legend)]
    layers += _center_layers(center_value, center_label, center_format or value_format,
                             thickness, geo)

    chart = finalize(alt.layer(*layers), width=width, height=height, title=title)
    centered = show_legend and is_horizontal(legend_position)
    return center_legend(chart) if centered else chart


def _prepare_slices(
    df: pd.DataFrame, x: str, y: str, max_slices: int | None, other_label: str,
) -> tuple[pd.DataFrame, list]:
    """
    One row per category (as text) with its value, its share of the total and the start/end
    of its slice in the turn, in order of appearance. Drops NaN, zeros and negatives (with a
    warning), adds up repeated ones and groups the rest with max_slices.
    """
    data = df[[x, y]].copy()
    data[y] = pd.to_numeric(data[y], errors="coerce")
    data = data.dropna()
    if (data[y] < 0).any():
        warnings.warn("donut_chart: negative values are dropped.", stacklevel=3)
    data = data[data[y] > 0]
    data[x] = data[x].astype(str)
    data = data.groupby(x, sort=False, as_index=False)[y].sum()

    if max_slices is not None and len(data) > max_slices:
        keep = data[y].rank(ascending=False, method="first") <= max_slices - 1
        other = pd.DataFrame({x: [other_label], y: [data.loc[~keep, y].sum()]})
        data = pd.concat([data[keep], other], ignore_index=True)
        data = data.groupby(x, sort=False, as_index=False)[y].sum()  # in case it already existed

    total = data[y].sum()
    data[_SHARE] = data[y] / total if total > 0 else 0.0
    data[_T1] = data[_SHARE].cumsum()
    data[_T0] = data[_T1] - data[_SHARE]
    return data.reset_index(drop=True), data[x].tolist()


def _geometry(
    order: list, legend_title: str | None, position: LegendPosition | None,
) -> dict:
    """
    Vega expressions to place the ring and the legend according to the size of the view
    (position=None: no legend):

    radius : outer radius. It takes the height, or the width left by a legend at a side. At the top
        and bottom Vega makes room for the legend: `height` is what is left.
    cx : horizontal center of the ring. Ring + legend are centered as a block, so in a wide
        container the legend stays next to the ring and not at the edge.
    legend : the legend (alt.Legend): at a side of the ring and vertically centered, or at the top
        or bottom (centered with center_legend); None if it isn't shown.
    """
    if position is None or is_horizontal(position):
        radius = "max(1, min(width, height) / 2)"
        legend = None if position is None else alt.Legend(
            orient=position, symbolType="circle", labelLimit=_LEGEND_LABEL_LIMIT,
            columns=legend_columns([str(c) for c in order], _LEGEND_CHAR, _LEGEND_SYMBOL,
                                   _LEGEND_LABEL_LIMIT),
        )
        return {"radius": f"({radius})", "cx": "(width / 2)", "legend": legend}

    longest = max([len(str(c)) for c in order] + [len(legend_title or "")], default=0)
    legend_w = _LEGEND_SYMBOL + min(longest * _LEGEND_CHAR, _LEGEND_LABEL_LIMIT)
    legend_h = len(order) * _LEGEND_ROW + (_LEGEND_TITLE if legend_title else 0)
    side = legend_w + _LEGEND_GAP  # width taken by the legend next to the ring

    radius = f"(max(1, min(height, width - {side}) / 2))"
    margin = f"max(0, width - 2 * {radius} - {side}) / 2"  # on each side of ring + legend
    if position == "left":
        cx = f"({margin} + {side} + {radius})"
        legend_x = margin
    else:
        cx = f"({margin} + {radius})"
        legend_x = f"{cx} + {radius} + {_LEGEND_GAP}"
    legend = alt.Legend(
        orient="none",
        legendX=alt.ExprRef(legend_x),
        legendY=alt.ExprRef(f"max(0, height / 2 - {legend_h / 2})"),
        symbolType="circle",
        labelLimit=_LEGEND_LABEL_LIMIT,
    )
    return {"radius": radius, "cx": cx, "legend": legend}


def _center_layers(
    value: float | str | None, label: str | None, fmt: str, thickness: float, geo: dict,
) -> list[alt.Chart]:
    """
    Center text: the value in large text and the label below, centered in the view.

    The font size scales with the radius and shrinks if the value is long, so it fits in the
    hole. With thickness=1 (pie) there is no hole: the text is written on top anyway.
    """
    if value is None and not label:
        return []

    is_number = value is not None and not isinstance(value, str)
    n_chars = (approx_text_len(float(value), fmt) if is_number
               else len(str(value)) if value is not None else 0)
    hole = max(1 - thickness, 0.5)  # usable diameter of the hole (fraction of the diameter)
    # ~0.6 em of width per character; the value takes at most ~80% of the hole
    value_k = min(0.36, 1.6 * hole / (0.6 * max(n_chars, 1)))
    value_size = f"({geo['radius']} * {value_k:.4f})"
    label_size = f"max(10, {geo['radius']} * 0.11)"

    data = pd.DataFrame({_CENTER: [value], _CENTER_LABEL: [label or ""]})
    base = alt.Chart(data)
    center_x = alt.ExprRef(geo["cx"])
    layers = []
    if value is not None:
        # With a label, the value moves up by half a label so the block is centered
        dy = f" - {label_size} * 0.6" if label else ""
        text = (alt.Text(f"{_CENTER}:Q", format=fmt) if is_number
                else alt.Text(f"{_CENTER}:N"))
        layers.append(
            base.mark_text(
                x=center_x, y=alt.ExprRef(f"height / 2{dy}"), baseline="middle",
                fontSize=alt.ExprRef(value_size), fontWeight="bold", color=theme.NEUTRAL,
            ).encode(text=text)
        )
    if label:
        offset = f" + {value_size} * 0.55 + 2" if value is not None else ""
        layers.append(
            base.mark_text(
                x=center_x, y=alt.ExprRef(f"height / 2{offset}"), baseline="middle",
                fontSize=alt.ExprRef(label_size), color=theme.NEUTRAL,
            ).encode(text=alt.Text(f"{_CENTER_LABEL}:N"))
        )
    return layers
