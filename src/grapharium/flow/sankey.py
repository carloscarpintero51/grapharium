"""
Sankey: how a total is split when going from one step to another (source -> target, or a chain of
several steps). Each step is a column of nodes with a height proportional to their value; each flow
is a curved ribbon with a thickness proportional to its value.

Vega-Lite has no sankey layout: positions and shapes are computed in Python, on a canvas of
`width × height` px (like treemap_chart):

- Nodes: one step per column, from left to right. All the steps share the px/value scale (so the
  thickness of a ribbon is the same at both ends) and each column spreads its spare height among
  its gaps.
- Ribbons: `mark_area` with the top and bottom edges sampled on a horizontal Bézier curve (that of
  d3-sankey). The thickness is vertical, so it matches exactly the stretch of the node at each end.
- Order of the nodes ("auto"): barycenter, the classic heuristic to reduce crossings; each node is
  placed at the mean height (weighted by value) of the nodes it connects with, sweeping the steps
  forwards and backwards.

With width="container" the real width isn't known in Python: _CONTAINER_WIDTH is assumed and Vega
stretches the canvas to the width of the container (horizontally: the thicknesses don't change).
Streamlit can also change the height (st.altair_chart(..., height=...)) and the canvas stretches or
shrinks vertically: that's why whether the labels fit, and their separation, are decided in Vega
with the real height (`height` signal), not in pandas.

Layers, from bottom to top: ribbons (tooltip, hover and click), nodes (tooltip, hover and click),
name and value of each node (show_labels) and title of each step (show_step_titles).
"""

from collections.abc import Sequence
from typing import Literal

import altair as alt
import numpy as np
import pandas as pd

from grapharium.core import (
    NO_PADDING,
    ChartWidth,
    Palette,
    ValueFormat,
    add_params,
    build_tooltip,
    click_selection,
    escape_field,
    finalize,
    hover_selection,
)
from grapharium.core import theme

NodeOrder = Literal["auto", "value", "input"]
LinkColor = Literal["source", "target", "neutral"]
SelectionTarget = Literal["link", "node"]
_NODE_ORDERS = ("auto", "value", "input")
_LINK_COLORS = ("source", "target", "neutral")
_SELECTION_TARGETS = ("link", "node")

# Assumed width (px) with width="container": that of Streamlit's centered column
_CONTAINER_WIDTH = 700
# Points per edge of each ribbon: 32 give a smooth curve; with many ribbons it goes down (to 8,
# with monotone interpolation it still looks curved) to stay below Altair's row limit (5000,
# MaxRowsError in notebooks).
_SAMPLES, _MIN_SAMPLES, _MAX_ROWS = 32, 8, 4500
_SWEEPS = 8  # sweeps (there and back) of the "auto" order
_CHUNK = 512  # rows per block when counting crossings (bounds the memory)
_OTHER = "Other"  # node that groups what doesn't fit in max_nodes

# Text (px)
_LABEL_SIZE = 12
_LINE = 15  # height of a line of text
_PAD = 6  # separation between the node and its label
_TITLE_ROW = 24  # top strip for the titles of the steps

# Opacities of the visual feedback
_LINK_HIGHLIGHT = 0.7  # ribbon under the cursor (or of a node under the cursor)
_LINK_DIM = 0.12  # other ribbons while something is highlighted or selected
_NODE_DIM = 0.35  # nodes not selected with a click

# Names of the hover selections (see sankey_chart: they must be fixed)
_LINK_HOVER, _NODE_HOVER = "sankey_link_hover", "sankey_node_hover"

# Internal columns (prefixed so they don't clash with the user's). Those that arrive in the
# selection event (step, node, source_step, source, target_step, target) have readable names; the
# data of each layer is built here, so they can't clash.
_VALUE = "_gph_value"
_ID = "_gph_id"  # identifier of each node
_LINK = "_gph_link"  # identifier of each ribbon
_SRC, _TGT = "_gph_src", "_gph_tgt"  # id of the source and target nodes of each ribbon
_STEP_IDX = "_gph_step"  # index of the step (0 = the leftmost)
_RANK = "_gph_rank"  # position of the node within its step (0 = top)
_X0, _X1 = "_gph_x0", "_gph_x1"  # left and right edges (canvas px)
_Y0, _Y1 = "_gph_y0", "_gph_y1"  # top and bottom edges (canvas px)
_X = "_gph_x"  # x of each point of a ribbon
_SHARE = "_gph_share"  # node: share of the total of its step
_SHARE_SRC, _SHARE_TGT = "_gph_share_src", "_gph_share_tgt"  # ribbon: of the source / target
_COLOR = "_gph_color"  # name of the node that gives the ribbon its color
_LABEL_X = "_gph_label_x"  # edge of the node next to which the label goes
_ALIGN = "_gph_align"  # "left" (label to the right of the node) | "right"
_MID = "_gph_mid"  # vertical center of the node (the labels move away from it in real px)


def sankey_chart(
    df: pd.DataFrame,
    steps: Sequence[str] = ("source", "target"),
    value: str | None = "value",
    *,
    width: ChartWidth = "container",
    height: int = 400,
    title: str | None = None,
    value_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    tooltip_fields: list[str] | None = None,
    selection_name: str | None = None,
    selection_target: SelectionTarget = "link",
    node_order: NodeOrder = "auto",
    max_nodes: int | None = None,
    link_color: LinkColor = "source",
    link_opacity: float = 0.4,
    palette: Palette | None = None,
    show_labels: bool = True,
    show_values: bool = True,
    show_step_titles: bool = True,
    node_width: int = 12,
    node_gap: int = 10,
    corner_radius: int = 2,
) -> alt.LayerChart:
    """
    Sankey: flows of a total between the nodes of two or more steps (columns).

    It answers "where does each part of the total come from and where does it go?": migrations
    between regions, origins and destinations of flights, funnels, the path of each row through
    several categories (island -> species -> sex). Hovering over a ribbon highlights that flow;
    over a node, all its flows. No axes, no zoom/pan (the positions are not a data scale) and no
    value axis.

    Parameters
    ----------
    df : DataFrame with one row per flow (one column per step and the value) or per observation
        (value=None: rows are counted). It is not modified.
    steps : columns of the steps, from left to right (at least 2). The flow between two consecutive
        steps is the sum of `value` over the rows with that pair of categories, so with more than 2
        steps each row must be a complete path. The same name in two steps makes two different
        nodes with the same color (e.g. "Europe" as source and as target). Categories are shown as
        text.
    value : numeric column with the size of each flow. Repeated rows are added up; values <= 0 and
        rows with NaN (in the value or in some step) are dropped. None = each row is worth 1
        (count).
    width : "container" fits the container; an int sets the width in px. With "container" the
        layout is computed for 700 px and stretched to the real width.
    height : height in px (it includes the strip of the step titles).
    title : chart title (None = no title).
    value_title : name of the value in the tooltip. None = the name of the column (or "Count" with
        value=None).
    value_format : d3 format of the value in the tooltip and the labels.
    tooltip_fields : extra columns in the tooltip of the ribbons (the first value of each flow is
        taken).
    selection_name : name of the click selection. Use it with st.altair_chart(on_select="rerun");
        the event arrives as
        event.selection[selection_name] -> [{source_step, source, target_step, target}] (a ribbon)
        or [{step, node}] (a node), where *_step is the name of the column of the step. None = no
        selection.
    selection_target : what the click selects: "link" (a ribbon) or "node".
    node_order : order of the nodes within each step, from top to bottom. "auto" = reduces the
        crossings between ribbons; "value" = from largest to smallest; "input" = order of
        appearance in `df` (or that of the categories, if the column is categorical).
        "Other" (max_nodes) always goes at the end with "value" and "input".
    max_nodes : maximum number of nodes per step: those with the lowest value are grouped in an
        "Other" node (which counts as one). None = all of them. Recommended with hundreds of flows:
        besides being easier to read, each ribbon takes 8-32 rows of data and in notebooks Altair
        rejects more than 5000 (MaxRowsError).
    link_color : color of the ribbons: "source" (that of their source node), "target" (that of
        their target node) or "neutral" (gray; only the nodes have color).
    link_opacity : opacity of the ribbons at rest (0-1). When highlighted, the ribbon goes up to
        0.7 and the others go down.
    palette : colors of the nodes instead of the theme's categorical palette: a Vega scheme by name
        ("tableau10", "set2"...) or a list of CSS colors (cycling). One color per node name, the
        same in all the steps.
        A dict {node: color} sets the color of each node (the missing ones, in gray).
    show_labels : writes the name of each node next to it (on the right; in the last step, on the
        left), if it fits in its height plus the gap.
    show_values : with show_labels, also writes the value below the name, if the node is tall
        enough for two lines.
    show_step_titles : writes the name of the column of each step above it.
    node_width : width of the nodes (px).
    node_gap : minimum gap between nodes of the same step (px). If they don't all fit, it is
        reduced.
    corner_radius : radius of the corners of the nodes (px). 0 = square corners.
    """
    steps = list(steps)
    _validate(steps, selection_target, node_order, max_nodes, link_color, link_opacity,
              node_width, node_gap, corner_radius)
    theme.palette_scale(palette, diverging=False)  # validates the palette
    canvas_w = width if isinstance(width, int) else _CONTAINER_WIDTH
    top = _TITLE_ROW if show_step_titles else 0
    extra = [f for f in dict.fromkeys(tooltip_fields or []) if f not in (*steps, value)]

    rows, input_orders = _prepare(df, steps, value, max_nodes, extra)
    nodes, links = _graph(rows, steps, extra)
    _order_nodes(nodes, links, node_order, input_orders)
    _place_nodes(nodes, len(steps), canvas_w, top, height, node_width, node_gap)
    _place_links(nodes, links)
    _label_position(nodes, len(steps))
    ribbons = _ribbons(links, nodes, link_color)

    v_title = value_title or (value if value else "Count")
    # Fixed names: the opacity expressions name their stores and Streamlit renames the automatic
    # ones ("param_<hash>") without touching the text of the expressions
    link_hover = hover_selection(_LINK, nearest=False, name=_LINK_HOVER)
    node_hover = hover_selection(_ID, nearest=False, name=_NODE_HOVER)
    link_fields = ["source_step", "source", "target_step", "target"]
    click = click_selection(
        selection_name, link_fields if selection_target == "link" else ["step", "node"],
    )
    link_click = click if selection_target == "link" else None
    node_click = click if selection_target == "node" else None

    # Canvas in px: x from 0 to canvas_w; y from 0 (top) to height (bottom)
    x_scale = _canvas_scale(canvas_w)
    y_scale = _canvas_scale(height, reverse=True)
    color_domain = pd.unique(nodes.sort_values([_STEP_IDX, _RANK])["node"]).tolist()
    palette_kwargs = theme.palette_scale(palette, diverging=False, domain=color_domain)
    color_scale = alt.Scale(**{**palette_kwargs, "domain": color_domain or alt.Undefined})

    # 1. Ribbons: one area per flow (detail), with the thickness between _Y0 and _Y1
    if link_color == "neutral":
        link_fill = alt.value(theme.NEUTRAL)
    else:
        link_fill = alt.Color(f"{_COLOR}:N", scale=color_scale, legend=None)
    ribbon_layer = alt.Chart(ribbons).mark_area(interpolate="monotone").encode(
        x=alt.X(f"{_X}:Q", axis=None, scale=x_scale),
        y=alt.Y(f"{_Y0}:Q", axis=None, scale=y_scale),
        y2=alt.Y2(_Y1),
        detail=alt.Detail(f"{_LINK}:N"),
        color=link_fill,
        opacity=_link_opacity(link_hover, node_hover, link_click, node_click, link_opacity),
        tooltip=_link_tooltip(steps, v_title, value_format, extra),
    )
    layers = [add_params(ribbon_layer, link_hover, link_click)]

    # 2. Nodes
    node_opacity = (
        alt.when(_unselected(node_click)).then(alt.value(_NODE_DIM)).otherwise(alt.value(1))
        if node_click is not None else alt.value(1)
    )
    position = {
        "x": alt.X(f"{_X0}:Q", axis=None, scale=x_scale),
        "y": alt.Y(f"{_Y0}:Q", axis=None, scale=y_scale),
    }
    node_layer = alt.Chart(nodes).mark_rect(cornerRadius=corner_radius).encode(
        x2=alt.X2(_X1), y2=alt.Y2(_Y1),
        color=alt.Color("node:N", scale=color_scale, legend=None),
        opacity=node_opacity,
        tooltip=_node_tooltip(v_title, value_format),
        **position,
    )
    layers.append(add_params(node_layer, node_hover, node_click))

    # 3. Name and value next to the node. Mid tone: readable on light and dark backgrounds.
    if show_labels:
        # Available width in real px: half the space between two columns, so the labels of
        # neighboring columns don't overlap.
        between = (canvas_w - node_width) / max(len(steps) - 1, 1) - node_width
        limit = alt.ExprRef(
            f"max(0, (scale('x', {between}) - scale('x', 0)) / 2 - {_PAD})"
        )
        text = {
            "fontSize": _LABEL_SIZE, "color": theme.NEUTRAL, "baseline": "middle",
            "align": alt.ExprRef(f"datum['{_ALIGN}']"),
            "dx": alt.ExprRef(f"datum['{_ALIGN}'] == 'left' ? {_PAD} : {-_PAD}"),
            "limit": limit,
        }
        labels = alt.Chart(nodes).encode(
            x=alt.X(f"{_LABEL_X}:Q", axis=None, scale=x_scale),
            y=alt.Y(f"{_MID}:Q", axis=None, scale=y_scale),
            tooltip=_node_tooltip(v_title, value_format),
        )
        # Real height of the node (px): the canvas measures `height` px, the chart the height
        # signal
        node_h = f"(datum['{_Y1}'] - datum['{_Y0}']) * height / {max(height, 1)}"
        gap_h = f"{node_gap} * height / {max(height, 1)}"
        # The name, if the node plus its gap are as tall as one line; the value, if the node is
        # tall enough for two (then the name moves up by half a line)
        fits_name = f"{node_h} + {gap_h} >= {_LINE}"
        fits_value = f"{node_h} >= {2 * _LINE}" if show_values else "false"
        layers.append(
            labels.transform_filter(fits_name)
            .mark_text(fontWeight="bold", dy=alt.ExprRef(
                f"{fits_value} ? {-_LINE / 2} : 0"), **text)
            .encode(text=alt.Text("node:N"))
        )
        if show_values:
            layers.append(
                labels.transform_filter(fits_value)
                .mark_text(dy=_LINE / 2, **text)
                .encode(text=alt.Text(f"{_VALUE}:Q", format=value_format))
            )

    # 4. Title of each step, aligned with its column of nodes
    if show_step_titles:
        titles = _step_titles(steps, canvas_w, node_width)
        layers.append(
            alt.Chart(titles).mark_text(
                fontSize=_LABEL_SIZE, fontWeight="bold", color=theme.NEUTRAL,
                baseline="top", align=alt.ExprRef(f"datum['{_ALIGN}']"),
            ).encode(
                x=alt.X(f"{_X}:Q", axis=None, scale=x_scale),
                y=alt.Y(f"{_Y0}:Q", axis=None, scale=y_scale),
                text=alt.Text("step:N"),
            )
        )

    return finalize(alt.layer(*layers), width=width, height=height, title=title,
                    padding=NO_PADDING)


def _validate(
    steps: list[str],
    selection_target: str,
    node_order: str,
    max_nodes: int | None,
    link_color: str,
    link_opacity: float,
    node_width: float,
    node_gap: float,
    corner_radius: float,
) -> None:
    if len(steps) < 2:
        raise ValueError(f"steps needs at least 2 columns, got {steps!r}")
    if len(set(steps)) != len(steps):
        raise ValueError(f"steps must be different columns, got {steps!r}")
    if selection_target not in _SELECTION_TARGETS:
        raise ValueError(f"selection_target must be one of {list(_SELECTION_TARGETS)}, "
                         f"got {selection_target!r}")
    if node_order not in _NODE_ORDERS:
        raise ValueError(f"node_order must be one of {list(_NODE_ORDERS)}, got {node_order!r}")
    if link_color not in _LINK_COLORS:
        raise ValueError(f"link_color must be one of {list(_LINK_COLORS)}, got {link_color!r}")
    if max_nodes is not None and max_nodes < 1:
        raise ValueError(f"max_nodes must be >= 1 or None, got {max_nodes!r}")
    if not 0 <= link_opacity <= 1:
        raise ValueError(f"link_opacity must be between 0 and 1, got {link_opacity!r}")
    if node_width < 1:
        raise ValueError(f"node_width must be >= 1, got {node_width!r}")
    if node_gap < 0:
        raise ValueError(f"node_gap must be >= 0, got {node_gap!r}")
    if corner_radius < 0:
        raise ValueError(f"corner_radius must be >= 0, got {corner_radius!r}")


def _prepare(
    df: pd.DataFrame,
    steps: list[str],
    value: str | None,
    max_nodes: int | None,
    extra: list[str],
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Clean rows: steps as text, value > 0 in _VALUE, no NaN and with the nodes that don't fit in
    max_nodes grouped in "Other". Also returns the input order of each step (that of the categories
    if the column is categorical).
    """
    data = df[list(dict.fromkeys([*steps, *([value] if value else []), *extra]))].copy()
    data[_VALUE] = pd.to_numeric(data[value], errors="coerce") if value else 1.0
    data = data.dropna(subset=[*steps, _VALUE])
    data = data[data[_VALUE] > 0]

    input_orders = {}
    for step in steps:
        col = data[step]
        if isinstance(col.dtype, pd.CategoricalDtype):
            order = [str(c) for c in col.cat.categories]
        else:
            order = []
        data[step] = col.astype(str)
        input_orders[step] = list(dict.fromkeys([*order, *pd.unique(data[step])]))
        if max_nodes is not None:
            totals = data.groupby(step, sort=False)[_VALUE].sum()
            if len(totals) > max_nodes:
                keep = totals.sort_values(ascending=False, kind="stable").index[
                    :max_nodes - 1]
                data[step] = data[step].where(data[step].isin(keep), _OTHER)
                kept = set(keep)
                input_orders[step] = [n for n in input_orders[step] if n in kept]
                input_orders[step].append(_OTHER)
    return data.reset_index(drop=True), input_orders


def _graph(
    rows: pd.DataFrame, steps: list[str], extra: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Nodes (one per step and category, with the total that goes through it) and ribbons (one per
    pair of categories of consecutive steps, with the sum of the value and the first value of each
    extra tooltip column).
    """
    nodes = pd.concat(
        [
            rows.groupby(step, sort=False, as_index=False)[_VALUE].sum()
            .rename(columns={step: "node"}).assign(**{_STEP_IDX: i, "step": step})
            for i, step in enumerate(steps)
        ],
        ignore_index=True,
    )
    nodes[_ID] = range(len(nodes))
    node_id = {(s, n): i for s, n, i in zip(nodes[_STEP_IDX], nodes["node"], nodes[_ID])}

    parts = []
    for i, (a, b) in enumerate(zip(steps, steps[1:])):
        agg = {_VALUE: (_VALUE, "sum"), **{f: (f, "first") for f in extra}}
        part = rows.groupby([a, b], sort=False).agg(**agg).reset_index()
        part = part.rename(columns={a: "source", b: "target"})
        part[_SRC] = [node_id[(i, n)] for n in part["source"]]
        part[_TGT] = [node_id[(i + 1, n)] for n in part["target"]]
        parts.append(part.assign(source_step=a, target_step=b))
    links = pd.concat(parts, ignore_index=True)
    links[_LINK] = range(len(links))

    node_value = nodes.set_index(_ID)[_VALUE]
    links[_SHARE_SRC] = links[_VALUE] / links[_SRC].map(node_value)
    links[_SHARE_TGT] = links[_VALUE] / links[_TGT].map(node_value)
    step_total = nodes.groupby(_STEP_IDX)[_VALUE].transform("sum")
    nodes[_SHARE] = nodes[_VALUE] / step_total
    return nodes, links


def _order_nodes(
    nodes: pd.DataFrame,
    links: pd.DataFrame,
    node_order: str,
    input_orders: dict[str, list[str]],
) -> None:
    """Adds to `nodes` their position within the step (_RANK, 0 = top)."""
    if node_order == "input":
        position = {
            (step, name): i for step, order in input_orders.items()
            for i, name in enumerate(order)
        }
        key = [position[(s, n)] for s, n in zip(nodes["step"], nodes["node"])]
        nodes[_RANK] = pd.Series(key, index=nodes.index).groupby(nodes[_STEP_IDX]).rank(
            method="first").astype(int) - 1
        return

    # By value (desc.), with "Other" at the end; it is also the seed of "auto"
    is_other = (nodes["node"] == _OTHER).astype(int)
    seed = nodes.assign(_o=is_other).sort_values(
        [_STEP_IDX, "_o", _VALUE], ascending=[True, True, False], kind="stable",
    )
    nodes[_RANK] = seed.groupby(_STEP_IDX).cumcount().reindex(nodes.index)
    if node_order == "value" or links.empty:
        return

    # Sweeps there and back; the order with the fewest crossings wins (it can be the seed)
    n_steps = int(nodes[_STEP_IDX].max()) + 1
    best, best_rank = _crossings(nodes, links), nodes[_RANK].copy()
    for _ in range(_SWEEPS):
        for i in range(1, n_steps):
            _barycenter(nodes, links, step=i, by=_SRC, own=_TGT)
        for i in range(n_steps - 2, -1, -1):
            _barycenter(nodes, links, step=i, by=_TGT, own=_SRC)
        score = _crossings(nodes, links)
        if score < best:
            best, best_rank = score, nodes[_RANK].copy()
    nodes[_RANK] = best_rank


def _crossings(nodes: pd.DataFrame, links: pd.DataFrame) -> float:
    """
    Crossings between ribbons, weighted by the product of their values: two ribbons between the
    same steps cross if the order of their sources and that of their targets are opposite. It
    measures the quality of an order of nodes.
    """
    rank = nodes.set_index(_ID)[_RANK]
    total = 0.0
    for _, group in links.groupby(links[_SRC].map(nodes.set_index(_ID)[_STEP_IDX])):
        src = group[_SRC].map(rank).to_numpy()
        tgt = group[_TGT].map(rank).to_numpy()
        w = group[_VALUE].to_numpy(dtype=float)
        for start in range(0, len(w), _CHUNK):  # in blocks: the matrix is n × n
            part = slice(start, start + _CHUNK)
            crossed = (src[part, None] < src[None, :]) & (tgt[part, None] > tgt[None, :])
            total += float(w[part] @ crossed @ w)
    return total


def _barycenter(
    nodes: pd.DataFrame, links: pd.DataFrame, step: int, by: str, own: str,
) -> None:
    """
    Reorders the nodes of step `step` by the mean height (weighted by value) of the nodes of the
    neighboring step they connect to (`by`). The height is the center of the node in the
    accumulated total of its step, without gaps. Ties: the current order is kept.
    """
    center = _centers(nodes)
    step_links = links[links[own].map(nodes.set_index(_ID)[_STEP_IDX]) == step]
    weight = step_links[_VALUE]
    bary = (step_links[by].map(center) * weight).groupby(step_links[own]).sum() / \
        weight.groupby(step_links[own]).sum()
    in_step = nodes[_STEP_IDX] == step
    ids = nodes.loc[in_step, _ID]
    key = ids.map(bary).fillna(ids.map(center))  # without ribbons: it stays where it is
    order = pd.DataFrame({"key": key, "rank": nodes.loc[in_step, _RANK]})
    nodes.loc[in_step, _RANK] = (
        order.sort_values(["key", "rank"], kind="stable").assign(new=range(len(order)))
        ["new"].reindex(order.index)
    )


def _centers(nodes: pd.DataFrame) -> pd.Series:
    """Center of each node (by id) as a fraction of the accumulated total of its step."""
    ordered = nodes.sort_values([_STEP_IDX, _RANK])
    total = ordered.groupby(_STEP_IDX)[_VALUE].transform("sum")
    end = ordered.groupby(_STEP_IDX)[_VALUE].cumsum()
    return pd.Series(((end - ordered[_VALUE] / 2) / total).to_numpy(), index=ordered[_ID])


def _place_nodes(
    nodes: pd.DataFrame,
    n_steps: int,
    canvas_w: float,
    top: float,
    height: float,
    node_width: float,
    node_gap: float,
) -> None:
    """
    Adds to `nodes` their edges on the canvas. A common px/value scale (that of the step that
    leaves the least room) and in each step the spare height is spread among the gaps (a step with
    a single node centers it).
    """
    for col in (_X0, _X1, _Y0, _Y1):
        nodes[col] = 0.0
    if nodes.empty:
        return
    avail = max(height - top, 1.0)
    step_x = (canvas_w - node_width) / (n_steps - 1)
    stats = nodes.groupby(_STEP_IDX)[_VALUE].agg(["sum", "size"])
    # Minimum gap per step: node_gap, or less if the gaps would take up half the height
    gaps = np.minimum(node_gap, 0.5 * avail / np.maximum(stats["size"] - 1, 1))
    ky = ((avail - gaps * (stats["size"] - 1)) / stats["sum"]).min()

    for step, group in nodes.sort_values(_RANK).groupby(_STEP_IDX):
        heights = group[_VALUE] * ky
        spare = avail - heights.sum()
        n = len(group)
        gap = spare / (n - 1) if n > 1 else 0.0
        start = top + (0.0 if n > 1 else spare / 2)
        y0 = start + (heights.cumsum() - heights) + gap * np.arange(n)
        nodes.loc[group.index, _Y0] = y0
        nodes.loc[group.index, _Y1] = y0 + heights
        nodes.loc[group.index, _X0] = step * step_x
        nodes.loc[group.index, _X1] = step * step_x + node_width


def _place_links(nodes: pd.DataFrame, links: pd.DataFrame) -> None:
    """
    Adds to `links` the stretch of each ribbon at its source node (_Y0 of the exit) and at its
    target node. Within a node, the ribbons are stacked in the order of their nodes at the other
    end, so they don't cross each other when leaving or entering.
    """
    for col in ("_gph_sy", "_gph_ty", "_gph_thick"):
        links[col] = 0.0
    if links.empty:
        return
    by_id = nodes.set_index(_ID)
    height = by_id[_Y1] - by_id[_Y0]
    ky = (height / by_id[_VALUE]).replace([np.inf], 0).fillna(0)
    links["_gph_thick"] = links[_VALUE] * links[_SRC].map(ky)
    for own, other, col in ((_SRC, _TGT, "_gph_sy"), (_TGT, _SRC, "_gph_ty")):
        order = links.assign(_r=links[other].map(by_id[_RANK])).sort_values(
            [own, "_r"], kind="stable")
        offset = order.groupby(own)["_gph_thick"].cumsum() - order["_gph_thick"]
        links.loc[order.index, col] = order[own].map(by_id[_Y0]) + offset


def _ribbons(links: pd.DataFrame, nodes: pd.DataFrame, link_color: str) -> pd.DataFrame:
    """
    Points of each ribbon: from 8 to 32 per flow (depending on how many there are) on d3-sankey's
    horizontal Bézier (control points halfway). At t: x advances with t³ + 1.5·t·(1 - t) and the
    height with 3t² - 2t³ (horizontal exit and arrival). Thick ribbons go first so the thin ones
    stay on top and can be pointed at.
    """
    by_id = nodes.set_index(_ID)
    links = links.sort_values("_gph_thick", ascending=False, kind="stable")
    links[_COLOR] = links["target" if link_color == "target" else "source"]
    samples = int(np.clip(_MAX_ROWS // max(len(links), 1), _MIN_SAMPLES, _SAMPLES))
    t = np.linspace(0, 1, samples)
    fx = t**3 + 1.5 * t * (1 - t)
    fy = 3 * t**2 - 2 * t**3

    out = links.loc[links.index.repeat(samples)].reset_index(drop=True)
    tiled = np.tile(np.arange(samples), len(links))
    x0 = out[_SRC].map(by_id[_X1]).to_numpy(dtype=float)
    x1 = out[_TGT].map(by_id[_X0]).to_numpy(dtype=float)
    sy, ty = out["_gph_sy"].to_numpy(dtype=float), out["_gph_ty"].to_numpy(dtype=float)
    out[_X] = x0 + (x1 - x0) * fx[tiled]
    out[_Y0] = sy + (ty - sy) * fy[tiled]
    out[_Y1] = out[_Y0] + out["_gph_thick"]
    return out.drop(columns=["_gph_sy", "_gph_ty", "_gph_thick"])


def _label_position(nodes: pd.DataFrame, n_steps: int) -> None:
    """
    Position of the labels: to the right of the node (in the last step, to the left) and centered
    on its height. Whether they fit is decided in Vega, with the real height.
    """
    last = nodes[_STEP_IDX] == n_steps - 1
    nodes[_ALIGN] = np.where(last, "right", "left")
    nodes[_LABEL_X] = nodes[_X0].where(last, nodes[_X1])
    nodes[_MID] = (nodes[_Y0] + nodes[_Y1]) / 2


def _step_titles(steps: list[str], canvas_w: float, node_width: float) -> pd.DataFrame:
    """One title per step: the first one aligned to the left, the last one to the right and those
    in between centered over their column."""
    n = len(steps)
    step_x = (canvas_w - node_width) / (n - 1)
    rows = []
    for i, step in enumerate(steps):
        if i == 0:
            x, align = 0.0, "left"
        elif i == n - 1:
            x, align = float(canvas_w), "right"
        else:
            x, align = i * step_x + node_width / 2, "center"
        rows.append({"step": step, _X: x, _Y0: 0.0, _ALIGN: align})
    return pd.DataFrame(rows)


def _canvas_scale(size: float, reverse: bool = False) -> alt.Scale:
    """Linear scale of the canvas: from 0 to `size` px, without rounding or forcing 0."""
    return alt.Scale(domain=[0, max(size, 1)], nice=False, zero=False, reverse=reverse)


def _store(param: alt.Parameter) -> str:
    """Name of the dataset where Vega-Lite stores what is selected by `param`."""
    return f"{param.name}_store"


def _has_selection(param: alt.Parameter | None) -> str:
    """Expression: something is selected in `param` (false if there is no parameter)."""
    return f"length(data('{_store(param)}')) > 0" if param is not None else "false"


def _in_selection(param: alt.Parameter | None, datum: str) -> str:
    """
    Expression: `datum` (a datum or an object such as {'_gph_id': datum._gph_src}) is in what is
    selected by `param`. It allows comparing a ribbon with the node under the cursor, which
    Altair's conditions (which compare the datum itself) can't do.
    """
    if param is None:
        return "false"
    return f"({_has_selection(param)} && vlSelectionTest('{_store(param)}', {datum}))"


def _unselected(param: alt.Parameter | None) -> str:
    """Expression: there is a click selection and the datum is not in it."""
    return f"({_has_selection(param)} && !{_in_selection(param, 'datum')})"


def _link_opacity(
    link_hover: alt.Parameter,
    node_hover: alt.Parameter,
    link_click: alt.Parameter | None,
    node_click: alt.Parameter | None,
    resting: float,
) -> dict:
    """
    Opacity of the ribbons: highlighted under the cursor or selected with a click (itself or one of
    its nodes); dimmed while something else is highlighted or selected; otherwise, the one at rest.
    """
    src_node = "{'step': datum['source_step'], 'node': datum['source']}"
    tgt_node = "{'step': datum['target_step'], 'node': datum['target']}"
    highlighted = " || ".join([
        _in_selection(link_hover, "datum"),
        _in_selection(link_click, "datum"),
        _in_selection(node_hover, f"{{'{_ID}': datum['{_SRC}']}}"),
        _in_selection(node_hover, f"{{'{_ID}': datum['{_TGT}']}}"),
        _in_selection(node_click, src_node),
        _in_selection(node_click, tgt_node),
    ])
    dimmed = " || ".join([
        _has_selection(link_hover), _has_selection(node_hover),
        _has_selection(link_click), _has_selection(node_click),
    ])
    return (
        alt.when(highlighted).then(alt.value(_LINK_HIGHLIGHT))
        .when(dimmed).then(alt.value(_LINK_DIM))
        .otherwise(alt.value(resting))
    )


def _link_tooltip(
    steps: list[str], value_title: str, value_format: str, extra: list[str],
) -> list[alt.Tooltip]:
    """Source, target, value and its share of the source node and of the target node."""
    two = len(steps) == 2
    tooltip = [
        alt.Tooltip("source:N", title=steps[0] if two else "Source"),
        alt.Tooltip("target:N", title=steps[1] if two else "Target"),
    ]
    if not two:
        tooltip.insert(0, alt.Tooltip("source_step:N", title="From step"))
    tooltip += [
        alt.Tooltip(f"{_VALUE}:Q", title=value_title, format=value_format),
        alt.Tooltip(f"{_SHARE_SRC}:Q", title="Share of source", format=".1%"),
        alt.Tooltip(f"{_SHARE_TGT}:Q", title="Share of target", format=".1%"),
    ]
    return build_tooltip(tooltip, [escape_field(f) for f in extra])


def _node_tooltip(value_title: str, value_format: str) -> list[alt.Tooltip]:
    """Step, node, total that goes through it and its share of the total of the step."""
    return [
        alt.Tooltip("step:N", title="Step"),
        alt.Tooltip("node:N", title="Node"),
        alt.Tooltip(f"{_VALUE}:Q", title=value_title, format=value_format),
        alt.Tooltip(f"{_SHARE}:Q", title="Share of step", format=".1%"),
    ]
