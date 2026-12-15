"""
Shared interactivity: hover, click (Streamlit events), zoom/pan and tooltips.

Vega-Lite's rule: each parameter (selection) is added to ONE layer only; adding it to
several gives a duplicate parameter error. In the other layers it is used inside a
condition (alt.condition / alt.when).
"""

import json
import math
import re

import altair as alt

from grapharium.core import theme


HOVER_OFF = "pointerover[false]"  # event of the turned-off hover: it never fires


def hover_selection(
    field: str | list[str], nearest: bool = True, name: str | None = None,
) -> alt.Parameter:
    """
    Selection of the point closest to the cursor (like st.line_chart).

    field : column that identifies the element, or a list of columns if more than one is
        needed (e.g. a heatmap cell = its x and its y).

    nearest=True adds a voronoi over the layer, so the tooltip shows on the closest point and
    not only when the cursor is right on top of it. Vega-Lite only supports it on point-like
    marks; on bars or rectangles use nearest=False.

    name : fixed name of the parameter. None = Altair's automatic one ("param_<hash>"), which
        Streamlit renames ("param_1"...) to keep the spec stable. If a hand-written expression
        names the parameter (e.g. data('<name>_store')), a fixed name is needed: Streamlit
        doesn't rewrite the names inside expressions.

    With hover turned off (theme.set_hover(False)) the parameter still exists, so that the
    conditions and layers that name it stay valid, but it listens to an event that never fires
    ("pointerover[false]", like the "click[false]" of legend_selection): nothing is ever
    selected. The voronoi of nearest stays, so the tooltip still shows on the closest point.
    """
    kwargs = {"name": name} if name else {}
    on = "pointerover" if theme.HOVER_ENABLED else HOVER_OFF
    return alt.selection_point(
        fields=_as_list(field), on=on, nearest=nearest, empty=False,
        clear="pointerout", **kwargs,
    )


def click_selection(
    name: str | None, field: str | list[str], nearest: bool = False,
    radius: float | None = None,
) -> alt.Parameter | None:
    """
    Click selection for st.altair_chart(on_select="rerun").

    The event comes back as event.selection[name] -> [{field: value}]. fields=[field] makes it
    return the value of the column instead of an internal _vgsid_. name=None -> no selection
    (returns None). With a list of columns, the event has one key per column:
    [{x: value, y: value}].

    How it is released (in every chart, even when the marks fill the canvas as in a treemap
    or a heatmap; double click doesn't work in Streamlit, because the first click already
    triggers a rerun):

    - a click on the only selected item releases it (shift+click adds or removes several);
    - a click outside the data (the background, the axes, the titles, the margins) clears the
      selection. A click on the legend doesn't touch it.

    nearest=True: the click picks the closest element (like hover_selection). It is needed if
    the layer also has a hover with nearest: the voronoi is on top, and a selection without
    nearest can't read the voronoi's datum. The voronoi covers the whole data area, so inside
    it there is no empty space that clears the selection.

    radius : with nearest, the click only picks if it lands less than `radius` px from the
        closest point; a click farther away clears the selection. For charts whose marks are
        the click target (points, bubbles, routes with dense points; see click_radius).
        None = no limit (x-based charts, whose voronoi cells are strips).
    """
    if not name:
        return None
    fields = _as_list(field)
    if nearest and radius is not None:
        near = _near_click(radius)
        on, clear = f"click[{near}]", f"click[!({near})]"
    else:
        # Vega-Lite listens to `on` only inside the data area and to `clear` in the whole chart:
        # without this clear, a click on the axes or the margins would do nothing
        on = f"click[!({_OFF_DATA}) && !({_ON_LEGEND})]"
        clear = f"click[{_OFF_DATA}], dblclick"
    return alt.selection_point(
        name=name, fields=fields, toggle=_toggle_same(name, fields), on=on, clear=clear,
        **({"nearest": True} if nearest else {}),
    )


def click_radius(area: float, margin: float = 10) -> float:
    """Click radius (click_selection) for marks of `area` px²: their radius plus a margin, so
    that a click anywhere on the mark picks it."""
    return round(math.sqrt(max(area, 0) / math.pi) + margin, 1)


# The clicked element: with nearest, the voronoi cell carries the point in datum
_CLICKED = "(event.item && event.item.isVoronoi === true ? datum.datum : datum)"


# Click outside the data: no element underneath, a group (the background), an axis or a
# title. The legend is separate: it has its own selection and must not clear this one.
_OFF_DATA = (
    "!event.item || indexof(event.item.mark.role || '', 'legend') < 0 && ("
    "event.item.mark.marktype === 'group' "
    "|| indexof(event.item.mark.role || '', 'axis') >= 0 "
    "|| indexof(event.item.mark.role || '', 'title') >= 0)"
)


def _toggle_same(name: str, fields: list[str]) -> str:
    """
    `toggle` expression: toggles (removes) instead of replacing with shift, or when the
    clicked item is the only selected one. Compares as text: a date value is a different Date
    on every read. `name` is hardcoded in the text (data('<name>_store')): Streamlit only
    renames automatic parameters, and selection_name isn't one.
    """
    store = f"data({json.dumps(name + '_store')})"
    same = " && ".join(
        f"toString({_CLICKED}[{json.dumps(_unescape(f))}]) === "
        f"toString({store}[0].values[{i}])"
        for i, f in enumerate(fields)
    )
    return f"event.shiftKey || (length({store}) == 1 && {same})"


_BACKSLASH = chr(92)  # the escape of core.escape_field


def _unescape(field: str) -> str:
    """Plain column name (undoes core.escape_field), to read it from the datum."""
    return re.sub(re.escape(_BACKSLASH) + "(.)", lambda m: m.group(1), field)


def _near_click(radius: float) -> str:
    """
    Vega event filter: the click lands on a voronoi cell (nearest) less than `radius` px from
    its point. The cell carries the point in event.item.datum (its x and y in px within the
    group, the same system as the pointer's x() / y()).
    """
    return ("event.item && event.item.isVoronoi === true && event.item.datum && "
            "sqrt(pow(x() - event.item.datum.x, 2) + pow(y() - event.item.datum.y, 2))"
            f" <= {radius:g}")


def _as_list(field: str | list[str]) -> list[str]:
    """One column or several, always as a list (what Vega-Lite's `fields` expects)."""
    return [field] if isinstance(field, str) else list(field)


def legend_selection(field: str, name: str, multi: bool = True) -> alt.Parameter:
    """
    Legend highlighting: a click on a series leaves only that one highlighted (the others are
    dimmed with alt.when(param)); a click on another replaces it; a second click on the same
    one releases it. Shift+click adds several. A click on an empty space (the background, the
    gap between legend entries, the axes) or a double click clears everything; a click on a
    figure with data (a box, a bar) doesn't.

    field : column of the legend (the one in the color encoding).
    name : fixed name of the parameter (e.g. "gph_boxplot_legend"). It is needed because the
        toggle names it inside an expression (data('<name>_store')) and Streamlit renames
        automatic parameters ("param_<hash>") but not the text of the expressions: with an
        automatic name the chart would come out empty in Streamlit.
    multi : shift+click adds several series. False = always a single one (shift+click replaces
        like a normal click); e.g. the treemap's zoom, which only has the layout of each group
        computed separately.

    Vega-Lite merges the legends of all layers and keeps that of the FIRST layer with color:
    the parameter must go on that layer (core.add_params). On another one, the legend is drawn
    but doesn't respond to clicks, and to_dict() doesn't detect it.
    """
    # Toggles (adds or removes) instead of replacing: with shift, or on the only series already
    # selected. `datum` is the legend entry under the cursor (its value).
    store = f"data('{name}_store')"
    toggle = f"length({store}) == 1 && {store}[0].values[0] === datum.value"
    if multi:
        toggle = f"event.shiftKey || ({toggle})"
    # - bind: the legend only listens to clicks on the legend itself. By default it listens to
    #   every click on the chart, and a click on any figure with data applied the last selected
    #   value again (the series was highlighted once more without touching the legend).
    # - on: an event that never happens. Vega-Lite only accepts `clear` on a legend selection
    #   if it also has `on` (otherwise it fails to compile: "t.events is not iterable"), and a
    #   real `on` would make a click on a figure select its series.
    return alt.selection_point(
        name=name, fields=[field], toggle=toggle,
        bind={"legend": f"click[{_ON_LEGEND}]"},
        on="click[false]", clear=f"click[{_EMPTY_SPOT}]",
    )


# event.item is the element under the cursor. Legend entries have a role that contains
# "legend" (the same filter Vega-Lite uses).
_ON_LEGEND = "event.item && indexof(event.item.mark.role || '', 'legend') >= 0"
# Click on an "empty space": no element underneath, or a group (the background of the chart
# or of the legend), an axis or the invisible voronoi of the nearest hover (isVoronoi; it
# covers the data area in line, dual_axis, roc...), as long as it isn't a legend entry
# (those change the selection).
_EMPTY_SPOT = (
    "!event.item || indexof(event.item.mark.role || '', 'legend') < 0 && ("
    "event.item.mark.marktype === 'group' "
    "|| indexof(event.item.mark.role || '', 'axis') >= 0 "
    "|| event.item.isVoronoi === true)"
)


# Dragging with and without shift held down (Vega events). They split the drag gesture
# between panning (with shift) and a brush (without shift).
SHIFT_DRAG = "[pointerdown[event.shiftKey], window:pointerup] > window:pointermove!"
PLAIN_DRAG = "[pointerdown[!event.shiftKey], window:pointerup] > window:pointermove!"


def scale_selection(
    zoom: bool = False,
    pan: bool = False,
    encodings: list[str] | None = None,
    pan_with_shift: bool = False,
) -> alt.Parameter | None:
    """
    Zoom (mouse wheel) and/or pan (drag) bound to the scales. Double click resets.

    Only works with continuous scales (Q or T); on categorical axes (N/O) it has no effect.
    encodings=["x"] limits zoom/pan to the x axis. Without zoom or pan -> None.

    pan_with_shift : panning requires dragging with shift held down. For charts with a brush,
        which takes the drag without shift (PLAIN_DRAG).
    """
    if not (zoom or pan):
        return None
    kwargs = {"encodings": encodings} if encodings else {}
    translate = SHIFT_DRAG if (pan and pan_with_shift) else pan
    return alt.selection_interval(bind="scales", zoom=zoom, translate=translate, **kwargs)


def add_params(chart: alt.Chart, *params: alt.Parameter | None) -> alt.Chart:
    """Adds to the layer only the parameters that aren't None."""
    params = [p for p in params if p is not None]
    return chart.add_params(*params) if params else chart


def build_tooltip(
    base: list[alt.Tooltip],
    extra_fields: list[str] | None = None,
) -> list[alt.Tooltip]:
    """The chart's base tooltip + extra columns chosen by the user (tooltip_fields)."""
    return base + [alt.Tooltip(f) for f in (extra_fields or [])]
