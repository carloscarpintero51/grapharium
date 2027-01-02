"""Building blocks shared by every chart."""

from grapharium.core.axes import grid_kwargs, value_axis
from grapharium.core.data import escape_field, to_long
from grapharium.core.domain import static_domains
from grapharium.core.export import EXPORT_WIDTH, ImageFormat, save_image, to_image
from grapharium.core.formatting import (
    ChartWidth,
    LineDash,
    Orientation,
    Palette,
    PointShape,
    ValueFormat,
    format_value,
)
from grapharium.core.interaction import (
    PLAIN_DRAG,
    SHIFT_DRAG,
    add_params,
    build_tooltip,
    click_radius,
    click_selection,
    hover_selection,
    legend_selection,
    scale_selection,
)
from grapharium.core.labels import approx_text_len, top_n_mask
from grapharium.core.layout import (
    CANVAS_MIN_ROWS,
    CHART_PADDING,
    NO_PADDING,
    Renderer,
    data_rows,
    finalize,
    get_renderer,
    with_renderer,
)
from grapharium.core.annotations import (
    Note,
    RefBand,
    as_list,
    band_label_room,
    note_layers,
    note_size,
    on_categories,
    ref_band_layers,
    text_width,
)
from grapharium.core.reference import RefLine, ref_line_layers, ref_line_text, ref_text_room
from grapharium.core.theme import (
    GridStyle,
    reset_palette,
    set_grid_style,
    set_hover,
    set_palette,
    set_theme,
)

__all__ = [
    "add_params", "approx_text_len", "as_list", "band_label_room", "build_tooltip",
    "CANVAS_MIN_ROWS", "CHART_PADDING", "ChartWidth", "click_radius", "click_selection",
    "data_rows", "escape_field", "EXPORT_WIDTH", "finalize", "format_value", "get_renderer",
    "grid_kwargs", "GridStyle", "hover_selection", "ImageFormat", "legend_selection", "LineDash",
    "NO_PADDING", "Note", "note_layers", "note_size", "on_categories", "Orientation", "Palette",
    "PLAIN_DRAG", "PointShape", "ref_band_layers", "ref_line_layers", "ref_line_text",
    "ref_text_room", "RefBand", "RefLine", "Renderer", "reset_palette", "save_image",
    "scale_selection", "set_grid_style", "set_hover", "set_palette", "set_theme", "SHIFT_DRAG",
    "static_domains", "text_width", "to_image", "to_long", "top_n_mask", "value_axis",
    "ValueFormat", "with_renderer",
]
