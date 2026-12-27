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
from grapharium.core.reference import RefLine, ref_line_layers
from grapharium.core.theme import (
    GridStyle,
    enable_theme,
    reset_palette,
    set_grid_style,
    set_hover,
    set_palette,
    set_theme,
)

__all__ = [
    "CANVAS_MIN_ROWS", "CHART_PADDING", "EXPORT_WIDTH", "ImageFormat", "NO_PADDING", "PLAIN_DRAG", "SHIFT_DRAG", "ChartWidth", "GridStyle",
    "LineDash", "Orientation", "Palette", "PointShape", "RefLine", "Renderer", "ValueFormat", "add_params", "approx_text_len",
    "build_tooltip", "click_radius", "click_selection", "data_rows", "enable_theme", "escape_field", "finalize",
    "format_value", "get_renderer",
    "grid_kwargs", "hover_selection", "legend_selection", "ref_line_layers", "reset_palette",
    "save_image", "scale_selection",
    "set_grid_style", "set_hover", "set_palette", "set_theme", "static_domains", "to_image", "to_long", "top_n_mask", "value_axis", "with_renderer",
]
