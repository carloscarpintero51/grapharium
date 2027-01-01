"""
grapharium: show your data in one line of code. Interactive Altair charts for Streamlit and
Jupyter.

    import grapharium as gph
    gph.set_theme()             # only in notebooks (or gph.set_theme("dark"))
    chart = gph.line_chart(df, ...)
    gph.save_image(chart, "chart.png")  # export to SVG, PNG or JPEG
    gph.with_renderer(chart, "svg")     # force SVG or canvas (by default, based on the data)

Each new chart is re-exported here so it can be imported from the root of the package.
"""

from grapharium.core import (
    Note,
    RefBand,
    RefLine,
    reset_palette,
    save_image,
    set_grid_style,
    set_hover,
    set_palette,
    set_theme,
    to_image,
    to_long,
    with_renderer,
)
from grapharium.correlation import heatmap_chart, scatter_chart
from grapharium.custom import extremes_line_chart, gantt_chart
from grapharium.distribution import (
    boxplot_chart,
    grouped_bar_chart,
    histogram_boxplot_chart,
    histogram_chart,
    percent_stacked_bar_chart,
    stacked_bar_chart,
)
from grapharium.evolution import dual_axis_chart, forecast_chart, line_chart
from grapharium.flow import sankey_chart
from grapharium.map import (
    bubble_map_chart,
    choropleth_chart,
    connection_map_chart,
    geo_lines,
    point_map_chart,
    surface_map_chart,
)
from grapharium.ml import (
    cluster_chart,
    confusion_matrix_chart,
    feature_importance_chart,
    learning_curve_chart,
    pca_variance_chart,
    precision_recall_chart,
    prediction_error_chart,
    roc_curve_chart,
)
from grapharium.part_of_whole import (
    bipolar_bar_chart,
    donut_chart,
    gauge_chart,
    kpi_donut_chart,
    linear_gauge_chart,
    packed_bubble_chart,
    progress_bar_chart,
    target_bar_chart,
    treemap_chart,
    waterfall_chart,
)
from grapharium.ranking import (
    bar_chart,
    bump_chart,
    dumbbell_chart,
    isotype_chart,
    radar_chart,
)
from grapharium.themes import available_themes

__version__ = "0.5.0"  # the version of the package: pyproject.toml reads it from here

__all__ = [
    "Note", "RefBand", "RefLine", "available_themes", "bar_chart", "bipolar_bar_chart", "bubble_map_chart", "bump_chart", "boxplot_chart", "choropleth_chart", "cluster_chart", "confusion_matrix_chart", "connection_map_chart", "donut_chart", "dual_axis_chart", "forecast_chart",
    "geo_lines",
    "point_map_chart",
    "dumbbell_chart",
    "reset_palette", "save_image",
    "extremes_line_chart", "feature_importance_chart", "gantt_chart", "gauge_chart",
    "grouped_bar_chart", "heatmap_chart", "histogram_boxplot_chart", "histogram_chart", "isotype_chart", "kpi_donut_chart", "learning_curve_chart",
    "line_chart",
    "linear_gauge_chart", "packed_bubble_chart", "pca_variance_chart", "progress_bar_chart",
    "percent_stacked_bar_chart", "precision_recall_chart", "prediction_error_chart",
    "radar_chart", "roc_curve_chart", "sankey_chart",
    "scatter_chart", "set_grid_style", "set_hover", "set_palette", "set_theme", "stacked_bar_chart",
    "surface_map_chart",
    "target_bar_chart", "to_image", "to_long",
    "treemap_chart", "waterfall_chart", "with_renderer",
]
