<p align="center">
  <a href="https://grapharium.streamlit.app">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/carloscarpintero51/grapharium/main/gallery/assets/logo_dark.svg">
      <img src="https://raw.githubusercontent.com/carloscarpintero51/grapharium/main/gallery/assets/logo_light.svg" alt="grapharium" width="360">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://grapharium.streamlit.app"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open the gallery in Streamlit"></a>
  <a href="https://pypi.org/project/grapharium/"><img src="https://img.shields.io/pypi/v/grapharium" alt="PyPI version"></a>
  <a href="https://github.com/carloscarpintero51/grapharium/actions/workflows/tests.yml"><img src="https://github.com/carloscarpintero51/grapharium/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://github.com/carloscarpintero51/grapharium/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/grapharium" alt="License"></a>
  <a href="https://ko-fi.com/carloscarpintero"><img src="https://img.shields.io/badge/Ko--fi-support-FF5E5B?logo=ko-fi&logoColor=white" alt="Support on Ko-fi"></a>
</p>

A collection of interactive charts made with [Altair](https://altair-viz.github.io/),
ready to use in **Streamlit** and **Jupyter**. They all share tooltips, hover, click
selection (Streamlit events), responsive width and a common theme; zoom/pan are turned on
with a parameter, and the value axis and its grid can be hidden (`show_value_axis`,
`show_grid`).

<p align="center">
  <a href="https://grapharium.streamlit.app">
    <img src="https://raw.githubusercontent.com/carloscarpintero51/grapharium/main/gallery/assets/cover.png" alt="Some of the charts in the grapharium gallery" width="100%">
  </a>
</p>

> **No code?** The [Grapharium Playground](https://grapharium-playground.streamlit.app/)
> turns a spreadsheet into a chart in the browser: pick a chart, upload a CSV or Excel file
> (or type the data), adjust it live and download the image.

## Installation

```bash
pip install grapharium

# with the optional extras
pip install "grapharium[ml,geo]"

# to develop this repo
pip install -e ".[dev,ml]"
```

Optional extras: `[ml]` (scikit-learn, for the `ml/` charts) and `[geo]` (contourpy,
shapely and scipy, for `surface_map_chart`). `[dev]` already includes `[geo]`.

## Usage

```python
import grapharium as gph

# Streamlit
st.altair_chart(gph.line_chart(df, x="month", y="sales"))

# Notebook (white background even if the notebook is in dark mode;
# background=None leaves it transparent)
gph.set_theme()
gph.line_chart(df, x="month", y="sales")

# Theme for notebooks and exported images: "light" (default), "dark", "nord",
# "solarized_light" or "colorblind"
# (in Streamlit the charts already follow the app's light/dark mode)
gph.set_theme("dark")  # set_theme("dark", background=None): transparent in notebooks
with gph.set_theme("light"):  # only inside the block
    gph.save_image(gph.line_chart(df, x="month", y="sales"), "sales.png")
# A theme of your own, in a JSON file (docs/theme.md)
gph.set_theme("brand.json")

# Grid style of the value axis (for all the charts that follow):
# "solid" (default), "dashed" or "dotted". The default is in core/theme.py (GRID_STYLE).
gph.set_grid_style("dashed")

# Hover (highlight the element under the cursor) for all the charts that follow;
# the tooltip still shows when it is off
gph.set_hover(False)

# Theme colors (for all the charts that follow); only what you pass changes
gph.set_palette(
    sequential=["#F0F0F0", "#F2E0D5", "#F3D0BB", "#F5BFA0", "#F7AF85",
                "#F89F6B", "#FA8F50", "#FC7E35", "#FD6E1B", "#FF5E00"],
    positive="#3CA951",
    negative="#E0262F",
)
gph.reset_palette()  # back to the colors of the theme
```

In Streamlit, the app theme (`gallery/.streamlit/config.toml`) overrides the color
**scales**, so `categorical`, `sequential` and `diverging` of `set_palette` only show in
notebooks; to change them in the app, edit `chartCategoricalColors`,
`chartSequentialColors` and `chartDivergingColors` in that file. All the charts take their
colors from those palettes, including the single-color ones (bar, gauge, kpi_donut...: the
first of `chartCategoricalColors`), the fills and the reference lines of a series.
Streamlit doesn't pass its `primaryColor` to the charts: with its default theme, the first
color of the palette is blue. The semantic colors (`positive`, `negative`, `warning`,
`neutral`) are written by the chart in the mark, so those change in both places.

## SVG or canvas

In the browser, Vega draws each chart as **SVG** or on a **canvas**. The charts choose by
themselves depending on the amount of data: with 500 rows or more (adding up the layers)
they use canvas, which redraws 1.5 to 2 times faster when filtering; with fewer, SVG, which
stays sharp with the browser zoom and is accessible to screen readers. To force one in a
given chart:

```python
chart = gph.with_renderer(gph.line_chart(df, x="month", y="sales"), "svg")  # or "canvas"
```

It works in Streamlit and Jupyter; exporting with `save_image` doesn't change. The
`choropleth` and `surface_map` maps always use canvas (in SVG the tooltip gets stuck when
the cursor leaves the map).

## Export as an image

Any chart can be saved as **SVG**, **PNG** or **JPEG**. It is meant mostly for notebooks
(figures for reports or presentations). The conversion is done by `vl-convert`, which is
installed with the package.

```python
chart = gph.line_chart(df, x="month", y="sales")

gph.save_image(chart, "figures/sales.png")              # the format comes from the extension
gph.save_image(chart, "figures/sales.svg", width=900)   # vector, scales without losing quality
gph.save_image(chart, "sales.jpg", scale=3, quality=95)

# Bytes without writing a file: to see it in the notebook or for a download button in Streamlit
from IPython.display import Image
Image(gph.to_image(chart, "png"))
st.download_button("Download PNG", gph.to_image(chart, "png"), "sales.png")
```

| Parameter | Default | What it does |
| --------- | ------- | ------------ |
| `format` | file extension | `"svg"`, `"png"`, `"jpeg"` / `"jpg"` |
| `width` / `height` | those of the chart | px of the chart area; `width="container"` is exported at 700 px |
| `scale` | `2` | multiplies the pixels of the PNG/JPEG (doesn't affect SVG) |
| `background` | that of the theme (white in `light`) | CSS color; `None` = transparent (SVG and PNG only) |
| `quality` | `90` | JPEG quality (1-100) |
| `theme` | `True` | applies the package theme even if `set_theme()` wasn't called |

The image is static: it shows the initial state of the chart (no tooltip, hover, click or
zoom). The theme font is only used if it is installed on the system.

## Gallery

Every chart has a page with real datasets, its variants, the code to copy and the
selection event: **[grapharium.streamlit.app](https://grapharium.streamlit.app)**. To run it locally:

```bash
streamlit run gallery/app.py
```

To try the charts on your own data without writing code, use the
**[Grapharium Playground](https://grapharium-playground.streamlit.app/)**.

| Category | Chart | Function |
| --------- | ------- | ------- |
| Distribution | Stacked bar (vertical / horizontal), adjustable gap between bars (`category_gap`), reference lines, shaded ranges (`RefBand`), notes (`Note`), theme palette or your own | `stacked_bar_chart` |
| Distribution | Grouped bar (vertical / horizontal), adjustable gaps between groups and bars (`category_gap`, `bar_gap`), reference lines, shaded ranges (`RefBand`), notes (`Note`), theme palette or your own | `grouped_bar_chart` |
| Distribution | Percent stacked bar (vertical / horizontal), adjustable gap between bars (`category_gap`), reference lines, shaded ranges (`RefBand`), notes (`Note`), theme palette or your own | `percent_stacked_bar_chart` |
| Distribution | Boxplot (vertical / horizontal): the five-number summary of a numeric variable, one box per category and series, with Tukey (`iqr_factor`) or min-max whiskers, outliers, the mean, labels with the IQR stats, every observation as jittered points over the box or beside it (`show_points`), reference lines, shaded ranges (`RefBand`), notes (`Note`), and a categorical, sequential or diverging palette (the median of each box gives the color) | `boxplot_chart` |
| Distribution | Histogram: how a numeric variable is spread, in equal-width bins (automatic, `bins` or `bin_width`) with an adjustable gap between bars (`bin_spacing`) and optional rounded top corners (`corner_radius`); count, percent or density; bars, a density curve (KDE or fitted normal) or both; several series stacked or overlapping; a sequential or diverging gradient by bin; labels, reference lines (mean, median, target...), shaded ranges (`RefBand`) and notes (`Note`) | `histogram_chart` |
| Distribution | Histogram with boxplot: a horizontal box (five-number summary, Tukey or min-max whiskers, outliers, the mean, IQR labels, every observation as jittered points) over a vertical histogram (count or percent, bin labels), sharing one x axis; reference lines and shaded ranges (`RefBand`) cross both, and notes (`Note`) go on the histogram | `histogram_boxplot_chart` |
| Correlation | Scatter / bubble: two numeric variables, with optional color (categorical, sequential or diverging; theme palette or your own), point size, log scales, brush, reference lines on both axes, shaded ranges (`RefBand`) and notes on a point (`Note`) | `scatter_chart` |
| Correlation | Heatmap: a matrix of values as colors (sequential or diverging, theme palette or your own), with square or circle cells (`square_cells` keeps them symmetric), optional values in the cells and 2D histograms (`x_bins` / `y_bins`); correlation matrices, calendars, activity by weekday and hour | `heatmap_chart` |
| Ranking | Bar: one value per category (horizontal / vertical), in input order or sorted by value or absolute value, top n (`max_bars`); adjustable gap between bars (`category_gap`); error bars (± a column or a low/high interval), a color per sign (diverging or green/red), bars or lollipop, labels past the error bar, reference lines, shaded ranges (`RefBand`), notes (`Note`) and a zero line with negatives | `bar_chart` |
| Ranking | Bump: how each item's rank changes over time (dates, numbers or ordered periods), from ranks or computed from values (`ranking`), with S-shaped ("bump"), straight, monotone or step lines; top N with lines that break on exits, a few series in color and the rest gray (`highlight`, `highlight_top`), names at the ends, image or Material icons, hover that highlights a line, legend, theme palette or your own, reference lines, shaded ranges of ranks or periods (`RefBand`), notes (`Note`), zoom/pan on both axes | `bump_chart` |
| Ranking | Dumbbell / Cleveland dot plot (horizontal / vertical): two or more series per category (e.g. percentiles), the line between all of them or a chosen pair (`line_between`), gray, colored by direction or as a gradient; a shape, size or Material icon per series (including `tick`), flags or icons next to each category (`icons`, any image URL), labels with the values or the signed difference, an inline legend, reference lines, shaded ranges (`RefBand`), notes (`Note`) and the theme's categorical or diverging palette (or your own) | `dumbbell_chart` |
| Ranking | Isotype: each value as a row of repeated Material icons where each icon is a fixed amount (`unit`, automatic or yours), with optional blocks per category (`series`), a faded track up to a total and the theme palette or your own | `isotype_chart` |
| Ranking | Radar (spider): the profile of one or a few series over three or more variables, one axis each from a shared center; rings and value ticks, optional translucent fill, markers (shape and size) and axis names, legend in the top-left corner, and always round whatever the container size; theme palette or your own | `radar_chart` |
| Part of a whole | Waterfall (vertical / horizontal), adjustable gap between bars (`category_gap`), reference lines, shaded ranges (`RefBand`), notes (`Note`) | `waterfall_chart` |
| Part of a whole | Target bar: progress against a limit or goal (horizontal / vertical), adjustable gap between bars (`category_gap`), reference lines, shaded ranges (`RefBand`), notes (`Note`) | `target_bar_chart` |
| Part of a whole | Bipolar bar: where each value falls between two opposite poles (personality profiles, semantic differentials), with how much it leans to one side ("67% Introverted"); diverging, sequential or categorical palette, from the theme or your own | `bipolar_bar_chart` |
| Part of a whole | Donut: share of a total, with an optional measure in the center; theme palette or your own | `donut_chart` |
| Part of a whole | KPI donut: progress of a single indicator, for KPI cards | `kpi_donut_chart` |
| Part of a whole | Gauge: progress toward a goal or a limit as a half ring ("$1,052 of $1,200"), with a single color or a traffic light by zones; `style="zones"` paints the whole track and marks the value with a needle | `gauge_chart` |
| Part of a whole | Linear gauge: the bar version of the gauge, with its value axis (the scale can start anywhere, e.g. 5 to 20); same styles (`"progress"` / `"zones"`) and traffic light | `linear_gauge_chart` |
| Part of a whole | Progress bar: progress of one or more goals or KPIs, one row each with an optional icon, name and percent; continuous bar or segments (`style="segments"`), a categorical color per row (theme palette or your own) or one color for all | `progress_bar_chart` |
| Part of a whole | Packed bubble: share of a total as touching bubbles sized by value, with the share (or value, or name) inside; soft (pastel) or solid style, stays round and packed at any width; theme palette or your own | `packed_bubble_chart` |
| Part of a whole | Treemap: share of a total as nested rectangles, with an optional second level (`series`: one color per group, legend on top; click to highlight a group, or `legend_zoom` to open it on the whole chart) and labels with name and value; squarified or slice-and-dice (mosaic) layout; theme palette or your own | `treemap_chart` |
| Evolution | Line: one or more series over time, with optional area fill, markers, line style per series, reference lines (`RefLine`), shaded ranges (`RefBand`), notes on a point (`Note`) and the theme palette or your own | `line_chart` |
| Evolution | Forecast: actual values, the forecast ahead and its confidence intervals (one or more levels, as bands or thin lines), joined at the last actual value, with a cutoff line, an optional comparison line (last year, observed), shaded ranges (`RefBand`) and notes (`Note`) | `forecast_chart` |
| Evolution | Dual axis: two variables with different units on the same x, each on its own y axis (two lines, or bars and a line; the gap between bars is `category_gap`), reference lines, shaded ranges (`RefBand`) and notes (`Note`) on either axis, theme palette or your own | `dual_axis_chart` |
| Flow | Sankey: how a total flows between the categories of two or more steps (origin → destination, or island → species → sex), from flows or from raw rows (`value=None` counts them); node order that reduces crossings, by value or as given, `max_nodes` groups the rest into "Other", ribbons colored by source, target or neutral, hover that highlights a flow or every flow of a node, and click on a flow or a node | `sankey_chart` |
| Map | Choropleth map: regions colored by a value, from a DataFrame joined by name or code; built-in world countries (or one continent, framed and clipped) and US states, or any GeoJSON / TopoJSON / GeoDataFrame (provinces, counties, sales zones; detailed borders are simplified to screen resolution without gaps, `simplify`); sequential or diverging palette (theme or your own), a smooth gradient or color classes (`color_bins` / `color_breaks`) with one swatch each, regions without data in gray, labels in the largest regions, custom frame and projection, hover outline and click on a region | `choropleth_chart` |
| Map | Bubble map: circles sized by a value over a gray basemap, one per coordinate (`lon` / `lat`: cities, stores, earthquakes) or one per region at its center (`region`, joined by name or code, rows summed or aggregated); built-in world countries (or one continent) and US states, any GeoJSON / TopoJSON (simplified to screen resolution, `simplify`) or no basemap; area proportional to the value, color that repeats it (one shared size-and-color legend), another numeric column, one color per group or series (categorical palette, legend click highlights a group) or a single theme color, sequential, diverging or categorical palette (theme or your own), legend on any side or hidden, frame to the data (`extent="data"`), a globe (`projection="orthographic"`, only the visible side) with sphere and graticule (`show_sphere`, `show_graticule`), turned to a `center` or with longitude/latitude sliders (`rotation_sliders`), labels on top of the largest bubbles, hover outline and click on a bubble | `bubble_map_chart` |
| Map | Connection map: routes that visit several places in order (a subway line, a delivery round, a trip), one row per stop in long format: `path` groups the stops into routes and `order` sorts them (or the order of the rows), placed by coordinates (`lon` / `lat`) or at the center of a region (`region`, joined by name or code); also one straight connection per row (`source` / `target`, by coordinates or region); straight legs on screen or smooth curves (`interpolate`), split at the map edge across the antimeridian, one color per series (categorical palette, theme or your own list, like official line colors; legend click highlights a series), points and labels on the stops (the busiest first), built-in world (or one continent) and US states, any GeoJSON / TopoJSON (simplified to screen resolution, `simplify`) or no basemap; `geo_lines` turns the lines of a GeoJSON / TopoJSON into rows; hover that highlights the nearest route (tooltip with its nearest stop) and click on a route | `connection_map_chart` |
| Map | Point map: one marker of the same size per place (stores, airports, earthquakes) over a gray basemap, by coordinate (`lon` / `lat`) or one per region at its center (`region`, joined by name or code); built-in world countries (or one continent) and US states, any GeoJSON / TopoJSON (simplified to screen resolution, `simplify`) or no basemap; a single theme color, one color per group or series (categorical palette, legend click highlights a group) or a numeric column (sequential or diverging), theme palette or your own; marker shape (circle, square, diamond, triangles, cross, a pin that points with its tip, or any SVG path), size, filled or hollow; legend on any side or hidden, frame to the data (`extent="data"`), labels on top of each marker, hover outline and click on a point | `point_map_chart` |
| Map | Surface map: a value measured at scattered points (home prices, rain, temperature) interpolated across the territory with IDW (`power`, all points or the nearest `neighbors`) and drawn as bands of color (isobands), like a heat map on the map; equal-width classes (`color_bins`) or limits of your own (`color_breaks`), one swatch each, theme palette or your own; clipped to the outline of the built-in world or US states or any GeoJSON / TopoJSON (districts of a city, provinces), with its borders and names on top, the measured points (`show_points`), custom frame and projection, hover outline and click on a band; needs the `[geo]` extra | `surface_map_chart` |
| Machine learning | Confusion matrix: how a classifier performs, the actual class of each sample (rows) against the predicted one (columns), for binary and multiclass models; counts or normalized by actual class, predicted class or total (`normalize`), class order and names (`labels` / `display_labels`), the value in each cell, a tooltip with the count and the share of the actual and predicted class, and click on a cell to list the samples behind it | `confusion_matrix_chart` |
| Machine learning | ROC curve: how well a classifier separates two classes at every threshold, straight from the model output (`predict_proba` or `decision_function`): one model, several models to compare (a dict) or one curve per class (multiclass, one-vs-rest); AUC in the legend, the random-model diagonal, area fill, the best threshold (Youden's index, `show_best`), a tooltip with the threshold, FPR and TPR, reference lines, shaded ranges (`RefBand`), notes (`Note`), zoom/pan, and click on a point to get its threshold (e.g. to build the confusion matrix at that cut) | `roc_curve_chart` |
| Machine learning | Feature importance: which input features a model relies on the most, straight from what you have: a fitted model (`feature_importances_` of trees and ensembles, `coef_` of linear models, also inside a Pipeline with the names of its steps), the result of `permutation_importance` (with its standard deviation as error bars) or plain values; sorted, top n with the rest grouped in "Other", share of the total (`normalize`), signed coefficients with a color per sign or as absolute values, one class or the mean of all in multiclass models (`class_label`), bars or lollipop, reference lines (e.g. the average of all the features), shaded ranges (`RefBand`), notes (`Note`), and click on a feature to get its name | `feature_importance_chart` |
| Machine learning | Clusters: how the groups of a clustering spread out, one point per row colored by its cluster, straight from what you have: a label column, the labels array (`fit_predict`) or the fitted model (`labels_` of KMeans, DBSCAN, AgglomerativeClustering; `predict` of GaussianMixture or a Pipeline); more than two features are projected to 2D with PCA (computed with numpy, standardized by default, explained variance in the axis names), the centroid of each cluster, an optional biplot with one arrow per feature (`show_loadings`), DBSCAN noise as a "Noise" group with no centroid, legend highlight, reference lines (also a statistic of one cluster), shaded ranges (`RefBand`), notes (`Note`), zoom/pan, and click on a point to get its row | `cluster_chart` |
| Machine learning | PCA variance (scree plot): how many principal components you need, straight from a fitted PCA (`explained_variance_ratio_`, also inside a Pipeline), the data (the PCA is computed with numpy, standardized by default) or the values per component; one bar per component with its share of the variance, the cumulative line, a threshold (90 % by default) with the first component that reaches it marked, the first n components (`max_components`), a tooltip with the share, the cumulative share and the variance, and click on a component to get how many to keep (`n_components`) | `pca_variance_chart` |
| Machine learning | Precision-recall curve: how much precision a classifier keeps as it finds more positives, the curve to read with imbalanced classes, straight from the model output (`predict_proba` or `decision_function`): one model, several models to compare (a dict) or one curve per class (multiclass, one-vs-rest); average precision (AP) in the legend, step curve (its area is the AP), the random-model line at the share of positives, area fill, the best-F1 threshold (`show_best`), iso-F1 curves (`show_iso_f1`), a tooltip with the threshold, recall, precision and F1, reference lines, shaded ranges (`RefBand`), notes (`Note`), zoom/pan, and click on a point to get its threshold | `precision_recall_chart` |
| Machine learning | Prediction error: where a regression misses, straight from the model output (`y_true`, `predict`): predicted against actual values with the perfect-prediction diagonal on a square plot (both axes on the same scale), or the residuals (`kind="residuals"`) around zero; one model or several to compare (a dict, one color each); R², MAE and RMSE in the legend, sample names in the tooltip, random subsampling for large sets (metrics use every sample), reference lines, shaded ranges (`RefBand`), notes (`Note`), zoom/pan, and click on a sample to get its index | `prediction_error_chart` |
| Machine learning | Learning curve: whether a model learns or overfits, straight from the training history: a Keras `History` (or its dict), a PyTorch-style dict (`train_loss`, `val_loss`...), a logger DataFrame with an `epoch` column, a fitted MLP (`loss_curve_`), XGBoost (`evals_result()`) or LightGBM (`evals_result_`), or the output of sklearn's `learning_curve` (score by training size with a band of ± one std across folds); train, validation and test told apart by the key names, any metric by name, the best validation epoch marked (rule and ring; lower or higher is better guessed from the name), the train-validation gap shaded (`show_gap`), several runs to compare (a dict), a tooltip with every curve at the epoch under the cursor, reference lines (also a statistic of one curve), shaded ranges (`RefBand`), notes (`Note`), zoom/pan, and click on an epoch to get it | `learning_curve_chart` |
| Custom | Extremes line: a single series (e.g. an account balance) colored by its level (theme palette or your own colors with `palette`), with its high and low marked, reference lines, shaded ranges (`RefBand`), notes (`Note`) | `extremes_line_chart` |
| Custom | Gantt chart: tasks as pills on a date axis on top, with optional progress (done part solid, the rest translucent, the title switching color at the edge) and its percentage after the bar (`show_progress`), an icon and a title inside each bar (cut with "…" when it doesn't fit), a color per group with a legend (theme palette or your own colors per group with `palette`, e.g. a traffic light by status; click to highlight a group, or `legend_zoom` to keep only its tasks and zoom the dates to them), a line on today's date, other dates marked with reference lines (a deadline), shaded ranges of days (`RefBand`, e.g. holidays) and notes on a task (`Note`), one row per owner or stage with overlapping tasks in their own sub-rows, grid lines on both axes or only one (`grid_lines`), a date axis by day, week, month, quarter or year (`time_unit`), zoom/pan on the dates, and click on a task to get its name | `gantt_chart` |

## Documentation

- [CONTRIBUTING.md](https://github.com/carloscarpintero51/grapharium/blob/main/CONTRIBUTING.md): setup, workflow, conventions and base contract of the
  charts.
- [docs/chart-request.md](https://github.com/carloscarpintero51/grapharium/blob/main/docs/chart-request.md): template to request a new chart.
- [docs/colors.md](https://github.com/carloscarpintero51/grapharium/blob/main/docs/colors.md): theme, palettes and semantic colors.
- [docs/theme.md](https://github.com/carloscarpintero51/grapharium/blob/main/docs/theme.md): theme options (light and dark, background, grid style, hover,
  reference line strokes, renderer).
- [docs/themes.md](https://github.com/carloscarpintero51/grapharium/blob/main/docs/themes.md): the themes, with an image of each one, and how to add yours.
- [docs/roadmap.md](https://github.com/carloscarpintero51/grapharium/blob/main/docs/roadmap.md): planned improvements and ideas, in order of
  priority.

## Credits

Some icons of the gallery (`gallery/icons/`) are based on the
[Visual Vocabulary](https://ft-interactive.github.io/visual-vocabulary/) of the Financial
Times: their colors were changed and several were edited; those that didn't exist there
were drawn in the same style.

The [original code](https://github.com/ft-interactive/visual-vocabulary) is published under
the [MIT](https://opensource.org/licenses/MIT) license, © The Financial Times Limited (see
[THIRD_PARTY_NOTICES.md](https://github.com/carloscarpintero51/grapharium/blob/main/THIRD_PARTY_NOTICES.md)). This project is not affiliated with or
endorsed by the Financial Times.

The maps that come with `choropleth_chart`, `bubble_map_chart`, `connection_map_chart`,
`point_map_chart` and `surface_map_chart` (`src/grapharium/map/data/`) come from
[Natural Earth](https://www.naturalearthdata.com), in the public domain; they are
regenerated with `python scripts/build_map_data.py`.

## Support

grapharium is free and maintained in spare time. If it is useful to you, you can support
its development on Ko-fi:

<a href="https://ko-fi.com/carloscarpintero"><img src="https://ko-fi.com/img/githubbutton_sm.svg" alt="Support grapharium on Ko-fi"></a>

Bug reports, chart ideas and pull requests help too: see
[CONTRIBUTING.md](https://github.com/carloscarpintero51/grapharium/blob/main/CONTRIBUTING.md).

## License

[MIT](https://github.com/carloscarpintero51/grapharium/blob/main/LICENSE) © Carlos Carpintero
