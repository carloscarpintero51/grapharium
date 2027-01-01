# Contributing

Thanks for your interest in grapharium. This guide covers the setup, the workflow and the
conventions that every chart follows.

- **Bugs and small fixes**: open an issue or go straight to a pull request.
- **New charts**: open an issue first with the
  [chart request template](docs/chart-request.md), so the design is agreed before coding.
- **New themes**: go straight to a pull request. A theme is a single file; the steps are in
  [docs/themes.md](docs/themes.md#2-add-a-theme).

The project is maintained in spare time, so replies to issues and pull requests may take a
while.

Code, comments, docs and visible text are written in English. The country aliases in
`src/grapharium/map/data/` and `scripts/build_map_data.py` are data and include other
languages.

## Commands

```bash
pip install -e ".[dev,ml]"       # install the package in editable mode ([dev] includes [geo])
pytest                           # tests
streamlit run gallery/app.py     # gallery
jupyter lab notebooks/           # notebooks (start with index.ipynb)
```

## Workflow

- Work in a branch, not on `main`: `feat/<chart>`, `fix/<something>`, `docs/<something>` or
  `chore/<something>`.
- Commit messages follow Conventional Commits (`feat: add violin chart`,
  `fix: handle NaN in waterfall`).
- Open a pull request against `main` that says what changes and how it was tested, with a
  screenshot if the drawing changes. The tests run on Linux for each pull request
  (`.github/workflows/tests.yml`).
- Pull requests are merged with squash: one commit per change in `main`.
- Releases: `__version__` is raised in `src/grapharium/__init__.py` in a pull request and, once
  merged, that commit is tagged `v<version>`. Pushing the tag publishes the version to PyPI
  (`.github/workflows/publish.yml`); a published version can't be replaced.

## Structure

```
src/grapharium/
  themes/          # light (default), dark, nord...: one file per theme, found by its file name
  core/            # common building blocks: theme, layout, axes, interaction, labels, legend, formatting, data, icons, export
  distribution/    # histogram, violin, boxplot, density
  correlation/     # scatter (with size, also bubble), heatmap
  ranking/         # bar, lollipop, dumbbell, isotype
  part_of_whole/   # donut/kpi, waterfall, treemap
  evolution/       # line, dual_axis, forecast
  flow/            # sankey
  map/             # choropleth, bubble, point, connection (routes), surface (IDW in bands; [geo] extra) + geo_lines (maps in map/data/, from Natural Earth)
  ml/              # confusion matrix, ROC-AUC, feature importance, clusters
  custom/          # custom ones: a specific use case with its own design (extremes_line, gantt)
gallery/           # Streamlit app (streamlit run gallery/app.py); home + one page per chart
  icons/           # one SVG per chart: icons/<category>/<name>.svg (home card and page header)
  assets/          # logo (light and dark) and favicon
notebooks/         # the same tests in Jupyter: <category>.ipynb (one per gallery section)
                   #   and index.ipynb (links, theme and image export)
  custom_themes/   # examples of themes in JSON files (themes/) and the notebook that shows them
tests/             # smoke tests: each chart is built and validated with to_dict()
docs/              # chart-request.md (template to request charts),
                   #   colors.md (theme, palette, color_scheme and semantic colors),
                   #   theme.md (themes, background, grid style, hover, strokes, renderer),
                   #   themes.md (image of each theme and how to add one; images in themes/)
scripts/           # build_map_data.py: regenerates the maps of map/data/;
                   #   preview_theme.py: draws the image of a theme for docs/themes.md
```

One chart = one file `src/grapharium/<category>/<name>.py` with a `<name>_chart` function,
re-exported in the `__init__.py` of its category and in the root one.

The `ml/` charts are wrappers that receive ML inputs (`y_true`, `y_score`, a model...),
compute with pandas/numpy (scikit-learn only if needed, imported inside the function because
it is an optional dependency, `[ml]`) and reuse the generic charts.

## Base contract of every chart

Reference signature (the parameters specific to each chart go at the end):

```python
def xxx_chart(
    df: pd.DataFrame,
    x: str = "category",               # input columns, with a reasonable default
    y: str = "value",
    *,                                 # the rest, keyword-only
    series: str | None = None,         # only if it supports several series (long format)
    width: ChartWidth = "container",   # "container" adapts; int = fixed px
    height: int = 400,
    title: str | None = None,
    x_title: str | None = None,        # None = axis without a title
    y_title: str | None = None,
    value_format: ValueFormat | str = ",.2f",
    axis_format: ValueFormat | str | None = None,  # only if there is a value axis
    show_value_axis: bool = True,      # same: tick labels of the value axis
    show_grid: bool = True,            # same: grid lines
    tooltip_fields: list[str] | None = None,  # extra columns in the tooltip
    selection_name: str | None = None,        # click -> Streamlit event
    zoom: bool = False,                # only if the chart has continuous scales
    pan: bool = False,
) -> alt.Chart | alt.LayerChart:
```

Rules:

1. **No Streamlit** in `src/`. Pure function: it returns the chart, doesn't draw it and
   doesn't modify `df` (work on a copy).
2. **Data is prepared in pandas.** Altair receives the data ready: no
   `transform_aggregate`, `transform_bin`, `transform_density`, etc. The only thing allowed
   is `transform_filter` on columns already computed (e.g. `show_label`).
3. **Long format.** Several series = a `series` column. For wide data there is
   `core.to_long`.
4. **Column types**: dates as `:T` (allows zoom/pan); categories as `:N` keeping the input
   order (`sort=order`).
5. **Size and title** always with `core.finalize` (it applies padding designed for Streamlit
   and chooses the renderer: canvas from `CANVAS_MIN_ROWS` rows, SVG otherwise; it respects
   one already set with `core.with_renderer`).
6. **Axis titles** hidden unless they are passed.
7. **Tooltip** always, with formatted values (`value_format`) and titles in English, built
   with `core.build_tooltip` to support `tooltip_fields`.
8. **Hover**: highlight the element closest to the cursor (`core.hover_selection`) when the
   chart has discrete elements (points, bars). With many marks, the highlight goes in a layer
   filtered by the hover (only that mark exists) and the chart sets its domains with
   `core.static_domains`: a conditional opacity or size re-encodes all the marks on each
   cursor movement, and a filtered layer without fixed domains makes the scales (and with
   them all the layers) recompute. In maps, the extent is also fixed (`_geo.points_fit`):
   without it, the filtered layer recomputes the projection. `tests/test_domain.py` checks
   that the drawing doesn't change.
9. **Click**: `selection_name` with `core.click_selection`, with visual feedback (opacity or
   size) on what is selected.
10. **Zoom/pan**: `zoom` and `pan` parameters (default `False`) with `core.scale_selection`,
    only if there are continuous scales. If the chart doesn't support it, they aren't exposed
    and the docstring says so.
11. **Each parameter (selection) is added to a single layer** (`core.add_params`); if it is
    repeated in several, Vega raises a duplicate parameter error.
12. **Colors** from `core.theme` (nothing hard-coded in the chart). Text (`mark_text`) is
    colored explicitly with mid tones: Streamlit's theme doesn't style it and in dark mode it
    would be black. Streamlit only changes the color *scales* and the default color of the
    marks: a palette color (categorical, sequential or diverging) is **never** written in the
    mark, or it would stay as the package's with any theme. A scale is used; for a single
    color, `theme_color()` (plus `with_theme_color(data)`); to paint another layer (fill,
    reference line, text) in the color of a series, `scale_color(series)` / `scale_gradient`
    or `luminance(scale('color', ...))`. Only the semantic ones (`POSITIVE`, `NEUTRAL`...)
    are written in the mark. `tests/test_theme.py` (`_THEMED`) checks that the spec has no
    colors of the categorical palette.
13. **Robust data**: NaN, empty DataFrame, a single row, repeated values.
14. **Docstring** in English explaining each parameter.
15. **Value axis** (the quantitative one: y when vertical, x when horizontal) always with
    `core.value_axis`, which applies `axis_format`, `show_value_axis` (tick labels, ticks and
    title) and `show_grid` (grid). Never `axis=None`: the other layers share the scale with
    their default axis and Vega-Lite fails when merging them (`to_dict()` doesn't catch it).
    Every chart with a value axis is added to `CHARTS` in `tests/test_value_axis.py`, which
    also compiles the spec with `vl-convert`.

Common options (only when the chart needs them): `show_labels` / `max_labels` (with
`core.top_n_mask`), `auto_scale_y` (y axis without forcing 0), legend highlight, crosshair.

Every chart with `show_legend` also has `legend_position` (`core.legend.LegendPosition`:
`"top"`, `"bottom"`, `"left"` or `"right"`), checked with `check_legend_position`, and is added
to `POSITIONS` in `tests/test_legend.py`. In a chart with a figure centered in the width (donut,
ROC, precision-recall, prediction error) the legend goes next to the figure: at the sides the
chart places it, and at the top and bottom `core.legend.center_legend` centers it and
`core.legend.legend_columns` wraps it. A heatmap with square cells (and the confusion matrix) only
centers it at the top and bottom.

## Definition of done (per chart)

- [ ] Function in `src/grapharium/<category>/<name>.py` following the contract
- [ ] Re-exported in `<category>/__init__.py` and in `grapharium/__init__.py`
- [ ] Page `gallery/<category>/<name>.py` (template below)
- [ ] Icon `gallery/icons/<category>/<name>.svg` (square, pastel background of its category)
- [ ] Section in `notebooks/<category>.ipynb` (it runs on its own, with its setup cell;
      `tests/test_notebooks.py` checks that every chart is there)
- [ ] Smoke test in `tests/` (it is built with several parameter combinations and `to_dict()`
      doesn't fail); if it has a value axis, added to `CHARTS` in `tests/test_value_axis.py`;
      if not, to `OTHER` in `tests/test_export.py` (it is exported to SVG/PNG/JPEG with
      `save_image`)
- [ ] Checked in Streamlit (light and dark theme) and in its notebook
- [ ] Row in the README table

### Gallery page template

```python
"""Practical example of <name>_chart."""

import streamlit as st
from altair.datasets import data

import grapharium as gph
from code_expander import show_code, show_params
from page_header import page_header

page_header("<Chart name>", "<What question it answers, in one line>")
show_params(gph.xxx_chart)

df = ...  # real dataset, prepared in pandas

st.subheader("Basic")
with show_code():
    st.altair_chart(gph.xxx_chart(df, ...))

st.subheader("<Main option>")
with show_code():
    st.altair_chart(gph.xxx_chart(df, ...))

st.subheader("Selection")
with show_code():
    event = st.altair_chart(
        gph.xxx_chart(df, selection_name="sel"),
        on_select="rerun",
        selection_mode="sel",  # only the click reaches Python; the hover stays in the browser
    )
    st.write(event.selection)
```

`page_header(title, caption)` (`gallery/page_header.py`) draws the header: the chart icon
(`gallery/icons/<category>/<name>.svg`, found automatically by the name of the page) to the
left of the title and the description below.
`show_params(fn)` (`gallery/code_expander.py`) adds a closed expander at the top with the
parameters of the function (name, type, default and the accepted values of Literal and bool,
read from the signature); `tests/test_gallery.py` checks that each page calls it with its
chart.
`show_code()` draws the block and, below it, an expander with its code, without comments.
Only the chart call goes inside the block (data preparation stays outside) and with the
arguments written out: no shared `**kwargs`, so the code can be copied as is. If the first
argument of `gph.<name>_chart(...)` is a DataFrame, the expander also has a "Data" tab with
that DataFrame (rows, columns and the type of each one): it is detected automatically by
evaluating that expression with the variables of the page, so it must be a variable or
expression of the page (`df`, `kpis["rain"]`), not something created inside the block.

The menu and the home (`gallery/home.py`, with a search box) come from `gallery/catalog.py`,
which reads the title and description of each page's `page_header` with `ast`: they must be
literal texts (checked by `tests/test_gallery.py`). A new category is added to `SECTIONS` in
`catalog.py` (name, icon and description).
The icon of each chart also appears on its home card (`home.py`).

Datasets: `altair.datasets` (`data.cars()`, `data.stocks()`, `data.seattle_weather()`,
`data.iris()`...). For ML, scikit-learn datasets (`load_breast_cancer`, ...).
