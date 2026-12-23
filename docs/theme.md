# Theme options

What can be changed in the look of the charts, beyond the colors, and where each option
applies. The colors (palettes, `palette`, semantic colors) are in [colors.md](colors.md).

## 1. Where the theme comes from

| Where | Theme | What to do |
|---|---|---|
| Streamlit | the app's theme (`gallery/.streamlit/config.toml`), light or dark | nothing: `st.altair_chart` applies it |
| Notebooks | the package theme (light version of the app's) | `gph.enable_theme()` once per notebook |
| Images (`save_image`, `to_image`) | the package theme | nothing: `theme=True` by default |

Streamlit's theme overrides most of the package theme (color scales, axes, legends). What
the chart writes in its own spec stays: the grid style, the semantic colors and the
renderer. The options below say where they show.

## 2. Global options (all the charts built afterwards)

| Function | What it changes | Streamlit | Notebooks |
|---|---|---|---|
| `gph.enable_theme(background=...)` | the package theme and the chart background | not needed | yes |
| `gph.set_grid_style(style)` | stroke of the grid lines | yes | yes |
| `gph.set_hover(enabled)` | highlight of the element under the cursor | yes | yes |
| `gph.set_palette(...)` / `gph.reset_palette()` | theme colors ([colors.md](colors.md)) | semantic colors only | yes |

```python
import grapharium as gph

gph.enable_theme()               # notebooks: white background
gph.set_grid_style("dashed")     # dashed grid lines
gph.set_hover(False)             # no highlight on hover (the tooltip still shows)
```

They apply to the charts **built afterwards**: a chart already built (or stored with
`st.cache_data`) doesn't change, it has to be built again. They are module variables, so
the value applies to the whole Python process: in a Streamlit app with several users, what
one session changes is seen by all. Call them once, at the top of the app or the notebook.

## 3. Background

`gph.enable_theme()` paints the charts on white (`NOTEBOOK_BACKGROUND`, the
`backgroundColor` of `[theme.light]` in `config.toml`), so they read the same with the
notebook in light or dark mode. The package theme is the light version: on a transparent
background in a dark notebook, the gray text and the grid are hard to read.

```python
gph.enable_theme()                       # white (default)
gph.enable_theme(background="#f7f7f7")   # any CSS color
gph.enable_theme(background=None)        # transparent: the notebook's background
```

| Where | Background |
|---|---|
| Streamlit | transparent: the app's background (light or dark) |
| Notebooks | `enable_theme(background=...)`: white by default |
| Images | `save_image(..., background=...)`: `"white"` by default; `None` = transparent (SVG and PNG; JPEG has no transparency) |

The same color is also painted with CSS behind the canvas: with a non-integer screen zoom
(125 %, 150 %), Vega's partial redraw on each hover leaves the edge of the redrawn area
semi-transparent, and on a dark notebook you would see gray frames around the points.

## 4. Grid style

`gph.set_grid_style(style)` changes the stroke of the grid lines:

| Style | Stroke |
|---|---|
| `"solid"` (default) | continuous line |
| `"dashed"` | dashes: 6 px of stroke, 4 px of gap |
| `"dotted"` | dots: 1 px of stroke, 3 px of gap |

```python
gph.set_grid_style("dotted")
gph.line_chart(df, x="date", y="price", series="symbol")
```

- It applies to every grid drawn by the package: the value axis of all the charts and the
  other grids (e.g. `gantt` with `grid_lines`).
- It works in Streamlit too: the style is written on each axis, not in the theme's config,
  which Streamlit overrides.
- The default is `GRID_STYLE` in `core/theme.py`; an invalid style raises `ValueError`.
- The grid color comes from the theme (`GRID`, light gray, in notebooks; Streamlit's in the
  app).

To show or hide the grid in **one chart**, use its parameters:

| Parameter | Charts | What it does |
|---|---|---|
| `show_grid` | the ones with a value axis | `False` hides the grid lines of the value axis |
| `show_value_axis` | the ones with a value axis | `False` hides the tick labels and the title of the value axis (the grid stays if `show_grid`) |
| `grid_lines` | gantt | `"both"`, `"vertical"` or `"horizontal"` (with `show_grid=True`) |

## 5. Hover

By default, the element under the cursor is highlighted: the rest is dimmed, or its
outline, its point or the crosshair is drawn, depending on the chart.

```python
gph.set_hover(False)   # no highlight
gph.set_hover(True)    # back to the default
```

With hover off:

- The **tooltip** still shows (also on the point closest to the cursor in lines and
  scatter).
- **Click** (`selection_name`), **zoom/pan** and the **legend** highlight keep working.

`enabled` must be a `bool` (`TypeError` otherwise). The default is `HOVER_ENABLED` in
`core/theme.py`.

## 6. Reference line strokes

The reference lines (`ref_lines=[gph.RefLine(...)]` in line, dual_axis, forecast, scatter,
histogram, histogram_boxplot and dumbbell) and the series lines (`line_dash` in line and
dual_axis) take a named stroke or a list of px `[dash, gap, ...]`:

| Stroke | Pattern (px) |
|---|---|
| `"solid"` | continuous |
| `"dashed"` | 6, 4 (the default of `RefLine`) |
| `"dotted"` | 1, 3 |
| `"dashdot"` | 6, 3, 1, 3 |

```python
gph.line_chart(df, x="date", y="price",
               ref_lines=[gph.RefLine("mean", label="Mean", dash="dotted"),
                          gph.RefLine(500, label="Target", dash=[8, 2])])
```

Their color is that of their series, or `NEUTRAL` gray without a series; `RefLine(color=...)`
sets one of its own ([colors.md](colors.md)).

## 7. Renderer (SVG or canvas)

Each chart picks how it is drawn in the browser from the amount of data: **canvas** with
`CANVAS_MIN_ROWS` (500) rows or more, adding up the layers, and **SVG** with fewer. Canvas
redraws faster when there is a lot of data; SVG stays sharp with the browser zoom and is
accessible to screen readers. To force one in a chart:

```python
chart = gph.with_renderer(gph.scatter_chart(df, x="x", y="y"), "svg")  # or "canvas"
```

It works in Streamlit and in notebooks, and doesn't change the exported images.
`choropleth` and `surface_map` always use canvas (in SVG the tooltip gets stuck when the
cursor leaves the map).

## 8. Size and texts of one chart

These aren't part of the theme, but every chart has them (see the contract in
[CONTRIBUTING.md](../CONTRIBUTING.md)):

| Parameter | Default | What it does |
|---|---|---|
| `width` | `"container"` | adapts to the container; an `int` = fixed px |
| `height` | `400` | px |
| `title` | `None` | chart title (none by default) |
| `x_title` / `y_title` | `None` | axis titles (hidden by default) |
| `value_format` | `",.2f"` | d3 format of the values in the tooltip and the labels |
| `axis_format` | `None` | d3 format of the value axis tick labels (`None` = Vega's automatic one) |

## 9. Changing the defaults in the package

The defaults are constants in `src/grapharium/core/theme.py`:

| Constant | Default | What it is |
|---|---|---|
| `GRID_STYLE` | `"solid"` | grid style (`set_grid_style` changes it at run time) |
| `HOVER_ENABLED` | `True` | hover on or off (`set_hover`) |
| `NOTEBOOK_BACKGROUND` | `"#FFFFFF"` | notebook background (`enable_theme(background=...)`) |
| `GRID` | `"#E4E8EC"` | grid color in notebooks |
| `FONT` | `"sans-serif"` | font of the notebook theme |
| `GRID_DASHES`, `LINE_DASHES` | see sections 4 and 6 | stroke patterns |

The palettes in that file are a copy of `gallery/.streamlit/config.toml`: if you change one,
change the other (`tests/test_theme.py` checks it).
