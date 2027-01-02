# Theme options

What can be changed in the look of the charts, beyond the colors, and where each option
applies. The colors (palettes, `palette`, semantic colors) are in [colors.md](colors.md).

## 1. Where the theme comes from

| Where | Theme | What to do |
|---|---|---|
| Streamlit | the app's theme (`gallery/.streamlit/config.toml`), light or dark | nothing: `st.altair_chart` applies it |
| Notebooks | the package theme: `light` by default, `dark`... | `gph.set_theme()` or `gph.set_theme("dark")` once per notebook |
| Images (`save_image`, `to_image`) | the package theme | nothing: `theme=True` by default |

In Streamlit the charts don't carry the package theme, so the color scales, the axes and the
legends are those of the app. What the chart writes in its own spec stays: the grid style, the
semantic colors and the renderer. The options below say where they show.

## 2. Global options (all the charts built afterwards)

| Function | What it changes | Streamlit | Notebooks |
|---|---|---|---|
| `gph.set_theme(name, background=...)` | the theme: palettes, semantic colors, grid, background, text and font | not needed ([section 3](#3-themes)) | yes |
| `gph.set_grid_style(style)` | stroke of the grid lines | yes | yes |
| `gph.set_hover(enabled)` | highlight of the element under the cursor | yes | yes |
| `gph.set_palette(...)` / `gph.reset_palette()` | theme colors ([colors.md](colors.md)) | semantic colors only | yes |

```python
import grapharium as gph

gph.set_theme("dark")            # notebooks: the theme (set_theme() = "light")
gph.set_grid_style("dashed")     # dashed grid lines
gph.set_hover(False)             # no highlight on hover (the tooltip still shows)
```

They apply to the charts **built afterwards**: a chart already built (or stored with
`st.cache_data`) doesn't change, it has to be built again. They are module variables, so
the value applies to the whole Python process: in a Streamlit app with several users, what
one session changes is seen by all. Call them once, at the top of the app or the notebook.

## 3. Themes

`gph.set_theme(name)` changes the whole look at once, in notebooks and in the exported images:

```python
gph.set_theme()                  # the default one, "light"
gph.set_theme("dark")            # another one, from now on
gph.set_theme("dark", background=None)   # dark theme, transparent background
gph.available_themes()           # the names of all of them
gph.set_theme("brand.json")      # a theme of your own (below)

with gph.set_theme("dark"):      # only inside the block
    gph.save_image(gph.bar_chart(df), "sales.png")
```

| Theme | Background | What it is for |
|---|---|---|
| `light` (default) | white | the look of the gallery in light mode |
| `dark` | almost black | the look of the gallery in dark mode |
| `nord` | dark blue-gray | dark, with muted and cooler colors ([Nord](https://www.nordtheme.com)) |
| `solarized_light` | cream | light and warm ([Solarized](https://ethanschoonover.com/solarized)) |
| `colorblind` | white | series that can be told apart with color blindness ([Okabe-Ito](https://jfly.uni-koeln.de/color)); increases and decreases in blue and dark orange |

- `background` is that of the theme by default; a CSS color or `None` (transparent) changes it
  ([section 4](#4-background)). Each call sets it again: it isn't kept from an earlier one.
- It undoes the changes of `set_palette`. To adjust a color of a theme, call `set_palette`
  afterwards; `reset_palette()` goes back to the colors of the theme.
- Build the charts after choosing the theme: the palettes, the grid and the background are
  applied when the chart is drawn, but the semantic colors are written when it is built.
- In a notebook, a chart is drawn at the end of the cell, when the `with` is already over:
  show it inside the block with `display(chart)`.
- **Streamlit**: it isn't needed, the charts already follow the light/dark mode of the app. If
  it is called, the charts take that theme and stop following the app (and it applies to every
  session, like the rest of the global options).

### A theme of your own

A JSON file with the colors of a brand or a project, without touching the package:

```json
{
  "base": "dark",
  "background": "#1B211C",
  "grid": "#364038",
  "categorical": ["#8FBF7F", "#D9A05B", "#7FB5B5", "#C98B9B"],
  "sequential": ["#2A332C", "#4B6248", "#6D9163", "#8FBF7F"],
  "font": "Georgia, serif"
}
```

```python
gph.set_theme("brand.json")      # a text ending in .json, or a Path
```

Ten examples, inspired by the colors of known brands, are in
[notebooks/custom_themes/](../notebooks/custom_themes/custom_themes.ipynb).

- Its keys are the fields of the table below, all of them optional: what isn't there comes from
  `base`, the name of a theme of the package (`"light"` by default). Colors are `"#RRGGBB"`.
- A relative path starts at the folder where Python runs (in Jupyter, that of the notebook).
- A misspelled key or an invalid color raises a `ValueError` that names the file, and the theme
  in use doesn't change.
- The file is read on each call: after editing it, call `set_theme` again.
- If `background` changes, choose a `base` of the same kind (light or dark) or set the palettes
  too: the sequential one starts close to the background, and the diverging one has its center
  there. The contrast isn't checked; the limits for the themes of the package are a good guide
  ([themes.md](themes.md#3-what-the-tests-check)).
- It isn't in `available_themes()`, which only lists the themes of the package.

### What a theme can set

Each theme of the package is a file of `src/grapharium/themes/` with a `THEME`; the name of the file is the
name of the theme. What it can set (`Theme`, in `themes/_base.py`):

| Field | Default (themes of the package) | What it is |
|---|---|---|
| `background`, `grid` | required | background of the charts and grid lines |
| `categorical`, `sequential`, `diverging` | required | palettes ([colors.md](colors.md)) |
| `positive`, `negative`, `warning`, `neutral` | mid tones, readable on light and dark | semantic colors |
| `text` | `None` = `neutral` | title, axes and legend |
| `font` | `"sans-serif"` | CSS font family, ending in a generic one (`"Georgia, serif"`) |

The font has to be installed on the system: the package doesn't download it. Font sizes aren't
part of the theme. `tests/test_themes.py` checks every theme of the folder: contrast of the
marks, the text and the grid, order of the sequential palette and font. The image of each theme
and how to propose a new one are in [themes.md](themes.md).

## 4. Background

`gph.set_theme()` paints the charts on the background of the theme (white in `light`), so
they read the same with the notebook in light or dark mode. On a transparent background in a
notebook of the other mode, the grid and the palettes are hard to read.

```python
gph.set_theme()                          # the theme's: white by default
gph.set_theme(background="#f7f7f7")      # any CSS color
gph.set_theme("dark", background=None)   # transparent: the notebook's background
```

| Where | Background |
|---|---|
| Streamlit | transparent: the app's background (light or dark) |
| Notebooks | the theme's (white in `light`), or `set_theme(..., background=...)` |
| Images | the theme's (white in `light`), or `save_image(..., background=...)`; `None` = transparent (SVG and PNG; JPEG has no transparency). The `background` of `set_theme` doesn't apply |

The same color is also painted with CSS behind the canvas: with a non-integer screen zoom
(125 %, 150 %), Vega's partial redraw on each hover leaves the edge of the redrawn area
semi-transparent, and on a dark notebook you would see gray frames around the points.

## 5. Grid style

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
- The grid color comes from the theme (its `grid` field in notebooks; Streamlit's in the app).

To show or hide the grid in **one chart**, use its parameters:

| Parameter | Charts | What it does |
|---|---|---|
| `show_grid` | the ones with a value axis | `False` hides the grid lines of the value axis |
| `show_value_axis` | the ones with a value axis | `False` hides the tick labels and the title of the value axis (the grid stays if `show_grid`) |
| `grid_lines` | gantt | `"both"`, `"vertical"` or `"horizontal"` (with `show_grid=True`) |

## 6. Hover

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

## 7. Reference line strokes

The reference lines (`ref_lines=[gph.RefLine(...)]` in line, dual_axis, forecast, scatter,
histogram, histogram_boxplot, dumbbell, boxplot, bar, grouped_bar, stacked_bar,
percent_stacked_bar, waterfall, gantt, target_bar, feature_importance, extremes_line, bump,
learning_curve, cluster, prediction_error, roc_curve and precision_recall) and the series lines
(`line_dash` in line and dual_axis) take a named stroke or a list of px `[dash, gap, ...]`:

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

## 8. Renderer (SVG or canvas)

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

## 9. Size and texts of one chart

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

## 10. Changing the defaults in the package

The colors and the font are in the file of each theme (`src/grapharium/themes/light.py` is the
default one). The rest are constants in `src/grapharium/core/theme.py`:

| Constant | Default | What it is |
|---|---|---|
| `GRID_STYLE` | `"solid"` | grid style (`set_grid_style` changes it at run time) |
| `HOVER_ENABLED` | `True` | hover on or off (`set_hover`) |
| `GRID_DASHES`, `LINE_DASHES` | see sections 5 and 7 | stroke patterns |

`light.py` and `dark.py` are a copy of `gallery/.streamlit/config.toml`: if you change one,
change the other (`tests/test_themes.py` checks it).
