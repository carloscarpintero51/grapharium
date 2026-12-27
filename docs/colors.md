# Colors and palettes

How the colors of the charts are chosen, from the general to the specific. The other theme
options (background, grid style, hover...) are in [theme.md](theme.md).

## 1. The theme (all the charts)

By default, every chart uses the theme's palettes:

| Palette | What for |
|---|---|
| categorical | series, categories, slices (one per color, cycling) |
| sequential | values from low to high (heatmap, choropleth...) |
| diverging | values with a center (negative and positive) |
| semantic | `positive`, `negative`, `warning`, `neutral` (increases/decreases, traffic lights, gray tracks) |

- **Streamlit**: the palettes come from `gallery/.streamlit/config.toml`
  (`chartCategoricalColors`, `chartSequentialColors`, `chartDivergingColors`) and change
  with light/dark mode.
- **Notebooks**: `gph.enable_theme()` applies the package theme (`light` by default) with a
  white background, so the charts are readable even if the notebook is in dark mode.
  `gph.set_theme("dark")` changes to another theme (see [theme.md](theme.md#3-themes)).
  `gph.enable_theme(background="#f7f7f7")` uses another color and `background=None` leaves
  it transparent. The same color is painted with CSS behind the canvas: with a non-integer
  screen zoom (125 %, 150 %), Vega's partial redraw on each hover leaves the edge of the
  redrawn area semi-transparent, and on a dark notebook you would see gray frames around
  the points.
- **Changing them for all the charts**: `gph.set_palette(...)` (and `gph.reset_palette()`
  to go back to the colors of the theme).

```python
gph.set_palette(categorical=["#264653", "#2a9d8f", "#e9c46a"], positive="#2e7d32")
```

> In Streamlit, `set_palette` only changes the **semantic** colors: the
> categorical/sequential/diverging palettes are overridden by `config.toml`.

## 2. `palette` and `reverse_palette` (one chart)

Custom colors for a single chart, without touching the theme:

```python
gph.line_chart(df, x="date", y="price", series="symbol", palette="dark2")
gph.stacked_bar_chart(df, x="month", y="days", series="weather",
                      palette=["#9aa5b1", "#3b78c2", "#f2b134", "#8ec5e8"])
gph.donut_chart(df, x="weather", y="days", reverse_palette=True)
gph.line_chart(df, x="date", y="price", series="symbol",
               palette={"AAPL": "#555555", "GOOG": "#e45756"})  # the rest, in gray
```

- `palette`:
  - **text**: a Vega scheme by name (`"tableau10"`, `"set2"`, `"blues"`, `"viridis"`,
    `"redblue"`...; full list at
    [vega.github.io/vega/docs/schemes](https://vega.github.io/vega/docs/schemes/)).
  - **list** of CSS colors (at least 2). On a categorical scale, one per series in the
    order of the data (cycling if there are more). On a continuous one, from the lowest to
    the highest value, and Vega interpolates between them.
  - **dict** `{category: color}` (categorical scales only): each category with its color,
    regardless of the order in which the chart draws them. Those missing from the dict go
    in gray (`NEUTRAL`), useful to highlight a few. The keys are compared as text (`"2024"`
    works for the year 2024). On a continuous scale, a dict is used as a list in its order.
  - `None` (default): the theme's palette.
- `reverse_palette`: reverses the order of the colors, the theme's too. It doesn't apply to
  a dict: each category already has its color.
- An invalid palette (a name that doesn't exist, fewer than 2 colors) raises `ValueError`
  before building the chart.
- **A custom palette looks the same in light and dark mode**: it no longer follows
  `config.toml`.
- Whatever depends on the color of a series follows it: the `area` fill, the reference
  lines of that series, the radar fill, the color of the text on the segments (light or
  dark depending on the background).

### Charts that support it

| Scale | Charts |
|---|---|
| Categorical (series, slices, groups) | line, dual_axis, forecast, grouped_bar, stacked_bar, percent_stacked_bar, donut, treemap, packed_bubble, progress_bar, radar, dumbbell, bump, isotype, gantt, sankey, connection_map, cluster, prediction_error |
| Depending on `color_scheme` | scatter, histogram, boxplot, bubble_map, point_map, heatmap, choropleth, surface_map, bipolar_bar |
| Sequential | confusion_matrix, extremes_line |

`dumbbell` also supports `diverging=True`: the series take the diverging palette (the first
and the last one at the ends, the middle one in `NEUTRAL` gray, because the center of a
diverging palette is barely visible on the background) and the legend becomes "inline". The
gradient of the line (`line_color="gradient"`) reads the colors from the scale in Vega, so
it follows the Streamlit theme.

`gantt` accepts the dict with one difference: its legend follows the order of the dict (in
the others, that of the data).

## 3. `color_scheme` (which type of scale)

In the charts whose color column can be of several types, `color_scheme` chooses the scale
and `palette` its colors:

| Value | Scale |
|---|---|
| `"auto"` | the chart decides from the data: e.g. in scatter, categorical with text and sequential with numbers; in the maps and the heatmap, diverging if the values fall on both sides of `color_midpoint` and sequential if not (see the docstring of each one) |
| `"categorical"` | one color per category |
| `"sequential"` | from low to high |
| `"diverging"` | with a center (usually 0) |
| `"single"` | a single color (bubble_map, point_map) |

Give each scale a scheme of its type: a sequential scheme (`"blues"`) on a categorical scale
leaves series that look almost the same, and a categorical one on a diverging scale loses
the center.

## 4. `color` (a single color)

Charts with a single indicator or a single series use `color` (a CSS color) instead of
`palette`: kpi_donut, gauge, linear_gauge, histogram_boxplot. `None` = the first color of
the categorical palette.

progress_bar has both: with `color=None` each row takes a color of the palette (`palette`);
with `color`, all of them take that color and `palette` isn't used.

> In scatter, bubble_map, point_map and gantt, on the other hand, `color` is **the name of
> the column** that gives the color.

## 5. What `palette` doesn't change

The **semantic** colors have a meaning and don't follow any palette: increases and decreases
in waterfall, the target in target_bar, the extremes in extremes_line, the `thresholds`
zones in the gauges, the gray tracks and lines. They are changed for all the charts with
`gph.set_palette(positive=..., negative=..., warning=..., neutral=...)`. Mid tones work best,
so they are readable on light and dark backgrounds.

## 6. Semantic colors of one chart (`<role>_color`)

To change them in a single chart, without touching the theme (in Streamlit, `set_palette`
changes module variables: it would affect every session), each role has its parameter. None =
the theme's semantic color; a custom color looks the same in light and dark mode and isn't
swapped by `invert_colors` / `over_target`.

| Chart | Parameters (None =) |
|---|---|
| waterfall | `increase_color` (green), `decrease_color` (red), `total_color` (gray); with `invert_colors`, green and red swapped |
| bar | `positive_color` (green), `negative_color` (red); only with `sign_colors="semantic"` |
| target_bar | `below_color` (gray), `over_color` (red with `over_target="bad"`, green with `"good"`) |
| extremes_line | `max_color` (green), `min_color` (red) |
| gantt | `today_color` (red): the today line and its label (the text picks light or dark if it is hex) |
| histogram | `threshold_color` (green with `over_threshold="good"`, red with `"bad"`) |
| gauge, linear_gauge | `zone_colors`: one color per zone |

```python
gph.waterfall_chart(df, increase_color="#2272b4", decrease_color="#f49d12")
gph.target_bar_chart(df, over_target="good", over_color="#7c5cc4")
```
