# Template to request a new chart

Copy this template, fill it in and paste it in a new issue along with the reference image.
It only describes what is **specific** to the chart: the base contract (tooltip, hover,
selection, width, colors, etc.) is already in [CONTRIBUTING.md](../CONTRIBUTING.md) and
always applies.

Sections that don't apply can be deleted; if you aren't sure about something, write "you
decide" (don't leave it out: an omission is ambiguous, "you decide" isn't).

If you don't know what an option means, see the [glossary](#glossary-of-options) at the end.

---

```markdown
# New chart: <name>

## 1. Identity
- Function: `<name>_chart`
- Category: distribution | correlation | ranking | part_of_whole | evolution | flow | map | ml | custom
- Visual reference: <attached image / link>
  - Take from the reference: <shape, annotations, layout, colors...>
  - Ignore: <what doesn't apply>

## 2. Purpose
- What question does it answer?
- Main use: Streamlit | notebook | both
- Typical size: <1/3 column, full width, KPI card...>

## 3. Input data
- Minimal example (3-5 rows):

  | <col> | <col> | <col> |
  |-------|-------|-------|

- Columns:

  | parameter | default column | type (N/O/Q/T) | required | description |
  |-----------|----------------|----------------|----------|-------------|

- Edge cases to handle: <NaN, negatives, 1 row, many categories (>N), ties...>
- Dataset for the example: <altair.datasets / sklearn / you decide>

## 4. Visual encoding
- x / y / color / size / shape / facet:
- Order, scale (log, start at 0...), palette (categorical, sequential, diverging):

## 5. Interactivity
- Zoom / pan: no | zoom | pan | both (continuous axes only)
- Extras: brush | legend highlight | crosshair | slider | linked views | none
- Selection in Streamlit: which field(s) should the click return?
- Exceptions to the base: <e.g. "no hover">

## 6. Labels and annotations
- What is labeled? Is there a limit to avoid overlaps?
- Reference lines or bands (mean, target, threshold)?

## 7. Configurable parameters wanted
- `<param>: <type> = <default>` — <what for>

## 8. Out of scope
- <what it must NOT do>

## 9. Acceptance criteria
- [ ] <criterion specific to this chart>
```

---

## Glossary of options

### Columns table (section 3)

Each row is a **DataFrame column** the chart needs, seen from the function:

| Cell | What to write | Example |
| ---- | ------------- | ------- |
| **parameter** | Name of the function argument that receives the name of that column | `x`, `y`, `series`, `size` |
| **default column** | Column name used if you don't pass that argument (its default in the signature) | `"category"`, `"value"`, `None` |
| **type (N/O/Q/T)** | What kind of data it holds (see [column types](#column-types-section-3)) | `T` for dates, `Q` for numbers |
| **required** | **yes** if the chart can't be drawn without it; **no** if it is optional (default `None`) | `x`: yes, `series`: no |
| **description** | What it represents in the chart | "One line per value" |

Example for a line chart with `data.stocks()`.

Minimal data:

| date | symbol | price |
| ---- | ------ | ----- |
| 2000-01-01 | AAPL | 25.94 |
| 2000-01-01 | MSFT | 39.81 |
| 2000-02-01 | AAPL | 28.66 |

Columns table:

| parameter | default column | type (N/O/Q/T) | required | description |
| --------- | -------------- | -------------- | -------- | ----------- |
| `x` | `"date"` | T | yes | Date of each point, on the x axis |
| `y` | `"value"` | Q | yes | Value of each point, on the y axis |
| `series` | `None` | N | no | If passed, draws one line per value (e.g. `symbol`) |

Notes:

- **Parameter and column aren't the same.** The parameter is fixed in the function (`y`);
  the column is whatever name it has in your DataFrame, and it can be changed:
  `line_chart(df, y="price")`. The default only says which name is expected if you don't
  give one.
- **The defaults are generic** (`"category"`, `"value"`, `"date"`), not those of the example
  dataset, so the function doesn't depend on a specific dataset.
- **Only columns, not options.** `show_labels`, `height`, etc. aren't DataFrame columns:
  they go in section 7 (configurable parameters).
- **If you don't know what to write**, put "you decide". The most useful part is the minimal
  data example: almost the whole table can be worked out from it.

### Column types (section 3)

| Type | Name | What it is | Example |
| ---- | ---- | ---------- | ------- |
| `N` | Nominal | Categories with no natural order | country, product, species |
| `O` | Ordinal | Categories with an order | size S/M/L, level low/medium/high |
| `Q` | Quantitative | Continuous numbers | price, temperature, amount |
| `T` | Temporal | Dates or times | sale date, month |

### Scale and palette (section 4)

- **Start at 0**: the axis starts at 0. Mandatory for bars (otherwise it exaggerates the
  differences); for lines it is usually better to let the axis fit the data.
- **Log scale**: each step of the axis multiplies (1, 10, 100...). Useful when the values go
  from very small to very large. It doesn't support 0 or negatives.
- **Categorical palette**: a different color per category, with no order (series, groups).
- **Sequential palette**: a single hue from light to dark for a value that goes from low to
  high (density, amount).
- **Diverging palette**: two hues that move apart from a meaningful center (0, the mean, a
  target): one color above it, the other one below.

### Interactivity (section 5)

| Option | What it does | Typical example |
| ------ | ------------ | --------------- |
| **Zoom** | Zoom in/out with the mouse wheel | See the detail of a stretch of a long series |
| **Pan** | Move the view by dragging | Go through the series after zooming in |
| **Brush** | Drag to draw a rectangle (or strip) that selects what falls inside | Select a group of points in a scatter to highlight them |
| **Legend highlight** | Click a legend item: that series is highlighted and the others are dimmed | Isolate one line among many |
| **Crosshair** | Guide lines that follow the cursor and mark the value on the axes | Read the value of all the series on the same date |
| **Slider** | A slider inside the chart itself that changes a parameter | Choose a year and show only that year |
| **Linked views** | Several charts in one chart (`hconcat`/`vconcat`); what you do in one affects the other | A brush on a timeline that filters a histogram |
| **Selection in Streamlit** | The click returns the fields of the selected element to Python | Click a bar to filter a table below |

Notes:

- **Zoom/pan** only make sense on continuous axes (`Q`, `T`), not on categories.
- **Linked views** only work within a single Altair chart. Two separate `st.altair_chart`
  don't communicate with each other; use the Streamlit selection for that.
- **Performance of the selection in Streamlit**: the selection itself is light (it runs in
  the browser, like the hover). The expensive part is that, with `on_select="rerun"`, each
  click runs the whole script again. In a dashboard with several charts:
  - turn it on only where it is needed (`selection_name=None` by default);
  - use `@st.cache_data` so the data isn't computed again on each rerun;
  - use `@st.fragment` so the click only reruns the affected part of the page.

### Labels and annotations (section 6)

- **Labels**: text with the value next to the element (bar, point). With many elements they
  overlap, so their number is limited (e.g. only the 10 largest).
- **Reference line**: marks **one specific value** (mean, target, threshold) with a
  horizontal or vertical line. It answers "is it above or below X?".
- **Reference band**: marks **a range** between two values (confidence interval, normal
  zone, mean ± 1 standard deviation) with a shaded area. It answers "is it inside or outside
  the range?".
- **Hide the value axis / grid**: already part of the base in every chart with a value axis
  (`show_value_axis`, `show_grid`), no need to ask for it. Useful when the labels already
  give each value and the axis numbers are redundant.
