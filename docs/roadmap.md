# Roadmap 2027

Improvements and ideas planned for grapharium this year, in order of priority. It is a guide,
not a promise: the project is maintained in spare time, so items can move, change or be dropped.

To comment on an item or work on one, open an [issue](https://github.com/carloscarpintero51/grapharium/issues)
first. New charts use the [chart request template](chart-request.md).

**Status:** ⬜ planned · 🟡 in progress · ✅ done

| # | Priority | Item | Type | Status |
|---|---|---|---|---|
| 1 | High | [Changelog and deprecation policy](#1-changelog-and-deprecation-policy) | Project | ⬜ |
| 2 | High | [Tests on more Python versions](#2-tests-on-more-python-versions) | Project | ⬜ |
| 3 | High | [Reference lines in bars and boxplots](#3-reference-lines-in-bars-and-boxplots) | All charts | ✅ |
| 4 | High | [Bands and notes](#4-bands-and-notes) | All charts | 🟡 |
| 5 | High | [Language and regional formats](#5-language-and-regional-formats) | All charts | ⬜ |
| 6 | Medium | [Stacked area chart](#6-stacked-area-chart) | New chart | ⬜ |
| 7 | Medium | [Violin and ridgeline charts](#7-violin-and-ridgeline-charts) | New chart | ⬜ |
| 8 | Medium | [Visual regression tests](#8-visual-regression-tests) | Project | ⬜ |
| 9 | Medium | [Large datasets](#9-large-datasets) | All charts | ⬜ |
| 10 | Medium | [Polars and other DataFrames](#10-polars-and-other-dataframes) | All charts | ⬜ |
| 11 | Low | [Funnel, Pareto and sparkline charts](#11-funnel-pareto-and-sparkline-charts) | New chart | ⬜ |
| 12 | Low | [Descriptions for screen readers](#12-descriptions-for-screen-readers) | All charts | ⬜ |
| 13 | Low | [Small multiples](#13-small-multiples) | All charts | ⬜ |
| 14 | Low | [Model explainability](#14-model-explainability) | New chart | ⬜ |
| 15 | Low | [Chart suggestions](#15-chart-suggestions) | Idea | ⬜ |

High priority goes first because it makes upgrades safer or improves many charts at once. Low
priority includes what is useful to fewer people and what needs a prototype before deciding.

## High priority

### 1. Changelog and deprecation policy

Anyone upgrading should be able to see what changed and what can break their code.

- `CHANGELOG.md` with the changes of each version, breaking ones first.
- A rule for renaming or removing parameters: the old name keeps working for at least one minor
  version, with a warning that says what to use instead.

### 2. Tests on more Python versions

The package declares Python 3.10 or later, but the tests only run on 3.12.

- Run them on the oldest and the newest supported versions.
- Add a run with the minimum versions of Altair and pandas declared in `pyproject.toml`.

### 3. Reference lines in bars and boxplots

The bar, grouped bar, stacked bar, percent stacked bar and boxplot charts, where a target or an
average is most common, take `ref_lines` too, in both orientations.

### 4. Bands and notes

Two more annotations, used the same way as `RefLine`:

- `RefBand`: a shaded range on an axis, such as a target range, a recession or a season.
- `Note`: a short text anchored to a point of the chart.

The goal is to have both, and `ref_lines`, in every chart where marking a value, a range or a point
helps to read it:

- **Available:** line, forecast, dual axis, scatter, boxplot, histogram, histogram with boxplot,
  dumbbell, the bar charts (bar, grouped, stacked and percent stacked), waterfall and gantt.
- **Pending:** target bar and feature importance; extremes line, bump and learning curve; clusters,
  prediction error, ROC and precision-recall.

The rest are left out on purpose: they have no axes to mark (donut, gauge, radar, treemap, sankey,
maps...), their color is the value (heatmap, confusion matrix) or they already have their own way to
do it (the zones of the linear gauge, the threshold of the PCA variance).

### 5. Language and regional formats

Month names, number separators and some tooltip titles ("Share", "Total", "Difference") are
always in English.

- One setting for all the charts, for example `gph.set_locale("es")`.
- It covers axes, labels, tooltips and exported images.
- **To check first:** Vega-Lite's `locale` setting works in exported images; it still has to be
  tested in Streamlit and Jupyter.

## Medium priority

### 6. Stacked area chart

How a total and its parts change over time, in absolute values or as a percentage.

### 7. Violin and ridgeline charts

The full shape of a distribution by category, where a boxplot hides details such as two peaks.
The density is computed in pandas/numpy, like the rest of the data.

### 8. Visual regression tests

Clipped titles and misplaced legends don't make `to_dict()` fail, so the current tests can miss
them.

- Compare an image of each chart with a reference image, with some tolerance.
- Run it on a single system, because fonts change the result.

### 9. Large datasets

The number of rows is what slows down a page with several charts the most.

- Line chart: fewer points while keeping peaks and valleys (LTTB algorithm).
- Scatter chart: an option to show density instead of every point.
- Both are optional, and the docs explain what is lost.

### 10. Polars and other DataFrames

Accept Polars, PyArrow and similar tables, converting them to pandas on input. Narwhals, which
is already installed with Altair, can do the conversion.

## Low priority

### 11. Funnel, Pareto and sparkline charts

- **Funnel:** how many are left at each step of a process, and the conversion between steps.
- **Pareto:** sorted bars with the cumulative percentage.
- **Sparkline:** a tiny line without axes, for KPI cards and tables.

Each one is a separate issue and pull request.

### 12. Descriptions for screen readers

A short automatic description of each chart (type, variables and range), which can be replaced
with your own text.

### 13. Small multiples

The same chart repeated for each category, with shared scales. It is one of the most useful ideas
here and also the hardest: Vega-Lite doesn't adapt the width of these views to the container, and
all the charts rely on that.

**First step:** a prototype with the line chart, to decide whether it is worth it.

### 14. Model explainability

SHAP summary, partial dependence and calibration curve. They go ahead if there are requests for
them, and without adding required dependencies.

### 15. Chart suggestions

`gph.suggest(df)` would propose suitable charts from the types of the columns. It is still an
idea: it needs a design before deciding.

## Out of scope

- **Dashboard pieces** (filters, page layout, navigation): grapharium only builds charts.
- **A second drawing engine** besides Altair: it would double the maintenance of every chart.
