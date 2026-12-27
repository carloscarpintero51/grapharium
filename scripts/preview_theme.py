"""
Draws the preview of one or more themes: an image with six charts that, together, use all the
colors of the theme (palettes, semantic colors, text, grid and background).

    python scripts/preview_theme.py nord          # docs/themes/nord.png
    python scripts/preview_theme.py               # every theme of the package

It is the image shown in docs/themes.md and the one to attach to the pull request of a new theme.
The package has to be installed in editable mode (see CONTRIBUTING.md). The data is made up and
always the same, so the previews of two themes can be compared.
"""

import argparse
import io
from pathlib import Path

import pandas as pd
from PIL import Image

import grapharium as gph
from grapharium.core.theme import active_background

OUTPUT = Path(__file__).parents[1] / "docs" / "themes"
WIDTH, HEIGHT = 360, 230  # px of the data area of each chart
COLUMNS = 3
MARGIN = 16  # px around each chart
SCALE = 1.5

_LINES = {"North": [12, 15, 14, 18, 21, 24], "South": [20, 18, 19, 16, 15, 13],
          "East": [8, 9, 12, 11, 14, 17], "West": [15, 14, 16, 20, 19, 22]}
_CHANGES = [("Jan", 42), ("Feb", 18), ("Mar", -25), ("Apr", 30), ("May", -12)]


def _charts() -> list:
    """The charts of the preview, built with the active theme."""
    size = {"width": WIDTH, "height": HEIGHT}
    lines = pd.DataFrame([
        {"month": month, "region": region, "sales": value}
        for region, values in _LINES.items()
        for month, value in zip(["Jan", "Feb", "Mar", "Apr", "May", "Jun"], values)
    ])
    parts = pd.DataFrame({"category": [f"Color {i}" for i in range(1, 9)],
                          "value": [20, 17, 15, 13, 11, 9, 8, 7]})
    cells = pd.DataFrame([
        {"x": x, "y": y, "value": (i + 1) * (j + 2)}
        for i, x in enumerate("ABCDEF") for j, y in enumerate(["Mon", "Tue", "Wed", "Thu"])
    ])
    centered = cells.assign(value=cells["value"] - 15)
    changes = pd.DataFrame(_CHANGES, columns=["month", "change"])
    return [
        gph.line_chart(lines, x="month", y="sales", series="region", show_points=True,
                       title="Categorical: series", **size),
        gph.donut_chart(parts, title="Categorical: all the colors", **size),
        gph.waterfall_chart(changes, x="month", y="change", value_format=",.0f",
                            title="Semantic: positive, negative, neutral", **size),
        gph.heatmap_chart(cells, x="x", y="y", value="value", color_scheme="sequential",
                          show_labels=True, value_format=",.0f", title="Sequential", **size),
        gph.heatmap_chart(centered, x="x", y="y", value="value", color_scheme="diverging",
                          show_labels=True, value_format=",.0f", title="Diverging", **size),
        gph.gauge_chart(0.55, style="zones", thresholds=(0.4, 0.75), value_format=".0%",
                        title="Semantic: traffic light", **size),
    ]


def preview(name: str) -> Image.Image:
    """Image with the charts of the preview in the theme `name`."""
    with gph.set_theme(name):
        images = [Image.open(io.BytesIO(gph.to_image(chart, "png", scale=SCALE))).convert("RGB")
                  for chart in _charts()]
        background = active_background()
    margin = round(MARGIN * SCALE)
    cell_w = max(image.width for image in images) + 2 * margin
    cell_h = max(image.height for image in images) + 2 * margin
    rows = -(-len(images) // COLUMNS)
    sheet = Image.new("RGB", (cell_w * COLUMNS, cell_h * rows), background)
    for i, image in enumerate(images):
        sheet.paste(image, (i % COLUMNS * cell_w + margin, i // COLUMNS * cell_h + margin))
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description="Draws the preview of one or more themes.")
    parser.add_argument("themes", nargs="*", metavar="theme",
                        help=f"{', '.join(gph.available_themes())} (default: all of them)")
    names = parser.parse_args().themes or gph.available_themes()
    unknown = sorted(set(names) - set(gph.available_themes()))
    if unknown:
        parser.error(f"unknown theme: {', '.join(unknown)} "
                     f"(available: {', '.join(gph.available_themes())})")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = OUTPUT / f"{name}.png"
        preview(name).save(path, optimize=True)
        print(path)


if __name__ == "__main__":
    main()
