"""
Catalog of the gallery: which pages there are, their category and what each one says.

It is used by app.py (to build the menu), home.py (cards and search box) and page_header.py (header
of each page). Each page is described by reading with `ast` the texts of its call to
`page_header(title, caption)`, without running it: this way the home never gets out of date and
loads no datasets or models. The icon of each page is gallery/icons/<category>/<chart>.svg (same
name as the page), if it exists.

It isn't a page: app.py only looks for pages in the folders of each category.
"""

import ast
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).parent
ICONS = ROOT / "icons"
TAGLINE = "Show your data in one line of code."  # tagline: home and about
# External links of the menu, the home, the about page and the footer
REPO_URL = "https://github.com/carloscarpintero51/grapharium"
PLAYGROUND_URL = "https://grapharium-playground.streamlit.app/"  # the charts without code
KOFI_URL = "https://ko-fi.com/carloscarpintero"  # support the project


@dataclass(frozen=True)
class Section:
    """A category of the package: folder, name in the menu, icon and description."""

    folder: str
    label: str
    icon: str
    description: str


@dataclass(frozen=True)
class Entry:
    """A page of the gallery (= one chart)."""

    section: Section
    path: Path
    title: str
    caption: str

    @property
    def function(self) -> str:
        """Name of the package function the page shows."""
        return f"{self.path.stem}_chart"

    @property
    def icon(self) -> Path | None:
        """SVG icon of the chart (gallery/icons/<category>/<chart>.svg) or None."""
        return icon_path(self.path)

    def matches(self, query: str) -> bool:
        """
        True if every word of `query` appears (case-insensitive) in the title, the description, the
        category or the name of the function. An empty search matches everything.
        """
        haystack = " ".join([
            self.title, self.caption, self.section.label, self.section.folder,
            self.function, self.function.replace("_", " "),
        ]).lower()
        return all(word in haystack for word in query.lower().split())


# Sections of the menu, in this order (same categories as the package)
SECTIONS = [
    Section("distribution", "Distribution", ":material/bar_chart:",
            "How values are spread, and how totals split into parts"),
    Section("correlation", "Correlation", ":material/scatter_plot:",
            "How two variables relate to each other"),
    Section("ranking", "Ranking", ":material/leaderboard:",
            "How categories compare, and which ones lead"),
    Section("part_of_whole", "Part of a whole", ":material/donut_large:",
            "Shares of a total, and progress toward a goal"),
    Section("evolution", "Evolution", ":material/show_chart:",
            "How values change over time"),
    Section("flow", "Flow", ":material/account_tree:",
            "Where quantities come from and where they go"),
    Section("map", "Maps", ":material/map:",
            "How a value changes across a territory: countries, states, any region"),
    Section("ml", "Machine learning", ":material/model_training:",
            "Model evaluation straight from y_true, y_score or a fitted model"),
    Section("custom", "Custom", ":material/auto_awesome:",
            "One concrete use case with a design of its own"),
]


def load_catalog() -> tuple[Entry, ...]:
    """All the pages, by section (order of SECTIONS) and by file name."""
    return tuple(
        Entry(section, path, *_title_and_caption(path))
        for section in SECTIONS
        for path in sorted((ROOT / section.folder).glob("[!_]*.py"))
    )


def icon_path(page: Path) -> Path | None:
    """SVG icon of a page: gallery/icons/<category>/<page>.svg, or None if there isn't one."""
    path = ICONS / page.parent.name / f"{page.stem}.svg"
    return path if path.exists() else None


def _title_and_caption(path: Path) -> tuple[str, str]:
    """
    Title and description from the first `page_header(title, caption)` call of the page (they must
    be literal texts). If it is missing, the title comes from the file name and the description is
    empty.
    """
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        call = node.value if isinstance(node, ast.Expr) else None
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "page_header"
            and len(call.args) == 2
            and all(isinstance(arg, ast.Constant) for arg in call.args)
        ):
            return call.args[0].value, call.args[1].value
    return path.stem.replace("_", " ").capitalize(), ""
