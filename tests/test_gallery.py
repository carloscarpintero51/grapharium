"""Helpers of the gallery (gallery/code_expander.py) and structure of its pages."""

import inspect
import sys
from pathlib import Path

import pandas as pd
import pytest

import grapharium as gph

GALLERY = Path(__file__).parents[1] / "gallery"
sys.path.insert(0, str(GALLERY))  # as Streamlit does with the folder of app.py

from code_expander import (  # noqa: E402
    _strip_comments,
    chart_inputs,
    _options_cell,
    data_summary,
    params_table,
    type_options,
)

CHARTS = [name for name in gph.__all__ if name.endswith("_chart")]
PAGES = sorted(p for p in GALLERY.glob("*/*.py") if not p.name.startswith("_"))


@pytest.mark.parametrize("name", CHARTS)
def test_params_table_matches_signature(name):
    fn = getattr(gph, name)
    table = params_table(fn)
    assert table["Parameter"].tolist() == list(inspect.signature(fn).parameters)
    assert table["Type"].all()  # all the charts annotate every parameter


def test_params_table_types_and_defaults_as_written():
    table = params_table(gph.donut_chart).set_index("Parameter")
    assert table.loc["value_format", "Type"] == "ValueFormat | str"  # the alias, not the Literal
    assert table.loc["value_format", "Default"] == "',.2f'"
    assert table.loc["df", "Default"] == "required"
    assert not table.loc["x", "Keyword-only"]
    assert table.loc["width", "Keyword-only"]


def test_params_table_lists_options():
    table = params_table(gph.bar_chart).set_index("Parameter")
    assert table.loc["sort", "Options"] == ["'input'", "'descending'", "'ascending'", "'absolute'"]
    assert table.loc["sign_colors", "Options"] == ["'diverging'", "'semantic'", "None"]
    assert table.loc["show_grid", "Options"] == ["True", "False"]
    assert table.loc["width", "Options"] == ["'container'", "any int"]
    assert table.loc["value_format", "Options"][-1] == "any str"  # or any d3 format
    assert table.loc["x", "Options"] == []  # nothing to list


def test_type_options():
    from typing import Literal, Sequence
    assert type_options(str | None) == []
    assert type_options(bool | None) == ["True", "False", "None"]
    assert type_options(Literal["a"] | Literal["b"]) == ["'a'", "'b'"]
    assert type_options(tuple[Literal["a", "b"], ...]) == ["items: 'a' · 'b'"]
    assert type_options(Literal["a"] | Sequence[float]) == ["'a'", "any Sequence[float]"]


def test_options_cell_truncates_long_lists():
    options = [repr(f"p{i}") for i in range(15)] + ["any list[str]", "None"]
    cell = _options_cell(options)
    assert "'p9'" in cell and "'p10'" not in cell
    assert cell.endswith("… +5 more · any list[str] · None")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_every_page_shows_its_params(page):
    assert f"show_params(gph.{page.stem}_chart)" in page.read_text(encoding="utf-8")


def test_strip_comments_keeps_hash_in_strings():
    code = 'x = "a # b"  # comentario\n# solo comentario\ny = 1\n'
    assert _strip_comments(code) == 'x = "a # b"\ny = 1'


def test_chart_inputs_finds_dataframes_passed_to_charts():
    cars = pd.DataFrame({"name": ["a"], "hp": [1.0]})
    kpis = {"rain": pd.DataFrame({"v": [1]})}
    source = (
        "st.altair_chart(gph.scatter_chart(cars, x='hp') + gph.reference_line(cars, 'mean'))\n"
        "st.altair_chart(gph.bar_chart(df=kpis['rain']))\n"
        "st.altair_chart(gph.scatter_chart(cars))\n"  # repeated: only once
    )
    frames = chart_inputs(source, {"kpis": kpis}, {"cars": cars})
    assert list(frames) == ["cars", "kpis['rain']"]
    assert frames["cars"] is cars


def test_chart_inputs_skips_what_is_not_a_dataframe():
    source = (
        "gph.gauge_chart(0.4)\n"              # number
        "gph.roc_curve_chart(y_true, y)\n"    # ML array
        "gph.bar_chart(missing)\n"            # it can't be evaluated
        "gph.bar_chart(x='a')\n"              # without a first argument
    )
    assert chart_inputs(source, {"y_true": [0, 1], "y": [0.2, 0.8]}, {}) == {}


def test_data_summary_shape_and_types():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-01"]),
        "value": [1.5],
        "name": ["a"],
        "flag": [True],
    })
    assert data_summary("df", df) == (
        "`df` · 1 row × 4 columns · date: date, value: number, name: text, flag: boolean"
    )


# --- catalog.py: what the menu and the home use --------------------------------

from catalog import SECTIONS, load_catalog  # noqa: E402


def test_catalog_lists_every_page_with_title_and_caption():
    catalog = load_catalog()
    assert sorted(e.path for e in catalog) == PAGES
    for entry in catalog:
        assert entry.title and entry.caption, entry.path  # page_header with literal texts
        assert entry.function in CHARTS


def test_catalog_covers_every_category_folder():
    folders = {p.parent.name for p in PAGES}
    assert folders <= {s.folder for s in SECTIONS}


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("", True),
        ("roc", True),             # title, case-insensitive
        ("classifier AUC", True),  # words of the description, in any order
        ("machine learning", True),  # category
        ("roc_curve_chart", True),   # name of the function
        ("roc donut", False),        # all the words must match
    ],
)
def test_catalog_search(query, expected):
    roc = next(e for e in load_catalog() if e.path.stem == "roc_curve")
    assert roc.matches(query) is expected


# --- Icons: gallery/icons/<category>/<chart>.svg -------------------------------

from catalog import ICONS  # noqa: E402

@pytest.mark.parametrize("entry", load_catalog(), ids=lambda e: e.path.stem)
def test_every_page_has_its_icon(entry):
    assert entry.icon is not None, f"falta {ICONS}/{entry.section.folder}/{entry.path.stem}.svg"


def test_every_icon_belongs_to_a_page():
    pages = {(p.parent.name, p.stem) for p in PAGES}
    orphans = [p for p in ICONS.rglob("*.svg") if (p.parent.name, p.stem) not in pages]
    assert not orphans  # same name and folder as its page


# --- home.py: the filters survive navigation -----------------------------------


def test_home_filters_survive_page_switch():
    """When opening a chart and going back to the home, the search and the category are still
    set."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(GALLERY / "app.py"), default_timeout=60).run()
    at.button_group(key="home_sections").set_value("map").run()
    at.text_input(key="home_search").input("bubble").run()
    at.switch_page("map/choropleth.py").run()
    at.switch_page("home.py").run()
    assert not at.exception
    assert at.button_group(key="home_sections").value == "map"
    assert at.text_input(key="home_search").value == "bubble"


# --- about.py: the comparison is real code and the page loads ---------------------


def test_about_snippets_build_valid_charts():
    """The two snippets About shows (package and plain Altair) build their chart."""
    import ast

    import vl_convert as vlc
    from altair.datasets import data

    # Only the definitions needed: running the whole page would draw Streamlit
    tree = ast.parse((GALLERY / "about.py").read_text(encoding="utf-8"))
    wanted = {"GPH_SNIPPET", "ALTAIR_SNIPPET", "build_snippet"}

    def defines(node: ast.stmt) -> set[str]:
        if isinstance(node, ast.FunctionDef):
            return {node.name}
        if isinstance(node, ast.Assign):
            return {t.id for t in node.targets if isinstance(t, ast.Name)}
        return set()

    nodes = [n for n in tree.body if defines(n) & wanted]
    scope = {"ast": ast, "gph": gph, "alt": __import__("altair"), "pd": pd}
    exec(compile(ast.Module(nodes, []), "about.py", "exec"), scope)
    g = data.gapminder()
    life = g[g["year"] == 2005][["country", "life_expect"]]
    for snippet in ("GPH_SNIPPET", "ALTAIR_SNIPPET"):
        spec = scope["build_snippet"](scope[snippet], life).to_dict()
        vlc.vegalite_to_vega(spec)  # it compiles: to_dict() doesn't catch all the errors


def test_about_page_loads():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(GALLERY / "app.py"), default_timeout=60).run()
    at.switch_page("about.py").run()
    assert not at.exception
