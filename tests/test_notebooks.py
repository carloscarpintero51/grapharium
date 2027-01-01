"""Test notebooks: one per category (like the gallery) and each chart in its own."""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
NOTEBOOKS = ROOT / "notebooks"
sys.path.insert(0, str(ROOT / "gallery"))

from catalog import SECTIONS, load_catalog  # noqa: E402


def _code(path: Path) -> str:
    """Code of all the cells of a notebook, joined."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


def test_one_notebook_per_gallery_section():
    found = {p.stem for p in NOTEBOOKS.glob("*.ipynb")}
    assert found == {"index"} | {s.folder for s in SECTIONS}


@pytest.mark.parametrize("entry", load_catalog(), ids=lambda e: e.path.stem)
def test_every_chart_in_its_category_notebook(entry):
    notebook = NOTEBOOKS / f"{entry.section.folder}.ipynb"
    assert f"gph.{entry.function}(" in _code(notebook)


def test_every_custom_theme_in_its_notebook():
    folder = NOTEBOOKS / "custom_themes"
    notebook = folder / "custom_themes.ipynb"
    files = {f"themes/{p.name}" for p in (folder / "themes").glob("*.json")}
    assert files
    assert set(re.findall(r'gallery\("(.+?)"\)', _code(notebook))) == files
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    text = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    assert set(re.findall(r"\]\((\S+\.json)\)", text)) == files
