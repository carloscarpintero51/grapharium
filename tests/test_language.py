"""
The repo is written in English: no file may contain Spanish text.

Exempt: the map data (names of places and their aliases).
"""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SUFFIXES = {".py", ".md", ".ipynb", ".toml", ".txt", ".bat", ".yml", ".yaml", ".css", ".html"}
EXEMPT = ("src/grapharium/map/data/", "tests/test_language.py")
ALLOWED = ("Bézier",)  # proper names with an accent

# Accented letters and opening marks, plus common words that carry no accent (lowercase only:
# "Los Angeles" and "Las Vegas" are fine)
SPANISH = re.compile(r"[áéíóúüñÁÉÍÓÚÜÑ¿¡]|\b(?:para|que|los|las|una|por|como|pero|cuando)\b")


def _spanish(text: str) -> bool:
    for word in ALLOWED:
        text = text.replace(word, "")
    return SPANISH.search(text) is not None


def _files() -> list[str]:
    """Files of the repo, also the new ones not added to git yet."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT, capture_output=True, check=True, encoding="utf-8",
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("needs git to list the files of the repo")
    return [f for f in out.splitlines()
            if Path(f).suffix in SUFFIXES and not f.startswith(EXEMPT) and (ROOT / f).is_file()]


@pytest.mark.parametrize("text, expected", [
    ("# vacío", True), ("# datos para la capa", True), ("¿x?", True),
    ("# a Bézier curve", False), ("Los Angeles", False), ("# empty", False),
])
def test_detector(text, expected):
    assert _spanish(text) is expected


def test_no_spanish():
    files = _files()
    assert len(files) > 100  # the list isn't empty by mistake
    found = [
        f"{file}:{number}: {line.strip()[:100]}"
        for file in files
        for number, line in enumerate((ROOT / file).read_text(encoding="utf-8").splitlines(), 1)
        if _spanish(line)
    ]
    assert not found, "Spanish text:\n" + "\n".join(found)
