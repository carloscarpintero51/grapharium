# Themes: gallery and how to add one

The themes that come with the package, and the steps to propose a new one in a pull request.
How to use them (`gph.set_theme`) is in [theme.md](theme.md#3-themes). For a theme only for you
or your company there is no need to add it here: it can be a
[JSON file](theme.md#a-theme-of-your-own), like those of
[notebooks/custom_themes/](../notebooks/custom_themes/custom_themes.ipynb).

## 1. The themes

### light (default)

![light theme](themes/light.png)

### dark

![dark theme](themes/dark.png)

### nord

![nord theme](themes/nord.png)

### solarized_light

![solarized_light theme](themes/solarized_light.png)

### colorblind

![colorblind theme](themes/colorblind.png)

## 2. Add a theme

No need to open an issue first: the image of the theme says it all. The setup (clone, install,
branch) is in [CONTRIBUTING.md](../CONTRIBUTING.md).

**1. Create the file** `src/grapharium/themes/<name>.py`. Its name, in lowercase and with `_`
between words, is the one passed to `gph.set_theme`. There is no list to add it to.

```python
"""
Forest: greens and browns on a dark background.

Palette of <name> (<link>, <license>).
"""

from grapharium.themes._base import Theme

THEME = Theme(
    background="#1B211C",
    grid="#364038",
    categorical=[  # at least 8; the first one is also that of single-color charts
        "#8FBF7F", "#D9A05B", "#7FB5B5", "#C98B9B",
        "#D8CF7A", "#A89BC9", "#C77B58", "#C9D3C5",
    ],
    sequential=["#2A332C", "#4B6248", "#6D9163", "#8FBF7F"],  # from low to high
    diverging=["#7FB5B5", "#4D6765", "#333A35", "#83664A", "#D9A05B"],  # low, center, high
    text="#C9D3C5",
)
```

The rest is optional: `positive`, `negative`, `warning`, `neutral`, `text` and `font`. Each field
is explained in `Theme` ([_base.py](../src/grapharium/themes/_base.py)).

**2. Look at it.** This draws the theme in `docs/themes/<name>.png`, with every color in use:

```bash
python scripts/preview_theme.py <name>
```

**3. Add it to this page**, with its image, and to the table of [theme.md](theme.md#3-themes).

**4. Run the tests** and open the pull request, with the image in the description:

```bash
pytest tests/test_themes.py
```

## 3. What the tests check

| Rule | Limit |
|---|---|
| Colors | `#RRGGBB`; at least 8 categorical ones |
| Categorical colors on the background | contrast of 1.8:1 or more (WCAG 2) |
| Semantic colors and text on the background | 3:1 or more |
| Grid on the background | from 1.1:1 to 2.5:1: visible, but behind the data |
| Labels on the categorical colors | APCA contrast of 45 or more |
| Labels on the three palettes | a single lightness limit has to separate the colors with light text from those with dark text |
| Sequential palette | always lighter or always darker, starting close to the background |
| Font | ends in `sans-serif`, `serif` or `monospace`: if it isn't installed, exported images would have no text |
| Docs | the image exists and is on this page |

If a color of a known palette doesn't pass, adjust it and say so in the docstring of the file
(see `solarized_light.py`).

## 4. What is accepted

- It **looks clearly different** from the themes above and is useful for more than one project.
  The brand colors of a company fit better in a [JSON file](theme.md#a-theme-of-your-own).
- Its palette is yours or has a **license compatible with MIT**, with the source in the docstring.
- Neighboring categorical colors are **easy to tell apart**, also in thin lines.

Every theme has to be maintained, so a pull request can be turned down even if the tests pass.
