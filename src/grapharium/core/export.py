"""
Export any chart in the package as a static image: SVG, PNG or JPEG.

Meant mainly for notebooks (saving the figure for a report or a presentation), although
to_image also works in Streamlit for a download button (st.download_button). The
conversion is done by vl-convert, which draws the Vega-Lite spec without a browser (it is
installed with the package).

What it solves compared with Altair's chart.save():

- Width: the charts use width="container", which means nothing in an image (Vega falls
  back to 300 px). Here it is replaced by a fixed width.
- Theme: the package's theme is applied even if enable_theme() wasn't called.
- Background: the notebook's one can be transparent (enable_theme); here the default is that of
  the theme, white in the light one (JPEG doesn't support transparency).
- Resolution: `scale` multiplies the pixels of the PNG/JPEG so it looks sharp.

The image shows the chart's initial state: tooltips, hover, click and zoom don't exist in
a static image.
"""

import copy
from io import BytesIO, IOBase
from pathlib import Path
from typing import Literal

import altair as alt
import numpy as np
import vl_convert as vlc
from PIL import Image

from grapharium.core.theme import THEME_NAME, active_background

ImageFormat = Literal["svg", "png", "jpeg"]

# Width (px) of the image when the chart has width="container". It is the assumed width of
# Streamlit's centered column, the same one sankey uses to compute its layout.
EXPORT_WIDTH = 700

_FORMATS: dict[str, ImageFormat] = {
    "svg": "svg",
    "png": "png",
    "jpeg": "jpeg",
    "jpg": "jpeg",
}
# Keys of a composite spec: there is no single width to set at the top level there.
_COMPOSITE_KEYS = ("hconcat", "vconcat", "concat", "facet", "repeat")


def _resolve_format(format: str | None, path: Path | None) -> ImageFormat:
    """The requested format, or the one given by the file extension."""
    if format is None:
        if path is None or not path.suffix:
            raise ValueError("pass format='svg', 'png' or 'jpeg' (or a path with one of "
                             "those extensions).")
        format = path.suffix[1:]
    resolved = _FORMATS.get(format.lower())
    if resolved is None:
        raise ValueError(f"format must be 'svg', 'png' or 'jpeg', got {format!r}")
    return resolved


def _fill_container(spec: dict, width: int, height: int | None) -> None:
    """
    Replaces in place every width/height="container" in the spec (also in nested layers and
    sub-charts) with a fixed size.
    """
    if spec.get("width") == "container":
        spec["width"] = width
    if spec.get("height") == "container":
        spec["height"] = height if height is not None else 400
    for key in ("layer", *_COMPOSITE_KEYS, "spec"):
        children = spec.get(key)
        if isinstance(children, dict):
            children = [children]
        if isinstance(children, list):
            for child in children:
                if isinstance(child, dict):
                    _fill_container(child, width, height)


def _export_spec(
    chart: alt.TopLevelMixin,
    *,
    width: int | None,
    height: int | None,
    background: str | None,
    theme: bool,
) -> dict:
    """Vega-Lite spec ready to draw: theme, fixed size and background."""
    if theme:
        # Altair's enable is also a context manager: on exit it goes back to whichever theme was
        # active, so the notebook's theme doesn't change
        with alt.theme.enable(THEME_NAME):
            spec = chart.to_dict()
    else:
        spec = chart.to_dict()
    spec = copy.deepcopy(spec)

    composite = any(key in spec for key in _COMPOSITE_KEYS)
    if width is not None and not composite:
        spec["width"] = width
    if height is not None and not composite:
        spec["height"] = height
    _fill_container(spec, width or EXPORT_WIDTH, height)

    if background == "theme":
        # theme=False with another Altair theme: the background of ours doesn't go with it
        ours = theme or alt.theme.active == THEME_NAME
        background = active_background() if ours else "white"
    spec["background"] = background if background is not None else "transparent"
    return spec


def _transparent_png(spec: dict, scale: float) -> bytes:
    """
    PNG without a background. vl-convert 1.x gets the alpha right but loses the color of the
    translucent pixels (each channel is cut to the alpha: a light orange comes out gray), so
    the color is recovered from the same image on black, where each channel is color * alpha.
    Drop it when vl-convert 2 is required: test_transparent_png_keeps_the_colors covers it.
    """
    with Image.open(BytesIO(vlc.vegalite_to_png(spec, scale=scale))) as image:
        dpi = image.info.get("dpi")
        alpha = np.asarray(image.convert("RGBA"))[..., 3:]
    on_black = vlc.vegalite_to_png({**spec, "background": "black"}, scale=scale)
    with Image.open(BytesIO(on_black)) as image:
        black = np.asarray(image.convert("RGB"))
    rgb = np.minimum(np.rint(black * 255.0 / np.maximum(alpha, 1)), 255).astype("uint8")
    buffer = BytesIO()
    Image.fromarray(np.concatenate([rgb, alpha], axis=2)).save(
        buffer, "PNG", **({"dpi": dpi} if dpi else {}))
    return buffer.getvalue()


def to_image(
    chart: alt.TopLevelMixin,
    format: ImageFormat | Literal["jpg"] = "png",
    *,
    width: int | None = None,
    height: int | None = None,
    scale: float = 2.0,
    background: str | None = "theme",
    quality: int = 90,
    theme: bool = True,
) -> bytes:
    """
    Draws the chart as an image and returns its bytes (no file is written).

    Useful for st.download_button in Streamlit, to show it in a notebook with
    IPython.display.Image or to attach it to an email. To save it to disk, use save_image.

    chart : any chart from the package (or from Altair).
    format : "svg" (vector: it can be enlarged without losing quality and edited in
        Inkscape/Illustrator), "png" (pixels, supports transparency) or "jpeg" / "jpg"
        (pixels, lighter, no transparency).
    width : width in px of the chart area. None = the chart's own if it is fixed, or
        EXPORT_WIDTH (700) if it is "container". In composite charts (concat, facet) it only
        applies to the parts with "container".
    height : height in px of the chart area. None = the chart's own.
    scale : multiplies the pixels of the PNG/JPEG (2 = twice as sharp, for high-density
        screens or printing). Doesn't affect SVG.
    background : CSS background color ("white", "#11171c"...). "theme" (default) = that of the
        package theme (white in the light one, see set_theme), or white with theme=False and
        another Altair theme. None = transparent (SVG and PNG only: JPEG has no alpha channel).
    quality : JPEG quality, from 1 to 100 (higher = better and heavier).
    theme : True applies the package's theme (the one of set_theme, light by default), whether
        it is active or not. False uses whichever Altair theme is active.

    The SVG is returned as UTF-8 text encoded to bytes (.decode() for the str). The theme's
    font is the default sans-serif of the system where it is exported.
    """
    fmt = _resolve_format(format, None)
    if fmt == "jpeg" and background is None:
        raise ValueError("JPEG has no transparency: pass a background color "
                         "(or use format='png').")
    if scale <= 0:
        raise ValueError(f"scale must be greater than 0, got {scale!r}")
    if not 1 <= quality <= 100:
        raise ValueError(f"quality must be between 1 and 100, got {quality!r}")
    spec = _export_spec(chart, width=width, height=height, background=background,
                        theme=theme)
    if fmt == "svg":
        return vlc.vegalite_to_svg(spec).encode("utf-8")
    if fmt == "png" and spec["background"] == "transparent":
        return _transparent_png(spec, scale)
    if fmt == "png":
        return vlc.vegalite_to_png(spec, scale=scale)
    return vlc.vegalite_to_jpeg(spec, scale=scale, quality=quality)


def save_image(
    chart: alt.TopLevelMixin,
    path: str | Path | IOBase,
    format: ImageFormat | Literal["jpg"] | None = None,
    *,
    width: int | None = None,
    height: int | None = None,
    scale: float = 2.0,
    background: str | None = "theme",
    quality: int = 90,
    theme: bool = True,
) -> Path | None:
    """
    Saves the chart as an SVG, PNG or JPEG image.

        gph.save_image(chart, "figures/sales.png")
        gph.save_image(chart, "figures/sales.svg", width=900)
        gph.save_image(chart, "sales.jpg", scale=3, quality=95)

    path : path of the file (missing folders are created) or a file opened in binary mode
        (e.g. io.BytesIO; in that case `format` is required).
    format : "svg", "png" or "jpeg" / "jpg". None = the one of the extension of `path`.

    The other parameters (width, height, scale, background, quality, theme) are those of
    to_image. Returns the path written, or None if `path` was an open file.
    """
    is_file = isinstance(path, IOBase)
    target = None if is_file else Path(path)
    fmt = _resolve_format(format, target)
    image = to_image(chart, fmt, width=width, height=height, scale=scale,
                         background=background, quality=quality, theme=theme)
    if is_file:
        path.write(image)  # type: ignore[union-attr]
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(image)
    return target
