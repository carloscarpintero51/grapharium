"""
Equal-width intervals (bins) with round limits, computed in pandas/numpy: used by the
histogram and by the heatmap's 2D histogram (Altair receives the data already grouped,
never a transform_bin).
"""

import numpy as np


def bin_layout(low: float, high: float, max_bins: int) -> tuple[float, float, int]:
    """
    (width, start, number of bins): the smallest width in the series 1, 2, 5 times a power of
    10 for which the range [low, high] fits in max_bins bins starting at a multiple of the
    width.
    """
    span = high - low
    if span <= 0:  # a single value: one bin of width 1 that contains it
        return 1.0, float(np.floor(low)), 1
    base = 10 ** np.floor(np.log10(span / max_bins))
    for factor in (1, 2, 5, 10, 20):
        step = float(factor * base)
        start = float(np.floor(low / step + 1e-9) * step)
        count = max(1, int(np.ceil((high - start) / step - 1e-9)))
        if count <= max_bins:
            return step, start, count
    return step, start, count


def width_layout(low: float, high: float, width: float) -> tuple[float, float, int]:
    """
    (width, start, number of bins) with a fixed width: the first bin starts at the multiple
    of `width` just below `low` (e.g. ages in steps of 5: 0-5, 5-10...) and there are as many
    as needed to reach `high`.
    """
    start = float(np.floor(low / width + 1e-9) * width)
    # A maximum exactly on a limit falls in the last bin (see bin_index)
    count = max(1, int(np.ceil((high - start) / width - 1e-9)))
    return float(width), start, count


def bin_index(values: np.ndarray, start: float, step: float, count: int) -> np.ndarray:
    """
    Bin (0 .. count - 1) of each value. As in numpy.histogram, the last bin includes its
    upper limit: the maximum falls inside.
    """
    index = np.floor((values - start) / step + 1e-9)
    return np.clip(index, 0, count - 1).astype(int)


def bin_format(step: float) -> str:
    """d3 format of the bin limits: as many decimals as the width needs."""
    decimals = max(0, -int(np.floor(np.log10(step) + 1e-9)))
    return f",.{decimals}f"
