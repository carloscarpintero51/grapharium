"""Helpers for value labels."""

import pandas as pd

from grapharium.core.formatting import format_value


def top_n_mask(magnitude: pd.Series, n: int | None) -> pd.Series:
    """
    True in the n rows with the largest |magnitude| (ties by order), to label only those when
    there are too many points and the labels overlap. NaN is never included.
    None -> all True.
    """
    if n is None:
        return pd.Series(True, index=magnitude.index)
    return magnitude.abs().rank(ascending=False, method="first") <= n


def approx_text_len(value: float, fmt: str) -> int:
    """
    Approximate length (in characters) of `value` written with the d3 format `fmt`
    (core.format_value). Only good for estimating how much room to reserve for the labels; if
    there is no value it returns 8.
    """
    return len(format_value(value, fmt)) or 8
