"""
Data preparation helpers.

The charts expect data in long format (one row per observation, one column that
identifies the series), which is Altair's native format. to_long converts wide data.
"""

import pandas as pd


def to_long(
    df: pd.DataFrame,
    id_col: str,
    value_cols: list[str] | None = None,
    series_name: str = "series",
    value_name: str = "value",
) -> pd.DataFrame:
    """
    Wide -> long.

    | month | sales | costs |        | month | series | value |
    | Jan   | 100   | 60    |   ->   | Jan   | sales  | 100   |
                                     | Jan   | costs  | 60    |

    value_cols=None uses every column except id_col.
    """
    return df.melt(
        id_vars=[id_col], value_vars=value_cols, var_name=series_name, value_name=value_name,
    )


def escape_field(field: str) -> str:
    """
    Column name escaped for Vega-Lite, which reads "a.b" as field b inside a, and "a[0]" as an
    index. With the escape, columns such as "price.usd" work.
    """
    return (str(field).replace("\\", "\\\\").replace(".", "\\.")
            .replace("[", "\\[").replace("]", "\\]"))
