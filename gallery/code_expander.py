"""
Code of the gallery shown in the app, always taken from the real code so it never gets out of date:

- show_params(fn): at the top of each page, an expander with the parameters of the function (name,
  type, default and accepted values) read from its signature.
- show_code(): below each example, an expander with the code that built it and, if the chart
  received a DataFrame, a "Data" tab with that DataFrame.

    show_params(gph.donut_chart)

    with show_code():
        st.altair_chart(gph.donut_chart(df, ...))

Pages import it with `from code_expander import show_code, show_params`: Streamlit adds the folder
of app.py (gallery/) to sys.path. It isn't a page: app.py only looks for pages in the folders of
each category.
"""

import ast
import inspect
import io
import linecache
import textwrap
import tokenize
import typing
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pandas as pd
import streamlit as st

from grapharium.core.signature import type_options

_REQUIRED = "required"  # default of the required parameters
_MAX_OPTIONS = 10  # values that fit in the cell; the rest go to a popover
_SEP = " · "  # the same separator type_options uses


def show_params(fn: Callable, label: str = "Parameters") -> None:
    """
    Expander (closed) with the parameter table of `fn`: name, type, default and accepted values
    (Options). The explanation of each one stays in the docstring.

    Long lists (e.g. the ~300 names of `palette`) are trimmed in the table and shown in full in a
    popover below.

    label : title of the expander.
    """
    table = params_table(fn)
    positional = table.loc[~table["Keyword-only"], "Parameter"].tolist()
    long = table[table["Options"].map(_literal_count) > _MAX_OPTIONS]
    shown = table.drop(columns="Keyword-only").assign(
        Options=table["Options"].map(_options_cell)
    )
    with st.expander(label, icon=":material/tune:"):
        note = f"`{fn.__name__}`: " + (
            f"{', '.join(f'`{p}`' for p in positional)} can be passed by position; "
            "the rest only by name." if positional else "all parameters by name."
        )
        st.caption(note)
        st.dataframe(shown, hide_index=True, width="stretch")
        for name, options in zip(long["Parameter"], long["Options"]):
            values = [o for o in options if o.startswith("'")]
            with st.popover(f"All `{name}` options ({len(values)})"):
                st.markdown(" ".join(f"`{v.strip(chr(39))}`" for v in values))


def params_table(fn: Callable) -> pd.DataFrame:
    """
    One row per parameter of `fn`, in the order of the signature: Parameter, Type (as written in
    the code, e.g. "ValueFormat | str", not the expanded Literal), Default ("required" if it has
    none), Options (list of accepted values, see `type_options`) and Keyword-only (it goes after
    the `*`).
    """
    annotations = _annotations_as_written(fn)
    hints = typing.get_type_hints(inspect.unwrap(fn))
    rows = []
    for name, param in inspect.signature(fn).parameters.items():
        default = param.default
        rows.append({
            "Parameter": name,
            "Type": annotations.get(name, ""),
            "Default": _REQUIRED if default is inspect.Parameter.empty else repr(default),
            "Options": type_options(hints[name]) if name in hints else [],
            "Keyword-only": param.kind is inspect.Parameter.KEYWORD_ONLY,
        })
    return pd.DataFrame(
        rows, columns=["Parameter", "Type", "Default", "Options", "Keyword-only"]
    )


def _literal_count(options: list[str]) -> int:
    """How many literal values (in quotes) there are in `options`."""
    return sum(o.startswith("'") for o in options)


def _options_cell(options: list[str]) -> str:
    """Text of the Options cell: trims the literals to _MAX_OPTIONS (+N more)."""
    literals = [o for o in options if o.startswith("'")]
    if len(literals) > _MAX_OPTIONS:
        hidden = len(literals) - _MAX_OPTIONS
        rest = [o for o in options if not o.startswith("'")]
        options = literals[:_MAX_OPTIONS] + [f"… +{hidden} more"] + rest
    return _SEP.join(options)


def _annotations_as_written(fn: Callable) -> dict[str, str]:
    """Text of the annotation of each parameter exactly as it is in the source code."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(fn))))
    node = tree.body[0]
    args = node.args
    every = args.posonlyargs + args.args + args.kwonlyargs
    every += [a for a in (args.vararg, args.kwarg) if a is not None]
    return {a.arg: ast.unparse(a.annotation) for a in every if a.annotation is not None}


@contextmanager
def show_code(label: str = "Code") -> Iterator[None]:
    """
    Runs the `with` block and then adds an expander (closed) with its code.

    If any chart in the block (`gph.<name>_chart(...)`) received a DataFrame as its first argument,
    the expander has two tabs: "Code" (the first one, open) and "Data", with that DataFrame. If it
    received something else (a number, ML arrays), only the code is shown.

    label : title of the expander.
    """
    caller = inspect.currentframe().f_back.f_back  # the frame of the page (f_back = contextlib)
    source = _with_body(caller.f_code.co_filename, caller.f_lineno)
    yield
    frames = chart_inputs(source, caller.f_globals, caller.f_locals)
    with st.expander(label, icon=":material/code:"):
        if not frames:
            st.code(source, language="python")
            return
        code_tab, data_tab = st.tabs([":material/code: Code", ":material/table: Data"])
        with code_tab:
            st.code(source, language="python")
        with data_tab:
            for name, df in frames.items():
                st.caption(data_summary(name, df))
                st.dataframe(df, hide_index=True, width="stretch")


def chart_inputs(source: str, globals_: dict, locals_: dict) -> dict[str, pd.DataFrame]:
    """
    DataFrames received by each chart of the `source` code: the first argument (or `df=`) of each
    `gph.<name>_chart(...)` call, evaluated with the variables of the page. The key is the
    expression as written (e.g. "cars"); those that don't give a DataFrame (numbers, arrays,
    errors) are skipped.
    """
    calls = [node for node in ast.walk(ast.parse(source)) if _is_chart_call(node)]
    calls.sort(key=lambda node: (node.lineno, node.col_offset))  # reading order
    frames = {}
    for node in calls:
        arg = node.args[0] if node.args else next(
            (k.value for k in node.keywords if k.arg == "df"), None)
        if arg is None:
            continue
        expr = ast.unparse(arg)
        if expr in frames:
            continue
        try:
            value = eval(compile(ast.Expression(arg), "<chart input>", "eval"),
                         globals_, locals_)
        except Exception:  # noqa: BLE001 - an expression that can't be evaluated is skipped
            continue
        if isinstance(value, pd.DataFrame):
            frames[expr] = value
    return frames


def _is_chart_call(node: ast.AST) -> bool:
    """True if `node` is a `gph.<name>_chart(...)` call."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "gph"
        and node.func.attr.endswith("_chart")
    )


def data_summary(name: str, df: pd.DataFrame) -> str:
    """
    One line about the DataFrame: name, rows x columns and the type of each column, e.g.
    "`cars` · 406 rows × 3 columns · Name: text, Year: date, Horsepower: number".
    """
    rows, cols = df.shape
    types = ", ".join(f"{c}: {_kind(df[c])}" for c in df.columns)
    return f"`{name}` · {_count(rows, 'row')} × {_count(cols, 'column')} · {types}"


def _count(n: int, word: str) -> str:
    """Number with its word in singular or plural: "1 row", "1,234 rows"."""
    return f"{n:,} {word}" + ("" if n == 1 else "s")


def _kind(col: pd.Series) -> str:
    """Readable type of a column (how the chart will read it: date, number, text...)."""
    if pd.api.types.is_bool_dtype(col):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(col):
        return "date"
    if pd.api.types.is_numeric_dtype(col):
        return "number"
    if isinstance(col.dtype, pd.CategoricalDtype):
        return "category"
    return "text"


def _with_body(filename: str, lineno: int) -> str:
    """
    Body of the `with` block that starts at line `lineno` (1 = first): the following lines with
    more indentation than that one, without common indentation, comments or trailing empty lines.
    """
    lines = linecache.getlines(filename)
    with_line = lines[lineno - 1]
    indent = len(with_line) - len(with_line.lstrip())
    body = []
    for line in lines[lineno:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        body.append(line)
    return _strip_comments(textwrap.dedent("".join(body))).strip("\n")


def _strip_comments(code: str) -> str:
    """
    Removes the comments (with tokenize, so a # inside a text isn't mistaken for one) and the lines
    that only had a comment.
    """
    lines = code.splitlines()
    comments = [
        tok.start for tok in tokenize.generate_tokens(io.StringIO(code).readline)
        if tok.type == tokenize.COMMENT
    ]
    only_comment = set()
    for row, col in comments:
        line = lines[row - 1]
        lines[row - 1] = line[:col].rstrip()
        if not lines[row - 1].strip():
            only_comment.add(row - 1)
    return "\n".join(l for i, l in enumerate(lines) if i not in only_comment)
