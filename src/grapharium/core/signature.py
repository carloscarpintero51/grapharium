"""
Introspection of chart signatures: which values each parameter accepts.

No Streamlit here: these helpers build things such as the gallery's parameter table
(gallery/code_expander.py). Not exported at the package root.
"""

import types
import typing
from collections.abc import Sequence

_SEP = " · "


def union_members(hint) -> list:
    """The members of a union (Union or X | Y), or [hint] if it isn't a union."""
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        return list(typing.get_args(hint))
    return [hint]


def literal_values(hint) -> list:
    """Values of every Literal in `hint` (direct or inside a union), in order."""
    return [
        v
        for member in union_members(hint)
        if typing.get_origin(member) is typing.Literal
        for v in typing.get_args(member)
    ]


def is_optional(hint) -> bool:
    """True if `hint` accepts None (X | None)."""
    return type(None) in union_members(hint)


def type_options(hint) -> list[str]:
    """
    Values accepted by a parameter annotated with `hint`, as text for a table:

    - Literal: each value with repr ("'input'", "'descending'"...), also inside aliases and
      unions (ValueFormat | str).
    - bool: "True", "False".
    - A sequence of Literal (tuple[Literal[...], ...]): "items: 'a' · 'b'".
    - The other types in the union, if they come with the above: "any str", "any int"...
      (e.g. value_format accepts the formats in ValueFormat or any d3 format).
    - None, at the end, if it is optional.

    Without Literal or bool (e.g. `str`, `int | None`) there are no values to list: [].
    """
    literals, others, optional = [], [], False
    for member in union_members(hint):
        if member is type(None):
            optional = True
        elif member is bool:
            literals += ["True", "False"]
        elif typing.get_origin(member) is typing.Literal:
            literals += [repr(v) for v in typing.get_args(member)]
        elif (items := sequence_literals(member)) is not None:
            literals.append("items: " + _SEP.join(items))
        else:
            others.append(f"any {type_name(member)}")
    if not literals:
        return []
    return literals + others + (["None"] if optional else [])


def sequence_literals(hint) -> list[str] | None:
    """Values of a sequence of Literal (tuple[Literal[...], ...]); None if it isn't one."""
    origin = typing.get_origin(hint)
    if not (isinstance(origin, type) and issubclass(origin, Sequence)) or origin is str:
        return None
    args = [a for a in typing.get_args(hint) if a is not Ellipsis]
    if len(args) == 1 and typing.get_origin(args[0]) is typing.Literal:
        return [repr(v) for v in typing.get_args(args[0])]
    return None


def type_name(hint) -> str:
    """Short name of a type: "str", "list[str]", "Sequence[float]"."""
    if isinstance(hint, type) and not typing.get_args(hint):
        return hint.__name__
    return repr(hint).replace("typing.", "").replace("collections.abc.", "")
