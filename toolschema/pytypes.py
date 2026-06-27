"""Map a Python type annotation to a JSON Schema fragment.

This is the heart of ``toolschema``: given anything you'd write in a function
annotation (``str``, ``List[int]``, ``Optional[float]``, a ``@dataclass``, an
``enum.Enum``, ``Literal[...]``, ``Union[...]`` …) return the matching JSON
Schema dict that an LLM function-calling API understands.

It is deliberately *defensive* — anything it doesn't recognise maps to ``{}``
("any"), so a stray annotation never blows up schema generation.
"""

from __future__ import annotations

import dataclasses
import enum
import types
import typing

NoneType = type(None)

# ``X | Y`` (PEP 604) produces ``types.UnionType`` on 3.10+ which is *not* the
# same object as ``typing.Union``; treat both as a union. ``None`` on <3.10.
_UNION_TYPE = getattr(types, "UnionType", None)

# Exact-type → JSON type name. Looked up by identity (not isinstance), so ``bool``
# correctly resolves to "boolean" even though it subclasses ``int``.
_SCALAR_NAMES = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    NoneType: "null",
}


def _is_union(origin) -> bool:
    return origin is typing.Union or (_UNION_TYPE is not None and origin is _UNION_TYPE)


def _value_type_name(value):
    """JSON type name for a literal/enum *value* (bool before int — it's a subclass)."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return None


def is_optional(tp) -> bool:
    """True if ``tp`` is ``Optional[...]`` / a ``Union`` that includes ``None``."""
    if tp is None or tp is NoneType:
        return False
    if _is_union(typing.get_origin(tp)):
        return any(a is NoneType for a in typing.get_args(tp))
    return False


def unwrap_optional(tp):
    """Return ``X`` for ``Optional[X]`` / ``Union[X, None]``; else ``tp`` unchanged."""
    if _is_union(typing.get_origin(tp)):
        non_none = [a for a in typing.get_args(tp) if a is not NoneType]
        if len(non_none) == 1:
            return non_none[0]
    return tp


def type_hints(func) -> dict:
    """Resolve ``func``'s annotations to real types (handles ``from __future__``).

    Best-effort: returns ``{}`` if the hints reference names we can't resolve.
    """
    try:
        return typing.get_type_hints(func)
    except Exception:
        return {}


def json_type(tp) -> dict:
    """Return a fresh JSON Schema fragment for the Python type/annotation ``tp``.

    Always returns a new dict so callers may safely add ``"description"`` etc.
    """
    # No annotation / explicit Any → accept anything.
    if tp is typing.Any:
        return {}
    if tp is None or tp is NoneType:
        return {"type": "null"}

    origin = typing.get_origin(tp)
    args = typing.get_args(tp)

    # Optional[X] / Union[...].
    if _is_union(origin):
        non_none = [a for a in args if a is not NoneType]
        if len(non_none) == 1:
            # Optional[X] → schema of X; the *caller* records "not required".
            return json_type(non_none[0])
        return {"anyOf": [json_type(a) for a in non_none]}

    # Literal[...] → enum of the values, type inferred from the first.
    if origin is typing.Literal:
        values = list(args)
        frag = {"enum": values}
        if values:
            name = _value_type_name(values[0])
            if name is not None:
                frag["type"] = name
        return frag

    # list / List[X]  (bare list → items omitted = any).
    if tp is list or origin is list:
        frag = {"type": "array"}
        if args:
            frag["items"] = json_type(args[0])
        return frag

    # tuple/set/frozenset → array; emit items only when homogeneous.
    if tp in (tuple, set, frozenset) or origin in (tuple, set, frozenset):
        frag = {"type": "array"}
        if args and (len(args) == 1 or (len(args) == 2 and args[1] is Ellipsis)):
            frag["items"] = json_type(args[0])
        return frag

    # dict / Dict[K, V]  (value type → additionalProperties when given).
    if tp is dict or origin is dict:
        frag = {"type": "object"}
        if len(args) == 2:
            frag["additionalProperties"] = json_type(args[1])
        return frag

    # An enum.Enum subclass → enum of its values.
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return {"enum": [e.value for e in tp]}

    # A @dataclass → an object with one property per field.
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        hints = type_hints(tp)
        props = {}
        required = []
        for f in dataclasses.fields(tp):
            props[f.name] = json_type(hints.get(f.name, f.type))
            no_default = (
                f.default is dataclasses.MISSING
                and f.default_factory is dataclasses.MISSING  # type: ignore[misc]
            )
            if no_default:
                required.append(f.name)
        frag = {"type": "object", "properties": props}
        if required:
            frag["required"] = required
        return frag

    # Plain scalar type.
    if isinstance(tp, type):
        name = _SCALAR_NAMES.get(tp)
        if name is not None:
            return {"type": name}

    # Unknown (incl. unresolved string annotations, inspect's empty sentinel) → any.
    return {}
