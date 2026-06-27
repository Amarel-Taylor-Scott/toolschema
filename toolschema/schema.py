"""Build OpenAI / Anthropic function-calling schemas from a Python function.

``function_schema`` reads a function's signature (types, defaults) and docstring
(summary, per-parameter descriptions) and emits the JSON the tool/function APIs
expect — so the schema is generated from the code and can't drift out of sync.
"""

from __future__ import annotations

import inspect

from . import docstring
from .pytypes import is_optional, json_type, type_hints

# Parameter kinds we never expose as tool inputs.
_SKIP_NAMES = ("self", "cls")


def _build_properties(func, doc_params):
    """Return ``(properties, required)`` for ``func``'s real parameters."""
    sig = inspect.signature(func)
    hints = type_hints(func)
    properties = {}
    required = []
    empty = inspect.Parameter.empty
    for name, p in sig.parameters.items():
        if name in _SKIP_NAMES:
            continue
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue  # ignore *args / **kwargs — not expressible as named inputs

        annotation = hints.get(name, p.annotation)
        prop = {} if annotation is empty else json_type(annotation)

        desc = doc_params.get(name)
        if desc:
            prop["description"] = desc
        properties[name] = prop

        # Required iff there's no default *and* the type isn't Optional[...].
        has_default = p.default is not empty
        optional_type = annotation is not empty and is_optional(annotation)
        if not has_default and not optional_type:
            required.append(name)
    return properties, required


def function_schema(func, *, style="openai", name=None, description=None) -> dict:
    """Return one tool schema for ``func``.

    ``style`` is ``"openai"`` (default) or ``"anthropic"``. ``name`` defaults to
    ``func.__name__`` and ``description`` to the docstring summary.
    """
    summary, doc_params = docstring.parse(getattr(func, "__doc__", None))
    properties, required = _build_properties(func, doc_params)

    if name is None:
        name = getattr(func, "__name__", "function")
    if description is None:
        description = summary

    parameters = {"type": "object", "properties": properties, "required": required}

    if style == "anthropic":
        return {"name": name, "description": description, "input_schema": parameters}
    # OpenAI is the default dialect.
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def schemas(funcs, *, style="openai") -> list:
    """Return a list of tool schemas, one per function in ``funcs``."""
    return [function_schema(f, style=style) for f in funcs]
