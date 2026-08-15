"""UNG node adapters for toolschema — pure, JSON-in/JSON-out wrappers.

toolschema's API takes live Python functions; UNG nodes take JSON. These
adapters bridge by accepting *function source code* as text: the source is
executed in a fresh isolated namespace (definitions only — same trust level
as the library's own ``module:function`` CLI imports) and the resulting
function objects are fed to the documented API. ``dispatch`` is intentionally
not wrapped: it runs the target function's body, whose effects and
determinism belong to that function, not to this library — use
``validate-arguments`` for the pure half. No I/O, no network, no filesystem
access.
"""

from __future__ import annotations

import inspect
from typing import Any, Optional

from .dispatch import validate_arguments as _validate_arguments
from .docstring import parse as _parse_docstring
from .schema import function_schema as _function_schema, schemas as _schemas


def _load_functions(source: str) -> dict:
    """Exec definition source in a fresh namespace; return {name: function}."""
    namespace: dict = {}
    exec(compile(source, "<ung-toolschema>", "exec"), namespace)  # noqa: S102
    return {name: obj for name, obj in namespace.items()
            if inspect.isfunction(obj) and not name.startswith("_")}


def _pick(functions: dict, function_name: Optional[str]):
    if not functions:
        raise ValueError("source defines no public functions")
    if function_name is None:
        return next(iter(functions.values()))
    if function_name not in functions:
        raise KeyError("function %r not found in source (have: %s)"
                       % (function_name, ", ".join(functions)))
    return functions[function_name]


def function_to_schema(source: str, function_name: Optional[str] = None,
                       style: str = "openai") -> dict:
    """Derive one LLM tool schema from a function defined in the source text."""
    return _function_schema(_pick(_load_functions(source), function_name),
                            style=style)


def source_to_schemas(source: str, style: str = "openai") -> list:
    """Derive a tool schema for every public function defined in the source."""
    return _schemas(list(_load_functions(source).values()), style=style)


def parse_docstring(docstring: str) -> dict:
    """Parse a Google/NumPy/reST docstring into a summary and param descriptions."""
    summary, params = _parse_docstring(docstring)
    return {"summary": summary, "params": params}


def validate_call_arguments(source: str, arguments: Any,
                            function_name: Optional[str] = None) -> dict:
    """Validate and coerce tool-call arguments against a function's signature."""
    return _validate_arguments(_pick(_load_functions(source), function_name),
                               arguments)


_TAGS = ["license.mit", "runtime.python", "dependency-free"]

_SOURCE_IN = {"name": "source", "type_id": "amarel.types.text",
              "description": "Python source defining the target function(s)."}
_STYLE_PARAM = {"name": "style", "value_type": "string", "default": "openai",
                "required": False, "choices": ["openai", "anthropic"]}
_NAME_PARAM = {"name": "function_name", "value_type": "string", "default": None,
               "required": False}


def _node(fn, action, caps, summary, inputs, outputs, parameters):
    return {
        "fn": fn,
        "id": "amarel.toolschema." + action,
        "capabilities": caps,
        "summary": summary,
        "inputs": inputs,
        "outputs": outputs,
        "parameters": parameters,
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": _TAGS,
    }


NODES = [
    _node(function_to_schema, "function-to-schema", ["code.derive-tool-schema"],
          "Turn a Python function's source into an OpenAI or Anthropic "
          "function-calling JSON schema (signature + docstring derived).",
          [_SOURCE_IN],
          [{"name": "schema", "type_id": "amarel.types.json-value",
            "description": "The tool schema, ready for the provider API."}],
          [_NAME_PARAM, _STYLE_PARAM]),
    _node(source_to_schemas, "source-to-schemas", ["code.derive-tool-schema"],
          "Turn every public function in a Python source into tool schemas, "
          "one per function, in definition order.",
          [_SOURCE_IN],
          [{"name": "schemas", "type_id": "amarel.types.records",
            "description": "One tool schema per public function."}],
          [_STYLE_PARAM]),
    _node(parse_docstring, "parse-docstring", ["code.parse-docstring"],
          "Parse a Google, NumPy, or reST docstring into its summary line and "
          "per-parameter descriptions.",
          [{"name": "docstring", "type_id": "amarel.types.text",
            "description": "The raw docstring text."}],
          [{"name": "summary", "type_id": "amarel.types.text",
            "description": "The one-line summary."},
           {"name": "params", "type_id": "amarel.types.json-value",
            "description": "{param_name: description}."}],
          []),
    _node(validate_call_arguments, "validate-arguments", ["code.validate-tool-call"],
          "Validate and lightly coerce a tool call's arguments against the "
          "function's live signature — without calling the function.",
          [_SOURCE_IN,
           {"name": "arguments", "type_id": "amarel.types.json-value",
            "description": "The arguments dict (or JSON string) from the model."}],
          [{"name": "kwargs", "type_id": "amarel.types.json-value",
            "description": "The validated, coerced keyword arguments."}],
          [_NAME_PARAM]),
]
