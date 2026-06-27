"""Validate a parsed tool call and dispatch it back to the Python function.

The model picks a tool and emits arguments; ``dispatch`` looks the function up
by name, light-coerces the arguments to the annotated types, checks the required
ones are present, and calls it. Both wire shapes are accepted:

  - OpenAI    ``{"function": {"name": ..., "arguments": <dict | JSON string>}}``
  - flat/Anthropic ``{"name": ..., "arguments"/"input": <dict | JSON string>}``
"""

from __future__ import annotations

import inspect
import json

from .pytypes import is_optional, type_hints, unwrap_optional

_TRUE = {"1", "true", "yes", "y", "on", "t"}
_SKIP_NAMES = ("self", "cls")


def _scalar_target(annotation):
    """The scalar type to coerce a string toward, or ``None`` to leave it alone."""
    if annotation is inspect.Parameter.empty:
        return None
    annotation = unwrap_optional(annotation)
    return annotation if annotation in (int, float, bool, str) else None


def _coerce(value, annotation):
    """Light coercion: ``"5"`` → ``5`` for an int param. Dicts/lists pass through."""
    target = _scalar_target(annotation)
    if target is None or not isinstance(value, str):
        return value
    s = value.strip()
    try:
        if target is int:
            return int(s) if s.lstrip("+-").isdigit() else int(float(s))
        if target is float:
            return float(s)
        if target is bool:
            return s.lower() in _TRUE
    except (ValueError, TypeError):
        return value  # un-coercible → hand the original through untouched
    return value


def validate_arguments(func, args) -> dict:
    """Coerce/validate ``args`` against ``func``'s signature.

    Returns the keyword dict to call ``func`` with. Raises ``ValueError`` listing
    any required parameter that's missing.
    """
    if not isinstance(args, dict):
        raise ValueError("arguments must be a dict, got %s" % type(args).__name__)
    sig = inspect.signature(func)
    hints = type_hints(func)
    empty = inspect.Parameter.empty
    accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())

    out = {}
    missing = []
    for name, p in sig.parameters.items():
        if name in _SKIP_NAMES:
            continue
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        annotation = hints.get(name, p.annotation)
        if name in args:
            out[name] = _coerce(args[name], annotation)
            continue
        has_default = p.default is not empty
        optional_type = annotation is not empty and is_optional(annotation)
        if not has_default and not optional_type:
            missing.append(name)

    if missing:
        raise ValueError("missing required argument(s): %s" % ", ".join(missing))

    # Forward any extra keys only when the function actually accepts **kwargs.
    if accepts_kwargs:
        for k, v in args.items():
            if k not in out and k not in _SKIP_NAMES:
                out[k] = v
    return out


def _as_args(raw) -> dict:
    """Normalise an arguments payload (a dict, or a JSON string) to a dict."""
    if raw is None:
        return {}
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return {}
        try:
            raw = json.loads(raw)
        except ValueError as e:
            raise ValueError("could not parse tool arguments as JSON: %s" % e)
    if not isinstance(raw, dict):
        raise ValueError("tool arguments must be an object, got %s" % type(raw).__name__)
    return raw


def _extract_call(call):
    """Pull ``(name, args)`` out of either the OpenAI or the flat call shape."""
    if not isinstance(call, dict):
        raise ValueError("tool call must be a dict, got %s" % type(call).__name__)
    if isinstance(call.get("function"), dict):  # OpenAI tool_call
        fn = call["function"]
        name, raw = fn.get("name"), fn.get("arguments", {})
    else:  # flat / Anthropic tool_use ("input")
        name = call.get("name")
        raw = call.get("arguments", call.get("input", {}))
    if not name:
        raise ValueError("tool call is missing a 'name'")
    return name, _as_args(raw)


def _lookup(funcs, name):
    """Find the function called ``name`` in a dict or a list of callables."""
    if isinstance(funcs, dict):
        return funcs.get(name)
    if callable(funcs):
        funcs = [funcs]
    for f in funcs:
        if getattr(f, "__name__", None) == name:
            return f
    return None


def dispatch(call, funcs, *, style="openai"):
    """Validate ``call`` and invoke the matching function, returning its result.

    ``funcs`` is a list of callables or a ``{name: func}`` mapping. Both call
    shapes are auto-detected, so ``style`` is accepted for symmetry but unused.
    Raises ``KeyError`` if no tool matches, ``ValueError`` on bad arguments.
    """
    name, args = _extract_call(call)
    func = _lookup(funcs, name)
    if func is None:
        raise KeyError("no tool named %r" % name)
    return func(**validate_arguments(func, args))
