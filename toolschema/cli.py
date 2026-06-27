"""``toolschema`` CLI — print tool schemas for ``module:function`` references.

    toolschema mymod:search                      # one OpenAI schema (pretty)
    toolschema mymod:search mymod:greet          # a JSON array of schemas
    toolschema pkg.sub:fetch --style anthropic   # Anthropic dialect
    toolschema mymod:search --compact            # single line
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys

from .schema import function_schema


def _load(ref):
    """Import ``module:function`` (dotted attr path allowed) and return the object."""
    if ":" not in ref:
        raise ValueError("expected 'module:function', got %r" % ref)
    mod_name, attr = ref.split(":", 1)
    obj = importlib.import_module(mod_name)
    for part in attr.split("."):  # supports Class.method
        obj = getattr(obj, part)
    return obj


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="toolschema",
        description="Generate OpenAI/Anthropic tool schemas from Python functions (stdlib only).",
    )
    p.add_argument("refs", nargs="+", metavar="module:func",
                   help="one or more 'module:function' references")
    p.add_argument("--style", choices=("openai", "anthropic"), default="openai",
                   help="schema dialect (default: openai)")
    p.add_argument("--compact", action="store_true", help="no indentation")
    a = p.parse_args(argv)

    # Make the current directory importable so local modules resolve.
    if "" not in sys.path:
        sys.path.insert(0, "")

    out = []
    for ref in a.refs:
        try:
            out.append(function_schema(_load(ref), style=a.style))
        except Exception as e:  # noqa: BLE001 — CLI boundary
            sys.stderr.write("toolschema: %s\n" % e)
            return 1

    indent = None if a.compact else 2
    result = out[0] if len(out) == 1 else out
    print(json.dumps(result, ensure_ascii=False, indent=indent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
