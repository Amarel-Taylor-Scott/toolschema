"""toolschema — turn a Python function into a function-calling JSON schema.

Stdlib only. Reads a function's signature + docstring and emits the tool schema
that OpenAI *and* Anthropic expect, then dispatches a validated tool call back
to the function — so your schemas never drift away from the code.

    from toolschema import function_schema, dispatch

    schema = function_schema(my_func)              # OpenAI dialect
    schema = function_schema(my_func, style="anthropic")
    result = dispatch(tool_call, [my_func])        # validate + call
"""

from .schema import function_schema, schemas
from .dispatch import dispatch, validate_arguments
from .pytypes import json_type, is_optional
from .docstring import parse as parse_docstring

__all__ = [
    "function_schema", "schemas",
    "dispatch", "validate_arguments",
    "json_type", "is_optional",
    "parse_docstring",
]
__version__ = "0.1.0"
