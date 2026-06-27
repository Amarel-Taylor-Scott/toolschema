"""Offline tests for toolschema — stdlib only, no network, fully deterministic."""

import os
import sys
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Literal, Optional, Union

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolschema import (  # noqa: E402
    function_schema, schemas, dispatch, validate_arguments, json_type, is_optional,
)
from toolschema.docstring import parse as parse_doc  # noqa: E402


class Color(Enum):
    RED = "red"
    GREEN = "green"
    BLUE = "blue"


@dataclass
class Point:
    x: int
    y: int
    label: str = "origin"


def search(query: str, limit: int = 10) -> list:
    """Search the catalog.

    Args:
        query: The text to search for.
        limit: Max number of results to return.
    """
    return [query] * limit


def greet(name: str, formal: bool = False) -> str:
    """Build a greeting.

    :param name: Who to greet.
    :param formal: Use a formal salutation.
    """
    return ("Dear " if formal else "Hi ") + name


def add(a: int, b: int) -> int:
    """Add two numbers.

    Args:
        a: first addend
        b: second addend
    """
    return a + b


# ---- type mapping -----------------------------------------------------------

def test_scalar_types():
    assert json_type(str) == {"type": "string"}
    assert json_type(int) == {"type": "integer"}
    assert json_type(float) == {"type": "number"}
    assert json_type(bool) == {"type": "boolean"}


def test_list_type():
    assert json_type(List[int]) == {"type": "array", "items": {"type": "integer"}}
    assert json_type(list) == {"type": "array"}


def test_optional_unwraps_and_is_optional():
    assert json_type(Optional[int]) == {"type": "integer"}
    assert is_optional(Optional[int]) is True
    assert is_optional(int) is False


def test_union_anyof():
    assert json_type(Union[int, str]) == {"anyOf": [{"type": "integer"}, {"type": "string"}]}


def test_dict_type():
    assert json_type(Dict[str, int]) == {"type": "object", "additionalProperties": {"type": "integer"}}
    assert json_type(dict) == {"type": "object"}


def test_literal_type():
    assert json_type(Literal["a", "b"]) == {"enum": ["a", "b"], "type": "string"}


def test_enum_type():
    assert json_type(Color) == {"enum": ["red", "green", "blue"]}


def test_dataclass_type():
    sch = json_type(Point)
    assert sch["type"] == "object"
    assert sch["properties"]["x"] == {"type": "integer"}
    assert sch["properties"]["label"] == {"type": "string"}
    assert sch["required"] == ["x", "y"]  # label has a default → not required


# ---- required vs optional detection -----------------------------------------

def test_default_makes_optional():
    req = function_schema(search)["function"]["parameters"]["required"]
    assert req == ["query"]  # limit has a default


def test_optional_annotation_not_required_without_default():
    def f(a: int, b: Optional[int]):
        return a, b
    req = function_schema(f)["function"]["parameters"]["required"]
    assert req == ["a"]  # b is Optional[...] → not required even with no default


# ---- docstring parsing + attachment -----------------------------------------

def test_google_docstring():
    summary, params = parse_doc(search.__doc__)
    assert summary == "Search the catalog."
    assert params["query"] == "The text to search for."
    assert params["limit"] == "Max number of results to return."


def test_rest_docstring():
    summary, params = parse_doc(greet.__doc__)
    assert summary == "Build a greeting."
    assert params["name"] == "Who to greet."
    assert params["formal"] == "Use a formal salutation."


def test_descriptions_attached_to_properties():
    props = function_schema(search)["function"]["parameters"]["properties"]
    assert props["query"]["description"] == "The text to search for."
    assert props["query"]["type"] == "string"


# ---- top-level shapes -------------------------------------------------------

def test_openai_shape():
    sch = function_schema(search, style="openai")
    assert sch["type"] == "function"
    assert sch["function"]["name"] == "search"
    assert sch["function"]["description"] == "Search the catalog."
    assert sch["function"]["parameters"]["type"] == "object"


def test_anthropic_shape():
    sch = function_schema(search, style="anthropic")
    assert sch["name"] == "search"
    assert sch["description"] == "Search the catalog."
    assert sch["input_schema"]["type"] == "object"
    assert "query" in sch["input_schema"]["properties"]
    assert "type" not in sch  # no OpenAI wrapper


def test_schemas_list():
    out = schemas([search, greet], style="anthropic")
    assert [s["name"] for s in out] == ["search", "greet"]


# ---- dispatch + validation --------------------------------------------------

def test_dispatch_openai_dict_args():
    call = {"function": {"name": "add", "arguments": {"a": 2, "b": 3}}}
    assert dispatch(call, [add]) == 5


def test_dispatch_arguments_json_string():
    call = {"function": {"name": "add", "arguments": '{"a": 4, "b": 6}'}}
    assert dispatch(call, [add]) == 10


def test_dispatch_flat_shape_with_input_key():
    assert dispatch({"name": "add", "input": {"a": 1, "b": 1}}, {"add": add}) == 2


def test_dispatch_unknown_tool_raises_keyerror():
    try:
        dispatch({"name": "nope", "arguments": {}}, [add])
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for unknown tool")


def test_validate_missing_required_raises():
    try:
        validate_arguments(add, {"a": 1})
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for missing required arg")


def test_validate_coerces_str_to_int():
    assert validate_arguments(add, {"a": "5", "b": "7"}) == {"a": 5, "b": 7}


def test_dispatch_with_coercion():
    call = {"function": {"name": "add", "arguments": {"a": "5", "b": "7"}}}
    assert dispatch(call, [add]) == 12


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("\n%d passed" % len(fns))
