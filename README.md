# toolschema

> Turn a Python function into an LLM **function-calling JSON schema** — OpenAI
> *and* Anthropic — straight from its signature and docstring, then **dispatch a
> validated tool call back** to it. Stdlib only, so your schemas can never drift
> away from your code.

```python
from toolschema import function_schema, dispatch

def get_weather(city: str, units: str = "celsius") -> dict:
    """Look up the current weather.

    Args:
        city: The city to look up.
        units: Either "celsius" or "fahrenheit".
    """
    ...

function_schema(get_weather)            # → ready for OpenAI `tools=[...]`
# {'type': 'function',
#  'function': {'name': 'get_weather',
#               'description': 'Look up the current weather.',
#               'parameters': {'type': 'object',
#                              'properties': {'city': {'type': 'string',
#                                                      'description': 'The city to look up.'},
#                                             'units': {'type': 'string',
#                                                       'description': 'Either "celsius" or "fahrenheit".'}},
#                              'required': ['city']}}}

# The model replies with a tool call → run the real function:
call = {"function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
dispatch(call, [get_weather])           # validates args, then get_weather(city="Paris")
```

No dependencies. No model call. Just `inspect` + the typing system.

## The problem

Hand-written tool schemas rot. You add a parameter, change a type, rename
something — and the JSON you mailed to the API still describes the *old*
function. `toolschema` derives the schema from the live signature, so the two
can't disagree.

| From the function | Into the schema |
|---|---|
| `name: str` | `{"type": "string"}` |
| `n: int = 10` (has a default) | property present, **not** in `required` |
| `tags: List[str]` | `{"type": "array", "items": {"type": "string"}}` |
| `where: Optional[int]` | `{"type": "integer"}`, **not** required |
| `mode: Literal["a", "b"]` | `{"enum": ["a", "b"], "type": "string"}` |
| a `@dataclass` / `enum.Enum` | nested object / `enum` |
| the docstring (`Args:` / `:param:` / NumPy) | per-property `"description"` |

## API

```python
from toolschema import (
    function_schema, schemas,          # build schemas
    dispatch, validate_arguments,      # run a tool call
    json_type, is_optional,            # the type → JSON-Schema primitives
)

function_schema(func, style="openai")          # one schema (style="anthropic" too)
function_schema(func, name=..., description=...) # override the defaults
schemas([f, g, h], style="anthropic")          # a list, one per function

validate_arguments(func, {"n": "5"})           # coerce + check required → kwargs dict
dispatch(call, [f, g])                         # look up by name, validate, call → result
dispatch(call, {"get_weather": f})             # or pass a {name: func} mapping
```

### Type mapping (`pytypes.json_type`)

Scalars (`str`/`int`/`float`/`bool`), `None`, `List[X]`, `Tuple`/`set`,
`Dict[K, V]`, `Optional[X]`, `Union[A, B]` (→ `anyOf`), `Literal[...]`,
`enum.Enum` subclasses, and `@dataclass` types all map to the right fragment.
Anything unknown maps to `{}` ("any"), so generation never crashes.

### Dispatch shapes

`dispatch` auto-detects both wire formats a model might hand you:

```python
{"function": {"name": "f", "arguments": {...} | "{...}"}}   # OpenAI tool_call
{"name": "f", "arguments": {...} | "{...}"}                 # flat
{"name": "f", "input": {...}}                               # Anthropic tool_use
```

`arguments` may be a dict **or** a JSON string. Missing required arguments raise
`ValueError`; an unknown tool name raises `KeyError`. Arguments get a light
coercion toward the annotated types (`"5"` → `5` for an `int` param); dicts and
lists are passed through untouched.

## CLI

```bash
toolschema mymod:get_weather                      # one OpenAI schema, pretty
toolschema mymod:get_weather mymod:search         # a JSON array of schemas
toolschema pkg.sub:fetch --style anthropic        # Anthropic dialect
toolschema mymod:get_weather --compact            # single line
```

## Layout

```
toolschema/
  pytypes.py    Python type/annotation → JSON Schema fragment
  docstring.py  best-effort Google / NumPy / reST docstring parsing
  schema.py     function_schema / schemas (OpenAI + Anthropic)
  dispatch.py   validate_arguments / dispatch a tool call back to the function
  cli.py        the `toolschema` command
```

MIT. Stdlib only — no dependencies, no network, no API keys.
