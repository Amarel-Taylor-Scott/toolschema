"""Best-effort docstring parsing → (summary, {param: description}).

Handles the three styles you'll actually meet in the wild:

  - **Google** ::

        Args:
            name: what it is
            name (type): what it is

  - **NumPy** ::

        Parameters
        ----------
        name : type
            what it is

  - **reST** ::

        :param name: what it is
        :param type name: what it is

Each style is parsed independently and merged (real docstrings use exactly one,
so they never collide). ``summary`` is the first paragraph, collapsed to a line.
"""

from __future__ import annotations

import inspect
import re

# Section titles that mark the *end* of a parameter block (so we stop scanning).
_SECTION = r"(Args|Arguments|Parameters|Returns|Return|Raises|Yields|Examples|Notes|Attributes|See Also)"


def parse(doc):
    """Return ``(summary, params)`` for a raw docstring (``None`` → ``("", {})``)."""
    doc = inspect.cleandoc(doc or "")
    if not doc:
        return "", {}
    summary = _summary(doc)
    params = {}
    for parser in (_parse_google, _parse_rest, _parse_numpy):
        for name, desc in parser(doc).items():
            # First style to supply a (non-empty) description wins.
            if name not in params or (not params[name] and desc):
                params[name] = desc
    return summary, params


def _summary(doc) -> str:
    """The first paragraph (text up to the first blank line), as one line."""
    lines = []
    for line in doc.splitlines():
        if not line.strip():
            break
        lines.append(line.strip())
    text = " ".join(lines).strip()
    # A docstring that opens straight into a section header has no real summary.
    if re.match(r"^%s\b" % _SECTION, text):
        return ""
    return text


def _indent(line) -> int:
    return len(line) - len(line.lstrip())


def _parse_google(doc) -> dict:
    """Parse a ``Args:`` / ``Parameters:`` block (``name (type): desc`` + wraps)."""
    out = {}
    lines = doc.splitlines()
    header = re.compile(r"^[ \t]*(Args|Arguments|Parameters)[ \t]*:[ \t]*$")
    entry = re.compile(r"^[ \t]*\*{0,2}(\w[\w.]*)[ \t]*(?:\(([^)]*)\))?[ \t]*:[ \t]*(.*)$")
    i, n = 0, len(lines)
    while i < n:
        if not header.match(lines[i]):
            i += 1
            continue
        i += 1
        base = None
        cur = None
        while i < n:
            line = lines[i]
            if not line.strip():
                i += 1
                continue
            ind = _indent(line)
            if ind == 0:
                break  # dedent → next section or end of the block
            if base is None:
                base = ind
            m = entry.match(line)
            if m and ind <= base:
                cur = m.group(1)
                out.setdefault(cur, m.group(3).strip())
            elif cur is not None:
                # A more-indented line continues the current parameter's text.
                extra = line.strip()
                out[cur] = (out[cur] + " " + extra).strip() if out.get(cur) else extra
            i += 1
    return out


def _parse_rest(doc) -> dict:
    """Parse reST ``:param name: desc`` (and ``:param type name:``) fields."""
    out = {}
    field = re.compile(r"^[ \t]*:param[ \t]+([^:]+):[ \t]*(.*)$")
    cur = None
    cur_indent = 0
    for line in doc.splitlines():
        m = field.match(line)
        if m:
            cur = m.group(1).strip().split()[-1]  # ":param int x:" → "x"
            out.setdefault(cur, m.group(2).strip())
            cur_indent = _indent(line)
        elif line.strip().startswith(":"):
            cur = None  # some other field (:type:, :returns:, …)
        elif cur is not None and line.strip() and _indent(line) > cur_indent:
            out[cur] = (out[cur] + " " + line.strip()).strip() if out.get(cur) else line.strip()
        elif not line.strip():
            cur = None
    return out


def _parse_numpy(doc) -> dict:
    """Parse a NumPy ``Parameters`` block (``name : type`` then indented desc)."""
    out = {}
    lines = doc.splitlines()
    dashes = re.compile(r"^[ \t]*-{3,}[ \t]*$")
    title = re.compile(r"^[ \t]*(Parameters|Arguments|Args)[ \t]*:?[ \t]*$")
    i, n = 0, len(lines)
    while i < n - 1:
        if not (title.match(lines[i]) and dashes.match(lines[i + 1])):
            i += 1
            continue
        i += 2
        base = None
        cur = None
        while i < n:
            line = lines[i]
            if not line.strip():
                i += 1
                continue
            # A title immediately followed by dashes is the *next* section: stop.
            if dashes.match(line) or (i + 1 < n and dashes.match(lines[i + 1])):
                break
            ind = _indent(line)
            if base is None:
                base = ind
            if ind <= base:
                name = re.split(r"[ \t]*:", line.strip(), 1)[0].strip()
                name = name.split(",")[0].strip()  # "x, y : int" → first name
                if re.match(r"^\w[\w.]*$", name):
                    cur = name
                    out.setdefault(cur, "")
            elif cur is not None:
                extra = line.strip()
                out[cur] = (out[cur] + " " + extra).strip() if out.get(cur) else extra
            i += 1
    return out
