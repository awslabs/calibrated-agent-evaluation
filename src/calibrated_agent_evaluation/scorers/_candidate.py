# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find the code or query an execution scorer runs, in the shapes a trace's output takes.

How a trace was collected decides where an agent's reply sits in its output. Ingest and the
executors decode a reply that is one bare JSON object into the output itself
(``{"code": ..., "language": "python"}``) and keep any other reply as prose under ``answer``;
older AgentCore executor traces keep the whole reply under ``text``. So the scorers read the
candidate from the first of these that holds one:

1. a string under the candidate's key (``code`` for the code scorer, ``sql`` for the SQL scorer);
2. else the reply under ``answer``, then under ``text``:

   a. the whole reply is a JSON object with a string under the candidate's key;
   b. else the last ```` ```json ```` block whose body is such an object;
   c. else the last block fenced with the candidate's language (```` ```python ```` or
      ```` ```py ```` for code, ```` ```sql ```` for a query).

Code from a JSON object is in that object's ``language`` (``python`` when it names none); code
from a fenced block is in its fence's language. Prose outside a fence, and a block fenced with no
language, are not read: the scorer cannot tell which of that text is the code.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Mapping
from typing import Any

from calibrated_agent_evaluation._fences import FENCE, fence_language

__all__ = ["code_candidate", "no_candidate", "sql_candidate"]

# The prose keys a reply can sit under, in the order they are read.
_REPLY_KEYS = ("answer", "text")
_CODE_FENCES = frozenset({"python", "py"})
_SQL_FENCES = frozenset({"sql"})


def code_candidate(output: Mapping[str, Any]) -> tuple[str, Any] | None:
    """The code the output carries and the language it is in, or ``None`` if it carries none."""
    found = _find(output, "code", _CODE_FENCES)
    if found is None:
        return None
    return found["code"], found.get("language", "python")


def sql_candidate(output: Mapping[str, Any]) -> str | None:
    """The query the output carries, or ``None`` if it carries none."""
    found = _find(output, "sql", _SQL_FENCES)
    return None if found is None else found["sql"]


def no_candidate(scorer: str, output: Mapping[str, Any], key: str, fence: str) -> str:
    """Why ``output`` holds no candidate: the keys it has and the shapes ``scorer`` reads."""
    return (
        f"{scorer} found no {key!r} to run in the output (got keys {sorted(output)}): it reads a "
        f"string {key!r}, or a reply under 'answer' or 'text' that is a JSON object with a string "
        f"{key!r}, holds a ```json block with one, or holds a ```{fence} block; have the agent "
        "reply in one of those shapes"
    )


def _find(output: Mapping[str, Any], key: str, fences: frozenset[str]) -> Mapping[str, Any] | None:
    if isinstance(output.get(key), str):
        return output
    for reply_key in _REPLY_KEYS:
        reply = output.get(reply_key)
        if isinstance(reply, str) and (found := _from_reply(reply, key, fences)) is not None:
            return found
    return None


def _from_reply(reply: str, key: str, fences: frozenset[str]) -> Mapping[str, Any] | None:
    whole = _object_with(reply, key)
    if whole is not None:
        return whole
    blocks = [(fence_language(m.group("info")), m.group("body")) for m in FENCE.finditer(reply)]
    for language, body in reversed(blocks):
        if language == "json" and (found := _object_with(body, key)) is not None:
            return found
    for language, body in reversed(blocks):
        if language in fences:
            # A fence indented under a list item indents its body too; Python needs it flush.
            return {key: textwrap.dedent(body), "language": "python" if key == "code" else key}
    return None


def _object_with(text: str, key: str) -> Mapping[str, Any] | None:
    """``text`` decoded, when it is one JSON object with a string under ``key``; else ``None``."""
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if isinstance(value, dict) and isinstance(value.get(key), str):
        return value
    return None
