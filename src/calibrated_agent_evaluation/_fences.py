# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find the fenced blocks in a model's Markdown reply (stdlib only).

The AgentCore failure detector reads its model's JSON answer out of a fenced block, and the
execution scorers read a coding agent's code or query out of one, so both use this one pattern.
"""

from __future__ import annotations

import re

__all__ = ["FENCE", "fence_language"]

# A fenced block: an opening fence at the start of a line with an optional info string, the body,
# and a closing fence alone on a later line.
FENCE = re.compile(
    r"^[ \t]*```(?P<info>[^\n`]*)\n(?P<body>.*?)^[ \t]*```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


def fence_language(info: str) -> str:
    """The language a fence's info string names, lower-cased: its first word, or ``""``."""
    words = info.split()
    return words[0].lower() if words else ""
