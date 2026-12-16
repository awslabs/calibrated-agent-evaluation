# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""One name for each span and each conversation message, wherever the review surface shows it.

The span tree and the attribution choices both name a span with :func:`span_labels`, so a labeler
picking the first divergence matches one name, not a sequence number to a span id. A simulated
conversation (its transcript in ``input["conversation"]``, its spans re-keyed ``t<n>:`` per agent
turn) names a span by its turn and agent, the same turn number :func:`dialogue` gives the
messages. FastHTML-free, like :mod:`~calibrated_agent_evaluation.review.renderers.base`.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from calibrated_agent_evaluation.schema import Trace

__all__ = ["Message", "conversation", "dialogue", "span_labels"]

_TURN = re.compile(r"t([1-9][0-9]*):")
_SPEAKERS = {"user": "Customer", "assistant": "Agent"}


@dataclass(frozen=True)
class Message:
    """One transcript message as the dialogue shows it."""

    turn: int
    speaker: str
    role: str
    text: str


def conversation(trace: Trace) -> Sequence[Mapping[str, Any]] | None:
    """The trace's transcript, or ``None`` when the trace is not a simulated conversation."""
    messages = trace.input.get("conversation")
    if not isinstance(messages, list) or not all(isinstance(m, Mapping) for m in messages):
        return None
    return messages


def dialogue(messages: Sequence[Mapping[str, Any]]) -> list[Message]:
    """Each message with its speaker and turn.

    Turn ``n`` is the ``n``-th agent reply and the customer message before it, which is also the
    ``t<n>:`` turn of that reply's spans.
    """
    shown: list[Message] = []
    replies = 0
    for message in messages:
        role = str(message.get("role", ""))
        if role == "assistant":
            replies += 1
            turn = replies
        else:
            turn = replies + 1
        text = message.get("text")
        shown.append(
            Message(
                turn=turn,
                speaker=_SPEAKERS.get(role, role or "unknown"),
                role=role,
                text=text if isinstance(text, str) else str(text),
            )
        )
    return shown


def span_labels(trace: Trace) -> dict[str, str]:
    """Each span's name, by span id: ``turn 2 · orderbot`` in a conversation, the agent elsewhere.

    A re-run of an agent adds ``(run 2)``. Should two spans still share a name, each gets its span
    id appended, so every choice in a picker names one span.
    """
    turns = conversation(trace) is not None
    labels: dict[str, str] = {}
    for span in trace.spans:
        name = span.agent if span.occurrence == 1 else f"{span.agent} (run {span.occurrence})"
        turn = _TURN.match(span.span_id) if turns else None
        labels[span.span_id] = f"turn {turn.group(1)} · {name}" if turn else name
    repeated = Counter(labels.values())
    return {
        span_id: f"{label} ({span_id})" if repeated[label] > 1 else label
        for span_id, label in labels.items()
    }
