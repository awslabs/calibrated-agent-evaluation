# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""A simulated conversation reads as a dialogue in the review app, with one name for each turn.

The traces are the committed simulated OrderBot conversations
(``fixtures/expected/simulated_runs/orderbot-simulated.traces.json``): the transcript sits in the
trace's ``input`` and each agent turn's spans carry a ``t<n>:`` id prefix. The page used to show
the transcript as the raw ``input`` JSON, number the turns ``seq=0, 1, 2`` in the span tree and by
span id in the attribution choices, and say nothing when a verdict was saved.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from calibrated_agent_evaluation.schema import Trace
from calibrated_agent_evaluation.schema.serde import trace_from_dict

from .conftest import FakeBackend

_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "expected"
    / "simulated_runs"
    / "orderbot-simulated.traces.json"
)


@pytest.fixture
def conversations() -> list[Trace]:
    doc = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    return [trace_from_dict(t) for t in doc["traces"]]


def _text(fragment: str) -> str:
    """The visible text of an HTML fragment, with whitespace runs collapsed."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


def _words(text: str) -> str:
    return " ".join(text.split())


def test_a_conversation_trace_shows_its_transcript_as_a_dialogue(
    make_client: Callable[..., Any], conversations: list[Trace]
) -> None:
    trace = conversations[0]
    client, _app = make_client(FakeBackend(conversations))

    page = client.get("/").text

    messages = trace.input["conversation"]
    shown = re.findall(r'<li class="hd-message[^"]*">(.*?)</li>', page, re.S)
    assert len(shown) == len(messages) == 8
    turn = 0
    for message, item in zip(messages, shown, strict=True):
        if message["role"] == "assistant":
            turn += 1
            speaker = f"Turn {turn} · Agent"
        else:
            speaker = f"Turn {turn + 1} · Customer"
        assert _text(item) == _words(f"{speaker} {message['text']}")
    # The transcript is not also dumped as the input's JSON.
    assert '"conversation":' not in html.unescape(page)
    assert trace.input["goal"] in html.unescape(page)


def _terminal(page: str) -> str:
    block = re.search(r'<section class="hd-terminal">(.*?)</section>', page, re.S)
    assert block is not None, "no terminal section"
    return block.group(1)


def test_a_conversations_last_reply_is_shown_once_not_again_as_its_output(
    make_client: Callable[..., Any], conversations: list[Trace]
) -> None:
    trace = conversations[0]
    last = next(
        m["text"] for m in reversed(trace.input["conversation"]) if m["role"] == "assistant"
    )
    # The committed conversation's output is that reply and nothing else.
    assert trace.output == {"answer": last}
    client, _app = make_client(FakeBackend(conversations))

    terminal = html.unescape(_terminal(client.get("/").text))

    assert terminal.count(last) == 1
    assert '"answer":' not in terminal
    replies = sum(1 for m in trace.input["conversation"] if m["role"] == "assistant")
    assert f"the agent's last reply, Turn {replies} above" in _text(terminal)


def test_what_else_a_conversations_output_holds_is_still_shown(
    make_client: Callable[..., Any], conversations: list[Trace]
) -> None:
    trace = conversations[0]
    extra = trace.model_copy(update={"output": {**trace.output, "refund_id": "RF-77"}})
    client, _app = make_client(FakeBackend([extra, conversations[1]]))

    terminal = html.unescape(_terminal(client.get("/").text))

    assert "output, besides the last reply:" in _text(terminal)
    assert '"refund_id": "RF-77"' in terminal
    assert terminal.count(trace.output["answer"]) == 1


def _span_heads(page: str) -> dict[str, str]:
    heads = re.findall(
        r'<li [^>]*data-span-id="([^"]+)"[^>]*>\s*<div class="hd-span-head">\s*'
        r"<strong>(.*?)</strong>",
        page,
        re.S,
    )
    return {html.unescape(span_id): _text(label) for span_id, label in heads}


def _choices(page: str, name: str) -> dict[str, str]:
    block = re.search(rf'<select name="{name}".*?</select>', page, re.S)
    assert block is not None, f"no {name} choice"
    options = re.findall(r'<option value="([^"]*)"[^>]*>(.*?)</option>', block.group(0), re.S)
    return {html.unescape(value): _text(label) for value, label in options if value}


def test_the_span_tree_and_the_attribution_choices_label_a_conversations_turns_the_same_way(
    make_client: Callable[..., Any], conversations: list[Trace]
) -> None:
    trace = conversations[0]
    client, _app = make_client(FakeBackend(conversations))

    page = client.get("/").text

    heads = _span_heads(page)
    assert set(heads) == {s.span_id for s in trace.spans}
    for name in ("culprit_span", "manifestation_span", "defect_span"):
        assert _choices(page, name) == heads
    for span in trace.spans:
        turn = span.span_id.split(":", 1)[0].removeprefix("t")
        assert heads[span.span_id] == f"turn {turn} · {span.agent}"
    assert "seq=" not in page


def test_saving_a_verdict_shows_a_confirmation(
    make_client: Callable[..., Any], conversations: list[Trace]
) -> None:
    first, second = conversations
    client, _app = make_client(FakeBackend(conversations))

    blocking = client.post("/label", data={"trace_id": first.trace_id, "outcome": "PASS"})
    optimistic = client.post(
        "/label",
        data={"trace_id": second.trace_id, "outcome": "FAIL", "critique": "refunded twice"},
        headers={"HD-Optimistic": "1"},
    )

    assert blocking.headers.get("HD-Label-Status") == "recorded"
    assert f"Saved PASS for trace {first.trace_id}." in _text(blocking.text)
    assert optimistic.headers.get("HD-Label-Status") == "recorded"
    assert _text(optimistic.text) == f"Saved FAIL for trace {second.trace_id}."
    assert 'name="trace_id"' not in optimistic.text  # the client already shows the next trace


def test_a_refused_verdict_shows_no_save_confirmation(
    make_client: Callable[..., Any], conversations: list[Trace]
) -> None:
    trace = conversations[0]
    backend = FakeBackend(conversations)
    client, _app = make_client(backend)

    refused = client.post("/label", data={"trace_id": trace.trace_id, "outcome": "FAIL"})

    assert refused.headers.get("HD-Label-Status") == "refused"
    assert "Not recorded" in refused.text
    assert "Saved" not in _text(refused.text)
    assert backend.labels == []
