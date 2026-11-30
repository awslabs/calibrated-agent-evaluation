# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The arm read through the AgentCore ingest's own source and both its readers, over ``Stubber``.

The span rows are served as each reader parses them, through the audit's read-only clients, so
the ingest's session re-keying is its own and not a double's.
"""

from __future__ import annotations

import contextlib
from typing import Any

import pytest

from _agentcore_capture import captured_run

pytest.importorskip("boto3")

from botocore.stub import Stubber

from _arms_fixture import (
    AB_TEST_ARN,
    CONTENT_GROUP,
    MAIN,
    RUNTIME,
    Spec,
    content_records,
    span_records,
    stub_insights,
    stub_omni,
    stub_omni_counts,
)
from calibrated_agent_evaluation.agentcore.arms import ARM_ARN_ATTRIBUTE, RawTraceLog, read_arms
from calibrated_agent_evaluation.agentcore.errors import AgentCoreArmsMissing
from calibrated_agent_evaluation.agentcore.optimization import audit_clients
from calibrated_agent_evaluation.agentcore.readers import LogsInsightsReader, OmniReader
from calibrated_agent_evaluation.agentcore.session import AwsClients
from calibrated_agent_evaluation.agentcore.sources import (
    AgentCoreSourceConfig,
    AgentCoreTraceSource,
    RawTrace,
    TimeWindow,
)

_WINDOW = TimeWindow(start="2026-10-28T19:00:00+00:00", end="2026-10-28T20:00:00+00:00")
# Every main-window trace but the one without a runtime session, which carries one session id
# only and so is never re-keyed.
_MIXED = [s for s in MAIN if s.label != "c-nosession"]


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> AwsClients:
    for key, value in {
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "CALIBRATED_AGENT_EVALUATION_AGENTCORE_SETTLE_SECONDS": "0",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    return audit_clients(region="us-west-2")


def _read(
    clients: AwsClients,
    specs: list[Spec],
    *,
    omni: bool,
    rekey: bool,
    order: str = "node-first",
    runtime: str = RUNTIME,
) -> Any:
    config = AgentCoreSourceConfig(runtime=runtime, window=_WINDOW, omni=omni, rekey_sessions=rekey)
    service = "cloudwatchomni" if omni else "logs"
    stub = Stubber(clients.client(service))
    spans, content = span_records(specs, order), content_records(specs)
    (stub_omni if omni else stub_insights)(stub, spans, content)
    if not omni and not specs:
        # An empty Logs Insights window read is checked against the runtime's spans stream.
        stub.add_response("filter_log_events", {"events": []})
    counts = Stubber(clients.client("logs"))
    if omni:
        stub_omni_counts(counts, spans)
    reader = OmniReader(clients, config) if omni else LogsInsightsReader(clients, config)
    log = RawTraceLog(reader)
    source = AgentCoreTraceSource(log, config)
    with stub, counts if omni else contextlib.nullcontext():
        read = read_arms(
            source,
            ab_test_arn=AB_TEST_ARN,
            runtime=runtime,
            window=_WINDOW,
            omni=omni,
            rekey_sessions=rekey,
            contentless=lambda: log.contentless(source.rekeyed),
            groups_read=log.groups_read,
        )
    stub.assert_no_pending_responses()
    return read


@pytest.mark.parametrize("omni", [False, True], ids=["logs-insights", "omni"])
def test_an_arms_read_that_delivered_no_trace_names_the_log_groups_read_and_suggests_omni(
    clients: AwsClients, omni: bool
) -> None:
    # Not the agent's build: no trace came back at all, so the read looked where the runtime's
    # spans are not, or the window held no run.
    with pytest.raises(AgentCoreArmsMissing) as refused:
        _read(clients, [], omni=omni, rekey=False)

    message = str(refused.value)
    assert f"no trace of runtime {RUNTIME!r} was read in window {_WINDOW.start} to " in message
    assert ("CloudWatch Omni read" if omni else "Logs Insights read") in message
    assert "aws/spans" in message
    assert CONTENT_GROUP in message
    if omni:
        # Omni and its Logs Insights count both found none, so reading without --omni would
        # repeat the count: that is not suggested.
        assert "both read paths found none" in message
        assert "without --omni" not in message
    else:
        assert "with --omni" in message
    assert "another window" in message
    assert "BedrockAgentCoreApp" not in message


def _by_label(read: Any, specs: list[Spec]) -> dict[str, tuple[str, str | None]]:
    labels = {s.trace_id: s.label for s in specs}
    return {labels.get(a.trace_id) or a.trace_id: (a.status, a.variant) for a in read.assignments}


# Every main-window trace by label, read with re-keying: each under its own trace id. Two turns
# share each of s-c1, s-c2, s-t1 and s-t2, and the two turns of s-split sit in two arms.
_EXPECTED = {
    "c-1": ("assigned", "C"),
    "c-2": ("assigned", "C"),
    "c-root": ("assigned", "C"),
    "c-fallback": ("assigned", "C"),
    "c-nosession": ("assigned", "C"),
    "t-1": ("assigned", "T1"),
    "t-2": ("assigned", "T1"),
    "t-otherversion": ("assigned", "T1"),
    "t-noconfig": ("assigned", "T1"),
    "unstamped": ("unassigned", None),
    "mixed": ("refused", None),
    "split-c": ("refused", None),
    "split-t": ("refused", None),
    "other-arn": ("other-experiment", None),
    "t2": ("refused", None),
    # Its two /invocations spans name two sessions: the ingest refuses it as ambiguous.
    "two-sessions": ("unread", None),
}


def _sessions(read: Any, specs: list[Spec]) -> dict[str, str | None]:
    labels = {s.trace_id: s.label for s in specs}
    return {labels[a.trace_id]: a.runtime_session_id for a in read.assignments}


@pytest.mark.parametrize("order", ["node-first", "invocations-first"])
@pytest.mark.parametrize("omni", [False, True], ids=["logs-insights", "omni"])
def test_both_readers_keep_each_trace_under_its_own_id_with_its_runtime_session(
    clients: AwsClients, omni: bool, order: str
) -> None:
    # The agent's own spans carry the trace's id as session.id; only the runtime's /invocations
    # span names the runtime session, whichever row comes first and however the ids sort.
    specs = list(MAIN)

    read = _read(clients, specs, omni=omni, rekey=True, order=order)

    assert _by_label(read, specs) == _EXPECTED
    assert all(a.rekey_sessions and a.omni is omni for a in read.assignments)
    sessions = _sessions(read, specs)
    for spec in specs:
        if _EXPECTED[spec.label][0] == "assigned":
            assert sessions[spec.label] == (spec.sessions[0] if spec.sessions else None)
    assert read.counts["C.traces"] == 5
    assert read.counts["C.runtime_sessions"] == 2
    assert read.counts["T1.traces"] == 4
    assert read.counts["T1.runtime_sessions"] == 2
    assert read.counts["refused.shared_id"] == 0


@pytest.mark.parametrize("omni", [False, True], ids=["logs-insights", "omni"])
def test_both_readers_rekey_a_mixed_session_trace_to_the_server_spans_session(
    clients: AwsClients, omni: bool
) -> None:
    # The agent runs an inner session of its own, whose id sorts before the runtime's.
    specs = [Spec("inner", "C", sessions=["s-runtime"], inner_session="a-inner")]

    for order in ("node-first", "invocations-first"):
        read = _read(clients, specs, omni=omni, rekey=True, order=order)
        [assignment] = read.assignments
        assert (assignment.trace_id, assignment.status, assignment.variant) == (
            specs[0].trace_id,
            "assigned",
            "C",
        )
        assert assignment.runtime_session_id == "s-runtime"


def test_a_trace_two_invocations_spans_name_two_sessions_is_not_rekeyed_to_a_guess(
    clients: AwsClients,
) -> None:
    specs = [s for s in MAIN if s.label in {"two-sessions", "c-1"}]

    read = _read(clients, specs, omni=False, rekey=True)

    labels = {s.trace_id: s.label for s in specs}
    by_label = {labels[a.trace_id]: a for a in read.assignments}
    unread = by_label["two-sessions"]
    assert unread.status == "unread"
    assert "ambiguous" in (unread.reason or "")
    assert (by_label["c-1"].variant, by_label["c-1"].runtime_session_id) == ("C", "s-c1")


@pytest.mark.parametrize("omni", [False, True], ids=["logs-insights", "omni"])
def test_without_rekeying_every_mixed_session_trace_is_unread_and_named(
    clients: AwsClients, omni: bool
) -> None:
    with pytest.raises(AgentCoreArmsMissing) as refused:
        _read(clients, _MIXED, omni=omni, rekey=False)

    message = str(refused.value)
    assert f"{len(_MIXED)} trace(s) came back unread" in message
    assert "--rekey-sessions" in message
    assert all(s.trace_id in message for s in _MIXED)
    assert "BedrockAgentCoreApp" not in message


_TWO_TURNS = [
    Spec("r-1", "C", sessions=["s-r"]),
    Spec("r-2", "C", sessions=["s-r"]),
    Spec("r-3", "T1", sessions=["s-r3"]),
]


def test_half_stamped_spans_on_two_turns_of_one_session_name_both_turns(
    clients: AwsClients,
) -> None:
    # The only half-stamped spans sit on two turns of one runtime session, and no span carries
    # both attributes, so the refusal must name each turn as half-stamped, not blame the build.
    half = {ARM_ARN_ATTRIBUTE: AB_TEST_ARN}
    specs = [
        Spec("r-1", sessions=["s-r"], half_node=half),
        Spec("r-2", sessions=["s-r"], half_node=half),
    ]

    with pytest.raises(AgentCoreArmsMissing) as refused:
        _read(clients, specs, omni=False, rekey=True, order="invocations-first")

    message = str(refused.value)
    assert f"half-stamped spans: {', '.join(sorted(s.trace_id for s in specs))}" in message
    assert "BedrockAgentCoreApp" not in message


@pytest.mark.parametrize("first", ["r-1", "r-2"])
@pytest.mark.parametrize("order", ["node-first", "invocations-first"])
@pytest.mark.parametrize("omni", [False, True], ids=["logs-insights", "omni"])
def test_rekeying_two_turns_of_one_session_assigns_both_under_their_own_ids(
    clients: AwsClients, omni: bool, order: str, first: str
) -> None:
    # Both turns keep their own trace ids and carry their one runtime session, so neither is
    # refused for sharing an id, and the session counts once in its arm.
    specs = sorted(_TWO_TURNS, key=lambda s: s.label != first)

    read = _read(clients, specs, omni=omni, rekey=True, order=order)

    assert _by_label(read, specs) == {
        "r-1": ("assigned", "C"),
        "r-2": ("assigned", "C"),
        "r-3": ("assigned", "T1"),
    }
    assert _sessions(read, specs) == {"r-1": "s-r", "r-2": "s-r", "r-3": "s-r3"}
    assert (read.counts["C.traces"], read.counts["C.runtime_sessions"]) == (2, 1)
    assert all(a.shared_id is None for a in read.assignments)


def test_a_half_stamped_turn_is_refused_alone_whichever_turn_comes_first(
    clients: AwsClients,
) -> None:
    hc1 = Spec("hc-1", "C", sessions=["s-hc"])
    hc2 = Spec("hc-2", "C", sessions=["s-hc"], half_node={ARM_ARN_ATTRIBUTE: AB_TEST_ARN})
    reads = [
        _read(clients, pair, omni=False, rekey=True, order="invocations-first")
        for pair in ([hc1, hc2], [hc2, hc1])
    ]

    assert reads[0].assignments == reads[1].assignments
    assert _by_label(reads[0], [hc1, hc2]) == {
        "hc-1": ("assigned", "C"),
        "hc-2": ("refused", None),
    }
    [half] = [a for a in reads[0].assignments if a.trace_id == hc2.trace_id]
    assert half.spans_half_stamped == 1


def test_a_window_read_again_keeps_each_trace_once() -> None:
    # A window read soon after it ends is read more than once; the log keeps the last read only.
    captured = captured_run()

    class _Same:
        def read_traces(self) -> Any:
            yield RawTrace(
                trace_id=captured["trace_id"],
                span_records=captured["span_records"],
                log_records=captured["log_records"],
                session_ids=tuple(captured["session_ids"]),
            )

        def read_scores(self) -> Any:
            return iter(())

    log = RawTraceLog(_Same())
    for _ in range(3):
        list(log.read_traces())

    assert [k.trace_id for k in log.kept] == [captured["trace_id"]]


def test_a_real_trace_without_a_gateway_carries_no_arm(clients: AwsClients) -> None:
    captured = captured_run()
    spans, content = captured["span_records"], captured["log_records"]
    runtime = spans[0]["resource"]["attributes"]["service.name"]
    # The hour the captured run started in: a window holds the traces that started inside it.
    window = TimeWindow(start="2026-11-06T18:00:00+00:00", end="2026-11-06T19:00:00+00:00")
    config = AgentCoreSourceConfig(runtime=runtime, window=window, rekey_sessions=True)
    stub = Stubber(clients.client("logs"))
    stub_insights(stub, spans, content)
    log = RawTraceLog(LogsInsightsReader(clients, config))
    source = AgentCoreTraceSource(log, config)

    with stub, pytest.raises(AgentCoreArmsMissing):
        read_arms(
            source,
            ab_test_arn=AB_TEST_ARN,
            runtime=runtime,
            window=window,
            rekey_sessions=True,
        )

    invocation = next(s for s in spans if s["name"] == "POST /invocations")
    assert log.kept[0].spans_stamped == 0
    assert invocation["attributes"]["session.id"] in log.kept[0].session_ids
