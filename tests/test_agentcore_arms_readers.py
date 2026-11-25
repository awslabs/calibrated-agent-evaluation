# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The arm read through the AgentCore ingest's own source and both its readers, over ``Stubber``.

The span rows are served as each reader parses them, through the audit's read-only clients, so
the ingest's session re-keying and its collision refusal are its own and not a double's.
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
            rekey_collisions=(lambda: log.collisions(source.rekeyed)) if rekey else None,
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


# The main window's traces whose runtime session holds no other trace, so re-keying each to its
# session collides nowhere; keyed by that session.
_ONE_TURN = [
    s
    for s in MAIN
    if s.label in {"c-1", "c-2", "t-1", "t-2", "unstamped", "mixed", "other-arn", "t2"}
]
_EXPECTED_ONE_TURN = {
    "s-c1": ("assigned", "C"),
    "s-c2": ("assigned", "C"),
    "s-t1": ("assigned", "T1"),
    "s-t2": ("assigned", "T1"),
    "s-u": ("unassigned", None),
    "s-m": ("refused", None),
    "s-o": ("other-experiment", None),
    "s-x": ("refused", None),
}


def _by_session(read: Any) -> dict[str, tuple[str, str | None]]:
    return {a.trace_id: (a.status, a.variant) for a in read.assignments}


@pytest.mark.parametrize("order", ["node-first", "invocations-first"])
@pytest.mark.parametrize("omni", [False, True], ids=["logs-insights", "omni"])
def test_both_readers_rekey_each_trace_to_its_invocations_spans_session_in_either_row_order(
    clients: AwsClients, omni: bool, order: str
) -> None:
    # The agent's own spans carry the trace's id as session.id; only the runtime's /invocations
    # span names the runtime session, whichever row comes first and however the ids sort.
    read = _read(clients, _ONE_TURN, omni=omni, rekey=True, order=order)

    assert _by_session(read) == _EXPECTED_ONE_TURN
    assert all(a.rekey_sessions and a.omni is omni for a in read.assignments)


@pytest.mark.parametrize("omni", [False, True], ids=["logs-insights", "omni"])
def test_both_readers_rekey_a_mixed_session_trace_to_the_server_spans_session(
    clients: AwsClients, omni: bool
) -> None:
    # The agent runs an inner session of its own, whose id sorts before the runtime's.
    specs = [Spec("inner", "C", sessions=["s-runtime"], inner_session="a-inner")]

    for order in ("node-first", "invocations-first"):
        read = _read(clients, specs, omni=omni, rekey=True, order=order)
        assert _by_session(read) == {"s-runtime": ("assigned", "C")}


def test_a_trace_two_invocations_spans_name_two_sessions_is_not_rekeyed_to_a_guess(
    clients: AwsClients,
) -> None:
    specs = [s for s in MAIN if s.label in {"two-sessions", "c-1"}]

    read = _read(clients, specs, omni=False, rekey=True)

    by_id = {a.trace_id: a for a in read.assignments}
    [unread] = [a for a in read.assignments if a.status == "unread"]
    assert unread.trace_id == next(s.trace_id for s in specs if s.label == "two-sessions")
    assert "ambiguous" in (unread.reason or "")
    assert by_id["s-c1"].variant == "C"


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


_COLLIDING = [
    Spec("r-1", "C", sessions=["s-r"]),
    Spec("r-2", "C", sessions=["s-r"]),
    Spec("r-3", "T1", sessions=["s-r3"]),
]


def test_half_stamped_spans_on_collided_traces_name_the_half_stamped_cause(
    clients: AwsClients,
) -> None:
    # The only half-stamped spans sit on two turns re-keyed to one runtime session, and no span
    # carries both attributes, so the refusal must say half-stamped, not blame the agent's build.
    half = {ARM_ARN_ATTRIBUTE: AB_TEST_ARN}
    specs = [
        Spec("r-1", sessions=["s-r"], half_node=half),
        Spec("r-2", sessions=["s-r"], half_node=half),
    ]

    with pytest.raises(AgentCoreArmsMissing) as refused:
        _read(clients, specs, omni=False, rekey=True, order="invocations-first")

    message = str(refused.value)
    assert "half-stamped spans: s-r" in message
    assert "BedrockAgentCoreApp" not in message


@pytest.mark.parametrize("first", ["r-1", "r-2"])
def test_a_logs_insights_rekey_collision_is_one_refused_assignment_whichever_turn_was_kept(
    clients: AwsClients, first: str
) -> None:
    order = sorted(_COLLIDING, key=lambda s: s.label != first)
    read = _read(clients, order, omni=False, rekey=True, order="invocations-first")
    by_id = {a.trace_id: a for a in read.assignments}

    shared = by_id["s-r"]
    assert shared.shared_id == "rekey-collision"
    assert shared.status == "refused"
    assert shared.otlp_trace_ids == tuple(sorted(s.trace_id for s in _COLLIDING[:2]))
    assert not any(a.status == "unread" for a in read.assignments)
    assert by_id["s-r3"].variant == "T1"


@pytest.mark.parametrize("order", ["node-first", "invocations-first"])
@pytest.mark.parametrize("omni", [False, True], ids=["logs-insights", "omni"])
def test_two_turns_of_one_session_collide_whichever_reader_and_row_order(
    clients: AwsClients, omni: bool, order: str
) -> None:
    # Both turns re-key to their one runtime session, so both are one refused collision; neither
    # is kept under its own trace id as if the trace id were a session.
    read = _read(clients, _COLLIDING, omni=omni, rekey=True, order=order)

    assert _by_session(read) == {"s-r": ("refused", None), "s-r3": ("assigned", "T1")}
    assert next(a for a in read.assignments if a.trace_id == "s-r").shared_id == "rekey-collision"


def test_a_half_stamped_collision_counts_both_turns_whichever_was_delivered(
    clients: AwsClients,
) -> None:
    from calibrated_agent_evaluation.agentcore.arms import ARM_ARN_ATTRIBUTE

    hc1 = Spec("hc-1", "C", sessions=["s-hc"])
    hc2 = Spec("hc-2", "C", sessions=["s-hc"], half_node={ARM_ARN_ATTRIBUTE: AB_TEST_ARN})
    reads = [
        _read(clients, pair, omni=False, rekey=True, order="invocations-first")
        for pair in ([hc1, hc2], [hc2, hc1])
    ]
    shared = [next(a for a in r.assignments if a.trace_id == "s-hc") for r in reads]

    assert shared[0] == shared[1]
    assert shared[0].shared_id == "rekey-collision"
    assert shared[0].spans_half_stamped == 1
    assert shared[0].spans_total == sum(len(span_records([s])) for s in (hc1, hc2))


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
            rekey_collisions=lambda: log.collisions(source.rekeyed),
        )

    invocation = next(s for s in spans if s["name"] == "POST /invocations")
    assert log.kept[0].spans_stamped == 0
    assert invocation["attributes"]["session.id"] in log.kept[0].session_ids
