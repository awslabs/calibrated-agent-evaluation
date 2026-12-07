# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Omni reader: query protocol + refusal (via Stubber) and the response decoders.

Also what both readers agree on: which traces a window holds.
"""

from __future__ import annotations

import contextlib
import json
import math
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

pytest.importorskip("boto3")

import boto3
from botocore.stub import Stubber

from _agentcore_capture import captured_run
from calibrated_agent_evaluation.agentcore.errors import AgentCoreError, AgentCorePartialResult
from calibrated_agent_evaluation.agentcore.readers import (
    LogsInsightsReader,
    OmniReader,
    agentcore_source,
    decode_content_row,
    decode_span_row,
    run_omni_query,
)
from calibrated_agent_evaluation.agentcore.session import AwsClients
from calibrated_agent_evaluation.agentcore.sources import (
    MAX_RUN_ENV_VAR,
    AgentCoreSourceConfig,
    AgentCoreTraceSource,
    RawTrace,
    TimeWindow,
    build_omni_sql,
    max_run_seconds,
)

_WINDOW = TimeWindow(start="2026-10-01T00:00:00+00:00", end="2026-10-01T01:00:00+00:00")


def _clients() -> AwsClients:
    session = boto3.Session(
        region_name="us-west-2", aws_access_key_id="testing", aws_secret_access_key="testing"
    )
    return AwsClients(session)


def _config(**over: Any) -> AgentCoreSourceConfig:
    base: dict[str, Any] = {"runtime": "nl_sql_agent", "window": _WINDOW, "omni": True}
    base.update(over)
    return AgentCoreSourceConfig(**base)


def _complete(rows: list[dict], partial: bool = False) -> dict:
    return {
        "status": "Complete",
        "rows": rows,
        "statistics": {"partialResults": {"partialResultsDetected": partial}},
    }


def _stub_counts(
    stub: Stubber, reads: list[list[dict[str, Any]]], group: str, *, discover: bool = True
) -> None:
    """Queue the Omni reader's Logs Insights count read, once per read, holding ``reads``' spans.

    The Omni reader checks each read against the traces Logs Insights holds for the runtime: the
    runtime's own group found (unless named), then aws/spans and that group, its spans only.
    """
    if discover:
        stub.add_response("describe_log_groups", {"logGroups": [{"logGroupName": group}]})
    for spans in reads:
        for docs in (spans, []):
            rows = [
                [{"field": "@message", "value": json.dumps(d)}, {"field": "@ptr", "value": f"p{i}"}]
                for i, d in enumerate(docs)
            ]
            stub.add_response("start_query", {"queryId": "q"})
            stub.add_response(
                "get_query_results",
                {
                    "results": rows,
                    "statistics": {"recordsMatched": float(len(rows))},
                    "status": "Complete",
                },
            )


def _stub_query(stub: Stubber, rows: list[dict], *, partial: bool = False) -> None:
    """Queue one full Omni query-session round (start session, start query, results, stop)."""
    stub.add_response("start_telemetry_query_session", {"sessionId": "sess"})
    stub.add_response("start_telemetry_query", {"queryId": "q", "sessionId": "sess"})
    stub.add_response("get_telemetry_query_results", _complete(rows, partial))
    stub.add_response("stop_telemetry_query_session", {})


# --- decoders (pure) ----------------------------------------------------------------------


def test_decode_span_row_reads_the_record_and_backfills_ids() -> None:
    row = {
        "traceId": "t-1",
        "spanId": "sp-1",
        "@message": json.dumps({"attributes": {"gen_ai.operation.name": "invoke_agent"}}),
    }
    span = decode_span_row(row)
    assert span["traceId"] == "t-1"
    assert span["spanId"] == "sp-1"
    assert span["attributes"]["gen_ai.operation.name"] == "invoke_agent"


def test_decode_content_row_reads_the_log_record_and_backfills_ids() -> None:
    row = {
        "traceId": "t-1",
        "spanId": "sp-1",
        "@message": json.dumps(
            {"eventName": "gen_ai.user.message", "body": {"content": [{"text": "hi"}]}}
        ),
    }
    record = decode_content_row(row)
    assert record["traceId"] == "t-1"
    assert record["spanId"] == "sp-1"
    assert record["eventName"] == "gen_ai.user.message"
    assert record["body"]["content"] == [{"text": "hi"}]


def test_decoding_an_unparseable_record_is_a_typed_refusal_not_a_raw_json_error() -> None:
    # A malformed @message must surface as the integration's own error, not a bare JSONDecodeError
    # escaping the read: the caller can only catch a family it can name.
    bad_row = {"traceId": "t-1", "spanId": "sp-1", "@message": "{not json"}
    with pytest.raises(AgentCoreError):
        decode_span_row(bad_row)
    with pytest.raises(AgentCoreError):
        decode_content_row(bad_row)


# --- query protocol + refusal (Stubber) ---------------------------------------------------


def test_read_traces_runs_two_queries_and_joins_content() -> None:
    clients = _clients()
    stub = Stubber(clients.client("cloudwatchomni"))
    span_rows = [
        {"traceId": "t-1", "spanId": "sp-1", "session_id": "s-1", "@message": json.dumps({})}
    ]
    content_rows = [
        {
            "traceId": "t-1",
            "spanId": "sp-1",
            "@message": json.dumps(
                {
                    "spanId": "sp-1",
                    "eventName": "gen_ai.user.message",
                    "body": {"content": [{"text": "hi"}]},
                }
            ),
        }
    ]
    _stub_query(stub, span_rows)  # spans query
    _stub_query(stub, content_rows)  # content query
    group = "/aws/bedrock-agentcore/runtimes/nl_sql_agent-a1b2c3d4e5-DEFAULT"
    logs = Stubber(clients.client("logs"))
    held = {
        "traceId": "t-1",
        "spanId": "sp-1",
        "resource": {"attributes": {"service.name": "nl_sql_agent"}},
    }
    _stub_counts(logs, [[held]], group, discover=False)
    with stub, logs:
        traces = list(OmniReader(clients, _config(log_group=group)).read_traces())
    assert len(traces) == 1
    assert traces[0].trace_id == "t-1"
    assert traces[0].session_ids == ("s-1",)
    assert traces[0].log_records[0]["eventName"] == "gen_ai.user.message"
    assert traces[0].log_records[0]["body"]["content"] == [{"text": "hi"}]
    stub.assert_no_pending_responses()


def test_a_partial_omni_result_aborts_the_read() -> None:
    clients = _clients()
    stub = Stubber(clients.client("cloudwatchomni"))
    stub.add_response("start_telemetry_query_session", {"sessionId": "sess"})
    stub.add_response("start_telemetry_query", {"queryId": "q", "sessionId": "sess"})
    stub.add_response("get_telemetry_query_results", _complete([], partial=True))
    stub.add_response("stop_telemetry_query_session", {})
    with stub, pytest.raises(AgentCorePartialResult):
        run_omni_query(clients.client("cloudwatchomni"), "SELECT 1")


def test_a_failed_terminal_status_aborts_the_read_rather_than_returning_a_subset() -> None:
    # A query that ends Failed (or Cancelled) is terminal but not success: whatever rows came back
    # are an unknown subset of the match, so the read must refuse rather than report a quietly
    # smaller result as if it were complete.
    clients = _clients()
    stub = Stubber(clients.client("cloudwatchomni"))
    stub.add_response("start_telemetry_query_session", {"sessionId": "sess"})
    stub.add_response("start_telemetry_query", {"queryId": "q", "sessionId": "sess"})
    stub.add_response(
        "get_telemetry_query_results", {"status": "Failed", "rows": [], "statistics": {}}
    )
    stub.add_response("stop_telemetry_query_session", {})
    with stub, pytest.raises(AgentCoreError, match="not Complete"):
        run_omni_query(clients.client("cloudwatchomni"), "SELECT 1")


def test_factory_builds_a_trace_source_when_omni_is_set() -> None:
    source = agentcore_source(_clients(), _config(omni=True))
    assert isinstance(source, AgentCoreTraceSource)


def test_factory_builds_the_logs_insights_reader_without_omni() -> None:
    source = agentcore_source(_clients(), _config(omni=False))
    assert isinstance(source, AgentCoreTraceSource)
    assert isinstance(source._reader, LogsInsightsReader)


# --- which traces a window holds ------------------------------------------------------------
# A span's record is stamped with the span's end, so a read of [since, until] alone keeps a trace
# that began before --since while losing the tool spans that ended before it. A trace belongs to
# the window its root span ended in, and both readers read back before --since by the longest a
# run lasts, so that trace comes with all its spans.

_PAD = timedelta(seconds=60)
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_WINDOW_QUERY = "fields @message, @ptr | filter ispresent(traceId) | limit 10000"
# The runtime's own group is read once, with each record's log stream.
_GROUP_QUERY = "fields @message, @ptr, @logStream | filter ispresent(traceId) | limit 10000"
_TIMED_RUNTIME = "nl_sql_agent.DEFAULT"
_TIMED_GROUP = "/aws/bedrock-agentcore/runtimes/nl_sql_agent-a1b2c3d4e5-DEFAULT"


def _timed_span(
    trace_id: str,
    span_id: str,
    start: datetime,
    end: datetime,
    parent: str | None = None,
    operation: str = "invoke_agent",
) -> dict[str, Any]:
    """One span; with no ``parent`` it is its trace's root."""
    span: dict[str, Any] = {
        "traceId": trace_id,
        "spanId": span_id,
        "startTimeUnixNano": (start - _EPOCH) // timedelta(microseconds=1) * 1000,
        "endTimeUnixNano": (end - _EPOCH) // timedelta(microseconds=1) * 1000,
        "resource": {"attributes": {"service.name": _TIMED_RUNTIME}},
        "attributes": {"gen_ai.operation.name": operation},
    }
    if parent is not None:
        span["parentSpanId"] = parent
    return span


def _omni_rows(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for span in spans:
        row = {"traceId": span["traceId"], "spanId": span["spanId"], "@message": json.dumps(span)}
        session = (span.get("attributes") or {}).get("session.id")
        if session:
            row["session_id"] = session
        rows.append(row)
    return rows


def _content_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"traceId": r["traceId"], "spanId": r["spanId"], "@message": json.dumps(r)} for r in records
    ]


def _insights_results(docs: list[dict[str, Any]], stream: str | None = None) -> dict[str, Any]:
    rows = []
    for i, doc in enumerate(docs):
        row = [{"field": "@message", "value": json.dumps(doc)}, {"field": "@ptr", "value": f"p{i}"}]
        if stream is not None:
            row.append({"field": "@logStream", "value": stream})
        rows.append(row)
    return {
        "results": rows,
        "statistics": {"recordsMatched": float(len(rows))},
        "status": "Complete",
    }


def _padded(config: AgentCoreSourceConfig) -> TimeWindow:
    """What a trace read reads: back by the longest run, and a minute past the window."""
    back = timedelta(seconds=config.run_lookback_seconds())
    return TimeWindow(
        start=(datetime.fromisoformat(config.window.start) - back).isoformat(),
        end=(datetime.fromisoformat(config.window.end) + _PAD).isoformat(),
    )


def _read_window(
    kind: str,
    config: AgentCoreSourceConfig,
    spans: list[dict[str, Any]],
    logs: list[dict[str, Any]],
    *,
    content_group: str | None = None,
    discover: bool = True,
) -> tuple[list[Any], Any]:
    """Read one window through ``kind``'s reader, the AWS reads stubbed, checking each bound."""
    padded = _padded(config)
    clients = _clients()
    extra: list[Stubber] = []
    reader: OmniReader | LogsInsightsReader
    if kind == "omni":
        stub = Stubber(clients.client("cloudwatchomni"))
        spans_sql = build_omni_sql(
            config.model_copy(update={"window": padded}), session_name="spans"
        )
        for sql, rows in ((spans_sql, _omni_rows(spans)), (None, _content_rows(logs))):
            stub.add_response("start_telemetry_query_session", {"sessionId": "sess"})
            params = {"sessionId": "sess", "queryString": sql} if sql else None
            stub.add_response(
                "start_telemetry_query", {"queryId": "q", "sessionId": "sess"}, params
            )
            stub.add_response("get_telemetry_query_results", _complete(rows))
            stub.add_response("stop_telemetry_query_session", {})
        counts = Stubber(clients.client("logs"))
        _stub_counts(counts, [spans], content_group or _TIMED_GROUP, discover=discover)
        extra.append(counts)
        reader = OmniReader(clients, config.model_copy(update={"omni": True}))
    else:
        stub = Stubber(clients.client("logs"))
        group = content_group or _TIMED_GROUP
        if discover:
            stub.add_response("describe_log_groups", {"logGroups": [{"logGroupName": group}]})
        bounds = {
            "startTime": math.floor(datetime.fromisoformat(padded.start).timestamp()),
            "endTime": math.ceil(datetime.fromisoformat(padded.end).timestamp()),
        }
        for name, query, result in (
            ("aws/spans", _WINDOW_QUERY, _insights_results(spans)),
            (group, _GROUP_QUERY, _insights_results(logs, stream="otel-rt-logs")),
        ):
            stub.add_response(
                "start_query",
                {"queryId": "q"},
                {"logGroupName": name, **bounds, "queryString": query},
            )
            stub.add_response("get_query_results", result)
        if spans and not logs:  # spans without content are checked against the log store
            stub.add_response("filter_log_events", {"events": []})
        reader = LogsInsightsReader(clients, config.model_copy(update={"omni": False}))
    with contextlib.ExitStack() as stack:
        for stubber in (stub, *extra):
            stack.enter_context(stubber)
        traces = list(reader.read_traces())
    for stubber in (stub, *extra):
        stubber.assert_no_pending_responses()
    return traces, reader


@pytest.mark.parametrize("kind", ["omni", "logs-insights"])
def test_a_trace_whose_tool_spans_ended_before_since_is_read_whole(kind: str) -> None:
    # Its root span ends inside the window, so the trace is this window's, and the read reaches
    # back far enough to bring the tool spans it ended before --since.
    run = captured_run()
    spans = run["span_records"]
    first_tools_end = max(
        int(s["endTimeUnixNano"])
        for s in spans
        if s["name"] in ("execute_tool lookup_order", "execute_tool check_refund_policy")
    )
    since = datetime.fromtimestamp(first_tools_end // 10**9 + 1, tz=UTC)
    runtime = spans[0]["resource"]["attributes"]["service.name"]
    group = spans[0]["resource"]["attributes"]["aws.log.group.names"]
    window = TimeWindow(start=since.isoformat(), end=(since + timedelta(minutes=10)).isoformat())
    config = AgentCoreSourceConfig(runtime=runtime, window=window)

    traces, _ = _read_window(kind, config, spans, run["log_records"], content_group=group)

    [trace] = traces
    assert trace.incomplete is None
    assert len(trace.span_records) == len(spans)
    tools = [s for s in trace.span_records if s["name"].startswith("execute_tool")]
    assert len(tools) == 3


@pytest.mark.parametrize("kind", ["omni", "logs-insights"])
def test_a_run_longer_than_the_read_back_is_flagged_not_stored_as_complete(kind: str) -> None:
    run = captured_run()
    spans = run["span_records"]
    root_end = max(int(s["endTimeUnixNano"]) for s in spans)
    since = datetime.fromtimestamp(root_end // 10**9 - 1, tz=UTC)
    runtime = spans[0]["resource"]["attributes"]["service.name"]
    group = spans[0]["resource"]["attributes"]["aws.log.group.names"]
    window = TimeWindow(start=since.isoformat(), end=(since + timedelta(minutes=10)).isoformat())
    # The run lasted about two minutes; a read that reaches back one may have missed its start.
    config = AgentCoreSourceConfig(
        runtime=runtime, window=window, max_run_seconds=60, log_group=group
    )

    traces, _ = _read_window(
        kind, config, spans, run["log_records"], content_group=group, discover=False
    )

    [trace] = traces
    assert trace.incomplete is not None
    assert MAX_RUN_ENV_VAR in trace.incomplete
    assert "now 60" in trace.incomplete


@pytest.mark.parametrize("kind", ["omni", "logs-insights"])
def test_both_readers_place_a_trace_in_the_window_its_root_span_ended_in(kind: str) -> None:
    since = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    until = datetime(2026, 10, 1, 1, 0, tzinfo=UTC)
    ms = timedelta(milliseconds=1)
    spans = [
        # Started before --since, and its root ended in the window: this window's, read whole.
        _timed_span("a" * 32, "s-a", since - timedelta(minutes=5), since + timedelta(seconds=5)),
        # Its root ended just before --until: this window's.
        _timed_span("b" * 32, "s-b", until - timedelta(seconds=30), until - ms),
        # Its root ended on --until: the next window's.
        _timed_span("c" * 32, "s-c", until - timedelta(seconds=10), until),
        # Its root ended before --since: an earlier window's, read only through the read-back.
        _timed_span("d" * 32, "s-d", since - timedelta(seconds=50), since - timedelta(seconds=1)),
        # Spans that ended in the window, but no root span: a tool call of an agent still running
        # at --until, whose own span was not read. Named, not stored.
        _timed_span(
            "e" * 32,
            "s-e",
            until - timedelta(minutes=2),
            until - timedelta(minutes=1),
            "s-agent",
            "execute_tool",
        ),
        # No root, and a span that ended after --until: the window its root ends in is later.
        _timed_span(
            "f" * 32,
            "s-f",
            until - timedelta(seconds=5),
            until + timedelta(seconds=5),
            "s-agent",
            "execute_tool",
        ),
        # A runtime without HTTP server instrumentation, invoked with a sampled traceparent: no
        # /invocations span, and its agent span's parent is the caller's, which is not in the
        # trace. The agent span roots the run, which ended in the window: this window's.
        _timed_span(
            "9" * 32, "s-9", until - timedelta(minutes=3), until - timedelta(minutes=2), "caller"
        ),
        _timed_span(
            "9" * 32,
            "s-9-tool",
            until - timedelta(minutes=3),
            until - timedelta(minutes=2, seconds=30),
            "s-9",
            "execute_tool",
        ),
    ]
    config = AgentCoreSourceConfig(
        runtime=_TIMED_RUNTIME, window=TimeWindow(start=since.isoformat(), end=until.isoformat())
    )

    traces, _ = _read_window(kind, config, spans, [])

    placed = {t.trace_id: t for t in traces}
    assert sorted(placed) == ["9" * 32, "a" * 32, "b" * 32, "e" * 32]
    assert placed["a" * 32].incomplete is None
    assert placed["b" * 32].incomplete is None
    assert placed["9" * 32].incomplete is None
    assert not placed["9" * 32].awaiting_root
    assert len(placed["9" * 32].span_records) == 2
    assert placed["e" * 32].awaiting_root
    assert "no root span" in (placed["e" * 32].incomplete or "")


def test_the_longest_run_comes_from_the_environment_and_a_bad_value_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(MAX_RUN_ENV_VAR, raising=False)
    assert max_run_seconds() == 900
    monkeypatch.setenv(MAX_RUN_ENV_VAR, "1800")
    assert _config().run_lookback_seconds() == 1800
    assert _config(max_run_seconds=120).run_lookback_seconds() == 120
    for bad in ("0", "-5", "fifteen minutes", "inf"):
        monkeypatch.setenv(MAX_RUN_ENV_VAR, bad)
        with pytest.raises(AgentCoreError, match=MAX_RUN_ENV_VAR):
            max_run_seconds()


# --- a window read soon after it ends, through either reader ----------------------------------


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.t = start

    def now(self) -> datetime:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += timedelta(seconds=seconds)


def _stub_reads(
    kind: str, clients: AwsClients, reads: list[tuple[list[Any], list[Any]]]
) -> list[Stubber]:
    """Queue each read's span and content responses on ``kind``'s clients, in order."""
    group = reads[-1][0][0]["resource"]["attributes"]["aws.log.group.names"]
    if kind == "omni":
        stub = Stubber(clients.client("cloudwatchomni"))
        for spans, logs in reads:
            for rows in (_omni_rows(spans), _content_rows(logs)):
                _stub_query(stub, rows)
        counts = Stubber(clients.client("logs"))
        _stub_counts(counts, [spans for spans, _ in reads], group)
        return [stub, counts]
    stub = Stubber(clients.client("logs"))
    stub.add_response("describe_log_groups", {"logGroups": [{"logGroupName": group}]})
    for spans, logs in reads:
        stub.add_response("start_query", {"queryId": "q"})
        stub.add_response("get_query_results", _insights_results(spans))
        stub.add_response("start_query", {"queryId": "q"})
        stub.add_response("get_query_results", _insights_results(logs, stream="otel-rt-logs"))
        if not spans and not logs:  # an empty read is checked against the runtime's spans stream
            stub.add_response("filter_log_events", {"events": []})
    return [stub]


@pytest.mark.parametrize("kind", ["omni", "logs-insights"])
def test_a_young_window_whose_first_read_is_empty_is_read_again(kind: str, tmp_path: Any) -> None:
    from calibrated_agent_evaluation.agentcore.ingest import ingest_agentcore
    from calibrated_agent_evaluation.agentcore.settle import SettlePolicy
    from calibrated_agent_evaluation.backends.local import LocalBackend

    run = captured_run()
    spans, logs = run["span_records"], run["log_records"]
    started = min(int(s["startTimeUnixNano"]) for s in spans) // 10**9
    ended = max(int(s["endTimeUnixNano"]) for s in spans) // 10**9 + 1
    window = TimeWindow(
        start=datetime.fromtimestamp(started - 10, tz=UTC).isoformat(),
        end=datetime.fromtimestamp(ended + 10, tz=UTC).isoformat(),
    )
    config = AgentCoreSourceConfig(
        runtime=spans[0]["resource"]["attributes"]["service.name"],
        window=window,
        omni=kind == "omni",
    )
    # The settle lag is lowered to 30 s, and the window ended 30 s ago: its first read is empty.
    clock = _Clock(datetime.fromisoformat(window.end) + timedelta(seconds=30))
    settle = SettlePolicy(lag_seconds=30, now=clock.now, sleep=clock.sleep)
    clients = _clients()
    stubs = _stub_reads(kind, clients, [([], []), (spans, logs), (spans, logs)])
    reader = OmniReader(clients, config) if kind == "omni" else LogsInsightsReader(clients, config)
    backend = LocalBackend(":memory:")

    with contextlib.ExitStack() as stack:
        for stub in stubs:
            stack.enter_context(stub)
        report = ingest_agentcore(
            AgentCoreTraceSource(reader, config, settle=settle), backend=backend
        )

    for stub in stubs:
        stub.assert_no_pending_responses()
    assert report.ingested == 1
    assert report.exit_code == 0
    assert backend.get_trace(run["trace_id"]).spans


def _young(window: TimeWindow, **policy: Any) -> tuple[Any, Any]:
    """A settle policy whose lag is lowered to 30 s, read 30 s after ``window`` ended."""
    from calibrated_agent_evaluation.agentcore.settle import SettlePolicy

    clock = _Clock(datetime.fromisoformat(window.end) + timedelta(seconds=30))
    return SettlePolicy(lag_seconds=30, now=clock.now, sleep=clock.sleep, **policy), clock


def test_a_young_omni_read_short_of_the_logs_insights_count_is_read_again_not_refused(
    tmp_path: Any,
) -> None:
    from calibrated_agent_evaluation.agentcore.ingest import ingest_agentcore
    from calibrated_agent_evaluation.backends.local import LocalBackend

    run = captured_run()
    spans, logs = run["span_records"], run["log_records"]
    started = min(int(s["startTimeUnixNano"]) for s in spans) // 10**9
    ended = max(int(s["endTimeUnixNano"]) for s in spans) // 10**9 + 1
    window = TimeWindow(
        start=datetime.fromtimestamp(started - 10, tz=UTC).isoformat(),
        end=datetime.fromtimestamp(ended + 10, tz=UTC).isoformat(),
    )
    config = AgentCoreSourceConfig(
        runtime=spans[0]["resource"]["attributes"]["service.name"], window=window, omni=True
    )
    settle, _clock = _young(window)
    clients = _clients()
    # Omni's copy trails the log groups: its first read has none of the run that Logs Insights
    # already counts, and the next two have it whole.
    group = spans[0]["resource"]["attributes"]["aws.log.group.names"]
    omni = Stubber(clients.client("cloudwatchomni"))
    for read_spans, read_logs in (([], []), (spans, logs), (spans, logs)):
        _stub_query(omni, _omni_rows(read_spans))
        _stub_query(omni, _content_rows(read_logs))
    counts = Stubber(clients.client("logs"))
    _stub_counts(counts, [spans, spans, spans], group)
    backend = LocalBackend(":memory:")

    with omni, counts:
        report = ingest_agentcore(
            AgentCoreTraceSource(OmniReader(clients, config), config, settle=settle),
            backend=backend,
        )

    omni.assert_no_pending_responses()
    counts.assert_no_pending_responses()
    assert report.ingested == 1
    assert report.exit_code == 0


class _ShortReader:
    """An Omni reader whose every read is short of Logs Insights' count by one trace."""

    groups_read = ("aws/spans",)

    def read_traces(self) -> Any:
        from calibrated_agent_evaluation.agentcore.errors import AgentCoreCountShortfall

        raise AgentCoreCountShortfall("1 of the traces is missing", missing=["f" * 32])
        yield  # pragma: no cover

    def read_scores(self) -> Any:
        return iter(())


def test_a_young_omni_read_still_short_when_its_rereads_stop_names_the_trace_not_stored() -> None:
    window = TimeWindow(start="2026-10-01T00:00:00+00:00", end="2026-10-01T00:05:00+00:00")
    config = AgentCoreSourceConfig(runtime="nl_sql_agent.DEFAULT", window=window, omni=True)
    # The re-reads stop a minute in, while the window is still young.
    settle, _clock = _young(window, reread_seconds=60)
    source = AgentCoreTraceSource(_ShortReader(), config, settle=settle)

    pulled = list(source.pull())

    (missing,) = pulled
    assert missing.source_id == "f" * 32
    assert missing.error is not None
    assert "in Logs Insights' count of the window and was not yet in the Omni read" in missing.error
    assert source.young_note is not None
    assert "short of the ones Logs Insights holds" in source.young_note


def test_a_final_omni_read_short_of_the_logs_insights_count_is_refused() -> None:
    from calibrated_agent_evaluation.agentcore.errors import AgentCoreCountShortfall
    from calibrated_agent_evaluation.agentcore.settle import SettlePolicy

    window = TimeWindow(start="2026-10-01T00:00:00+00:00", end="2026-10-01T00:05:00+00:00")
    config = AgentCoreSourceConfig(runtime="nl_sql_agent.DEFAULT", window=window, omni=True)
    late = datetime.fromisoformat(window.end) + timedelta(hours=1)
    settle = SettlePolicy(lag_seconds=0, now=lambda: late, sleep=lambda _s: None)

    with pytest.raises(AgentCoreCountShortfall):
        list(AgentCoreTraceSource(_ShortReader(), config, settle=settle).pull())


def test_a_young_trace_awaiting_its_root_is_named_without_a_doubled_quote() -> None:
    raw = RawTrace(trace_id="ab" * 16, span_records=[], log_records=[], awaiting_root=True)

    reason = AgentCoreTraceSource._pending(raw)

    assert reason == f"the root span of trace {'ab' * 16!r} had not been read"


def test_an_omni_read_that_returns_fewer_traces_than_logs_insights_holds_is_refused() -> None:
    # Omni's copy of the account's telemetry holds 13 of the window's 18 traces: its integration
    # did not exist for part of the window.
    since = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    spans = [
        _timed_span(
            f"{n:032x}",
            f"s-{n}",
            since + timedelta(minutes=n),
            since + timedelta(minutes=n, seconds=30),
        )
        for n in range(1, 19)
    ]
    config = AgentCoreSourceConfig(
        runtime=_TIMED_RUNTIME,
        window=TimeWindow(start=since.isoformat(), end=(since + timedelta(hours=1)).isoformat()),
        omni=True,
    )
    clients = _clients()
    omni = Stubber(clients.client("cloudwatchomni"))
    _stub_query(omni, _omni_rows(spans[:13]))
    _stub_query(omni, [])
    logs = Stubber(clients.client("logs"))
    _stub_counts(logs, [spans], _TIMED_GROUP)

    with omni, logs, pytest.raises(AgentCorePartialResult) as refused:
        list(OmniReader(clients, config).read_traces())

    message = str(refused.value)
    assert "13 of the 18 traces" in message
    assert "5 missing" in message
    assert "without --omni" in message
    # The groups the count was taken from are named.
    assert f"aws/spans, {_TIMED_GROUP}" in message


def test_an_omni_read_of_a_recreated_runtime_counts_every_group_of_its_name() -> None:
    # The runtime was deleted and created again under the same name: its old group is still there,
    # so the count reads both groups, and finds the Omni read whole, rather than refusing it.
    since = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    spans = [
        _timed_span(
            f"{n:032x}", f"s-{n}", since + timedelta(minutes=n), since + timedelta(minutes=n)
        )
        for n in (1, 2)
    ]
    old = _TIMED_GROUP.replace("a1b2c3d4e5", "Zz9Yy8Xx7W")
    config = AgentCoreSourceConfig(
        runtime=_TIMED_RUNTIME,
        window=TimeWindow(start=since.isoformat(), end=(since + timedelta(hours=1)).isoformat()),
        omni=True,
    )
    clients = _clients()
    omni = Stubber(clients.client("cloudwatchomni"))
    _stub_query(omni, _omni_rows(spans))
    _stub_query(omni, [])
    logs = Stubber(clients.client("logs"))
    logs.add_response(
        "describe_log_groups",
        {"logGroups": [{"logGroupName": g} for g in (_TIMED_GROUP, old)]},
    )
    for docs, stream in ((spans[:1], None), (spans[1:], "spans"), ([], "spans")):
        rows = []
        for i, d in enumerate(docs):
            row = [
                {"field": "@message", "value": json.dumps(d)},
                {"field": "@ptr", "value": f"p{i}"},
            ]
            if stream:
                row.append({"field": "@logStream", "value": stream})
            rows.append(row)
        logs.add_response("start_query", {"queryId": "q"})
        logs.add_response(
            "get_query_results",
            {
                "results": rows,
                "statistics": {"recordsMatched": float(len(rows))},
                "status": "Complete",
            },
        )
    reader = OmniReader(clients, config)

    with omni, logs:
        traces = list(reader.read_traces())

    assert len(traces) == 2
    assert reader.groups_read == ("aws/spans", old, _TIMED_GROUP)
    assert reader.read_note is not None
    assert old in reader.read_note
    logs.assert_no_pending_responses()


@pytest.mark.parametrize("denied", ["describe_log_groups", "start_query"])
def test_an_omni_read_whose_role_cannot_run_the_count_says_it_is_the_cross_check(
    denied: str,
) -> None:
    # A role granted Omni alone: the trace-count cross-check's Logs calls are denied.
    since = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    config = AgentCoreSourceConfig(
        runtime=_TIMED_RUNTIME,
        window=TimeWindow(start=since.isoformat(), end=(since + timedelta(hours=1)).isoformat()),
        omni=True,
    )
    clients = _clients()
    omni = Stubber(clients.client("cloudwatchomni"))
    _stub_query(omni, [])
    _stub_query(omni, [])
    logs = Stubber(clients.client("logs"))
    if denied == "start_query":
        logs.add_response("describe_log_groups", {"logGroups": [{"logGroupName": _TIMED_GROUP}]})
    logs.add_client_error(denied, service_error_code="AccessDeniedException", http_status_code=400)

    with omni, logs, pytest.raises(AgentCoreError) as refused:
        list(OmniReader(clients, config).read_traces())

    message = str(refused.value)
    assert "trace-count cross-check" in message
    assert "AccessDeniedException" in message
    for permission in ("logs:DescribeLogGroups", "logs:StartQuery", "logs:GetQueryResults"):
        assert permission in message
    assert "without --omni" in message
