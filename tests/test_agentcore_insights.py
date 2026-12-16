# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Logs Insights fallback reader: the two-query read, runtime scoping, and completeness.

Stubbed with botocore's ``Stubber`` over the real CloudWatch Logs model (a wrong operation or
parameter name fails the test); the assertions are on the decoded :class:`RawTrace` and the typed
refusal, grounded in the shapes a live ``aws/spans`` + ``otel-rt-logs`` read returns.
"""

from __future__ import annotations

import datetime
import json
from typing import Any

import pytest

pytest.importorskip("boto3")

import boto3
from botocore.stub import Stubber

from calibrated_agent_evaluation.agentcore.errors import (
    AgentCoreError,
    AgentCoreLogGroupUnresolved,
    AgentCoreSettlingLag,
    AgentCoreTruncatedResult,
)
from calibrated_agent_evaluation.agentcore.readers import (
    WINDOW_PAD_SECONDS,
    LogsInsightsReader,
    read_trace_events,
    run_logs_insights,
)
from calibrated_agent_evaluation.agentcore.session import AwsClients
from calibrated_agent_evaluation.agentcore.sources import (
    DEFAULT_MAX_RUN_SECONDS,
    AgentCoreSourceConfig,
    TimeWindow,
)

# How far the trace reader reads before and past the window (see the readers' window tests).
_READ_BACK = int(DEFAULT_MAX_RUN_SECONDS)
_PAD = WINDOW_PAD_SECONDS

_WINDOW = TimeWindow(start="2026-10-01T00:00:00+00:00", end="2026-10-01T01:00:00+00:00")
_RUNTIME = "SupportAgent.DEFAULT"
# The runtime's own log group: its content in every layout, and its spans under unified telemetry.
_RUNTIME_GROUP = "/aws/bedrock-agentcore/runtimes/SupportAgent-a1b2c3d4e5-DEFAULT"
_QUERY = "fields @message, @ptr | filter ispresent(traceId) | limit 10000"
# The runtime's group is read once, with each record's log stream, and split by stream.
_GROUP_QUERY = "fields @message, @ptr, @logStream | filter ispresent(traceId) | limit 10000"


def _clients() -> AwsClients:
    session = boto3.Session(
        region_name="us-east-1", aws_access_key_id="testing", aws_secret_access_key="testing"
    )
    return AwsClients(session)


def _config(**over: Any) -> AgentCoreSourceConfig:
    base: dict[str, Any] = {"runtime": _RUNTIME, "window": _WINDOW, "omni": False}
    base.update(over)
    return AgentCoreSourceConfig(**base)


def _epoch(iso: str) -> int:
    return int(datetime.datetime.fromisoformat(iso).timestamp())


def _start_params(group: str, *, padded: bool = False, query: str = _QUERY) -> dict[str, Any]:
    """The StartQuery parameters for ``group``; ``padded`` is the trace reader's wider read."""
    before, after = (_READ_BACK, _PAD) if padded else (0, 0)
    return {
        "logGroupName": group,
        "startTime": _epoch(_WINDOW.start) - before,
        "endTime": _epoch(_WINDOW.end) + after,
        "queryString": query,
    }


def _span(span_id: str, *, runtime: str = _RUNTIME, trace_id: str = "t-1") -> dict[str, Any]:
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "resource": {
            "attributes": {"service.name": runtime, "aws.log.group.names": _RUNTIME_GROUP}
        },
        "attributes": {"gen_ai.operation.name": "invoke_agent", "session.id": "sess-1"},
    }


def _content(span_id: str, trace_id: str = "t-1") -> dict[str, Any]:
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "eventName": "gen_ai.user.message",
        "body": {"content": [{"text": "hi"}]},
    }


def _rows(*docs: dict[str, Any], stream: str | None = None) -> list[list[dict[str, str]]]:
    # @ptr is the record's unique id; using the message as the ptr means the same record dedups
    # across split windows, which is what the real @ptr guarantees. ``stream`` is the @logStream
    # the runtime's group serves each record from.
    out: list[list[dict[str, str]]] = []
    for doc in docs:
        msg = json.dumps(doc)
        row = [{"field": "@message", "value": msg}, {"field": "@ptr", "value": msg + str(stream)}]
        if stream is not None:
            row.append({"field": "@logStream", "value": stream})
        out.append(row)
    return out


def _results(rows: list[list[dict[str, str]]], *, matched: int | None = None) -> dict[str, Any]:
    return {
        "results": rows,
        "statistics": {"recordsMatched": float(matched if matched is not None else len(rows))},
        "status": "Complete",
    }


def _stub_insights(
    stub: Stubber,
    group: str,
    rows: list[list[dict[str, str]]],
    *,
    matched: int | None = None,
    padded: bool = True,
    query: str | None = None,
) -> None:
    """Queue one full Logs Insights round (start_query + get_query_results) for ``group``.

    ``padded`` is the trace reader's read of the window; without it, the window as given.
    ``query`` is the query string expected, by default the one the reader sends ``group``.
    """
    if query is None:
        query = _GROUP_QUERY if group == _RUNTIME_GROUP and padded else _QUERY
    stub.add_response(
        "start_query", {"queryId": "q"}, _start_params(group, padded=padded, query=query)
    )
    stub.add_response("get_query_results", _results(rows, matched=matched))


def _stub_discovery(stub: Stubber, *groups: str) -> None:
    """Queue the listing that finds the runtime's own group from its service name."""
    stub.add_response(
        "describe_log_groups",
        {"logGroups": [{"logGroupName": g} for g in groups]},
        {"logGroupNamePrefix": "/aws/bedrock-agentcore/runtimes/SupportAgent-"},
    )


def _stub_window(
    stub: Stubber,
    shared: list[list[dict[str, str]]],
    own: list[list[dict[str, str]]],
) -> None:
    """Queue one window read: the runtime's group found, then aws/spans, then that group."""
    _stub_discovery(stub, _RUNTIME_GROUP)
    _stub_insights(stub, "aws/spans", shared)
    _stub_insights(stub, _RUNTIME_GROUP, own)


# A split runtime's spans are in aws/spans; a unified one's in its own group's spans stream. Its
# content is in its own group's otel-rt-logs stream either way.
_LAYOUTS = {
    "split": lambda spans, content: (
        _rows(*spans),
        _rows(*content, stream="otel-rt-logs"),
    ),
    "unified": lambda spans, content: (
        _rows(),
        _rows(*spans, stream="spans") + _rows(*content, stream="otel-rt-logs"),
    ),
}


@pytest.mark.parametrize("layout", sorted(_LAYOUTS))
def test_reads_spans_then_content_and_returns_the_trace_with_both(layout: str) -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_window(stub, *_LAYOUTS[layout]([_span("sp-1")], [_content("sp-1")]))
    reader = LogsInsightsReader(clients, _config())
    with stub:
        traces = list(reader.read_traces())
    assert len(traces) == 1
    assert traces[0].trace_id == "t-1"
    assert [s["spanId"] for s in traces[0].span_records] == ["sp-1"]
    assert traces[0].log_records[0]["eventName"] == "gen_ai.user.message"
    assert traces[0].session_ids == ("sess-1",)
    # Both groups are read in either layout, and the reader says so.
    assert reader.groups_read == ("aws/spans", _RUNTIME_GROUP)
    stub.assert_no_pending_responses()


def test_a_runtime_group_the_caller_names_is_read_without_listing_groups() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))  # no describe_log_groups queued
    _stub_insights(stub, "aws/spans", _rows())
    _stub_insights(
        stub,
        _RUNTIME_GROUP,
        _rows(_span("sp-1"), stream="spans") + _rows(_content("sp-1"), stream="otel-rt-logs"),
    )
    with stub:
        traces = list(LogsInsightsReader(clients, _config(log_group=_RUNTIME_GROUP)).read_traces())
    assert [t.trace_id for t in traces] == ["t-1"]
    stub.assert_no_pending_responses()


def test_an_array_form_log_group_names_attribute_is_read_not_crashed() -> None:
    # The OTel convention types aws.log.group.names as a string array; a span that carries the
    # array form must not crash the read (a list element would be unhashable in the group set and
    # the wrong shape for a scalar logGroupName).
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    span = _span("sp-1")
    span["resource"]["attributes"]["aws.log.group.names"] = [_RUNTIME_GROUP]
    _stub_window(stub, _rows(span), _rows(_content("sp-1"), stream="otel-rt-logs"))
    with stub:
        traces = list(LogsInsightsReader(clients, _config()).read_traces())
    assert len(traces) == 1
    assert traces[0].log_records[0]["eventName"] == "gen_ai.user.message"
    stub.assert_no_pending_responses()


def test_a_span_from_another_runtime_is_filtered_out() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    # Two spans in the shared aws/spans group; only the configured runtime's span is ours.
    _stub_window(
        stub,
        _rows(_span("sp-1"), _span("other", runtime="SomeOtherAgent.DEFAULT")),
        _rows(_content("sp-1"), stream="otel-rt-logs"),
    )
    with stub:
        traces = list(LogsInsightsReader(clients, _config()).read_traces())
    assert len(traces) == 1
    assert [s["spanId"] for s in traces[0].span_records] == ["sp-1"]
    stub.assert_no_pending_responses()


def test_spans_found_only_in_the_runtime_groups_spans_stream_yield_the_trace() -> None:
    # A unified runtime writes nothing to aws/spans: the read used to stop there and report a
    # window with traffic as empty.
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_window(
        stub,
        _rows(),
        _rows(_span("sp-1"), stream="spans") + _rows(_content("sp-1"), stream="otel-rt-logs"),
    )
    with stub:
        traces = list(LogsInsightsReader(clients, _config()).read_traces())
    assert [t.trace_id for t in traces] == ["t-1"]
    assert [r["spanId"] for r in traces[0].log_records] == ["sp-1"]
    stub.assert_no_pending_responses()


def test_a_unified_multi_agent_trace_is_read_from_the_runtime_group() -> None:
    supervisor = _span("sup")
    specialist = {**_span("spec"), "parentSpanId": "sup"}
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_window(
        stub,
        _rows(),
        _rows(supervisor, specialist, stream="spans")
        + _rows(_content("sup"), _content("spec"), stream="otel-rt-logs"),
    )
    with stub:
        (trace,) = list(LogsInsightsReader(clients, _config()).read_traces())
    assert sorted(s["spanId"] for s in trace.span_records) == ["spec", "sup"]
    assert sorted(r["spanId"] for r in trace.log_records) == ["spec", "sup"]


def test_a_window_spanning_a_split_to_unified_switch_returns_both_halves() -> None:
    # A layout switch moves no span already written: before it, the runtime's spans are in
    # aws/spans; after it, in its own group. A span in both is kept once.
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    before, after = _span("sp-a", trace_id="t-a"), _span("sp-b", trace_id="t-b")
    _stub_window(
        stub,
        _rows(before, after),
        _rows(after, stream="spans")
        + _rows(_content("sp-a", "t-a"), _content("sp-b", "t-b"), stream="otel-rt-logs"),
    )
    with stub:
        traces = list(LogsInsightsReader(clients, _config()).read_traces())
    assert {t.trace_id: [s["spanId"] for s in t.span_records] for t in traces} == {
        "t-a": ["sp-a"],
        "t-b": ["sp-b"],
    }


def test_an_empty_window_reports_the_log_groups_it_read() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_window(stub, _rows(), _rows())
    # The empty read is confirmed against the log store; a split runtime has no spans stream.
    stub.add_client_error("filter_log_events", "ResourceNotFoundException", "no such stream")
    reader = LogsInsightsReader(clients, _config())
    with stub:
        traces = list(reader.read_traces())
    assert traces == []
    assert reader.groups_read == ("aws/spans", _RUNTIME_GROUP)
    stub.assert_no_pending_responses()


def test_an_empty_span_read_contradicted_by_the_log_store_raises_lag() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_window(stub, _rows(), _rows())
    stub.add_response(
        "filter_log_events",
        {"events": [{"message": json.dumps(_span("sp-1"))}]},
        {
            "logGroupName": _RUNTIME_GROUP,
            "startTime": (_epoch(_WINDOW.start) - _READ_BACK) * 1000,
            "endTime": (_epoch(_WINDOW.end) + _PAD) * 1000,
            "logStreamNames": ["spans"],
        },
    )
    with stub, pytest.raises(AgentCoreSettlingLag, match="lagging"):
        list(LogsInsightsReader(clients, _config()).read_traces())


def test_a_runtime_with_no_log_group_is_read_from_aws_spans_alone_with_a_note() -> None:
    # A split runtime's spans are in aws/spans and its content named by its spans, so a lookup
    # that finds no group of its own reads them there, and says no group was found.
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_discovery(stub)
    _stub_insights(stub, "aws/spans", _rows(_span("sp-1")))
    # The content group its spans name is read for content alone, as a split runtime's is.
    _stub_insights(stub, _RUNTIME_GROUP, _rows(_content("sp-1")), query=_QUERY)
    reader = LogsInsightsReader(clients, _config())
    with stub:
        traces = list(reader.read_traces())
    assert [t.trace_id for t in traces] == ["t-1"]
    assert reader.groups_read == ("aws/spans", _RUNTIME_GROUP)
    assert reader.read_note is not None
    assert "no log group of runtime 'SupportAgent.DEFAULT' was found" in reader.read_note
    assert "only aws/spans was read" in reader.read_note
    stub.assert_no_pending_responses()


def test_a_recreated_runtimes_groups_are_all_read_and_named() -> None:
    # Deleting a runtime and creating it again under the same name leaves its old group behind;
    # the window's spans may be in either, so both are read rather than the read refused.
    old = _RUNTIME_GROUP.replace("a1b2c3d4e5", "Zz9Yy8Xx7W")
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_discovery(stub, old, _RUNTIME_GROUP)
    _stub_insights(stub, "aws/spans", _rows())
    _stub_insights(stub, old, _rows(), query=_GROUP_QUERY)
    _stub_insights(
        stub,
        _RUNTIME_GROUP,
        _rows(_span("sp-1"), stream="spans") + _rows(_content("sp-1"), stream="otel-rt-logs"),
    )
    reader = LogsInsightsReader(clients, _config())
    with stub:
        traces = list(reader.read_traces())
    assert [t.trace_id for t in traces] == ["t-1"]
    assert reader.groups_read == ("aws/spans", old, _RUNTIME_GROUP)
    assert reader.read_note is not None
    assert old in reader.read_note
    assert _RUNTIME_GROUP in reader.read_note
    stub.assert_no_pending_responses()


def test_a_runtime_that_is_not_a_service_name_is_refused_before_any_read() -> None:
    clients = _clients()
    with Stubber(clients.client("logs")), pytest.raises(AgentCoreLogGroupUnresolved):
        list(LogsInsightsReader(clients, _config(runtime="SupportAgent")).read_traces())


def _stub_any(stub: Stubber, rows: list[list[dict[str, str]]], matched: int) -> None:
    """Queue one query round, matching any window bounds (sub-window epochs vary when splitting)."""
    stub.add_response("start_query", {"queryId": "q"})
    stub.add_response("get_query_results", _results(rows, matched=matched))


def test_a_window_matching_more_than_one_query_is_split_and_stitched() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    # Full window: 1 row returned but 5 matched -> cannot be held in one query, so it is split.
    _stub_any(stub, _rows(_span("cap")), matched=5)
    # The two half-windows each return a complete slice; stitched, they are the real result.
    _stub_any(stub, _rows(_span("sp-1")), matched=1)
    _stub_any(stub, _rows(_span("sp-2")), matched=1)
    with stub:
        records = run_logs_insights(clients.client("logs"), "aws/spans", _config())
    span_ids = sorted(r["spanId"] for r in records)
    # The capped parent read is discarded; the two leaf slices are stitched (no duplicate).
    assert span_ids == ["sp-1", "sp-2"]
    stub.assert_no_pending_responses()


def test_a_split_window_leaves_no_subsecond_gap() -> None:
    # StartQuery takes whole seconds, and whether its end bound includes the records stamped
    # inside that last second is not documented. Halves that share their boundary second cover the
    # window whichever it is; halves split at [start, mid] and [mid + 1, end] can miss the records
    # stamped after mid.000 and before mid + 1.
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    start, end = 1_790_000_000, 1_790_000_010
    window = TimeWindow(
        start=datetime.datetime.fromtimestamp(start, tz=datetime.UTC).isoformat(),
        end=datetime.datetime.fromtimestamp(end, tz=datetime.UTC).isoformat(),
    )

    def _expect(lo: int, hi: int, rows: list[list[dict[str, str]]], matched: int) -> None:
        params = {
            "logGroupName": "aws/spans",
            "startTime": lo,
            "endTime": hi,
            "queryString": _QUERY,
        }
        stub.add_response("start_query", {"queryId": "q"}, params)
        stub.add_response("get_query_results", _results(rows, matched=matched))

    _expect(start, end, _rows(_span("cap")), matched=5)
    _expect(start, start + 5, _rows(_span("sp-1")), matched=1)
    _expect(start + 5, end, _rows(_span("sp-1"), _span("sp-2")), matched=2)
    with stub:
        records = run_logs_insights(clients.client("logs"), "aws/spans", _config(window=window))
    # The record both halves returned (stamped in the shared second) is kept once.
    assert sorted(r["spanId"] for r in records) == ["sp-1", "sp-2"]
    stub.assert_no_pending_responses()


def test_a_fractional_window_is_read_out_to_the_second_after_its_end() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    window = TimeWindow(start="2026-10-01T00:00:00.400+00:00", end="2026-10-01T00:10:00.400+00:00")
    params = {
        "logGroupName": "aws/spans",
        "startTime": _epoch("2026-10-01T00:00:00+00:00"),
        "endTime": _epoch("2026-10-01T00:10:01+00:00"),
        "queryString": _QUERY,
    }
    stub.add_response("start_query", {"queryId": "q"}, params)
    stub.add_response("get_query_results", _results(_rows(_span("sp-1"))))
    with stub:
        run_logs_insights(clients.client("logs"), "aws/spans", _config(window=window))
    stub.assert_no_pending_responses()


def test_an_empty_read_that_filter_log_events_contradicts_is_a_lag_error() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_any(stub, _rows(), matched=0)  # Insights index says empty...
    stub.add_response("filter_log_events", {"events": [{"message": "x"}]})  # ...but events exist
    with stub, pytest.raises(AgentCoreError, match="lagging"):
        run_logs_insights(
            clients.client("logs"),
            _RUNTIME_GROUP,
            _config(),
            cross_check=True,
            stream="otel-rt-logs",
        )


def test_a_genuinely_empty_window_cross_checks_clean_and_returns_empty() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_any(stub, _rows(), matched=0)  # Insights empty...
    stub.add_response("filter_log_events", {"events": []})  # ...and FilterLogEvents agrees
    with stub:
        records = run_logs_insights(
            clients.client("logs"), _RUNTIME_GROUP, _config(), cross_check=True
        )
    assert records == []
    stub.assert_no_pending_responses()


def test_a_filter_log_events_failure_fails_closed_not_open() -> None:
    # The cross-check exists to catch Insights index lag; if FilterLogEvents itself fails, refusing
    # (raising) is correct — failing open (treating it as "empty") would defeat the whole purpose.
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_any(stub, _rows(), matched=0)  # Insights index says empty...
    stub.add_client_error("filter_log_events", service_error_code="ServiceUnavailable")
    with stub, pytest.raises(AgentCoreError, match="cross-check"):
        run_logs_insights(
            clients.client("logs"),
            _RUNTIME_GROUP,
            _config(),
            cross_check=True,
            stream="otel-rt-logs",
        )


def test_the_cross_check_pages_past_an_empty_first_page_before_trusting_absence() -> None:
    # FilterLogEvents can return an empty page with a nextToken before a page that holds events, so
    # the cross-check pages to exhaustion; events on a later page are still found (a lag error), not
    # mistaken for "nothing produced" after the first empty page.
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_any(stub, _rows(), matched=0)  # Insights index says empty...
    stub.add_response("filter_log_events", {"events": [], "nextToken": "p2"})  # empty first page
    stub.add_response("filter_log_events", {"events": [{"message": "x"}]})  # ...events on page 2
    with stub, pytest.raises(AgentCoreError, match="lagging"):
        run_logs_insights(
            clients.client("logs"),
            _RUNTIME_GROUP,
            _config(),
            cross_check=True,
            stream="otel-rt-logs",
        )


def test_a_single_second_window_that_still_overflows_is_refused() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    # A sub-second window floors to one epoch second: it cannot be split any finer.
    narrow = _config(
        window=TimeWindow(start="2026-10-01T00:00:00+00:00", end="2026-10-01T00:00:00.800000+00:00")
    )
    _stub_any(stub, _rows(_span("sp-1")), matched=5)  # matched exceeds what one query returned
    with stub, pytest.raises(AgentCoreTruncatedResult, match="incomplete"):
        run_logs_insights(clients.client("logs"), "aws/spans", narrow)


def test_a_non_complete_query_status_is_a_typed_error() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_discovery(stub, _RUNTIME_GROUP)
    stub.add_response("start_query", {"queryId": "q"}, _start_params("aws/spans", padded=True))
    stub.add_response("get_query_results", {"results": [], "status": "Failed"})
    with stub, pytest.raises(AgentCoreError, match="not Complete"):
        list(LogsInsightsReader(clients, _config()).read_traces())


def test_an_unparseable_message_is_a_typed_refusal_not_a_dropped_record() -> None:
    # A row whose @message is not valid JSON must surface as the integration's own error, not be
    # silently skipped (which would drop a span) nor let a bare JSONDecodeError escape the read.
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    bad = [[{"field": "@message", "value": "{not json"}, {"field": "@ptr", "value": "p1"}]]
    _stub_discovery(stub, _RUNTIME_GROUP)
    stub.add_response("start_query", {"queryId": "q"}, _start_params("aws/spans", padded=True))
    stub.add_response("get_query_results", _results(bad))
    with stub, pytest.raises(AgentCoreError, match="unparseable"):
        list(LogsInsightsReader(clients, _config()).read_traces())


def test_the_omni_client_is_never_built_on_the_fallback_path() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_window(stub, _rows(_span("sp-1")), _rows(_content("sp-1"), stream="otel-rt-logs"))
    with stub:
        list(LogsInsightsReader(clients, _config()).read_traces())
    # The fallback path touches CloudWatch Logs only; the Omni client is never constructed.
    assert "cloudwatchomni" not in clients._clients


def test_without_a_trace_id_the_window_query_is_unchanged() -> None:
    # The window readers pass no trace id, so the query they send stays exactly what it was.
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    _stub_insights(stub, "aws/spans", _rows(_span("sp-1")), padded=False)
    with stub:
        records = run_logs_insights(clients.client("logs"), "aws/spans", _config())
    assert [r["spanId"] for r in records] == ["sp-1"]
    stub.assert_no_pending_responses()


def test_a_trace_id_puts_a_trace_filter_in_the_query() -> None:
    trace_id = "6ae4a4b645731a5a5f27454c968f7694"
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    params = _start_params("aws/spans")
    params["queryString"] = f"fields @message, @ptr | filter traceId = '{trace_id}' | limit 10000"
    stub.add_response("start_query", {"queryId": "q"}, params)
    stub.add_response("get_query_results", _results(_rows(_span("sp-1", trace_id=trace_id))))
    with stub:
        records = run_logs_insights(
            clients.client("logs"), "aws/spans", _config(), trace_id=trace_id
        )
    assert [r["traceId"] for r in records] == [trace_id]
    stub.assert_no_pending_responses()


@pytest.mark.parametrize("bad", ["t-1", "6ae4a4b6' or '1'='1", "6AE4" * 7])
def test_a_malformed_trace_id_is_refused_before_any_query(bad: str) -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))  # no responses queued: any call would fail the test
    with stub, pytest.raises(AgentCoreError, match="trace id"):
        run_logs_insights(clients.client("logs"), "aws/spans", _config(), trace_id=bad)


_TRACE = "6ae4a4b645731a5a5f27454c968f7694"


def _filter_params(group: str, **over: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "logGroupName": group,
        "startTime": _epoch(_WINDOW.start) * 1000,
        "endTime": _epoch(_WINDOW.end) * 1000,
        "filterPattern": f'{{ $.traceId = "{_TRACE}" }}',
    }
    params.update(over)
    return params


def _event(event_id: str, record: Any) -> dict[str, Any]:
    return {"eventId": event_id, "message": json.dumps(record)}


def test_a_trace_read_from_the_log_store_pages_to_exhaustion_and_dedups_by_event_id() -> None:
    # An empty first page can carry a token; the read must page on, and an event served on two
    # pages counts once.
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    stub.add_response("filter_log_events", {"events": [], "nextToken": "t1"}, _filter_params("g"))
    stub.add_response(
        "filter_log_events",
        {"events": [_event("e1", _span("sp-1", trace_id=_TRACE))], "nextToken": "t2"},
        _filter_params("g", nextToken="t1"),
    )
    stub.add_response(
        "filter_log_events",
        {"events": [_event("e1", _span("sp-1", trace_id=_TRACE)), _event("e2", _span("sp-2"))]},
        _filter_params("g", nextToken="t2"),
    )
    with stub:
        records = read_trace_events(clients.client("logs"), "g", _config(), _TRACE)
    assert sorted(r["spanId"] for r in records) == ["sp-1", "sp-2"]
    stub.assert_no_pending_responses()


def test_a_log_store_read_that_fails_raises_rather_than_reading_as_empty() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    stub.add_client_error("filter_log_events", "AccessDeniedException", "not allowed")
    with stub, pytest.raises(AgentCoreError, match="FilterLogEvents"):
        read_trace_events(clients.client("logs"), "g", _config(), _TRACE)


@pytest.mark.parametrize("message", ["not json", json.dumps(["a", "list"])])
def test_a_log_store_record_that_is_not_a_json_object_is_refused(message: str) -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    stub.add_response(
        "filter_log_events",
        {"events": [{"eventId": "e1", "message": message}]},
        _filter_params("g"),
    )
    with stub, pytest.raises(AgentCoreError, match="FilterLogEvents message"):
        read_trace_events(clients.client("logs"), "g", _config(), _TRACE)


def test_a_malformed_trace_id_is_refused_before_any_log_store_read() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))  # no responses queued: any call would fail the test
    with stub, pytest.raises(AgentCoreError, match="trace id"):
        read_trace_events(clients.client("logs"), "g", _config(), "6ae4a4b6' or '1'='1")
