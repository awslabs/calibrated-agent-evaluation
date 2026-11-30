# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The span-group helper: naming a runtime's own group, finding it, and merging two groups' reads.

The AWS calls are stubbed with botocore's ``Stubber`` over the real CloudWatch Logs model, so a
wrong operation or parameter name fails the test.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

pytest.importorskip("boto3")

import boto3
from botocore.stub import Stubber

from calibrated_agent_evaluation.agentcore import runtime, span_groups
from calibrated_agent_evaluation.agentcore.errors import AgentCoreError, AgentCoreLogGroupUnresolved
from calibrated_agent_evaluation.agentcore.session import AwsClients
from calibrated_agent_evaluation.agentcore.sources import AgentCoreSourceConfig, TimeWindow

_ARN = "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/orderbot-5GKsoO91WY"
_GROUP = "/aws/bedrock-agentcore/runtimes/orderbot-5GKsoO91WY-DEFAULT"
_WINDOW = TimeWindow(start="2026-10-01T00:00:00+00:00", end="2026-10-01T01:00:00+00:00")
_TRACE = "6ae4a4b645731a5a5f27454c968f7694"


def _clients() -> AwsClients:
    session = boto3.Session(
        region_name="us-east-1", aws_access_key_id="testing", aws_secret_access_key="testing"
    )
    return AwsClients(session)


def _config() -> AgentCoreSourceConfig:
    return AgentCoreSourceConfig(runtime="orderbot.DEFAULT", window=_WINDOW)


# --- naming a runtime's own group -------------------------------------------------------------


def test_the_group_is_named_from_the_runtime_arn_and_the_endpoint() -> None:
    assert span_groups.runtime_log_group_for_arn(_ARN, "DEFAULT") == _GROUP
    assert span_groups.runtime_log_group_for_arn(_ARN, "canary") == _GROUP.replace(
        "-DEFAULT", "-canary"
    )


@pytest.mark.parametrize(
    ("arn", "qualifier"),
    [
        ("arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/orderbot", "DEFAULT"),
        ("runtime/orderbot-5GKsoO91WY", "DEFAULT"),
        (_ARN, "not-an-endpoint"),
        (_ARN, ""),
    ],
)
def test_a_malformed_arn_or_endpoint_names_no_group(arn: str, qualifier: str) -> None:
    with pytest.raises(AgentCoreError):
        span_groups.runtime_log_group_for_arn(arn, qualifier)


def test_the_name_shapes_follow_the_runtime_patterns() -> None:
    # The helper keeps its own copies so the name checks import on a bare install.
    arn_id = runtime.AGENT_RUNTIME_ARN.rsplit("runtime/", 1)[-1]
    assert arn_id == span_groups._RUNTIME_ID
    assert span_groups._ENDPOINT == runtime.ENDPOINT_NAME


def test_only_a_runtime_group_shape_is_a_runtime_group() -> None:
    assert span_groups.is_runtime_log_group(_GROUP)
    assert not span_groups.is_runtime_log_group("aws/spans")
    assert not span_groups.is_runtime_log_group("/aws/bedrock-agentcore/runtimes/orderbot")


def test_a_config_refuses_a_log_group_that_is_not_a_runtime_group() -> None:
    with pytest.raises(AgentCoreError, match="runtime's own log group"):
        AgentCoreSourceConfig(runtime="orderbot.DEFAULT", window=_WINDOW, log_group="aws/spans")


# --- finding it from a service name -----------------------------------------------------------


def _listing(*names: str, token: str | None = None) -> dict[str, Any]:
    response: dict[str, Any] = {"logGroups": [{"logGroupName": n} for n in names]}
    if token:
        response["nextToken"] = token
    return response


def test_the_runtimes_group_is_found_from_its_service_name() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    prefix = {"logGroupNamePrefix": "/aws/bedrock-agentcore/runtimes/orderbot-"}
    # Another endpoint's group, and another runtime whose name only starts the same, don't match.
    stub.add_response(
        "describe_log_groups",
        _listing("/aws/bedrock-agentcore/runtimes/orderbot-5GKsoO91WY-canary", token="t1"),
        prefix,
    )
    stub.add_response("describe_log_groups", _listing(_GROUP), {**prefix, "nextToken": "t1"})
    with stub:
        found = span_groups.discover_runtime_log_groups(clients.client("logs"), "orderbot.DEFAULT")
    assert found == (_GROUP,)
    assert span_groups.discovered_groups_note("orderbot.DEFAULT", found) is None
    stub.assert_no_pending_responses()


def test_every_group_of_a_runtime_recreated_under_its_name_is_found_and_named() -> None:
    # Names hold no hyphen, so each group of this shape is a runtime of this name on this
    # endpoint: deleting a runtime and creating it again leaves the old group behind.
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    again = _GROUP.replace("5GKsoO91WY", "Zq81PxW4tR")
    stub.add_response("describe_log_groups", _listing(again, _GROUP))
    with stub:
        found = span_groups.discover_runtime_log_groups(clients.client("logs"), "orderbot.DEFAULT")

    assert found == tuple(sorted((_GROUP, again)))
    note = span_groups.discovered_groups_note("orderbot.DEFAULT", found)
    assert note is not None
    assert "2 log groups" in note
    assert _GROUP in note
    assert again in note


def test_no_group_for_a_service_name_is_found_empty_with_a_note_naming_the_prefix() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    stub.add_response("describe_log_groups", _listing())
    with stub:
        found = span_groups.discover_runtime_log_groups(clients.client("logs"), "orderbot.DEFAULT")

    assert found == ()
    note = span_groups.discovered_groups_note("orderbot.DEFAULT", found)
    assert note is not None
    assert "/aws/bedrock-agentcore/runtimes/orderbot-*-DEFAULT" in note
    assert "only aws/spans was read" in note
    assert "--runtime" in note


@pytest.mark.parametrize("service_name", ["orderbot", "orderbot.not-an-endpoint", ".DEFAULT"])
def test_a_runtime_that_is_not_a_service_name_is_refused_before_any_call(
    service_name: str,
) -> None:
    clients = _clients()
    with Stubber(clients.client("logs")), pytest.raises(AgentCoreLogGroupUnresolved):
        span_groups.discover_runtime_log_groups(clients.client("logs"), service_name)


# --- the split and the merge ------------------------------------------------------------------


def _span(span_id: str, trace_id: str = _TRACE) -> dict[str, Any]:
    return {"traceId": trace_id, "spanId": span_id, "name": span_id}


def test_a_runtime_groups_records_are_split_by_their_stream_not_their_fields() -> None:
    key = span_groups.LOG_STREAM_KEY
    span = {**_span("s-1"), key: "spans"}
    content = {
        "traceId": _TRACE,
        "spanId": "s-1",
        "eventName": "gen_ai.choice",
        key: "otel-rt-logs",
    }
    app_log = {"traceId": _TRACE, "spanId": "s-1", "body": "Invocation completed", key: "runtime"}

    spans, records = span_groups.split_by_stream([span, content, app_log])

    assert spans == [_span("s-1")]
    assert records == [{k: v for k, v in content.items() if k != key}]


def test_a_record_without_its_stream_is_refused() -> None:
    with pytest.raises(AgentCoreError, match="log stream"):
        span_groups.split_by_stream([_span("s-1")])


def test_a_span_in_both_groups_is_kept_once() -> None:
    merged = span_groups.merge_spans([_span("s-1"), _span("s-2")], [_span("s-2"), _span("s-3")])
    assert [s["spanId"] for s in merged] == ["s-1", "s-2", "s-3"]


# --- the reads ---------------------------------------------------------------------------------


def _results(*docs: dict[str, Any], stream: str | None = None) -> dict[str, Any]:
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


def test_one_trace_is_read_by_id_from_both_groups() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    queries = []
    for group, fields in (("aws/spans", "@message, @ptr"), (_GROUP, "@message, @ptr, @logStream")):
        queries.append(f"fields {fields} | filter traceId = '{_TRACE}' | limit 10000")
        stub.add_response(
            "start_query",
            {"queryId": "q"},
            {
                "logGroupName": group,
                "startTime": int(_WINDOW_START),
                "endTime": int(_WINDOW_END),
                "queryString": queries[-1],
            },
        )
        if group == "aws/spans":
            stub.add_response("get_query_results", _results(_span("gateway")))
        else:
            stub.add_response("get_query_results", _results(_span("agent"), stream="spans"))
    with stub:
        read = span_groups.read_span_groups(
            clients.client("logs"), _GROUP, _config(), trace_id=_TRACE
        )
    assert [s["spanId"] for s in read.spans] == ["gateway", "agent"]
    assert read.groups == ("aws/spans", _GROUP)
    stub.assert_no_pending_responses()


def test_every_group_of_a_recreated_runtime_is_read_and_merged() -> None:
    # The old runtime's group and the new one's are each read; a span written to both is kept once.
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    again = _GROUP.replace("5GKsoO91WY", "Zq81PxW4tR")
    for group, response in (
        ("aws/spans", _results()),
        (_GROUP, _results(_span("old"), _span("both"), stream="spans")),
        (again, _results(_span("both"), _span("new"), stream="spans")),
    ):
        stub.add_response("start_query", {"queryId": "q"}, _any_query(group))
        stub.add_response("get_query_results", response)
    with stub:
        read = span_groups.read_span_groups(
            clients.client("logs"), (_GROUP, again), _config(), trace_id=_TRACE
        )
    assert [s["spanId"] for s in read.spans] == ["old", "both", "new"]
    assert read.groups == ("aws/spans", _GROUP, again)
    stub.assert_no_pending_responses()


def test_with_no_runtime_group_only_aws_spans_is_read() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    stub.add_response("start_query", {"queryId": "q"}, _any_query("aws/spans"))
    stub.add_response("get_query_results", _results(_span("split")))
    with stub:
        read = span_groups.read_span_groups(clients.client("logs"), (), _config(), trace_id=_TRACE)
    assert [s["spanId"] for s in read.spans] == ["split"]
    assert read.groups == ("aws/spans",)
    stub.assert_no_pending_responses()


def test_a_runtime_group_that_does_not_exist_is_refused_by_type_naming_it() -> None:
    from calibrated_agent_evaluation.agentcore.errors import AgentCoreLogGroupMissing

    clients = _clients()
    stub = Stubber(clients.client("logs"))
    stub.add_response("start_query", {"queryId": "q"}, _any_query("aws/spans"))
    stub.add_response("get_query_results", _results())
    stub.add_client_error(
        "start_query", service_error_code="ResourceNotFoundException", http_status_code=400
    )
    with stub, pytest.raises(AgentCoreLogGroupMissing) as refused:
        span_groups.read_span_groups(clients.client("logs"), _GROUP, _config(), trace_id=_TRACE)

    assert refused.value.group == _GROUP
    assert _GROUP in str(refused.value)


def _any_query(group: str) -> dict[str, Any]:
    from botocore.stub import ANY

    return {"logGroupName": group, "startTime": ANY, "endTime": ANY, "queryString": ANY}


def test_one_trace_is_read_from_both_groups_log_store() -> None:
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    pattern = f'{{ $.traceId = "{_TRACE}" }}'
    for group, events in (
        ("aws/spans", [{"eventId": "e1", "message": json.dumps(_span("gateway"))}]),
        (
            _GROUP,
            [
                {"eventId": "e2", "logStreamName": "spans", "message": json.dumps(_span("agent"))},
                {
                    "eventId": "e3",
                    "logStreamName": "otel-rt-logs",
                    "message": json.dumps({"traceId": _TRACE, "spanId": "agent", "body": {}}),
                },
            ],
        ),
    ):
        stub.add_response(
            "filter_log_events",
            {"events": events},
            {
                "logGroupName": group,
                "startTime": int(_WINDOW_START) * 1000,
                "endTime": int(_WINDOW_END) * 1000,
                "filterPattern": pattern,
            },
        )
    with stub:
        read = span_groups.read_span_groups_from_store(
            clients.client("logs"), _GROUP, _config(), _TRACE
        )
    assert [s["spanId"] for s in read.spans] == ["gateway", "agent"]
    assert [r["spanId"] for r in read.content] == ["agent"]
    stub.assert_no_pending_responses()


_WINDOW_START = 1790812800  # 2026-10-01T00:00:00Z
_WINDOW_END = 1790816400  # 2026-10-01T01:00:00Z


# --- the span that roots a run ----------------------------------------------------------------


def _run_span(span_id: str, parent: str, operation: str, start: int = 0) -> dict[str, Any]:
    return {
        "traceId": _TRACE,
        "spanId": span_id,
        "parentSpanId": parent,
        "startTimeUnixNano": start,
        "attributes": {"gen_ai.operation.name": operation},
    }


_INVOCATIONS = {
    "traceId": _TRACE,
    "spanId": "invocations",
    "parentSpanId": "caller",
    "kind": "SERVER",
    "attributes": {"http.route": "/invocations"},
}


def test_an_agent_span_whose_parent_is_outside_the_trace_roots_it() -> None:
    # A runtime without HTTP server instrumentation, invoked with a sampled traceparent.
    agent = _run_span("agent", "caller", "invoke_agent")
    tool = _run_span("tool", "agent", "execute_tool", start=5)
    assert span_groups.root_span([tool, agent]) is agent


def test_the_invocations_span_is_the_root_when_it_was_read() -> None:
    agent = _run_span("agent", "invocations", "invoke_agent")
    assert span_groups.root_span([agent, _INVOCATIONS]) is _INVOCATIONS


def test_spans_under_an_agent_still_running_have_no_root() -> None:
    tool = _run_span("tool", "agent", "execute_tool")
    chat = _run_span("chat", "agent", "chat", start=5)
    assert span_groups.root_span([tool, chat]) is None


def test_an_inner_agent_read_beside_the_spans_of_the_agent_above_it_is_not_the_root() -> None:
    inner = _run_span("inner", "delegating-tool", "invoke_agent", start=5)
    outer_chat = _run_span("chat", "outer-agent", "chat")
    assert span_groups.root_span([inner, outer_chat]) is None


def test_a_caller_that_knows_its_span_waits_for_the_root_its_traceparent_named() -> None:
    # The agent's span landed before the /invocations span it runs under.
    early = _run_span("agent", "invocations", "invoke_agent")
    assert span_groups.root_span([early], caller_span_id="caller") is None
    assert span_groups.root_span([early, _INVOCATIONS], caller_span_id="caller") is _INVOCATIONS
    # A runtime with no /invocations span: the agent's parent is the caller's span.
    direct = _run_span("agent", "caller", "invoke_agent")
    assert span_groups.root_span([direct], caller_span_id="caller") is direct
