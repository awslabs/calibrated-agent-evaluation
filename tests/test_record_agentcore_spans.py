# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The span and A/B test recorder reads read-only, redacts, checks its capture, and writes on ask.

The AWS calls are stubbed with botocore's ``Stubber`` over the real service models, so a wrong
operation or parameter name fails the test; nothing reaches AWS.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytest.importorskip("boto3")

import boto3
from botocore.stub import Stubber

from calibrated_agent_evaluation.agentcore.session import AwsClients
from calibrated_agent_evaluation.agentcore.sources import MAX_RUN_ENV_VAR
from calibrated_agent_evaluation.agentcore.span_groups import LOG_STREAM_KEY

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "record_agentcore_spans.py"
_ABTEST = _REPO / "fixtures" / "raw" / "agentcore" / "abtest"
_ACCOUNT = "202020202020"
_RUNTIME = "orderbot.DEFAULT"
_GROUP = "/aws/bedrock-agentcore/runtimes/orderbot-5GKsoO91WY-DEFAULT"
_TRACE = "6ae4a4b645731a5a5f27454c968f7694"
_OTHER_TRACE = "6ae4a4b645731a5a5f27454c968f7695"
_MIDNIGHT = 1790812800  # 2026-10-01T00:00:00Z


def _recorder() -> ModuleType:
    spec = importlib.util.spec_from_file_location("record_agentcore_spans", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clients(region: str = "us-east-1") -> AwsClients:
    session = boto3.Session(
        region_name=region, aws_access_key_id="testing", aws_secret_access_key="testing"
    )
    return AwsClients(session)


def _span(span_id: str, service: str, *, trace_id: str = _TRACE, **attrs: Any) -> dict[str, Any]:
    return {
        "traceId": trace_id,
        "spanId": span_id,
        "name": span_id,
        "attributes": attrs,
        "resource": {"attributes": {"service.name": service, "aws.account.id": _ACCOUNT}},
    }


def _own(record: dict[str, Any], stream: str) -> dict[str, Any]:
    return {**record, LOG_STREAM_KEY: stream}


# --- redaction and writing --------------------------------------------------------------------


def test_the_recorder_replaces_account_attributes_as_well_as_arns_key_ids_and_internal_hosts() -> (
    None
):
    recorder = _recorder()
    recorded = {
        "resource": {"attributes": {"aws.account.id": _ACCOUNT, "service.name": _RUNTIME}},
        "wire": [{"key": "cloud.account.id", "value": {"stringValue": _ACCOUNT}}],
        "cloud.resource_id": f"arn:aws:bedrock-agentcore:us-east-1:{_ACCOUNT}:runtime/orderbot-x",
        "aws.auth.account.access_key": "ASIAIOSFODNN7EXAMPLE",
        "http.server_name": "runtime.example.aws.dev",
        "session.id": "d165f123456789012c637402f2b4b9b5",
        "createdAt": datetime.fromisoformat("2026-10-28T18:30:00+00:00"),
    }

    assert recorder.scrub(recorded) == {
        "resource": {"attributes": {"aws.account.id": "111122223333", "service.name": _RUNTIME}},
        "wire": [{"key": "cloud.account.id", "value": {"stringValue": "111122223333"}}],
        "cloud.resource_id": "arn:aws:bedrock-agentcore:us-east-1:111122223333:runtime/orderbot-x",
        "aws.auth.account.access_key": "REDACTED-ACCESS-KEY-ID",
        "http.server_name": "agentcore-runtime.invalid",
        "session.id": recorded["session.id"],
        "createdAt": "2026-10-28T18:30:00+00:00",
    }


def test_without_write_nothing_is_written_and_with_it_every_file_is(tmp_path: Path) -> None:
    recorder = _recorder()
    files = {
        tmp_path / "spans" / "unified" / "groups.json.gz": {"aws/spans": [_span("s-1", _RUNTIME)]},
        tmp_path / "spans" / "unified" / "capture.json": {"capture": "unified"},
    }

    lines = recorder.emit(files, account_id=_ACCOUNT, write=False)

    assert not (tmp_path / "spans").exists()
    assert lines[-1] == "nothing was written: pass --write to write these files"
    assert all(line.startswith("would write ") for line in lines[:-1])

    recorder.emit(files, account_id=_ACCOUNT, write=True)

    groups = json.loads(gzip.decompress((tmp_path / "spans/unified/groups.json.gz").read_bytes()))
    assert groups["aws/spans"][0]["resource"]["attributes"]["aws.account.id"] == "111122223333"
    capture = json.loads((tmp_path / "spans/unified/capture.json").read_text(encoding="utf-8"))
    assert capture == {"capture": "unified"}


@pytest.mark.parametrize(
    ("leak", "reason"),
    [
        ({"note": f"recorded in {_ACCOUNT}"}, "account id"),
        ({"token": "IQoJb3JpZ2luX2VjEXAMPLEEXAMPLEEXAMPLE"}, "credential"),
        ({"http.request.header.x-amz-security-token": "redacted"}, "credential"),
    ],
)
def test_a_file_that_would_leak_is_refused_and_no_file_is_written(
    tmp_path: Path, leak: dict[str, Any], reason: str
) -> None:
    recorder = _recorder()
    files = {tmp_path / "clean.json": {"capture": "split"}, tmp_path / "leaks.json": leak}

    with pytest.raises(SystemExit, match=reason):
        recorder.emit(files, account_id=_ACCOUNT, write=True)

    assert list(tmp_path.iterdir()) == []


# --- a window of span reads -------------------------------------------------------------------


def _results(*rows: tuple[dict[str, Any], str | None]) -> dict[str, Any]:
    results = []
    for i, (doc, stream) in enumerate(rows):
        row = [{"field": "@message", "value": json.dumps(doc)}, {"field": "@ptr", "value": f"p{i}"}]
        if stream is not None:
            row.append({"field": "@logStream", "value": stream})
        results.append(row)
    return {
        "results": results,
        "statistics": {"recordsMatched": float(len(results))},
        "status": "Complete",
    }


def test_a_unified_window_is_read_from_both_groups_keeping_only_the_runtimes_traces_of_aws_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(MAX_RUN_ENV_VAR, "600")
    recorder = _recorder()
    clients = _clients()
    stub = Stubber(clients.client("logs"))
    gateway = _span("gateway", "orderbot-gateway")
    elsewhere = _span("other", "another.DEFAULT", trace_id=_OTHER_TRACE)
    agent = _span("agent", _RUNTIME, **{"gen_ai.agent.name": "supervisor"})
    content = {"traceId": _TRACE, "spanId": "agent", "body": {"input": "hello"}}
    stub.add_response(
        "describe_log_groups",
        {"logGroups": [{"logGroupName": _GROUP}]},
        {"logGroupNamePrefix": "/aws/bedrock-agentcore/runtimes/orderbot-"},
    )
    # The window read reaches back by the longest run (600 s here) and 60 s past --until.
    for group, fields, rows in (
        ("aws/spans", "@message, @ptr", [(gateway, None), (elsewhere, None)]),
        (_GROUP, "@message, @ptr, @logStream", [(agent, "spans"), (content, "otel-rt-logs")]),
    ):
        stub.add_response(
            "start_query",
            {"queryId": "q"},
            {
                "logGroupName": group,
                "startTime": _MIDNIGHT + 300,
                "endTime": _MIDNIGHT + 1860,
                "queryString": f"fields {fields} | filter ispresent(traceId) | limit 10000",
            },
        )
        stub.add_response("get_query_results", _results(*rows))

    with stub:
        files = recorder.capture_spans(
            clients.client("logs"),
            "unified",
            _RUNTIME,
            "2026-10-01T00:15:00+00:00",
            "2026-10-01T00:30:00+00:00",
            log_group=None,
            root=tmp_path,
        )
    stub.assert_no_pending_responses()

    directory = tmp_path / "spans" / "unified"
    assert files[directory / "groups.json.gz"] == {
        "aws/spans": [gateway],
        _GROUP: [_own(agent, "spans"), _own(content, "otel-rt-logs")],
    }
    summary = files[directory / "capture.json"]
    assert summary["groups"] == ["aws/spans", _GROUP]
    assert summary["read"] == {
        "start": "2026-10-01T00:05:00+00:00",
        "end": "2026-10-01T00:31:00+00:00",
    }
    assert summary["records"] == {
        "aws/spans": {"kept": 1, "left_out": 1},
        _GROUP: {"otel-rt-logs": 1, "spans": 1},
    }
    assert summary["traces"] == 1
    assert summary["group_found_by_discovery"] is True


_SPLIT_SPAN = _span("agent", _RUNTIME, **{"gen_ai.agent.name": "supervisor"})
_UNIFIED_SPAN = _own(_span("agent", _RUNTIME, **{"gen_ai.agent.name": "supervisor"}), "spans")


@pytest.mark.parametrize(
    ("capture", "shared", "own", "reason"),
    [
        ("split", [], [], "no span of runtime"),
        ("split", [_SPLIT_SPAN], [_UNIFIED_SPAN], "not a split capture"),
        ("unified", [_SPLIT_SPAN], [_UNIFIED_SPAN], "not a unified capture"),
        ("unified", [_SPLIT_SPAN], [], "not a unified capture"),
        ("multi-agent", [], [_UNIFIED_SPAN], "not a multi-agent capture"),
    ],
)
def test_a_capture_that_is_not_what_its_name_says_is_refused(
    capture: str, shared: list[dict[str, Any]], own: list[dict[str, Any]], reason: str
) -> None:
    with pytest.raises(SystemExit, match=reason):
        _recorder().check_capture(capture, _RUNTIME, _GROUP, shared, own)


def test_each_capture_name_passes_on_the_layout_it_names() -> None:
    recorder = _recorder()
    critic = _own(_span("critic", _RUNTIME, **{"gen_ai.agent.name": "critic"}), "spans")
    recorder.check_capture("split", _RUNTIME, _GROUP, [_SPLIT_SPAN], [])
    recorder.check_capture("unified", _RUNTIME, _GROUP, [], [_UNIFIED_SPAN])
    recorder.check_capture("multi-agent", _RUNTIME, _GROUP, [], [_UNIFIED_SPAN, critic])


# --- an A/B test ------------------------------------------------------------------------------


def _as_response(doc: Any, keys: frozenset[str]) -> Any:
    """``doc`` as botocore parses it, in the test account: timestamps as datetimes."""
    text = json.dumps(doc).replace("111122223333", _ACCOUNT)

    def parse(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                k: datetime.fromisoformat(v) if k in keys and isinstance(v, str) else parse(v)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [parse(v) for v in value]
        return value

    return parse(json.loads(text))


_TIMES = frozenset(
    {
        "startedAt",
        "stoppedAt",
        "maxDurationExpiresAt",
        "createdAt",
        "updatedAt",
        "analysisTimestamp",
        "versionCreatedAt",
    }
)


def test_an_ab_test_is_recorded_with_each_bundle_arms_version_and_redacts_back_to_the_fixture(
    tmp_path: Path,
) -> None:
    recorder = _recorder()
    clients = _clients("us-west-2")
    test = json.loads((_ABTEST / "abtest_running.json").read_text(encoding="utf-8"))
    versions = {
        name: json.loads((_ABTEST / f"bundle_version_{name}.json").read_text(encoding="utf-8"))
        for name in ("control", "treatment")
    }
    data = Stubber(clients.client("bedrock-agentcore"))
    control = Stubber(clients.client("bedrock-agentcore-control"))
    data.add_response("get_ab_test", _as_response(test, _TIMES), {"abTestId": test["abTestId"]})
    for doc in versions.values():
        control.add_response(
            "get_configuration_bundle_version",
            _as_response(doc, _TIMES),
            {"bundleId": doc["bundleId"], "versionId": doc["versionId"]},
        )

    with data, control:
        files = recorder.capture_ab_test(clients, "running", test["abTestId"], root=tmp_path)
    data.assert_no_pending_responses()
    control.assert_no_pending_responses()
    recorder.emit(files, account_id=_ACCOUNT, write=True)

    directory = tmp_path / "abtest" / "recorded" / "running"
    arms = [v["name"] for v in test["variants"]]
    assert sorted(p.name for p in directory.iterdir()) == sorted(
        ["abtest.json", *(f"bundle_version_{arm}.json" for arm in arms)]
    )
    written = json.loads((directory / "abtest.json").read_text(encoding="utf-8"))
    assert written == test
    for arm, name in zip(arms, versions, strict=True):
        doc = json.loads((directory / f"bundle_version_{arm}.json").read_text(encoding="utf-8"))
        assert doc == versions[name]


def test_the_recorder_makes_only_read_calls() -> None:
    recorder = _recorder()
    for service, operation in recorder._SPANS_OPERATIONS | recorder._ABTEST_OPERATIONS:
        assert operation.startswith(("Get", "Describe")) or (service, operation) == (
            "logs",
            "StartQuery",
        )
