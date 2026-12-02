# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""``calibrated-agent-evaluation audit abtest`` and ``arms`` end to end, with no AWS call reaching
the wire."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest

pytest.importorskip("boto3")

from botocore.stub import Stubber

from _arms_fixture import MAIN, Spec, build, otlp_id
from calibrated_agent_evaluation.agentcore import optimization
from calibrated_agent_evaluation.agentcore.sources import RawTrace
from calibrated_agent_evaluation.cli import main
from calibrated_agent_evaluation.cli.dispatch import EXIT_DOMAIN_ERROR, EXIT_OK, EXIT_USAGE

_RAW = Path(__file__).resolve().parents[1] / "fixtures" / "raw" / "agentcore" / "abtest"
_BUNDLE_ID = "fixture-bundle-AbCdEf1234"
_TEST_ID = "fixture-abtest-stopped"
_WINDOW = ["--since", "2026-10-28T19:00:00+00:00", "--until", "2026-10-28T20:00:00+00:00"]


def _fixture(name: str) -> dict[str, Any]:
    return json.loads((_RAW / name).read_text(encoding="utf-8"))


@pytest.fixture
def aws(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The audit's real clients, with the AgentCore reads stubbed; no request leaves the process."""
    for key, value in {
        "AWS_ACCESS_KEY_ID": "testing",
        "AWS_SECRET_ACCESS_KEY": "testing",
        "AWS_DEFAULT_REGION": "us-west-2",
        "CALIBRATED_AGENT_EVALUATION_AGENTCORE_SETTLE_SECONDS": "0",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    built: list[Any] = []
    real = optimization.audit_clients

    def clients(region: str | None = None, profile: str | None = None) -> Any:
        made = real(region or "us-west-2", profile)
        built.append(made)
        return made

    monkeypatch.setattr(optimization, "audit_clients", clients)
    return built


def _stub_abtest(clients: Any, test: str = "abtest_stopped.json") -> list[Stubber]:
    data = Stubber(clients.client("bedrock-agentcore"))
    control = Stubber(clients.client("bedrock-agentcore-control"))
    doc = _fixture(test)
    data.add_response("get_ab_test", doc, {"abTestId": doc["abTestId"]})
    treatment = (
        "bundle_version_aa.json" if test == "abtest_aa.json" else "bundle_version_treatment.json"
    )
    for name in ("bundle_version_control.json", treatment):
        version = _fixture(name)
        control.add_response(
            "get_configuration_bundle_version",
            version,
            {"bundleId": _BUNDLE_ID, "versionId": version["versionId"]},
        )
    data.activate()
    control.activate()
    return [data, control]


def _run_abtest(
    root: Path, monkeypatch: pytest.MonkeyPatch, test: str = "abtest_stopped.json"
) -> int:
    stubs: list[Stubber] = []
    real = optimization.audit_clients

    def stubbed(region: str | None = None, profile: str | None = None) -> Any:
        made = real(region, profile)
        stubs.extend(_stub_abtest(made, test))
        return made

    monkeypatch.setattr(optimization, "audit_clients", stubbed)
    doc = _fixture(test)
    try:
        return main(["--root", str(root), "audit", "abtest", "--ab-test-id", doc["abTestId"]])
    finally:
        for stub in stubs:
            stub.deactivate()
        # The next read stubs the real clients again, not this read's stubbed ones.
        monkeypatch.setattr(optimization, "audit_clients", real)


def _claims(root: Path) -> list[dict[str, Any]]:
    path = root / "records" / "agentcore-abtest" / "agentcore_abtest_record.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _printed_once(out: str, expected: list[str]) -> None:
    """``out`` prints each of ``expected`` once and nothing else (blank lines aside)."""
    assert sorted(line for line in out.splitlines() if line.strip()) == sorted(expected)


def test_audit_abtest_stores_the_claim(
    tmp_path: Path, aws: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from calibrated_agent_evaluation.agentcore.audit_report import claim_lines
    from calibrated_agent_evaluation.cli.present import EXPLAIN_HINT
    from calibrated_agent_evaluation.cli.records import load_records_of

    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_EXPLAIN")
    assert _run_abtest(tmp_path, monkeypatch, "abtest_running.json") == EXIT_OK

    out = capsys.readouterr().out
    assert "AgentCore reported (vendor claim, not evidence)" in out
    assert "provisional: the test is RUNNING; analysis time 2026-10-29T19:00:00+00:00" in out
    assert "evaluator arn:" not in out
    assert out.rstrip().endswith(EXPLAIN_HINT)
    [claim] = _claims(tmp_path)
    assert claim["ab_test_id"] == "fixture-abtest-running"
    assert "F036-CANARY-PROMPT" not in json.dumps(claim)

    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_EXPLAIN", "1")
    assert _run_abtest(tmp_path / "explained", monkeypatch, "abtest_running.json") == EXIT_OK
    [record] = load_records_of(tmp_path / "explained", "agentcore-abtest")
    _printed_once(capsys.readouterr().out, claim_lines(record))


@pytest.mark.parametrize(
    ("test", "qualifier"),
    [
        ("abtest_aa.json", "A/A comparison: both arms' bundle versions have identical components"),
        (
            "abtest_not_started.json",
            "AgentCore reported no results (status ACTIVE, execution NOT_STARTED)",
        ),
        ("abtest_stopped.json", None),
    ],
    ids=["a-a", "no-results", "stopped"],
)
def test_plain_audit_abtest_prints_what_qualifies_the_claim_and_explain_each_line_once(
    tmp_path: Path,
    aws: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    test: str,
    qualifier: str | None,
) -> None:
    from calibrated_agent_evaluation.agentcore.audit_report import claim_lines
    from calibrated_agent_evaluation.cli.records import load_records_of

    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_EXPLAIN")
    assert _run_abtest(tmp_path, monkeypatch, test) == EXIT_OK
    out = capsys.readouterr().out
    [record] = load_records_of(tmp_path, "agentcore-abtest")
    lines = out.splitlines()
    assert lines[:3] == claim_lines(record)[:3]
    if qualifier is not None:
        assert f"  {qualifier}" in lines
    assert not any(line.startswith("  arm ") for line in lines)

    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_EXPLAIN", "1")
    assert _run_abtest(tmp_path / "explained", monkeypatch, test) == EXIT_OK
    [record] = load_records_of(tmp_path / "explained", "agentcore-abtest")
    _printed_once(capsys.readouterr().out, claim_lines(record))


def test_audit_abtest_on_a_missing_test_exits_one(
    tmp_path: Path, aws: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = optimization.audit_clients
    stubs: list[Stubber] = []

    def missing(region: str | None = None, profile: str | None = None) -> Any:
        made = real(region, profile)
        stub = Stubber(made.client("bedrock-agentcore"))
        stub.add_client_error("get_ab_test", service_error_code="ResourceNotFoundException")
        stub.activate()
        stubs.append(stub)
        return made

    monkeypatch.setattr(optimization, "audit_clients", missing)
    code = main(["--root", str(tmp_path), "audit", "abtest", "--ab-test-id", "nope"])
    for stub in stubs:
        stub.deactivate()

    assert code == EXIT_DOMAIN_ERROR
    err = capsys.readouterr().err
    assert "GetABTest" in err
    assert "nope" in err
    assert _claims(tmp_path) == []


@pytest.mark.parametrize("test", ["abtest_variant_both.json", "abtest_variant_neither.json"])
def test_a_test_whose_variant_names_both_or_neither_writes_nothing(
    tmp_path: Path, aws: Any, monkeypatch: pytest.MonkeyPatch, test: str
) -> None:
    real = optimization.audit_clients
    stubs: list[Stubber] = []

    def refusing(region: str | None = None, profile: str | None = None) -> Any:
        made = real(region, profile)
        stub = Stubber(made.client("bedrock-agentcore"))
        doc = _fixture(test)
        stub.add_response("get_ab_test", doc, {"abTestId": doc["abTestId"]})
        stub.activate()
        stubs.append(stub)
        return made

    monkeypatch.setattr(optimization, "audit_clients", refusing)
    code = main(
        ["--root", str(tmp_path), "audit", "abtest", "--ab-test-id", _fixture(test)["abTestId"]]
    )
    for stub in stubs:
        stub.deactivate()

    assert code == EXIT_DOMAIN_ERROR
    assert _claims(tmp_path) == []


# --- arms -------------------------------------------------------------------------------------


class _FakeReader:
    """Stands in for the ingest's reader classes: yields fixture raw traces, makes no AWS call."""

    made: ClassVar[list[str]] = []
    traces: ClassVar[list[RawTrace]] = []

    def __init__(self, clients: Any, config: Any) -> None:
        type(self).made.append(type(self).__name__)

    def read_traces(self) -> Any:
        yield from type(self).traces

    def read_scores(self) -> Any:
        return iter(())


class _FakeOmni(_FakeReader):
    pass


class _FakeInsights(_FakeReader):
    pass


def _raw(spec: Spec) -> RawTrace:
    spans = build(spec)["resourceSpans"][0]["scopeSpans"][0]["spans"]
    sessions = tuple(
        dict.fromkeys(
            s["attributes"]["session.id"] for s in spans if "session.id" in s["attributes"]
        )
    )
    content = [
        {
            "spanId": s["spanId"],
            "eventName": "gen_ai.user.message",
            "body": {"content": [{"text": "q"}]},
        }
        for s in spans
        if s["name"].startswith("agent.")
    ]
    return RawTrace(
        trace_id=spec.trace_id,
        span_records=spans,
        log_records=content,
        session_ids=sessions,
        # The session the trace's first /invocations span names (a re-keyed trace is still
        # delivered under its own id); the arm read refuses a trace whose two such spans disagree.
        runtime_session_id=spec.sessions[0] if spec.sessions else None,
    )


@pytest.fixture
def readers(monkeypatch: pytest.MonkeyPatch) -> type[_FakeReader]:
    from calibrated_agent_evaluation.agentcore import readers as f029

    _FakeReader.made = []
    _FakeReader.traces = [_raw(s) for s in MAIN]
    monkeypatch.setattr(f029, "OmniReader", _FakeOmni)
    monkeypatch.setattr(f029, "LogsInsightsReader", _FakeInsights)
    return _FakeReader


def _arms(root: Path, *extra: str) -> int:
    return main(
        [
            "--root",
            str(root),
            "audit",
            "arms",
            "--ab-test-id",
            _TEST_ID,
            "--runtime",
            "fixture-runtime.DEFAULT",
            *_WINDOW,
            *extra,
        ]
    )


def _assignments(root: Path) -> list[dict[str, Any]]:
    path = root / "records" / "agentcore-arms" / "agentcore_arms_record.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def test_audit_arms_reads_through_the_agentcore_source(
    tmp_path: Path,
    aws: Any,
    monkeypatch: pytest.MonkeyPatch,
    readers: type[_FakeReader],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run_abtest(tmp_path, monkeypatch) == EXIT_OK
    monkeypatch.setattr(
        optimization, "audit_clients", lambda region=None, profile=None: _NoClients()
    )

    assert _arms(tmp_path, "--rekey-sessions") == EXIT_OK
    assert readers.made == ["_FakeInsights"]
    stored = {a["trace_id"]: a for a in _assignments(tmp_path)}
    assert stored[otlp_id("c-1")]["status"] == "assigned"
    assert stored[otlp_id("c-1")]["variant"] == "C"
    assert stored[otlp_id("c-1")]["rekey_sessions"] is True
    assert stored[otlp_id("c-1")]["omni"] is False
    assert stored[otlp_id("split-c")]["status"] == "refused"
    out = capsys.readouterr().out
    assert "arms read arms-" in out

    assert _arms(tmp_path, "--rekey-sessions", "--omni") == EXIT_OK
    assert readers.made == ["_FakeInsights", "_FakeOmni"]
    assert len({a["read_id"] for a in _assignments(tmp_path)}) == 2


def test_the_reader_arms_wraps_is_the_one_agentcore_source_picks() -> None:
    from calibrated_agent_evaluation.agentcore.readers import (
        LogsInsightsReader,
        OmniReader,
        agentcore_source,
    )
    from calibrated_agent_evaluation.agentcore.sources import AgentCoreSourceConfig, TimeWindow

    window = TimeWindow(start=_WINDOW[1], end=_WINDOW[3])
    for omni, expected in ((True, OmniReader), (False, LogsInsightsReader)):
        source = agentcore_source(
            cast("Any", _NoClients()), AgentCoreSourceConfig(runtime="r", window=window, omni=omni)
        )
        assert type(source._reader) is expected  # pins the ingest's choice


class _NoClients:
    """Clients that are never asked for a client: the fake readers make no AWS call."""

    def __enter__(self) -> _NoClients:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def client(self, name: str) -> Any:
        raise AssertionError(f"no AWS client should be built ({name})")


def test_audit_arms_without_a_runtime_exits_one_before_any_aws_call(
    tmp_path: Path, aws: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["--root", str(tmp_path), "audit", "arms", "--ab-test-id", _TEST_ID, *_WINDOW])

    assert code == EXIT_USAGE
    assert "--runtime" in capsys.readouterr().err
    assert aws == []


def test_audit_arms_needs_a_stored_claim_record_and_one_named_when_several(
    tmp_path: Path,
    aws: Any,
    monkeypatch: pytest.MonkeyPatch,
    readers: type[_FakeReader],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _arms(tmp_path) == EXIT_DOMAIN_ERROR
    assert "calibrated-agent-evaluation audit abtest" in capsys.readouterr().err

    assert _run_abtest(tmp_path, monkeypatch) == EXIT_OK
    assert _run_abtest(tmp_path, monkeypatch) == EXIT_OK
    capsys.readouterr()
    ids = [c["record_id"] for c in _claims(tmp_path)]
    assert len(ids) == 2
    monkeypatch.setattr(
        optimization, "audit_clients", lambda region=None, profile=None: _NoClients()
    )

    assert _arms(tmp_path, "--rekey-sessions") == EXIT_DOMAIN_ERROR
    err = capsys.readouterr().err
    assert all(i in err for i in ids)
    assert "--claim-record" in err
    assert readers.made == []
    assert _arms(tmp_path, "--rekey-sessions", "--claim-record", ids[0]) == EXIT_OK


def test_every_arms_read_is_kept_and_a_changed_reread_is_refused(
    tmp_path: Path,
    aws: Any,
    monkeypatch: pytest.MonkeyPatch,
    readers: type[_FakeReader],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run_abtest(tmp_path, monkeypatch) == EXIT_OK
    monkeypatch.setattr(
        optimization, "audit_clients", lambda region=None, profile=None: _NoClients()
    )
    assert _arms(tmp_path, "--rekey-sessions") == EXIT_OK
    stored = tmp_path / "records" / "agentcore-arms" / "agentcore_arms_record.json"
    before = stored.read_bytes()
    capsys.readouterr()

    assert _arms(tmp_path, "--rekey-sessions") == EXIT_OK
    assert "unchanged" in capsys.readouterr().out
    assert stored.read_bytes() == before

    readers.traces = [_raw(s) for s in MAIN if s.label != "t-2"]
    assert _arms(tmp_path, "--rekey-sessions") == EXIT_DOMAIN_ERROR
    err = capsys.readouterr().err
    assert otlp_id("t-2") in err
    assert stored.read_bytes() == before


def test_assigned_ids_the_store_lacks_are_counted_beside_the_read_path(
    tmp_path: Path,
    aws: Any,
    monkeypatch: pytest.MonkeyPatch,
    readers: type[_FakeReader],
    capsys: pytest.CaptureFixture[str],
) -> None:
    from calibrated_agent_evaluation.backends.local import LocalBackend
    from calibrated_agent_evaluation.schema.serde import trace_from_dict

    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "normalized" / "CLM-4471.json"
    backend = LocalBackend(tmp_path)
    backend.put_trace(trace_from_dict(json.loads(fixture.read_text(encoding="utf-8"))))
    backend.close()
    assert _run_abtest(tmp_path, monkeypatch) == EXIT_OK
    monkeypatch.setattr(
        optimization, "audit_clients", lambda region=None, profile=None: _NoClients()
    )
    capsys.readouterr()

    assert _arms(tmp_path, "--rekey-sessions") == EXIT_OK

    out = capsys.readouterr().out
    assert "9 assigned trace id(s) not in this root's trace store" in out
    assert "read path Logs Insights, re-key sessions on" in out


def _assigned_ids(root: Path) -> list[str]:
    return sorted(a["trace_id"] for a in _assignments(root) if a["status"] == "assigned")


def test_plain_audit_arms_prints_the_counts_and_the_store_check_and_explain_each_line_once(
    tmp_path: Path,
    aws: Any,
    monkeypatch: pytest.MonkeyPatch,
    readers: type[_FakeReader],
    capsys: pytest.CaptureFixture[str],
) -> None:
    from calibrated_agent_evaluation.cli.present import EXPLAIN_HINT

    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_EXPLAIN")
    assert _run_abtest(tmp_path, monkeypatch) == EXIT_OK
    monkeypatch.setattr(
        optimization, "audit_clients", lambda region=None, profile=None: _NoClients()
    )
    capsys.readouterr()

    assert _arms(tmp_path, "--rekey-sessions") == EXIT_OK
    plain = capsys.readouterr().out.splitlines()
    assert plain[0].startswith("arms read arms-")
    assert "5 trace(s) assigned to C and 4 to T1, 5 refused; 16 assignment(s) stored" in plain[0]
    assert plain[1].startswith("  9 assigned trace id(s) not in this root's trace store")
    assert plain[2:] == [EXPLAIN_HINT]

    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_EXPLAIN", "1")
    assert _arms(tmp_path, "--rekey-sessions") == EXIT_OK
    explained = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(explained) == len(set(explained))
    assert explained[1] == plain[1]
    assert "  C: 5 trace(s), 2 runtime session(s), 1 without a session" in explained


def test_arms_into_an_empty_store_counts_every_assigned_id_as_missing(
    tmp_path: Path,
    aws: Any,
    monkeypatch: pytest.MonkeyPatch,
    readers: type[_FakeReader],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run_abtest(tmp_path, monkeypatch) == EXIT_OK
    monkeypatch.setattr(
        optimization, "audit_clients", lambda region=None, profile=None: _NoClients()
    )
    capsys.readouterr()

    assert _arms(tmp_path, "--rekey-sessions") == EXIT_OK

    out = capsys.readouterr().out
    ids = _assigned_ids(tmp_path)
    assert len(ids) == 9
    # Printed once, though the read's plain and explained lines both reach --explain output.
    assert out.count("9 assigned trace id(s) not in this root's trace store (read path ") == 1
    assert ", ".join(ids) in out
    # Counting reads the store; it does not create one.
    assert not (tmp_path / "store.sqlite3").exists()


def _langfuse_store(monkeypatch: pytest.MonkeyPatch, trace_ids: list[str]) -> None:
    """``--backend langfuse`` reads a Langfuse project holding ``trace_ids``."""
    import calibrated_agent_evaluation.cli.backends as cli_backends
    from _helpers import make_span, make_trace
    from calibrated_agent_evaluation.backends.langfuse import LangfuseBackend, LangfuseLike
    from test_backends_langfuse import StubLangfuseClient

    project = LangfuseBackend(cast("LangfuseLike", StubLangfuseClient()))
    for trace_id in trace_ids:
        project.put_trace(make_trace(trace_id=trace_id, spans=[make_span(trace_id=trace_id)]))
    real = cli_backends.backend_from_flag
    monkeypatch.setattr(
        cli_backends,
        "backend_from_flag",
        lambda flag, **kw: project if flag == "langfuse" else real(flag, **kw),
    )
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")


def test_arms_under_backend_langfuse_without_its_keys_is_refused_before_the_read(
    tmp_path: Path,
    aws: Any,
    monkeypatch: pytest.MonkeyPatch,
    readers: type[_FakeReader],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run_abtest(tmp_path, monkeypatch) == EXIT_OK
    monkeypatch.setattr(
        optimization, "audit_clients", lambda region=None, profile=None: _NoClients()
    )
    for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(key, raising=False)
    readers.made = []
    capsys.readouterr()

    arms = ["--ab-test-id", _TEST_ID, "--runtime", "fixture-runtime", *_WINDOW]
    code = main(["--backend", "langfuse", "--root", str(tmp_path), "audit", "arms", *arms])

    assert code == EXIT_DOMAIN_ERROR
    assert "needs LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY" in capsys.readouterr().err
    # Nothing was read from AgentCore, and no read was stored.
    assert readers.made == []
    assert _assignments(tmp_path) == []


def test_arms_under_backend_langfuse_counts_ids_missing_from_the_langfuse_store(
    tmp_path: Path,
    aws: Any,
    monkeypatch: pytest.MonkeyPatch,
    readers: type[_FakeReader],
    capsys: pytest.CaptureFixture[str],
) -> None:
    from calibrated_agent_evaluation.backends.local import LocalBackend
    from calibrated_agent_evaluation.schema.serde import trace_from_dict

    # A stale local store beside the records holds another trace, and is not the one counted.
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "normalized" / "CLM-4471.json"
    with LocalBackend(tmp_path) as local:
        local.put_trace(trace_from_dict(json.loads(fixture.read_text(encoding="utf-8"))))
    assert _run_abtest(tmp_path, monkeypatch) == EXIT_OK
    monkeypatch.setattr(
        optimization, "audit_clients", lambda region=None, profile=None: _NoClients()
    )
    # A first read finds which ids the window assigns; the Langfuse store then holds two.
    assert _arms(tmp_path, "--rekey-sessions") == EXIT_OK
    ids = _assigned_ids(tmp_path)
    _langfuse_store(monkeypatch, ids[:2])
    capsys.readouterr()

    arms = ["--ab-test-id", _TEST_ID, "--runtime", "fixture-runtime", *_WINDOW, "--rekey-sessions"]
    code = main(["--backend", "langfuse", "--root", str(tmp_path), "audit", "arms", *arms])

    assert code == EXIT_OK
    out = capsys.readouterr().out
    assert "7 assigned trace id(s) not in the Langfuse trace store" in out
    assert ", ".join(ids[2:]) in out
    assert ids[0] not in out.split("Langfuse trace store")[1]


def test_an_arms_read_with_every_trace_refused_says_so_and_does_not_exit_0(
    tmp_path: Path,
    aws: Any,
    monkeypatch: pytest.MonkeyPatch,
    readers: type[_FakeReader],
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_EXPLAIN")
    assert _run_abtest(tmp_path, monkeypatch) == EXIT_OK
    monkeypatch.setattr(
        optimization, "audit_clients", lambda region=None, profile=None: _NoClients()
    )
    assert _arms(tmp_path, "--rekey-sessions") == EXIT_OK
    out = capsys.readouterr().out
    assert "5 trace(s) assigned to C and 4 to T1, 5 refused; 16 assignment(s) stored" in out

    # A required bundle value no trace carries refuses every trace the window stamped.
    wrong = ["--applied-bundle-attribute", "config.bundle_version"]
    wrong += ["--applied-bundle-require", "config.source=no-such-source"]
    code = _arms(tmp_path, "--rekey-sessions", *wrong)

    assert code == EXIT_DOMAIN_ERROR
    err = capsys.readouterr().err
    assert "0 trace(s) assigned to C and 0 to T1, " in err
    assert "no trace was assigned to either arm, so no re-test can use this read" in err
    # The read is still stored, with each trace's reason.
    reads: dict[str, list[dict[str, Any]]] = {}
    for a in _assignments(tmp_path):
        reads.setdefault(a["read_id"], []).append(a)
    assert len(reads) == 2
    refused = next(group for group in reads.values() if group[0]["applied_bundle_require"])
    assert {a["status"] for a in refused} - {"refused", "unassigned", "other-experiment"} == set()
    assert all(a["reason"] for a in refused)


@pytest.mark.parametrize("omni", [False, True], ids=["logs-insights", "omni"])
def test_audit_arms_reads_through_the_agentcore_source_over_its_real_readers(
    tmp_path: Path, aws: Any, monkeypatch: pytest.MonkeyPatch, omni: bool
) -> None:
    from _arms_fixture import (
        content_records,
        span_records,
        stub_insights,
        stub_omni,
        stub_omni_counts,
    )

    # Two turns share each of s-c1, s-c2, s-t1, s-t2 and s-split; each turn keeps its own id.
    one = list(MAIN)
    assert _run_abtest(tmp_path, monkeypatch) == EXIT_OK
    real = optimization.audit_clients
    stubs: list[Stubber] = []

    def stubbed(region: str | None = None, profile: str | None = None) -> Any:
        made = real(region, profile)
        stub = Stubber(made.client("cloudwatchomni" if omni else "logs"))
        (stub_omni if omni else stub_insights)(stub, span_records(one), content_records(one))
        stub.activate()
        stubs.append(stub)
        if omni:
            counts = Stubber(made.client("logs"))
            stub_omni_counts(counts, span_records(one))
            counts.activate()
            stubs.append(counts)
        return made

    monkeypatch.setattr(optimization, "audit_clients", stubbed)
    flags = ["--rekey-sessions", *(["--omni"] if omni else [])]
    code = _arms(tmp_path, *flags)
    for stub in stubs:
        stub.assert_no_pending_responses()
        stub.deactivate()

    assert code == EXIT_OK
    stored = {a["trace_id"]: a for a in _assignments(tmp_path)}
    # Each trace is kept under its own id, with the runtime session its /invocations span names,
    # so both turns of one session are assigned.
    assert set(stored) == {s.trace_id for s in MAIN}
    for label, session in (("c-1", "s-c1"), ("c-root", "s-c1"), ("t-1", "s-t1")):
        assert stored[otlp_id(label)]["runtime_session_id"] == session
        assert stored[otlp_id(label)]["status"] == "assigned"
    assert stored[otlp_id("c-root")]["variant"] == "C"
    assert stored[otlp_id("t-1")]["variant"] == "T1"
    # Two turns of one session in two arms are seen as one session, and refused for it.
    assert "has traces in C and T1" in (stored[otlp_id("split-c")]["reason"] or "")
    assert stored[otlp_id("c-nosession")]["runtime_session_id"] is None
    assert {a["omni"] for a in stored.values()} == {omni}
