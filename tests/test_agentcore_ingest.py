# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""ingest_agentcore: trace persistence, advisory-score dedup, and re-key notes."""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from _agentcore_capture import CAPTURED_QUESTION, captured_run
from calibrated_agent_evaluation.agentcore.ingest import ingest_agentcore
from calibrated_agent_evaluation.agentcore.settle import SettlePolicy
from calibrated_agent_evaluation.agentcore.sources import (
    AgentCoreSourceConfig,
    AgentCoreTraceSource,
    RawTrace,
    TimeWindow,
)
from calibrated_agent_evaluation.backends.base import SourceTrace
from calibrated_agent_evaluation.backends.local import LocalBackend
from calibrated_agent_evaluation.schema.types import Span, Trace


def _trace(trace_id: str, session_id: str | None = None) -> Trace:
    return Trace(
        trace_id=trace_id,
        session_id=session_id,
        frame="production-representative",
        ownership="owned",
        input={"q": "x"},
        output={"a": "y"},
        taxonomy_cell={},
        spans=[
            Span(
                span_id="sp-1",
                trace_id=trace_id,
                agent="agent",
                role="specialist",
                parent=None,
                seq=0,
                status="completed",
                input={"q": "x"},
                output={"a": "y"},
            )
        ],
    )


def _score(trace_id: str = "t-1", value: float = 1.0, label: str = "Correct") -> dict[str, Any]:
    return {
        "evaluatorArn": "arn:aws:bedrock-agentcore:us-west-2:111122223333:evaluator/correctness",
        "evaluatorName": "correctness",
        "explanation": "matches expected",
        "context": {"spanContext": {"traceId": trace_id}},
        "value": value,
        "label": label,
    }


class _FakeSource:
    """Stands in for AgentCoreTraceSource: yields prebuilt normalized traces + result records."""

    def __init__(
        self,
        traces: list[Trace],
        scores: list[dict] | None = None,
        rekeyed: list[tuple[str, str]] | None = None,
    ) -> None:
        self._traces = traces
        self._scores = scores or []
        self.rekeyed = rekeyed or []

    def pull(self) -> Iterator[SourceTrace]:
        for trace in self._traces:
            yield SourceTrace(source_id=trace.trace_id, trace=trace)

    def read_scores(self) -> Iterator[dict]:
        yield from self._scores


def test_traces_are_persisted_to_the_backend(tmp_path: Any) -> None:
    backend = LocalBackend(root=str(tmp_path / "store"))
    report = ingest_agentcore(_FakeSource([_trace("t-1")]), backend=backend)
    assert report.ingested == 1
    assert backend.get_trace("t-1").trace_id == "t-1"


def test_an_agentcore_ingest_names_each_trace_as_an_agentcore_source(tmp_path: Any) -> None:
    backend = LocalBackend(root=str(tmp_path / "store"))
    report = ingest_agentcore(_FakeSource([_trace("t-1"), _trace("t-2")]), backend=backend)
    assert sorted(r.source for r in report.results) == ["agentcore:t-1", "agentcore:t-2"]


def test_an_agentcore_trace_that_cannot_be_read_is_reported_as_agentcore(tmp_path: Any) -> None:
    class _Unreadable(_FakeSource):
        def pull(self) -> Iterator[SourceTrace]:
            yield SourceTrace(source_id="t-9", error="the run's content records are missing")

    backend = LocalBackend(root=str(tmp_path / "store"))
    (result,) = ingest_agentcore(_Unreadable([]), backend=backend).results
    assert result.status == "skipped"
    assert (result.source, result.adapter) == ("agentcore:t-9", "agentcore")


def test_dry_run_writes_nothing(tmp_path: Any) -> None:
    backend = LocalBackend(root=str(tmp_path / "store"))
    report = ingest_agentcore(
        _FakeSource([_trace("t-1")], scores=[_score()]),
        backend=backend,
        dry_run=True,
        with_scores=True,
    )
    assert report.dry_run
    assert backend.query() == []
    assert backend.get_scores("t-1") == []


def test_with_scores_stores_advisory_labels(tmp_path: Any) -> None:
    backend = LocalBackend(root=str(tmp_path / "store"))
    ingest_agentcore(
        _FakeSource([_trace("t-1")], scores=[_score()]), backend=backend, with_scores=True
    )
    labels = backend.get_scores("t-1")
    assert len(labels) == 1
    assert labels[0].kind == "llm-judge"
    # The label names the evaluator that gave it.
    assert labels[0].rater_id == _score()["evaluatorArn"]


def test_labels_from_two_evaluators_carry_distinct_rater_ids(tmp_path: Any) -> None:
    backend = LocalBackend(root=str(tmp_path / "store"))
    helpfulness = {
        **_score(),
        "evaluatorArn": "arn:aws:bedrock-agentcore:us-west-2:111122223333:evaluator/helpfulness",
        "evaluatorName": "helpfulness",
    }
    ingest_agentcore(
        _FakeSource([_trace("t-1")], scores=[_score(), helpfulness]),
        backend=backend,
        with_scores=True,
    )
    raters = sorted(label.rater_id or "" for label in backend.get_scores("t-1"))
    assert raters == sorted([_score()["evaluatorArn"], helpfulness["evaluatorArn"]])


def test_a_result_naming_no_evaluator_records_no_rater(tmp_path: Any) -> None:
    backend = LocalBackend(root=str(tmp_path / "store"))
    anonymous = {k: v for k, v in _score().items() if k not in ("evaluatorArn", "evaluatorName")}
    ingest_agentcore(
        _FakeSource([_trace("t-1")], scores=[anonymous]), backend=backend, with_scores=True
    )
    [label] = backend.get_scores("t-1")
    assert label.rater_id is None


def test_a_re_read_adds_no_label_twice_but_one_stored_without_its_rater_is_stored_again(
    tmp_path: Any,
) -> None:
    backend = LocalBackend(root=str(tmp_path / "store"))
    source = _FakeSource([_trace("t-1")], scores=[_score()])
    ingest_agentcore(source, backend=backend, with_scores=True)
    [label] = backend.get_scores("t-1")

    again = ingest_agentcore(source, backend=backend, with_scores=True)

    assert again.scores is not None
    assert (again.scores.stored, again.scores.already_stored) == (0, 1)
    assert backend.get_scores("t-1") == [label]

    # A store an earlier release filled holds the same verdict with no rater: another identity.
    fresh = LocalBackend(root=str(tmp_path / "earlier"))
    fresh.put_trace(_trace("t-1"))
    fresh.put_score(label.model_copy(update={"rater_id": None}))

    reread = ingest_agentcore(source, backend=fresh, with_scores=True)

    assert reread.scores is not None
    assert (reread.scores.stored, reread.scores.already_stored) == (1, 0)
    assert sorted(lbl.rater_id or "" for lbl in fresh.get_scores("t-1")) == [
        "",
        _score()["evaluatorArn"],
    ]


def test_without_scores_no_label_is_stored(tmp_path: Any) -> None:
    backend = LocalBackend(root=str(tmp_path / "store"))
    ingest_agentcore(
        _FakeSource([_trace("t-1")], scores=[_score()]), backend=backend, with_scores=False
    )
    assert backend.get_scores("t-1") == []


def test_re_reading_scores_adds_no_duplicate(tmp_path: Any) -> None:
    backend = LocalBackend(root=str(tmp_path / "store"))
    args = {"backend": backend, "with_scores": True}
    ingest_agentcore(_FakeSource([_trace("t-1")], scores=[_score()]), **args)
    ingest_agentcore(_FakeSource([_trace("t-1")], scores=[_score()]), **args)
    assert len(backend.get_scores("t-1")) == 1


def test_a_score_for_a_trace_not_ingested_this_pull_is_dropped(tmp_path: Any) -> None:
    # A result addressing a trace that did not ingest in this pull (another runtime's evaluation
    # that shared the window, or a refused trace) is dropped rather than written against an id that
    # is not in the store.
    backend = LocalBackend(root=str(tmp_path / "store"))
    source = _FakeSource([_trace("t-1")], scores=[_score("other-trace")])
    ingest_agentcore(source, backend=backend, with_scores=True)
    assert backend.get_scores("other-trace") == []
    assert backend.get_scores("t-1") == []


def _session_score(session_id: str) -> dict[str, Any]:
    """A result addressed by its session alone, as a session-level evaluator's can be."""
    return {**_score(), "context": {"spanContext": {"sessionId": session_id}}}


def test_a_score_for_a_rekeyed_trace_is_attached_to_its_own_trace_id(tmp_path: Any) -> None:
    # A re-keyed trace is stored under its own id "t-1", with its runtime session "rt-9" as its
    # session; a result addressed to "t-1" is filed there, and nothing under the session id.
    backend = LocalBackend(root=str(tmp_path / "store"))
    source = _FakeSource([_trace("t-1", "rt-9")], scores=[_score("t-1")], rekeyed=[("t-1", "rt-9")])
    report = ingest_agentcore(source, backend=backend, with_scores=True)
    assert len(backend.get_scores("t-1")) == 1
    assert backend.get_scores("rt-9") == []
    assert report.scores is not None
    assert report.scores.stored == 1


def test_a_result_naming_only_a_session_is_filed_under_the_one_trace_of_that_session(
    tmp_path: Any,
) -> None:
    # As an Evaluate result naming only its call's session maps to that call's one trace.
    backend = LocalBackend(root=str(tmp_path / "store"))
    source = _FakeSource(
        [_trace("t-1", "rt-9"), _trace("t-2", "rt-8")],
        scores=[_session_score("rt-9")],
        rekeyed=[("t-1", "rt-9")],
    )
    report = ingest_agentcore(source, backend=backend, with_scores=True)
    [label] = backend.get_scores("t-1")
    assert label.span_id is None
    assert backend.get_scores("t-2") == []
    assert report.scores is not None
    assert (report.scores.stored, report.scores.unaddressable) == (1, 0)


def test_a_result_naming_only_a_session_of_several_stored_turns_is_unaddressable(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # Two turns of session rt-9 are two stored traces. A session verdict scored the whole
    # conversation, so it is filed under neither turn alone nor under each; a result naming one
    # turn's trace is still filed under that turn.
    backend = LocalBackend(root=str(tmp_path / "store"))
    source = _FakeSource(
        [_trace("t-1", "rt-9"), _trace("t-2", "rt-9")],
        scores=[_session_score("rt-9"), _score("t-2")],
        rekeyed=[("t-1", "rt-9"), ("t-2", "rt-9")],
    )

    with caplog.at_level(logging.WARNING, logger="calibrated_agent_evaluation.agentcore.ingest"):
        report = ingest_agentcore(source, backend=backend, with_scores=True)

    assert backend.get_scores("t-1") == []
    assert len(backend.get_scores("t-2")) == 1
    assert backend.get_scores("rt-9") == []
    assert report.scores is not None
    assert (report.scores.stored, report.scores.unaddressable, report.scores.dropped) == (1, 1, 0)
    assert "name a session and no trace" in caplog.text


def test_a_result_with_no_verdict_is_skipped_not_stored(tmp_path: Any) -> None:
    # A result for an ingested trace that carries neither a value nor a label has no verdict to
    # record; it is collected as a failure and skipped, never stored as an empty label, and one
    # such record does not abort the rest of the pass.
    backend = LocalBackend(root=str(tmp_path / "store"))
    no_verdict = {
        "evaluatorArn": "arn:aws:bedrock-agentcore:us-west-2:111122223333:evaluator/correctness",
        "context": {"spanContext": {"traceId": "t-1"}},
        "value": None,
        "label": "",
    }
    source = _FakeSource([_trace("t-1")], scores=[no_verdict, _score("t-1")])
    ingest_agentcore(source, backend=backend, with_scores=True)
    # The empty record was skipped; the valid one was still stored (no abort after the bad record).
    assert len(backend.get_scores("t-1")) == 1


def test_a_categorical_result_is_counted_as_unreadable_not_stored_as_a_fail(
    tmp_path: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # AgentCore sends a categorical scale's result as a label with no value. Ingest has no judge,
    # so no scale says whether "Good" passes: the result is counted and skipped, and the pass goes
    # on to store the numerical result after it.
    backend = LocalBackend(root=str(tmp_path / "store"))
    categorical = {
        "evaluatorArn": "arn:aws:bedrock-agentcore:us-west-2:111122223333:evaluator/refund-policy",
        "evaluatorName": "refund-policy",
        "context": {"spanContext": {"traceId": "t-1"}},
        "value": None,
        "label": "Good",
    }
    source = _FakeSource([_trace("t-1")], scores=[categorical, categorical, _score("t-1")])

    with caplog.at_level(logging.WARNING, logger="calibrated_agent_evaluation.agentcore.ingest"):
        ingest_agentcore(source, backend=backend, with_scores=True)

    (stored,) = backend.get_scores("t-1")
    assert "refund-policy" not in stored.critique
    assert (
        "skipped 2 evaluator result(s) with a label and no value, as a categorical rating scale "
        "gives" in caplog.text
    )


def test_a_result_from_an_evaluator_with_no_pass_direction_is_skipped_not_stored(
    tmp_path: Any,
) -> None:
    # A Refusal score has no defined pass, so it is counted unmappable and skipped; the pass goes on
    # to store the valid result after it.
    backend = LocalBackend(root=str(tmp_path / "store"))
    refusal = {
        "evaluatorArn": "arn:aws:bedrock-agentcore:::evaluator/Builtin.Refusal",
        "evaluatorName": "Builtin.Refusal",
        "context": {"spanContext": {"traceId": "t-1"}},
        "value": 1.0,
        "label": "Yes",
    }
    source = _FakeSource([_trace("t-1")], scores=[refusal, _score("t-1")])
    ingest_agentcore(source, backend=backend, with_scores=True)
    (stored,) = backend.get_scores("t-1")
    assert "Builtin.Refusal" not in stored.critique


def test_a_failing_score_read_leaves_no_partial_write_behind(tmp_path: Any) -> None:
    from calibrated_agent_evaluation.agentcore.errors import AgentCoreError

    class _FailingScores(_FakeSource):
        def read_scores(self) -> Iterator[dict]:
            # One group read, then the next refused, after the traces were already read.
            yield _score("t-1")
            raise AgentCoreError(
                "could not read evaluator results from 1 group: AccessDeniedException"
            )

    backend = LocalBackend(root=str(tmp_path / "store"))
    source = _FailingScores([_trace("t-1"), _trace("t-2")])

    with pytest.raises(AgentCoreError, match="AccessDeniedException"):
        ingest_agentcore(source, backend=backend, with_scores=True)

    assert backend.query() == []
    assert backend.get_scores("t-1") == []


def test_scores_are_read_after_the_traces_and_before_anything_is_written(tmp_path: Any) -> None:
    backend = LocalBackend(root=str(tmp_path / "store"))
    events: list[str] = []

    class _Ordered(_FakeSource):
        def pull(self) -> Iterator[SourceTrace]:
            events.append("pull")
            yield from super().pull()

        def read_scores(self) -> Iterator[dict]:
            events.append(f"scores, {len(backend.query())} trace(s) stored")
            yield from super().read_scores()

    ingest_agentcore(
        _Ordered([_trace("t-1")], scores=[_score()]), backend=backend, with_scores=True
    )

    assert events == ["pull", "scores, 0 trace(s) stored"]
    assert len(backend.get_scores("t-1")) == 1


def test_a_rekeyed_trace_is_noted_on_its_result(tmp_path: Any) -> None:
    backend = LocalBackend(root=str(tmp_path / "store"))
    source = _FakeSource([_trace("t-1", "rt-9")], rekeyed=[("t-1", "rt-9")])
    report = ingest_agentcore(source, backend=backend)
    [noted] = report.results
    assert noted.trace_id == "t-1"
    assert noted.reason is not None
    assert "'rt-9'" in noted.reason
    assert "own trace id" in noted.reason


# --- the session an ingested trace belongs to ------------------------------------------------

_CAPTURE_ID = captured_run()["trace_id"]
_PAST = TimeWindow(start="2026-10-01T00:00:00+00:00", end="2026-10-01T01:00:00+00:00")


_KEEP = object()


def _capture(*, session: object = _KEEP) -> RawTrace:
    """The committed AgentCore capture as a reader decodes it: session ids from the spans."""
    run = captured_run()
    spans, logs = run["span_records"], run["log_records"]
    if session is not _KEEP:
        for span in spans:
            span["attributes"].pop("session.id", None)
            if session is not None:
                span["attributes"]["session.id"] = str(session)
    # As the readers build them: the distinct non-empty values, sorted. The capture carries one
    # session, which its /invocations span names.
    sessions = sorted({s["attributes"].get("session.id") for s in spans} - {None, ""})
    return RawTrace(
        trace_id=_CAPTURE_ID,
        span_records=spans,
        log_records=logs,
        session_ids=tuple(sessions),
        runtime_session_id=sessions[0] if sessions else None,
    )


def _with_sessions(raw: RawTrace, sessions: tuple[str, ...], runtime: str | None) -> RawTrace:
    return dataclasses.replace(raw, session_ids=tuple(sorted(sessions)), runtime_session_id=runtime)


class _FileReader:
    """A reader that serves decoded traces, like the Omni and Logs Insights readers yield."""

    def __init__(self, traces: list[RawTrace], scores: list[dict] | None = None) -> None:
        self._traces = traces
        self._scores = scores or []

    def read_traces(self) -> Iterator[RawTrace]:
        yield from self._traces

    def read_scores(self) -> Iterator[dict]:
        yield from self._scores


def _pull(
    traces: list[RawTrace], tmp_path: Path, *, scores: list[dict] | None = None, **config: Any
) -> tuple[Any, LocalBackend]:
    source = AgentCoreTraceSource(
        _FileReader(traces, scores),
        AgentCoreSourceConfig(runtime="nl_sql_agent", window=_PAST, **config),
        settle=SettlePolicy(lag_seconds=0),
    )
    backend = LocalBackend(root=str(tmp_path / "store"))
    report = ingest_agentcore(source, backend=backend, with_scores=scores is not None)
    return report, backend


def test_an_ingested_trace_keeps_the_session_its_spans_carry(tmp_path: Path) -> None:
    raw = _capture()
    [expected] = raw.session_ids

    report, backend = _pull([raw], tmp_path)

    assert report.ingested == 1
    assert backend.get_trace(_CAPTURE_ID).session_id == expected


def test_a_trace_with_no_session_on_its_spans_is_stored_with_none(tmp_path: Path) -> None:
    _, backend = _pull([_capture(session=None)], tmp_path)

    assert backend.get_trace(_CAPTURE_ID).session_id is None


def test_a_blank_span_session_is_stored_with_none_and_the_pull_continues(tmp_path: Path) -> None:
    blank = _with_sessions(_capture(), ("  ",), "  ")
    mixed_with_blank = _with_sessions(
        dataclasses.replace(_capture(), trace_id="t-real"), ("s-1", "  "), "  "
    )

    report, backend = _pull([blank, mixed_with_blank], tmp_path)

    assert report.ingested == 2
    assert backend.get_trace(_CAPTURE_ID).session_id is None
    # The blank value is no session, so the other trace is not mixed: it keeps its real one.
    assert backend.get_trace("t-real").session_id == "s-1"


def _mixed_capture(trace_id: str = _CAPTURE_ID) -> tuple[list[dict[str, Any]], list[Any], str]:
    """The capture as a mixed-session trace: its agent's spans carry the trace's own id as their
    session, as seen on a deployed agent, and only the /invocations span the runtime session.

    Returns the span and content records and the runtime session.
    """
    run = captured_run()
    spans, logs = run["span_records"], run["log_records"]
    runtime = next(s["attributes"]["session.id"] for s in spans if s["name"] == "POST /invocations")
    for span in spans:
        span["traceId"] = trace_id
        if span["name"] != "POST /invocations":
            span["attributes"]["session.id"] = trace_id
    for record in logs:
        record["traceId"] = trace_id
    return spans, logs, runtime


def _grouped(kind: str, spans: list[dict[str, Any]], logs: list[Any]) -> RawTrace:
    """The trace as ``kind``'s reader groups it: its own pick of the runtime session."""
    from calibrated_agent_evaluation.agentcore import readers

    if kind == "omni":
        # A span without a session.id has no session_id column in Omni's rows.
        rows = [
            {
                "traceId": s["traceId"],
                "spanId": s["spanId"],
                **(
                    {"session_id": s["attributes"]["session.id"]}
                    if "session.id" in s["attributes"]
                    else {}
                ),
                "@message": json.dumps(s),
            }
            for s in spans
        ]
        [raw] = list(readers._group_traces(rows, {spans[0]["traceId"]: logs}))
        return raw
    # The grouping makes no AWS call, so the reader needs no clients.
    no_clients = cast("Any", None)
    reader = readers.LogsInsightsReader(
        no_clients, AgentCoreSourceConfig(runtime="x.DEFAULT", window=_PAST)
    )
    [raw] = list(reader._group_traces(spans, {spans[0]["traceId"]: logs}))
    return raw


@pytest.mark.parametrize("order", ["as-recorded", "reversed"])
@pytest.mark.parametrize("kind", ["omni", "logs-insights"])
def test_rekey_never_picks_the_trace_id_as_the_runtime_session(
    tmp_path: Path, kind: str, order: str
) -> None:
    spans, logs, runtime = _mixed_capture()
    if order == "reversed":
        spans.reverse()
    raw = _grouped(kind, spans, logs)
    assert set(raw.session_ids) == {runtime, _CAPTURE_ID}

    report, backend = _pull([raw], tmp_path, rekey_sessions=True)

    assert report.ingested == 1
    # Stored under its own trace id, stamped with the session the runtime's request span names.
    assert [t.trace_id for t in backend.query()] == [_CAPTURE_ID]
    assert backend.get_trace(_CAPTURE_ID).session_id == runtime


@pytest.mark.parametrize("order", ["as-recorded", "reversed"])
@pytest.mark.parametrize("kind", ["omni", "logs-insights"])
def test_both_readers_rekey_a_mixed_session_trace_to_the_server_spans_session(
    tmp_path: Path, kind: str, order: str
) -> None:
    # The agent runs an inner session whose id sorts before the runtime's.
    spans, logs, runtime = _mixed_capture()
    for span in spans:
        if span["name"] != "POST /invocations":
            span["attributes"]["session.id"] = "0-inner-session"
    if order == "reversed":
        spans.reverse()
    raw = _grouped(kind, spans, logs)
    assert raw.runtime_session_id == runtime

    report, backend = _pull([raw], tmp_path, rekey_sessions=True)

    assert report.ingested == 1
    assert backend.get_trace(_CAPTURE_ID).session_id == runtime


def _two_turns(kind: str, order: str) -> tuple[list[RawTrace], str]:
    """Two turns of one runtime session, each its own mixed-session trace, as ``kind`` reads them.

    Returns the two traces and the runtime session they share.
    """
    turns = []
    for trace_id in (_CAPTURE_ID, "f" * 32):
        spans, logs, runtime = _mixed_capture(trace_id)
        if order == "reversed":
            spans.reverse()
        turns.append(_grouped(kind, spans, logs))
    return turns, runtime


@pytest.mark.parametrize("order", ["as-recorded", "reversed"])
@pytest.mark.parametrize("kind", ["omni", "logs-insights"])
def test_rekeying_two_turns_of_one_session_loses_neither(
    tmp_path: Path, kind: str, order: str
) -> None:
    # A multi-turn conversation is one trace per turn in one runtime session: both turns are
    # stored, each under its own trace id, and both carry the runtime session they share.
    turns, runtime = _two_turns(kind, order)

    report, backend = _pull(turns, tmp_path, rekey_sessions=True)

    assert report.ingested == 2
    assert [r.status for r in report.results] == ["ingested", "ingested"]
    assert {t.trace_id for t in backend.query()} == {_CAPTURE_ID, "f" * 32}
    assert {backend.get_trace(t.trace_id).session_id for t in turns} == {runtime}


@pytest.mark.parametrize("kind", ["omni", "logs-insights"])
def test_scores_for_rekeyed_turns_reach_their_traces_and_a_session_verdict_is_unaddressable(
    tmp_path: Path, kind: str
) -> None:
    # A result naming a turn's trace id is filed under that turn; one naming only the session the
    # two turns share has no one trace to be filed under.
    turns, runtime = _two_turns(kind, "as-recorded")
    second = "f" * 32

    report, backend = _pull(
        turns, tmp_path, scores=[_score(second), _session_score(runtime)], rekey_sessions=True
    )

    assert report.ingested == 2
    assert len(backend.get_scores(second)) == 1
    assert backend.get_scores(_CAPTURE_ID) == []
    assert report.scores is not None
    assert (report.scores.stored, report.scores.unaddressable) == (1, 1)


def test_a_session_verdict_for_one_rekeyed_turn_is_filed_under_that_turn(tmp_path: Path) -> None:
    spans, logs, runtime = _mixed_capture()

    report, backend = _pull(
        [_grouped("logs-insights", spans, logs)],
        tmp_path,
        scores=[_session_score(runtime)],
        rekey_sessions=True,
    )

    assert len(backend.get_scores(_CAPTURE_ID)) == 1
    assert report.scores is not None
    assert report.scores.stored == 1


def test_a_rekey_with_no_invocations_span_is_refused_as_ambiguous(tmp_path: Path) -> None:
    raw = _with_sessions(_capture(), ("s-1", "s-2"), None)

    report, backend = _pull([raw], tmp_path, rekey_sessions=True)

    [result] = report.results
    assert result.status == "skipped"
    assert "ambiguous" in (result.reason or "")
    assert backend.query() == []


@pytest.mark.parametrize("order", ["as-recorded", "reversed"])
@pytest.mark.parametrize("kind", ["omni", "logs-insights"])
def test_both_readers_leave_a_trace_no_invocations_span_names_a_session_ambiguous(
    tmp_path: Path, kind: str, order: str
) -> None:
    # The agent's spans carry two session ids and the runtime's request span names none, so no
    # session is the runtime's: the trace is refused, under neither id nor its own.
    spans, logs, _runtime = _mixed_capture()
    agent_spans = [s for s in spans if s["name"] != "POST /invocations"]
    for span in spans:
        if span["name"] == "POST /invocations":
            del span["attributes"]["session.id"]
    agent_spans[0]["attributes"]["session.id"] = "0-inner-session"
    if order == "reversed":
        spans.reverse()
    raw = _grouped(kind, spans, logs)
    assert raw.runtime_session_id is None
    assert len(raw.session_ids) == 2

    report, backend = _pull([raw], tmp_path, rekey_sessions=True)

    [result] = report.results
    assert result.status == "skipped"
    assert "ambiguous" in (result.reason or "")
    assert backend.query() == []


def test_a_mixed_session_trace_is_still_refused_without_rekeying(tmp_path: Path) -> None:
    raw = _with_sessions(_capture(), ("s-1", "s-2"), "s-1")

    report, backend = _pull([raw], tmp_path)

    assert report.ingested == 0
    [result] = report.results
    assert result.status == "skipped"
    assert "2 session ids" in (result.reason or "")
    assert backend.query() == []


def _as_exported(trace: Trace) -> RawTrace:
    """``trace`` as the Evaluate serializer writes it: unified spans, messages on the spans.

    The span documents carry the agent's messages on their own attributes in the Converse shape
    (``{"role", "content": [{"text"}]}``) under a generic instrumentation scope, with no
    ``otel-rt-logs`` records; exported into ``aws/spans``, that is what a reader decodes.
    """
    from calibrated_agent_evaluation.agentcore.evaluate_payload import trace_to_evaluation_input

    documents = trace_to_evaluation_input(trace)["sessionSpans"]
    trace_id = documents[0]["traceId"]
    return RawTrace(
        trace_id=trace_id, span_records=documents, log_records=[], session_ids=(trace_id,)
    )


def test_converse_shape_messages_on_the_agent_span_survive_or_refuse(tmp_path: Path) -> None:
    _, original = _pull([_capture()], tmp_path / "original")
    exported = _as_exported(original.get_trace(_CAPTURE_ID))

    report, backend = _pull([exported], tmp_path / "exported")

    [result] = report.results
    assert result.status == "ingested", result.reason
    [agent] = backend.get_trace(exported.trace_id).spans
    assert CAPTURED_QUESTION in json.dumps(agent.input)
    assert "RF-30187" in json.dumps(agent.output)  # the refund id the agent's answer gives
    assert len(agent.tool_calls) == 3


def test_an_agent_whose_messages_are_unreadable_is_refused_though_its_tools_kept_args(
    tmp_path: Path,
) -> None:
    _, original = _pull([_capture()], tmp_path / "original")
    exported = _as_exported(original.get_trace(_CAPTURE_ID))
    for span in exported.span_records:
        attributes = span["attributes"]
        if attributes.get("gen_ai.operation.name") != "invoke_agent":
            continue
        # The same messages in a shape no reader knows: neither parts nor content blocks.
        for key, role in (("gen_ai.input.messages", "user"), ("gen_ai.output.messages", "agent")):
            [message] = attributes[key]
            attributes[key] = [{"role": role, "text": message["content"][0]["text"]}]
        for key in ("gen_ai.task.input", "gen_ai.task.output"):
            attributes.pop(key)
        for key in ("agentcore.invocation.user_prompt", "agentcore.invocation.agent_response"):
            attributes.pop(key)
        span["scope"] = {"name": "strands.telemetry.tracer"}

    report, backend = _pull([exported], tmp_path / "exported")

    [result] = report.results
    assert result.status == "refused"
    assert "agent input or output" in (result.reason or "")
    assert backend.query() == []


def test_a_cut_off_run_is_refused_naming_missing_agent_spans(tmp_path: Path) -> None:
    # A session stopped right after the reply loses the run's last spans for good: only the ones
    # that ended first reach CloudWatch. Those are the first turn's model calls and tools, so the
    # tools arrive with no agent span to belong to.
    raw = _capture()
    first_to_end = sorted(raw.span_records, key=lambda s: int(s["endTimeUnixNano"]))[:5]
    assert not any(
        s["attributes"].get("gen_ai.operation.name") == "invoke_agent" for s in first_to_end
    )
    assert any(s["attributes"].get("gen_ai.operation.name") == "execute_tool" for s in first_to_end)
    cut_off = dataclasses.replace(raw, span_records=first_to_end)

    report, backend = _pull([cut_off], tmp_path)

    [result] = report.results
    assert result.status == "refused"
    assert "no agent span" in (result.reason or "")
    assert "adapter/parent-linking mismatch" not in (result.reason or "")
    assert backend.query() == []


def test_a_sampled_ingest_given_a_frame_is_refused_before_the_source_is_read(
    tmp_path: Any,
) -> None:
    from calibrated_agent_evaluation.ingest import ingest_langfuse
    from calibrated_agent_evaluation.ingest.errors import IngestError

    class _Unread:
        def pull(self) -> Any:
            raise AssertionError("the source was read")

    backend = LocalBackend(root=str(tmp_path / "store"))
    with pytest.raises(IngestError, match="takes no frame"):
        ingest_langfuse(
            _Unread(),  # type: ignore[arg-type]
            backend=backend,
            sample_size=5,
            sample_seed=0,
            frame="production-representative",
        )
    assert backend.query() == []
