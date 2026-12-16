# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The AgentCore trace source's pull orchestration (over a fake reader, no AWS)."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from datetime import datetime, timedelta
from typing import Any

import pytest

from calibrated_agent_evaluation.agentcore.errors import AgentCoreSettlingLag
from calibrated_agent_evaluation.agentcore.settle import SettlePolicy
from calibrated_agent_evaluation.agentcore.sources import (
    AgentCoreSourceConfig,
    AgentCoreTraceSource,
    RawTrace,
    TimeWindow,
)
from calibrated_agent_evaluation.backends.base import TraceStoreBackend
from calibrated_agent_evaluation.schema.errors import BackendError

_PAST = TimeWindow(start="2026-10-01T00:00:00+00:00", end="2026-10-01T01:00:00+00:00")
_FUTURE = TimeWindow(start="2099-01-01T00:00:00+00:00", end="2099-01-01T01:00:00+00:00")
# A settle policy that never blocks for a past window (lag already cleared).
_SETTLED = SettlePolicy(lag_seconds=0)


def _agent_span(span_id: str, trace_id: str = "t-1") -> dict[str, Any]:
    return {
        "spanId": span_id,
        "traceId": trace_id,
        "attributes": {"gen_ai.operation.name": "invoke_agent"},
    }


def _chat_span(span_id: str, parent: str, trace_id: str = "t-1") -> dict[str, Any]:
    return {
        "spanId": span_id,
        "traceId": trace_id,
        "parentSpanId": parent,
        "attributes": {"gen_ai.operation.name": "chat"},
    }


def _log(span_id: str, event: str, body: dict[str, Any]) -> dict[str, Any]:
    return {"spanId": span_id, "eventName": event, "body": body}


def _raw(
    trace_id: str = "t-1", *, session_ids: tuple[str, ...] = ("s-1",), runtime: str | None = None
) -> RawTrace:
    # One invoke_agent with a chat child carrying the content the converter re-homes onto it.
    return RawTrace(
        trace_id=trace_id,
        span_records=[
            _agent_span("sp-1", trace_id),
            _chat_span("sp-c", "sp-1", trace_id),
        ],
        log_records=[
            _log("sp-c", "gen_ai.user.message", {"content": [{"text": "hello"}]}),
            _log(
                "sp-c",
                "gen_ai.choice",
                {"message": {"content": [{"text": "hi"}]}},
            ),
        ],
        session_ids=session_ids,
        runtime_session_id=runtime,
    )


class _FakeReader:
    def __init__(self, traces: list[RawTrace], scores: list[dict] | None = None) -> None:
        self._traces = traces
        self._scores = scores or []

    def read_traces(self) -> Iterator[RawTrace]:
        yield from self._traces

    def read_scores(self) -> Iterator[dict]:
        yield from self._scores


class _UnreachableReader:
    def read_traces(self) -> Iterator[RawTrace]:
        raise BackendError("AgentCore account unreachable")
        yield  # pragma: no cover - makes this a generator

    def read_scores(self) -> Iterator[dict]:
        return iter(())


def _cfg(**over: object) -> AgentCoreSourceConfig:
    base: dict[str, Any] = {"runtime": "nl_sql_agent", "window": _PAST}
    base.update(over)
    return AgentCoreSourceConfig(**base)


def _source(
    reader: Any, cfg: AgentCoreSourceConfig | None = None, settle: SettlePolicy = _SETTLED
) -> AgentCoreTraceSource:
    return AgentCoreTraceSource(reader, cfg or _cfg(), settle=settle)


def test_pull_yields_one_otlp_source_trace_per_trace() -> None:
    src = _source(_FakeReader([_raw("t-1"), _raw("t-2")]))
    pulled = list(src.pull())
    assert [p.source_id for p in pulled] == ["t-1", "t-2"]
    assert all(p.otlp is not None and p.error is None for p in pulled)


def test_an_unreachable_account_raises_before_any_trace_is_yielded() -> None:
    src = _source(_UnreachableReader())
    with pytest.raises(BackendError):
        list(src.pull())


def test_the_source_is_not_a_trace_store() -> None:
    src = _source(_FakeReader([]))
    assert not isinstance(src, TraceStoreBackend)
    assert not hasattr(src, "put_trace")


def test_a_mixed_session_trace_is_refused_naming_both_ids() -> None:
    src = _source(_FakeReader([_raw("t-1", session_ids=("s-1", "s-2"))]))
    (pulled,) = list(src.pull())
    assert pulled.otlp is None
    assert pulled.error is not None
    assert "s-1" in pulled.error
    assert "s-2" in pulled.error


def test_rekey_keeps_the_trace_id_and_sets_the_runtime_session_and_records_it() -> None:
    src = _source(
        _FakeReader([_raw("t-1", session_ids=("s-1", "s-2"), runtime="rt-9")]),
        _cfg(rekey_sessions=True),
    )
    (pulled,) = list(src.pull())
    assert pulled.source_id == "t-1"
    assert pulled.session_id == "rt-9"
    assert pulled.otlp is not None
    assert src.rekeyed == [("t-1", "rt-9")]


def test_two_mixed_session_turns_of_one_runtime_session_are_both_delivered() -> None:
    # Two turns of one runtime session: each keeps its own trace id, so neither overwrites the
    # other, and both carry the session they share.
    src = _source(
        _FakeReader(
            [
                _raw("t-1", session_ids=("s-1", "rt-9"), runtime="rt-9"),
                _raw("t-2", session_ids=("s-2", "rt-9"), runtime="rt-9"),
            ]
        ),
        _cfg(rekey_sessions=True),
    )
    first, second = list(src.pull())
    assert (first.source_id, first.session_id, first.error) == ("t-1", "rt-9", None)
    assert (second.source_id, second.session_id, second.error) == ("t-2", "rt-9", None)
    assert src.rekeyed == [("t-1", "rt-9"), ("t-2", "rt-9")]


def test_a_trace_the_reader_could_not_read_whole_is_named_and_not_stored() -> None:
    reason = "trace 't-1' started before the read began"
    cut = dataclasses.replace(_raw("t-1"), incomplete=reason)

    first, second = list(_source(_FakeReader([cut, _raw("t-2")])).pull())

    assert (first.source_id, first.otlp, first.error) == ("t-1", None, reason)
    assert second.otlp is not None


def test_a_trace_missing_its_content_is_refused_not_emptied() -> None:
    no_content = RawTrace(
        trace_id="t-1",
        span_records=[_agent_span("sp-1")],  # a content-bearing span...
        log_records=[],  # ...with no content records to re-home
        session_ids=("s-1",),
    )
    (pulled,) = list(_source(_FakeReader([no_content])).pull())
    assert pulled.otlp is None
    assert pulled.error is not None


# --- a window read soon after it ends ---------------------------------------------------------
# With the settle lag lowered, the first read comes before the window's telemetry has all landed,
# so one read cannot tell an empty window from one whose traces are still arriving.

_ENDED = datetime.fromisoformat(_PAST.end)


class _Clock:
    """A fake wall clock whose ``sleep`` advances time, so a re-read loop makes progress."""

    def __init__(self, start: datetime) -> None:
        self.t = start
        self.slept: list[float] = []

    def now(self) -> datetime:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.t += timedelta(seconds=seconds)


class _Reads:
    """A reader whose reads return each given result in turn, then the last one again."""

    def __init__(self, *reads: list[RawTrace]) -> None:
        self._reads = list(reads)
        self.count = 0

    def read_traces(self) -> Iterator[RawTrace]:
        result = self._reads[min(self.count, len(self._reads) - 1)]
        self.count += 1
        yield from result

    def read_scores(self) -> Iterator[dict]:
        return iter(())


def _young(lag: float = 30) -> tuple[_Clock, SettlePolicy]:
    """A clock at the window's end plus a lowered lag, and the policy that reads on it."""
    clock = _Clock(_ENDED + timedelta(seconds=lag))
    return clock, SettlePolicy(lag_seconds=lag, now=clock.now, sleep=clock.sleep)


def test_a_young_window_whose_first_read_is_empty_is_read_again_until_its_traces_arrive() -> None:
    clock, settle = _young()
    reader = _Reads([], [_raw("t-1")])

    pulled = list(_source(reader, settle=settle).pull())

    assert [p.source_id for p in pulled] == ["t-1"]
    assert pulled[0].otlp is not None
    # Empty, then the trace on two reads in a row, which says it has stopped arriving.
    assert reader.count == 3
    assert clock.slept


def test_a_young_window_that_stays_empty_reports_no_trace_and_says_it_was_young() -> None:
    clock, settle = _young()
    reader = _Reads([])
    source = _source(reader, settle=settle)

    assert list(source.pull()) == []

    # Read again until the window was old enough for one read to be final, then taken as final.
    assert clock.t == _ENDED + timedelta(seconds=300)
    note = source.young_note or ""
    assert "first read 30s after it ended" in note
    assert "no trace" in note
    assert "--runtime" in note
    # The window is final now, so the advice names no time that has already passed.
    assert "again now" in note


def test_the_re_reads_of_a_young_window_back_off() -> None:
    clock, settle = _young()

    list(_source(_Reads([]), settle=settle).pull())

    # Each read is a billed scan: the waits double up to a minute, and end at the final age.
    assert clock.slept == [10, 20, 40, 60, 60, 60, 20]


def test_a_young_window_still_changing_when_its_re_reads_stop_is_stored_as_read() -> None:
    _, settle = _young()

    class _Growing(_Reads):
        def read_traces(self) -> Iterator[RawTrace]:
            self.count += 1
            yield from (_raw(f"t-{n}") for n in range(self.count))

    source = _source(_Growing(), settle=settle)
    pulled = list(source.pull())

    assert pulled
    assert all(p.otlp is not None for p in pulled)
    assert "still changing" in (source.young_note or "")


def test_a_young_trace_whose_content_has_not_landed_is_read_again() -> None:
    _, settle = _young()
    without_content = RawTrace(
        trace_id="t-1",
        span_records=_raw("t-1").span_records,
        log_records=[],
        session_ids=("s-1",),
    )
    reader = _Reads([without_content], [_raw("t-1")])

    (pulled,) = list(_source(reader, settle=settle).pull())

    assert pulled.otlp is not None
    assert reader.count == 3


def test_a_young_trace_with_no_agent_span_yet_is_read_again() -> None:
    _, settle = _young()
    no_agent_yet = RawTrace(
        trace_id="t-1",
        span_records=[_chat_span("sp-c", "sp-1")],
        log_records=_raw("t-1").log_records,
        session_ids=("s-1",),
    )
    reader = _Reads([no_agent_yet], [_raw("t-1")])

    (pulled,) = list(_source(reader, settle=settle).pull())

    assert pulled.otlp is not None
    assert reader.count == 3


def test_a_trace_still_incomplete_when_the_re_reads_stop_is_named_and_the_rest_stored() -> None:
    _, settle = _young()
    # One run cut off for good: its content never arrives. The window's other run is whole.
    without_content = RawTrace(
        trace_id="t-1", span_records=_raw("t-1").span_records, log_records=[], session_ids=()
    )

    cut, whole = list(_source(_Reads([without_content, _raw("t-2")]), settle=settle).pull())

    assert cut.source_id == "t-1"
    assert cut.otlp is None
    assert "'t-1' came back without its content" in (cut.error or "")
    assert whole.otlp is not None


def test_a_re_read_that_stops_early_names_the_time_the_window_becomes_final() -> None:
    clock = _Clock(_ENDED + timedelta(seconds=30))
    settle = SettlePolicy(lag_seconds=30, reread_seconds=60, now=clock.now, sleep=clock.sleep)
    source = _source(_Reads([]), settle=settle)

    list(source.pull())

    final_at = _ENDED + timedelta(seconds=300)
    assert final_at > clock.now()
    assert f"after {final_at.isoformat()}" in (source.young_note or "")


def test_a_window_old_enough_to_be_final_is_read_once_even_when_empty() -> None:
    clock = _Clock(_ENDED + timedelta(seconds=301))
    reader = _Reads([], [_raw("t-1")])
    settle = SettlePolicy(lag_seconds=30, now=clock.now, sleep=clock.sleep)

    assert list(_source(reader, settle=settle).pull()) == []
    assert reader.count == 1
    assert clock.slept == []


def test_a_window_too_recent_to_settle_is_refused() -> None:
    src = _source(
        _FakeReader([_raw()]),
        _cfg(window=_FUTURE),
        SettlePolicy(lag_seconds=300, max_wait_seconds=0),
    )
    with pytest.raises(AgentCoreSettlingLag):
        list(src.pull())
