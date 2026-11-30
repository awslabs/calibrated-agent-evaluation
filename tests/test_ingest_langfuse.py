# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Langfuse-pull tests: every trace is pulled from a source into the destination, and an
unreachable source raises before anything is persisted. Most tests use a source
stand-in that returns already-normalized traces; the pagination tests at the end read through a
real ``LangfuseBackend`` over a stub client that pages like the v3 endpoint."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from _helpers import make_label, parity_sha256
from calibrated_agent_evaluation.backends.base import SourceTrace
from calibrated_agent_evaluation.backends.langfuse import (
    _QUERY_PAGE_SIZE,
    LangfuseBackend,
    LangfuseLike,
)
from calibrated_agent_evaluation.backends.local import LocalBackend
from calibrated_agent_evaluation.ingest import ingest_langfuse
from calibrated_agent_evaluation.normalize import OTelSpans, StrandsSession, normalize
from calibrated_agent_evaluation.schema.errors import BackendError
from calibrated_agent_evaluation.schema.types import Frame, Label, Ownership, Trace
from test_backends_langfuse import StubLangfuseClient

_RAW = Path(__file__).resolve().parent.parent / "fixtures" / "raw"


class _SourceBackend:
    """A Langfuse-source stand-in: ``query`` returns pre-normalized traces (as the backend does)."""

    def __init__(self, traces: list[Trace]) -> None:
        self._traces = list(traces)

    def query(
        self,
        frame: Frame | None = None,
        cell: dict[str, str] | None = None,
        ownership: Ownership | None = None,
    ) -> list[Trace]:
        return list(self._traces)

    def get_trace(self, trace_id: str) -> Trace:  # pragma: no cover - unused by ingest_langfuse
        for trace in self._traces:
            if trace.trace_id == trace_id:
                return trace
        raise BackendError(trace_id)

    def put_trace(self, trace: Trace) -> None:  # pragma: no cover
        self._traces.append(trace)

    def put_score(self, label: Label) -> None:  # pragma: no cover
        raise NotImplementedError

    def get_scores(self, trace_id: str, span_id: str | None = None) -> list[Label]:
        return []

    def retract_score(self, label: Label) -> None:  # pragma: no cover - unused here
        raise NotImplementedError


class _UnreachableSource(_SourceBackend):
    def query(
        self,
        frame: Frame | None = None,
        cell: dict[str, str] | None = None,
        ownership: Ownership | None = None,
    ) -> list[Trace]:
        raise BackendError("langfuse unreachable")


def _fixture_traces() -> list[Trace]:
    strands = StrandsSession(path=_RAW / "strands" / "CLM-4471.otlp.json", trace_id="CLM-4471")
    otel = OTelSpans(path=_RAW / "otel" / "ORD-1002.events.otlp.json", trace_id="ORD-1002")
    return [normalize(strands), normalize(otel)]


def test_a_langfuse_ingest_continues_to_name_each_trace_as_a_langfuse_source(
    tmp_path: Path,
) -> None:
    dest = LocalBackend(root=str(tmp_path / "store"))
    report = ingest_langfuse(_SourceBackend(_fixture_traces()), backend=dest)
    assert report.results
    assert all(r.source.startswith("langfuse:") for r in report.results)


def test_pulls_all_source_traces_into_destination(tmp_path: Path) -> None:
    """Every trace from the source lands in the destination backend."""
    dest = LocalBackend(root=str(tmp_path / "store"))
    report = ingest_langfuse(_SourceBackend(_fixture_traces()), backend=dest)

    assert report.exit_code == 0
    assert report.ingested == 2
    assert {r.trace_id for r in report.results} == {"CLM-4471", "ORD-1002"}
    assert dest.get_trace("CLM-4471").trace_id == "CLM-4471"
    assert dest.get_trace("ORD-1002").trace_id == "ORD-1002"


def test_unreachable_source_raises_before_persisting_anything(tmp_path: Path) -> None:
    """Negative: an unreachable source raises BackendError; the destination stays empty."""
    dest = LocalBackend(root=str(tmp_path / "store"))
    with pytest.raises(BackendError):
        ingest_langfuse(_UnreachableSource([]), backend=dest)
    assert dest.query() == []


def test_dry_run_pulls_but_writes_nothing(tmp_path: Path) -> None:
    """For the pull path: a dry run reports the traces but persists none."""
    dest = LocalBackend(root=str(tmp_path / "store"))
    report = ingest_langfuse(_SourceBackend(_fixture_traces()), backend=dest, dry_run=True)
    assert report.exit_code == 0
    assert report.ingested == 2
    assert dest.query() == []


def test_persists_every_source_trace_without_truncation(tmp_path: Path) -> None:
    """Edge: ingest_langfuse persists EVERY trace the source returns (here 5) — no dropped
    tail. The multi-page walk is covered by the pagination tests below."""
    src_file = _RAW / "strands" / "CLM-4471.otlp.json"
    many = [normalize(StrandsSession(path=src_file, trace_id=f"MANY-{i}")) for i in range(5)]
    dest = LocalBackend(root=str(tmp_path / "store"))
    report = ingest_langfuse(_SourceBackend(many), backend=dest)
    assert report.ingested == 5
    assert {t.trace_id for t in dest.query()} == {f"MANY-{i}" for i in range(5)}


# --- the pull walks a paged source to exhaustion -----------


def _paged_source(client: object) -> LangfuseBackend:
    return LangfuseBackend(cast("LangfuseLike", client))


def _seed(source: LangfuseBackend, n: int) -> list[Trace]:
    src_file = _RAW / "strands" / "CLM-4471.otlp.json"
    seeded = [normalize(StrandsSession(path=src_file, trace_id=f"PAGE-{i}")) for i in range(n)]
    for trace in seeded:
        source.put_trace(trace)
    return seeded


def test_pull_reads_every_page_of_the_source_listing(tmp_path: Path) -> None:
    """A source listing more than two pages lands whole, every trace equal to what was put.

    The source is a real ``LangfuseBackend`` over the stub client whose ``trace.list`` pages the
    way the v3 endpoint does (``page``/``limit``, ``meta.total_pages``).
    """
    source = _paged_source(StubLangfuseClient())
    seeded = _seed(source, _QUERY_PAGE_SIZE * 2 + 3)
    dest = LocalBackend(root=str(tmp_path / "store"))

    report = ingest_langfuse(source, backend=dest)

    assert report.exit_code == 0
    assert report.ingested == len(seeded)
    assert sorted(str(r.trace_id) for r in report.results) == sorted(t.trace_id for t in seeded)
    for trace in seeded:
        assert dest.get_trace(trace.trace_id) == trace


def test_pull_stops_on_an_empty_page_without_dropping_or_repeating(tmp_path: Path) -> None:
    """Edge: a listing with no page count, holding an exact multiple of the page size.

    Without ``meta.total_pages`` the walk only knows it is done when a page comes back short, so it
    must read the empty page after the last full one: every trace once, none twice, none dropped.
    """
    client = StubLangfuseClient()
    paged_list = client.api.trace.list
    pages_read: list[int] = []

    def list_without_meta(*, tags: list[str] | None = None, page: int = 1, limit: int = 50) -> Any:
        pages_read.append(page)
        return SimpleNamespace(data=paged_list(tags=tags, page=page, limit=limit).data)

    client.api.trace.list = list_without_meta  # type: ignore[method-assign]
    source = _paged_source(client)
    seeded = _seed(source, _QUERY_PAGE_SIZE * 2)
    dest = LocalBackend(root=str(tmp_path / "store"))

    report = ingest_langfuse(source, backend=dest)

    assert pages_read == [1, 2, 3]
    assert report.ingested == len(seeded)
    ids = [r.trace_id for r in report.results]
    assert len(ids) == len(set(ids)) == len(seeded)


# --- the labels come with the traces ---------------------------------------------------------


def _labelled_source(n: int = 2) -> tuple[LangfuseBackend, list[Trace], list[Label]]:
    """A Langfuse project the library wrote ``n`` traces into, each with a human and a judge label.

    The human label's expected output holds a whole-number float, which the server hands back as
    an int unless the label envelope keeps it as written.
    """
    client = StubLangfuseClient()
    client.api.projects = SimpleNamespace(  # type: ignore[attr-defined]
        get=lambda: SimpleNamespace(data=[SimpleNamespace(id="proj-1", name="orders")])
    )
    source = _paged_source(client)
    traces = _seed(source, n)
    labels = [
        label
        for trace in traces
        for label in (
            make_label(
                trace_id=trace.trace_id,
                failure_mode="over_refund",
                rater_id="rater-a",
                expected={"action": "refund", "refund_usd": 149.0},
            ),
            make_label(
                trace_id=trace.trace_id,
                kind="llm-judge",
                outcome="PASS",
                critique="the refund follows the policy",
                failure_mode="over_refund",
                rater_id="refund-judge@0a4a0ba1a9c07a97",
            ),
        )
    ]
    for label in labels:
        source.put_score(label)
    return source, traces, labels


def _stored_labels(dest: LocalBackend, traces: list[Trace]) -> list[Label]:
    return [label for trace in traces for label in dest.get_scores(trace.trace_id)]


def test_ingest_from_langfuse_carries_each_traces_labels(tmp_path: Path) -> None:
    source, traces, labels = _labelled_source()
    dest = LocalBackend(root=str(tmp_path / "store"))

    report = ingest_langfuse(source, backend=dest, copy_labels=True)

    assert report.exit_code == 0
    assert (report.ingested, report.labels_copied, report.labels_held) == (2, 4, 0)
    assert [r.labels_copied for r in report.results] == [2, 2]
    # Hashed, not compared with ==, so 149.0 read back as 149 would not pass.
    assert parity_sha256(_stored_labels(dest, traces)) == parity_sha256(labels)


def test_ingesting_the_same_project_again_copies_no_label_twice(tmp_path: Path) -> None:
    source, _, labels = _labelled_source()
    dest = LocalBackend(root=str(tmp_path / "store"))
    ingest_langfuse(source, backend=dest, copy_labels=True)

    again = ingest_langfuse(source, backend=dest, copy_labels=True)

    assert (again.ingested, again.labels_copied, again.labels_held) == (2, 0, 4)
    assert len(dest.all_scores()) == len(labels)


def test_a_dry_run_and_a_refused_trace_copy_no_label(tmp_path: Path) -> None:
    source, traces, _ = _labelled_source()
    dest = LocalBackend(root=str(tmp_path / "store"))
    dry = ingest_langfuse(source, backend=dest, copy_labels=True, dry_run=True)
    assert (dry.copy_labels, dry.labels_copied) == (True, 0)
    assert _stored_labels(dest, traces) == []

    # The destination holds another trace under the first id, so that trace is refused.
    dest.put_trace(traces[0].model_copy(update={"output": {"answer": "a different run"}}))
    report = ingest_langfuse(source, backend=dest, copy_labels=True)
    assert sorted(r.status for r in report.results) == ["ingested", "refused"]
    assert dest.get_scores(traces[0].trace_id) == []
    assert len(dest.get_scores(traces[1].trace_id)) == 2


def test_a_label_read_that_fails_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    source, traces, _ = _labelled_source()
    client = cast("StubLangfuseClient", source._client)  # type: ignore[attr-defined]
    real = client.api.score_v_2.get
    reads: list[str] = []

    def second_read_fails(**kwargs: Any) -> Any:
        reads.append(kwargs["trace_id"])
        if len(reads) == 2:
            raise ConnectionError("connection refused")
        return real(**kwargs)

    client.api.score_v_2.get = second_read_fails  # type: ignore[method-assign]
    dest = LocalBackend(root=str(tmp_path / "store"))

    with pytest.raises(BackendError, match="nothing was ingested") as refused:
        ingest_langfuse(source, backend=dest, copy_labels=True)

    message = str(refused.value)
    assert traces[1].trace_id in message
    assert "connection refused" in message
    assert "run the ingest again" in message
    assert dest.query() == []
    assert dest.all_scores() == []


def _damage_label(source: LangfuseBackend, trace: Trace) -> str:
    """Damage the envelope of ``trace``'s first label score in the source; return the score id."""
    client = cast("StubLangfuseClient", source._client)  # type: ignore[attr-defined]
    stored = client._scores[client.create_trace_id(seed=trace.trace_id)][0]
    stored.metadata["calibrated_agent_evaluation_label"] = "calibrated-agent-evaluation-json:{"
    return str(stored.id)


def test_a_label_whose_score_cannot_be_read_is_named_and_the_rest_still_come_in(
    tmp_path: Path,
) -> None:
    source, traces, labels = _labelled_source()
    score_id = _damage_label(source, traces[0])
    dest = LocalBackend(root=str(tmp_path / "store"))

    report = ingest_langfuse(source, backend=dest, copy_labels=True)

    assert (report.ingested, report.labels_copied, report.labels_held) == (2, 3, 0)
    assert {t.trace_id for t in dest.query()} == {t.trace_id for t in traces}
    assert parity_sha256(_stored_labels(dest, traces)) == parity_sha256(labels[1:])
    [skipped] = report.labels_not_copied
    assert skipped.trace_id == traces[0].trace_id
    assert f"score {score_id} on trace {traces[0].trace_id!r}" in skipped.reason
    assert "is damaged" in skipped.reason
    assert "delete that score in Langfuse" in skipped.reason
    # A label left out is a drop, so the ingest says so in its exit code.
    assert report.exit_code == 1


class _ForeignItemSource(_SourceBackend):
    """A source holding one foreign export, ``refund-run``, and the labels held under it."""

    def __init__(self, labels: list[Label]) -> None:
        super().__init__([])
        self._labels = list(labels)

    def pull(self) -> Any:
        path = _RAW / "otel" / "ORD-1002.events.otlp.json"
        yield SourceTrace(source_id="refund-run", otlp=json.loads(path.read_text(encoding="utf-8")))

    def get_scores(self, trace_id: str, span_id: str | None = None) -> list[Label]:
        return list(self._labels) if trace_id == "refund-run" else []


def _comes_in_as_two_traces(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make each ingested source normalize to two traces, ``<id>/a`` and ``<id>/b``."""
    import calibrated_agent_evaluation.ingest.core as core

    normalize_source = core._normalize_source

    def split(descriptor: Any) -> Any:
        [(trace, recovery, tools)] = normalize_source(descriptor)
        parts = []
        for part in ("a", "b"):
            trace_id = f"{trace.trace_id}/{part}"
            spans = [span.model_copy(update={"trace_id": trace_id}) for span in trace.spans]
            parts.append(
                (trace.model_copy(update={"trace_id": trace_id, "spans": spans}), recovery, tools)
            )
        return parts

    monkeypatch.setattr(core, "_normalize_source", split)


def test_an_item_that_comes_in_as_several_traces_copies_each_label_once_beside_its_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _comes_in_as_two_traces(monkeypatch)
    on_a = make_label(trace_id="refund-run/a")
    on_b = make_label(trace_id="refund-run/b", rater_id="rater-b")
    on_the_item = make_label(trace_id="refund-run", rater_id="rater-c")
    source = _ForeignItemSource([on_a, on_b, on_the_item])
    dest = LocalBackend(root=str(tmp_path / "store"))

    report = ingest_langfuse(source, backend=dest, copy_labels=True)

    counts = [(r.trace_id, r.labels_copied, r.labels_held) for r in report.results]
    assert counts == [("refund-run/a", 1, 0), ("refund-run/b", 1, 0)]
    assert dest.get_scores("refund-run/a") == [on_a]
    assert dest.get_scores("refund-run/b") == [on_b]
    # A label naming none of the stored traces is not written under an id the store lacks.
    assert dest.get_scores("refund-run") == []
    [unmatched] = report.labels_not_copied
    assert unmatched.trace_id == "refund-run"
    assert (
        "none of the traces langfuse:refund-run was stored as (refund-run/a, refund-run/b)"
        in unmatched.reason
    )

    again = ingest_langfuse(source, backend=dest, copy_labels=True)

    held = [(r.trace_id, r.labels_copied, r.labels_held) for r in again.results]
    assert held == [("refund-run/a", 0, 1), ("refund-run/b", 0, 1)]
    assert (again.labels_copied, again.labels_held) == (0, 2)


def test_a_source_that_cannot_read_labels_is_refused_when_asked_to_copy_them(
    tmp_path: Path,
) -> None:
    from calibrated_agent_evaluation.ingest import IngestError

    class _PullOnly:
        def pull(self) -> Any:
            return iter(())

    with pytest.raises(IngestError, match="can't read labels"):
        ingest_langfuse(
            cast("Any", _PullOnly()),
            backend=LocalBackend(root=str(tmp_path / "store")),
            copy_labels=True,
        )


def test_the_from_langfuse_summary_counts_the_labels_it_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import calibrated_agent_evaluation.cli.backends as cli_backends
    from calibrated_agent_evaluation.cli import main

    source, traces, _ = _labelled_source()
    real = cli_backends.backend_from_flag
    monkeypatch.setattr(
        cli_backends,
        "backend_from_flag",
        lambda flag, **kw: source if flag == "langfuse" else real(flag, **kw),
    )
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    root = tmp_path / "root"
    ingest = ["--root", str(root), "ingest", "--from-langfuse", "orders"]

    assert main([*ingest, "--dry-run"]) == 0
    assert "labels are copied on a real run, not on a dry run" in capsys.readouterr().out
    assert main(ingest) == 0
    assert "2 ingested, 0 refused, 0 skipped; 4 label(s) copied" in capsys.readouterr().out
    assert main(ingest) == 0
    assert "; 0 label(s) copied (4 already in the store)" in capsys.readouterr().out
    assert len(_stored_labels(LocalBackend(root=str(root)), traces)) == 4


def test_the_from_langfuse_summary_names_each_label_it_could_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import calibrated_agent_evaluation.cli.backends as cli_backends
    from calibrated_agent_evaluation.cli import main

    source, traces, _ = _labelled_source()
    score_id = _damage_label(source, traces[1])
    real = cli_backends.backend_from_flag
    monkeypatch.setattr(
        cli_backends,
        "backend_from_flag",
        lambda flag, **kw: source if flag == "langfuse" else real(flag, **kw),
    )
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    root = tmp_path / "root"

    assert main(["--root", str(root), "ingest", "--from-langfuse", "orders"]) == 1

    # A failing outcome is reported on stderr.
    out = capsys.readouterr().err
    assert "2 ingested, 0 refused, 0 skipped; 3 label(s) copied, 1 not copied" in out
    assert (
        f"  [label not copied] trace {traces[1].trace_id}: Langfuse score {score_id} on trace "
        f"{traces[1].trace_id!r}: metadata 'calibrated_agent_evaluation_label' is damaged"
    ) in out
