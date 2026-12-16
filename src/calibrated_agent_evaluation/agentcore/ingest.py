# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Orchestrate an AgentCore ingest: traces through the shared pull path, scores as advisory labels.

Vendor-free: this speaks the ``TraceSource`` / ``Trace`` / ``Label`` surface and the destination
backend only, never boto3. The trace half reuses the shared pull orchestration (``ingest_langfuse``
is source-generic); the score half maps evaluator results to advisory labels, each naming its
evaluator as its rater, and persists them with a de-dup so a re-read of results this release
stored adds none twice. A label stored by an earlier release names no rater, so it is another
identity, and a re-read of its results stores a second copy beside it.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from calibrated_agent_evaluation.agentcore.errors import (
    AgentCoreNoPassDirection,
    AgentCoreScoreCategorical,
    AgentCoreScoreIncomplete,
)
from calibrated_agent_evaluation.agentcore.scores import result_to_label
from calibrated_agent_evaluation.backends.base import SourceTrace, TraceSource
from calibrated_agent_evaluation.ingest import ingest_langfuse
from calibrated_agent_evaluation.ingest.core import IngestReport
from calibrated_agent_evaluation.schema.serde import label_identity

if TYPE_CHECKING:
    from calibrated_agent_evaluation.backends.base import TraceStoreBackend
    from calibrated_agent_evaluation.schema.types import Frame

logger = logging.getLogger(__name__)


@runtime_checkable
class AgentCoreReadSource(TraceSource, Protocol):
    """A :class:`TraceSource` that also reads evaluator scores and records mixed-session re-keys.

    What :func:`ingest_agentcore` needs; ``AgentCoreTraceSource`` satisfies it, and so does a test
    double, since it is structural.
    """

    rekeyed: list[tuple[str, str]]

    def read_scores(self) -> Iterator[dict[str, Any]]:
        """Yield the source's evaluator-result records (empty when none/unrequested)."""
        ...


@dataclass(frozen=True)
class ScoreCounts:
    """What a score ingest did with the evaluator results it read.

    Attributes:
        stored: Labels stored.
        already_stored: Results whose label the store already held, so nothing was added.
        dropped: Results for a trace this pull did not ingest (another runtime's, or a refused
            trace).
        failed: Results that could not be mapped to a label: no verdict, or an evaluator with no
            pass direction.
        categorical: Results with a label and no value, as a categorical rating scale gives:
            nothing says which label is a pass, so none was stored.
        unaddressable: Results that name a session and no trace, when this pull stored more than
            one trace (turn) of that session: a session verdict scores the whole conversation,
            and no one turn is the trace it scored, so none was stored.
    """

    stored: int = 0
    already_stored: int = 0
    dropped: int = 0
    failed: int = 0
    categorical: int = 0
    unaddressable: int = 0


@dataclass(frozen=True)
class AgentCoreIngestReport(IngestReport):
    """An :class:`IngestReport` with what the score ingest did, when scores were read."""

    scores: ScoreCounts | None = None


def ingest_agentcore(
    source: AgentCoreReadSource,
    *,
    backend: TraceStoreBackend,
    dry_run: bool = False,
    require_owned: bool = False,
    with_scores: bool = False,
    frame: Frame | None = None,
) -> AgentCoreIngestReport:
    """Pull AgentCore traces into ``backend``; optionally read evaluator scores as advisory labels.

    The traces go through the same gate and report as any pulled source. A mixed-session trace the
    source re-keyed (stored under its own id, with its runtime session) is noted on its result.
    When ``with_scores`` is set, evaluator results are mapped to advisory ``llm-judge`` labels and
    persisted, each naming its evaluator as its ``rater_id``, skipping any whose identity is
    already stored, so re-reading results this release stored adds none twice. A label an earlier
    release stored has no ``rater_id``, so it is not the same identity, and re-reading its results
    into the same store adds a second label for each. ``frame`` stamps every pulled trace with that
    sampling frame, as :func:`~calibrated_agent_evaluation.ingest.ingest_langfuse` does.

    Everything is read before anything is written: the traces (after the window settles), then
    the scores, then the writes. A score read that fails raises with the store untouched, rather
    than after the traces and some labels were written. With scores, the report's ``scores``
    counts what was stored, already stored, dropped, failed and unaddressable; none of them fails
    the ingest.
    """
    pulled = list(source.pull())
    scores = list(source.read_scores()) if with_scores and not dry_run else []
    report = ingest_langfuse(
        _Pulled(pulled),
        backend=backend,
        dry_run=dry_run,
        require_owned=require_owned,
        source_kind="agentcore",
        frame=frame,
    )
    report = _note_rekeys(report, dict(source.rekeyed))
    counts: ScoreCounts | None = None
    if with_scores and not dry_run:
        ingested_ids = {
            r.trace_id for r in report.results if r.status == "ingested" and r.trace_id is not None
        }
        counts = _ingest_scores(
            scores,
            backend=backend,
            ingested_ids=ingested_ids,
            turns=_turns_by_session(pulled, ingested_ids),
        )
    return AgentCoreIngestReport(
        results=report.results, dry_run=report.dry_run, sample=report.sample, scores=counts
    )


class _Pulled:
    """A :class:`TraceSource` over traces already pulled, so the writes can follow every read."""

    def __init__(self, pulled: list[SourceTrace]) -> None:
        self._pulled = pulled

    def pull(self) -> Iterator[SourceTrace]:
        """The traces as they were pulled."""
        yield from self._pulled


def _note_rekeys(report: IngestReport, rekeyed: dict[str, str]) -> IngestReport:
    """Record on each re-keyed trace's result the runtime session it was stored with."""
    if not rekeyed:
        return report
    results = [
        dataclasses.replace(
            r,
            reason=(
                f"mixed-session trace re-keyed to runtime session {rekeyed[r.trace_id]!r}, "
                "stored under its own trace id"
            ),
        )
        if r.trace_id in rekeyed and r.status == "ingested"
        else r
        for r in report.results
    ]
    return dataclasses.replace(report, results=results)


def _turns_by_session(
    pulled: list[SourceTrace], ingested_ids: set[str]
) -> dict[str, tuple[str, ...]]:
    """Per session, the traces of it this pull stored: one per turn of a multi-turn session."""
    turns: dict[str, list[str]] = {}
    for item in pulled:
        trace_id = item.trace.trace_id if item.trace is not None else item.source_id
        session = item.trace.session_id if item.trace is not None else item.session_id
        if session and trace_id in ingested_ids:
            turns.setdefault(session, []).append(trace_id)
    return {session: tuple(sorted(set(ids))) for session, ids in turns.items()}


def _evaluator_rater(result: dict[str, Any]) -> str | None:
    """The rater an evaluator result names: its evaluator's ARN, else its name; ``None`` if none."""
    for key in ("evaluatorArn", "evaluatorId", "evaluatorName"):
        value = result.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _ingest_scores(
    results: list[dict[str, Any]],
    *,
    backend: TraceStoreBackend,
    ingested_ids: set[str],
    turns: dict[str, tuple[str, ...]],
) -> ScoreCounts:
    """Persist advisory labels for the evaluator results that belong to this pull's traces.

    A result is stored only when it addresses a trace that actually ingested in THIS pull; a result
    for any other trace (another runtime's evaluation that shared the window, or a trace that was
    refused) is dropped rather than written against an id that is not in the store. Every trace,
    re-keyed or not, is stored under its own id, so a result naming a trace id is filed under it.
    A result naming only a session is filed, as an Evaluate result naming only its call's session
    is, under the one trace of that session: ``turns`` gives each session's traces in this pull.
    When the pull stored several turns of the session, the verdict scored the whole conversation
    and no one turn is the trace it scored, so it is counted as unaddressable rather than filed
    under a guess or once per turn. A result that cannot be mapped to a label is collected and
    reported, never raised, so one bad record does not abort the pass after partial writes; an
    already-stored identity is skipped, so a re-read of results stored with their evaluator as
    rater adds none twice (one stored before labels named their rater is another identity, and is
    stored again).
    """
    stored = already = dropped = failed = categorical = unaddressable = 0
    seen: dict[str, set[str]] = {}
    for result in results:
        context = result.setdefault("context", {})
        span_context = context.setdefault("spanContext", {})
        named_trace = span_context.get("traceId")
        named_session = span_context.get("sessionId")
        final_id: str | None = None
        if isinstance(named_trace, str) and named_trace:
            final_id = named_trace
        elif isinstance(named_session, str) and named_session:
            of_session = turns.get(named_session, ())
            if len(of_session) > 1:
                unaddressable += 1
                continue
            # No trace of this pull carries the session: the id can still be a stored trace's.
            final_id = of_session[0] if of_session else named_session
        if final_id not in ingested_ids:
            dropped += 1
            continue
        # Attach the label to the id the trace is stored under.
        span_context["traceId"] = final_id
        try:
            label = result_to_label(result)
        except AgentCoreScoreCategorical:
            categorical += 1
            continue
        except (AgentCoreScoreIncomplete, AgentCoreNoPassDirection):
            failed += 1
            continue
        # Name the evaluator that gave the verdict, so two evaluators on one trace read as two
        # raters. Set here rather than in result_to_label, which other readers of results share.
        label = label.model_copy(update={"rater_id": _evaluator_rater(result)})
        known = seen.get(label.trace_id)
        if known is None:
            known = {label_identity(existing) for existing in backend.get_scores(label.trace_id)}
            seen[label.trace_id] = known
        identity = label_identity(label)
        if identity in known:
            already += 1
            continue
        backend.put_score(label)
        known.add(identity)
        stored += 1
    logger.info("stored %d advisory AgentCore evaluator label(s)", stored)
    if dropped:
        logger.info(
            "dropped %d evaluator result(s) not addressed to a trace ingested in this pull", dropped
        )
    if failed:
        logger.warning("skipped %d evaluator result(s) that could not be mapped to a label", failed)
    if categorical:
        logger.warning(
            "skipped %d evaluator result(s) with a label and no value, as a categorical rating "
            "scale gives: nothing says which label is a pass, so none was stored as PASS or FAIL",
            categorical,
        )
    if unaddressable:
        logger.warning(
            "skipped %d evaluator result(s) that name a session and no trace, for a session this "
            "pull stored several turns of: a session verdict scores the whole conversation, so "
            "none was stored on one turn or on each",
            unaddressable,
        )
    return ScoreCounts(
        stored=stored,
        already_stored=already,
        dropped=dropped,
        failed=failed,
        categorical=categorical,
        unaddressable=unaddressable,
    )
