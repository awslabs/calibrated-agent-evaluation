# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read one AgentCore Runtime run's span tree by id — the live ``RunSpanReader`` the executor uses.

The AgentCore Runtime executor invokes an agent and, before stopping the run's session, asks this
reader for that one run's span tree. Unlike the window ingest (which reads a time window of a
runtime's traces and yields them for the shared ingest path to normalize), this reader looks the
run up by the ids the executor generated for it and returns the normalized ``Span`` tree directly,
or raises a typed :class:`~calibrated_agent_evaluation.agentcore.errors.AgentCoreError` rather than
return a partial or empty result.

It is a by-id sibling of the window readers and reuses them: the window-ingest AWS drivers
(``run_omni_query`` and the row decoders, and on the Logs Insights path the span-group reads of
:mod:`~calibrated_agent_evaluation.agentcore.span_groups`, which read ``aws/spans`` and the
runtime's own group ``/aws/bedrock-agentcore/runtimes/<runtime id>-<qualifier>``), the
``adot_to_otlp`` content
re-home, and the window ingest's own normalization seam (write the assembled OTLP to a temporary
``.otlp.json`` and run it through ``detect_source`` → ``normalize``, which detects the Strands
grammar and keys every span to the Calibrated Agent Evaluation trace id). The net-new code is the
by-id query, the short settle-poll, and the whole-tree-or-raise orchestration the contract requires.
On the Logs Insights path each poll also reads the run's records straight from the log store with
``FilterLogEvents`` (unbilled), and a read the index has not caught up with is polled again.

Billed calls: only ``cloudwatchomni:StartTelemetryQuery`` is billed, so the Logs Insights path
(the default) spends none of the budget. On the Omni path one read issues two
``StartTelemetryQuery`` calls (spans + content) per poll, so an upper bound for one
``read_spans`` is ``2 * (ceil(settle_deadline_seconds / poll_interval_seconds) + 1)``, which is 62
with the defaults (300s, every 10s; :func:`most_billed_calls_per_read`); a budget on the injected
clients covers the invocations, retries and this read together. The deadline bounds when a new
poll may start, not total wall time: a single Logs Insights or Omni query can itself take a while
to complete.
"""

from __future__ import annotations

import json
import math
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

from calibrated_agent_evaluation._errors import CalibratedAgentEvaluationDataError
from calibrated_agent_evaluation.agentcore.adot import adot_to_otlp, agent_spans_missing
from calibrated_agent_evaluation.agentcore.errors import (
    AgentCoreContentMissing,
    AgentCoreError,
    AgentCoreLogGroupMissing,
    AgentCoreMixedSession,
    AgentCoreSettlingLag,
)
from calibrated_agent_evaluation.agentcore.readers import (
    decode_content_row,
    decode_span_row,
    require_otel_trace_id,
    run_omni_query,
)
from calibrated_agent_evaluation.agentcore.sources import AgentCoreSourceConfig, TimeWindow
from calibrated_agent_evaluation.agentcore.span_groups import (
    SHARED_SPANS_GROUP,
    read_span_groups,
    read_span_groups_from_store,
    runtime_log_group_for_arn,
)
from calibrated_agent_evaluation.ingest.detect import detect_source
from calibrated_agent_evaluation.normalize import normalize

if TYPE_CHECKING:
    from calibrated_agent_evaluation.agentcore.run_spans import RunSpanQuery
    from calibrated_agent_evaluation.agentcore.session import AwsClients
    from calibrated_agent_evaluation.schema.types import Span

_OMNI_SERVICE = "cloudwatchomni"
_LOGS_SERVICE = "logs"
# Measured live: a run's spans land within about ten seconds, but its content records can trail
# them in the Logs Insights index for minutes (156s from invoke to a whole tree on the Logs Insights
# path). The default leaves room for that, and polls every ten seconds so a billed Omni read stays
# within a small bound.
_DEFAULT_SETTLE_DEADLINE_SECONDS = 300.0
_DEFAULT_POLL_INTERVAL_SECONDS = 10.0
# Slack added to each side of the invocation window (see read_spans).
_WINDOW_SLACK_SECONDS = 60
# Each Omni poll is two StartTelemetryQuery calls: the spans, then the content.
_OMNI_QUERIES_PER_POLL = 2


def most_billed_calls_per_read(
    *,
    use_omni: bool,
    settle_deadline_seconds: float = _DEFAULT_SETTLE_DEADLINE_SECONDS,
    poll_interval_seconds: float = _DEFAULT_POLL_INTERVAL_SECONDS,
) -> int:
    """The most billed calls one :meth:`AgentCoreSpanReader.read_spans` makes on its path.

    The Logs Insights path makes none. The Omni path makes two ``StartTelemetryQuery`` calls per
    poll, and polls at most ``ceil(settle_deadline_seconds / poll_interval_seconds) + 1`` times, so
    the bound is 62 with the defaults (300 s, every 10 s).

    Args:
        use_omni: Whether the reader reads through CloudWatch Omni.
        settle_deadline_seconds: The reader's settle deadline.
        poll_interval_seconds: The reader's poll interval.
    """
    if not use_omni:
        return 0
    polls = math.ceil(settle_deadline_seconds / poll_interval_seconds) + 1
    return _OMNI_QUERIES_PER_POLL * polls


def _require_w3c(trace_id: str) -> str:
    """The run's 32-hex W3C trace id, lowercased, or a refusal.

    Validated before it reaches either query (Omni SQL has no bind parameters), through the same
    validator the Logs Insights filter uses.
    """
    return require_otel_trace_id(trace_id)


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _session_id(span: dict[str, Any]) -> str | None:
    """The ``session.id`` attribute of a decoded span (attributes are a dict in these records)."""
    value = _mapping(span.get("attributes")).get("session.id")
    return value if isinstance(value, str) and value else None


class _NoAgentTree(AgentCoreError):
    """A stable read whose spans form no agent span tree (only the runtime's HTTP span, so far)."""


class _IndexBehindStore(AgentCoreSettlingLag):
    """A Logs Insights read missing records the log store already holds for the run."""

    def __init__(self, index: tuple[int, int], store: tuple[int, int]) -> None:
        super().__init__(
            f"the Logs Insights index held {index[0]} of the {store[0]} spans and {index[1]} of "
            f"the {store[1]} content records the log store holds for the run"
        )
        self.index = index
        self.store = store


def _span_ids(spans: list[dict[str, Any]]) -> set[str]:
    return {s["spanId"] for s in spans if isinstance(s.get("spanId"), str)}


def _refuse_half_joined(tree: list[Span], w3c: str) -> None:
    """Refuse a completed agent span whose content came back with its input or output missing.

    ``adot_to_otlp`` refuses an agent span with no content at all, but one that got its input and
    not its output passes it: that is what a read returned live when the agent's final answer was
    not yet in the Logs Insights index. An errored agent can legitimately end without an answer,
    so it is returned for error analysis rather than refused.
    """
    for span in tree:
        if span.status != "completed":
            continue
        missing = [
            half for half, value in (("input", span.input), ("output", span.output)) if not value
        ]
        if missing:
            raise AgentCoreContentMissing(
                f"span {span.span_id!r} of run {w3c!r} completed but came back without its "
                f"{' and '.join(missing)}; its content records were not all readable, so the tree "
                "is refused rather than returned half joined. Retry once the telemetry settles"
            )


def _omni_spans_sql(window: TimeWindow, w3c_trace_id: str) -> str:
    # By-id: filter on the run's trace id, not a runtime's service.name. The id is 32-hex-validated
    # and the window bounds are ISO-8601-validated (TimeWindow), so neither can carry a quote; Omni
    # StartTelemetryQuery takes a query string with no bind-parameter facility.
    return (
        "SELECT traceId, spanId, parentSpanId, name, "  # noqa: S608
        "attributes['session.id'] AS session_id, `@message` "
        "FROM traces.default "
        f"WHERE `@timestamp` >= to_timestamp('{window.start}') "
        f"AND `@timestamp` < to_timestamp('{window.end}') "
        f"AND traceId = '{w3c_trace_id}'"
    )


def _omni_content_sql(window: TimeWindow, w3c_trace_id: str) -> str:
    return (
        "SELECT traceId, spanId, `@message` "  # noqa: S608 - inputs validated (see _omni_spans_sql)
        "FROM logs.default "
        f"WHERE `@timestamp` >= to_timestamp('{window.start}') "
        f"AND `@timestamp` < to_timestamp('{window.end}') "
        "AND `@logStream` = 'otel-rt-logs' "
        f"AND traceId = '{w3c_trace_id}'"
    )


class AgentCoreSpanReader:
    """Reads one AgentCore Runtime run's span tree by id, satisfying the executor's reader contract.

    Built from the same :class:`~calibrated_agent_evaluation.agentcore.session.AwsClients` as the
    executor, so its billed reads count against the shared budget and a guard's refusal (for example
    :class:`~calibrated_agent_evaluation.agentcore.errors.BilledCallBudgetExceeded`) propagates to
    the caller. The read path is Logs Insights by default, or CloudWatch Omni when
    ``use_omni=True`` (Omni needs no domain, so the path is an explicit flag, as in the window
    ingest). The Logs Insights path reads ``aws/spans`` and the runtime's own log group, named from
    the query's ``runtime_arn`` and ``qualifier``, and merges them, since a run's spans are in one,
    the other or both by the runtime's telemetry layout. It needs ``logs:StartQuery``,
    ``logs:GetQueryResults`` and ``logs:FilterLogEvents`` on both groups.
    """

    def __init__(
        self,
        clients: AwsClients,
        *,
        use_omni: bool = False,
        settle_deadline_seconds: float = _DEFAULT_SETTLE_DEADLINE_SECONDS,
        poll_interval_seconds: float = _DEFAULT_POLL_INTERVAL_SECONDS,
    ) -> None:
        # A zero interval would issue billed Omni queries back to back, and a deadline shorter than
        # one interval can never see the two equal polls a whole tree needs.
        if poll_interval_seconds <= 0 or settle_deadline_seconds < poll_interval_seconds:
            raise AgentCoreError(
                f"poll_interval_seconds must be > 0 and settle_deadline_seconds at least that long "
                f"(got {poll_interval_seconds:g}s and {settle_deadline_seconds:g}s)"
            )
        self._clients = clients
        self._use_omni = use_omni
        self._settle_deadline_seconds = settle_deadline_seconds
        self._poll_interval_seconds = poll_interval_seconds

    def read_spans(self, query: RunSpanQuery) -> list[Span]:
        """The run's whole normalized span tree, every span keyed to ``query.trace_id``.

        Polls the by-id read until a stable read (the same span count and content-record count on
        two polls in a row) assembles into a whole tree. On the Logs Insights path a read counts
        only when it holds the same spans and as many content records as the log store already
        holds for the run, since the index serves a run's records in batches minutes apart and
        two equal reads can both be missing one. A stable read that is not yet whole (no
        agent span tree yet, an agent with no content, or a completed agent missing its input or
        output) is polled again; at the deadline the reader raises that refusal
        (:class:`~calibrated_agent_evaluation.agentcore.errors.AgentCoreContentMissing`, or an
        ``AgentCoreError`` naming that no agent tree formed). A run that never appears, or is still
        changing at the deadline, raises :class:`AgentCoreSettlingLag`. A run carrying more than one
        session id raises :class:`AgentCoreMixedSession`. An errored agent span may lack its answer.
        A partial or truncated read raises its typed error (from the reused drivers). Never returns
        a partial or empty list.
        """
        w3c = _require_w3c(query.w3c_trace_id)
        # Pad the invocation window: a record stamped at or just after the client-observed end, or
        # clock skew between client and AWS, would otherwise be missed on every poll. The queries
        # filter on the 32-hex trace id, so a wider window cannot pull in another run.
        slack = timedelta(seconds=_WINDOW_SLACK_SECONDS)
        try:
            started = datetime.fromisoformat(query.started_at)
            ended = datetime.fromisoformat(query.ended_at)
        except (TypeError, ValueError) as exc:
            raise AgentCoreError(
                f"run {query.trace_id!r} has an invocation time that is not ISO-8601 "
                f"(started_at={query.started_at!r}, ended_at={query.ended_at!r})"
            ) from exc
        window = TimeWindow(start=(started - slack).isoformat(), end=(ended + slack).isoformat())
        # The runtime's own group, named from the run's runtime and endpoint: under unified
        # telemetry the run's spans are only there. A malformed ARN is refused before any read.
        runtime_group = runtime_log_group_for_arn(query.runtime_arn, query.qualifier)
        config = AgentCoreSourceConfig(
            runtime=query.runtime_arn.rsplit("/", 1)[-1],
            window=window,
            omni=self._use_omni,
            log_group=runtime_group,
        )
        deadline = time.monotonic() + self._settle_deadline_seconds
        previous: tuple[int, int] | None = None
        while True:
            try:
                spans, content, sessions = self._read_once(config, w3c)
            except AgentCoreLogGroupMissing as gone:
                # The endpoint's group is created as its runtime first writes to it, so a run on a
                # new endpoint can find none at first; one still missing at the deadline names
                # the qualifier, since the group is named from it.
                if time.monotonic() >= deadline:
                    raise AgentCoreLogGroupMissing(
                        gone.group,
                        reason=(
                            f"run {w3c!r} was invoked on qualifier {query.qualifier!r} of runtime "
                            f"{query.runtime_arn}, and that endpoint's log group {gone.group} did "
                            f"not exist within {self._settle_deadline_seconds:g}s, so the run's "
                            "spans could not be read from it"
                        ),
                        next_step=(
                            "check that the qualifier names an endpoint the runtime has (`aws "
                            "bedrock-agentcore-control list-agent-runtime-endpoints "
                            "--agent-runtime-id <runtime id>` lists them), that the invocation "
                            "reached it, and that --region is the runtime's region"
                        ),
                    ) from gone
                previous = None
                time.sleep(self._poll_interval_seconds)
                continue
            except _IndexBehindStore as behind:
                # Two equal index reads can both miss a batch the index has not served yet, so a
                # read the store contradicts never counts toward the two in a row.
                if time.monotonic() >= deadline:
                    raise AgentCoreSettlingLag(
                        f"run {w3c!r} was still being indexed at the "
                        f"{self._settle_deadline_seconds:g}s deadline: {behind}. Returning it now "
                        "would hand back a partial tree. Refused; retry with a longer settle "
                        "deadline"
                    ) from behind
                previous = None
                time.sleep(self._poll_interval_seconds)
                continue
            # The content records lag the spans in the Logs Insights index (observed live: the spans
            # had settled while an agent's final answer was not yet readable), so the tree has
            # stopped arriving only when both counts hold between two polls.
            signature = (len(spans), len(content))
            not_settled: AgentCoreError | None = None
            if spans and signature == previous:
                if len(sessions) > 1:
                    raise AgentCoreMixedSession(
                        f"run {query.trace_id!r} (w3c {w3c!r}) carries {len(sessions)} session ids "
                        f"({', '.join(sorted(sessions))}); a single invocation carries one "
                        "session, so the tree is ambiguous and is refused rather than fused"
                    )
                try:
                    return self._assemble(spans, content, query.trace_id, w3c)
                except (AgentCoreContentMissing, _NoAgentTree) as exc:
                    # Stable but not yet readable as a whole tree: content still lagging in the
                    # index, or the agent spans not landed yet. Poll again; refuse at the deadline.
                    not_settled = exc
            if time.monotonic() >= deadline:
                if not_settled is not None:
                    raise not_settled
                if not spans:
                    raise AgentCoreSettlingLag(self._no_spans(w3c, config))
                raise AgentCoreSettlingLag(
                    f"run {w3c!r} was still changing at the {self._settle_deadline_seconds:g}s "
                    f"deadline ({len(spans)} spans, {len(content)} content records on the last "
                    "poll); returning it now could hand back a partial tree. Refused; retry with a "
                    "longer settle deadline"
                )
            previous = signature
            time.sleep(self._poll_interval_seconds)

    def _no_spans(self, w3c: str, config: AgentCoreSourceConfig) -> str:
        """The refusal for a run none of whose spans was read, naming where it looked."""
        where = (
            "CloudWatch Omni's traces.default"
            if self._use_omni
            else f"{SHARED_SPANS_GROUP} or {config.log_group}"
        )
        return (
            f"no spans for run {w3c!r} in {where} within {self._settle_deadline_seconds:g}s. "
            "Check that the invocation's trace context was sampled: a traceparent without the 01 "
            "sampled flag makes the runtime record no agent spans, even though its content logs "
            "still land. Under unified telemetry, the runtime's spans go to the spans stream of "
            "its own log group for the endpoint invoked, so check that the run's qualifier names "
            "that endpoint. Otherwise the telemetry has not settled yet. Refused rather than "
            "returned empty"
        )

    def _assemble(
        self, spans: list[dict[str, Any]], content: list[dict[str, Any]], trace_id: str, w3c: str
    ) -> list[Span]:
        """Join, normalize and check one stable read; raise when it is not yet a whole tree."""
        if agent_spans_missing(spans):
            # Only the runtime's HTTP span, or model and tool spans, so far: no agent roots a tree.
            raise _NoAgentTree(
                f"run {trace_id!r} (w3c {w3c!r}) has no agent span yet ({len(spans)} span(s) "
                "read), so its spans form no agent span tree. Refused rather than returned as an "
                "empty list"
            )
        otlp = adot_to_otlp(spans, content)
        tree = self._normalize(otlp, trace_id)
        if not tree:
            # Raw spans that normalize to no agent span tree (only the runtime's HTTP span so far,
            # or a short-circuited run) degrade to a probed trace; never hand back an empty list.
            raise _NoAgentTree(
                f"run {trace_id!r} (w3c {w3c!r}) normalized to no agent span tree; its spans did "
                "not form an owned trace (agent spans not landed, or a short-circuited run). "
                "Refused rather than returned as an empty list"
            )
        _refuse_half_joined(tree, w3c)
        return tree

    def _read_once(
        self, config: AgentCoreSourceConfig, w3c: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
        """One by-id read of the run's spans + content, through the configured path."""
        if self._use_omni:
            return self._read_omni(config, w3c)
        return self._read_logs_insights(config, w3c)

    def _read_omni(
        self, config: AgentCoreSourceConfig, w3c: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
        client = self._clients.client(_OMNI_SERVICE)
        span_rows, _ = run_omni_query(client, _omni_spans_sql(config.window, w3c))
        content_rows, _ = run_omni_query(client, _omni_content_sql(config.window, w3c))
        sessions = {
            row["session_id"]
            for row in span_rows
            if isinstance(row.get("session_id"), str) and row["session_id"]
        }
        spans = [decode_span_row(row) for row in span_rows]
        content = [decode_content_row(row) for row in content_rows]
        return spans, content, sessions

    def _read_logs_insights(
        self, config: AgentCoreSourceConfig, w3c: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
        client = self._clients.client(_LOGS_SERVICE)
        runtime_group = config.log_group
        if runtime_group is None:  # read_spans always names it; a direct caller must too
            raise AgentCoreError("a run's Logs Insights read needs the runtime's own log group")
        # Every query filters to this run inside Logs Insights, so the shared aws/spans group is
        # read for one trace, not every runtime's spans in the window. The run's spans are in
        # aws/spans (split telemetry), in the runtime's own group (unified), or in both (a run that
        # calls a Gateway, whose spans stay in aws/spans); the reads merge them. The content read
        # runs without the window ingest's empty-read cross-check: inside a poll, an index that
        # has not caught up is a reason to poll again, not an error.
        index = read_span_groups(client, runtime_group, config, trace_id=w3c)
        sessions = {sid for span in index.spans if (sid := _session_id(span)) is not None}
        # The log store has a run's records seconds after it ends; the index serves them in batches
        # minutes apart (observed live: 9 of 25 spans for two polls in a row while the store held
        # all 25), so the index read is only trusted once it matches the store.
        store = read_span_groups_from_store(client, runtime_group, config, w3c)
        if _span_ids(index.spans) != _span_ids(store.spans) or len(index.content) != len(
            store.content
        ):
            raise _IndexBehindStore(
                (len(index.spans), len(index.content)), (len(store.spans), len(store.content))
            )
        return index.spans, index.content, sessions

    def _normalize(self, otlp: dict[str, Any], trace_id: str) -> list[Span]:
        """Normalize the assembled OTLP through the window ingest's seam, keyed to the trace id.

        The temporary file, source detection and normalization can fail outside the AgentCore
        error family (a filesystem error, an ingest or normalization refusal); each is wrapped so
        ``read_spans`` only ever raises an ``AgentCoreError``.
        """
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "run.otlp.json"
                path.write_text(json.dumps(otlp), encoding="utf-8")
                source = detect_source(path, trace_id=trace_id, frame="production-representative")
                trace = normalize(source)
        except (OSError, CalibratedAgentEvaluationDataError) as exc:
            raise AgentCoreError(
                f"could not normalize run {trace_id!r} into a span tree: {type(exc).__name__}"
            ) from exc
        return list(trace.spans)
