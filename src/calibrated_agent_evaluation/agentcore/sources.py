# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The AgentCore trace source and its configuration.

Read-only: the source pulls AgentCore telemetry from AWS and yields it as canonical OTLP-JSON for
the shared ingest path to normalize. It never writes to AWS. The configuration types are
vendor-free (plain ISO-8601 strings and flags); the source itself (added with the story tasks)
reads through the ``calibrated_agent_evaluation.agentcore`` AWS clients.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

from pydantic import ConfigDict, field_validator, model_validator

from calibrated_agent_evaluation._model import CalibratedAgentEvaluationModel
from calibrated_agent_evaluation.agentcore.adot import adot_to_otlp, agent_spans_missing
from calibrated_agent_evaluation.agentcore.errors import (
    AgentCoreContentMissing,
    AgentCoreCountShortfall,
    AgentCoreError,
    AgentCoreIndexingTooLow,
    AgentCoreMixedSession,
    AgentCorePartialResult,
    AgentCoreTruncatedResult,
)
from calibrated_agent_evaluation.backends.base import SourceTrace

if TYPE_CHECKING:
    from calibrated_agent_evaluation.agentcore.settle import SettlePolicy

logger = logging.getLogger(__name__)


class TimeWindow(CalibratedAgentEvaluationModel):
    """The read window, as timezone-aware ISO-8601 bounds.

    Timezone-aware is required: a naive bound compared against AWS timestamps silently shifts the
    window by the local offset, so a naive value is refused rather than coerced.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    invalid_error: ClassVar[type[Exception]] = AgentCoreError

    start: str
    end: str

    @field_validator("start", "end")
    @classmethod
    def _tz_aware_iso(cls, value: str) -> str:
        try:
            parsed = datetime.fromisoformat(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{value!r} is not ISO-8601") from exc
        if parsed.utcoffset() is None:
            raise ValueError(f"{value!r} has no timezone; window bounds must be tz-aware")
        return value

    @model_validator(mode="after")
    def _start_before_end(self) -> TimeWindow:
        # Swapped --since/--until would otherwise read an empty window and report "0 ingested"
        # with no error, which reads as "nothing happened" rather than "you asked for nothing".
        # Raise the family's typed error directly: a ``mode="after"`` validator's ``ValueError``
        # escapes as a raw pydantic ``ValidationError`` (the base's wrap only catches field-level
        # failures), so the typed error keeps the same surface as the field validators above.
        if datetime.fromisoformat(self.start) >= datetime.fromisoformat(self.end):
            raise AgentCoreError(
                f"window start {self.start!r} is not before end {self.end!r}; "
                "check the order of --since and --until"
            )
        return self


class AgentCoreSourceConfig(CalibratedAgentEvaluationModel):
    """What to read, resolved from the CLI flags.

    ``omni`` selects the CloudWatch Omni SQL path; otherwise spans are read from Logs Insights.
    (Omni queries need no domain — verified live — so this is a plain flag, not a domain name:
    a domain value would only pick the path while never reaching a call, so a typo would read the
    default silently.) ``rekey_sessions`` opts into collapsing a mixed-session trace to the runtime
    session id. ``with_scores`` additionally reads AgentCore evaluator results as advisory labels.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    invalid_error: ClassVar[type[Exception]] = AgentCoreError

    runtime: str
    window: TimeWindow
    omni: bool = False
    rekey_sessions: bool = False
    with_scores: bool = False
    # The runtime's own log group (/aws/bedrock-agentcore/runtimes/<runtime id>-<endpoint>), for a
    # caller that knows the runtime; ``None`` finds it from ``runtime`` (see span_groups).
    log_group: str | None = None
    # How long a run can last: a window read reaches this far back before its start, so a run that
    # ended in the window is read whole. ``None`` reads it from the environment (max_run_seconds).
    max_run_seconds: float | None = None

    @field_validator("max_run_seconds")
    @classmethod
    def _positive_run(cls, value: float | None) -> float | None:
        if value is not None and not value > 0:
            raise ValueError(f"max_run_seconds must be a positive number of seconds, got {value!r}")
        return value

    def run_lookback_seconds(self) -> float:
        """How far before the window's start a read reaches: ``max_run_seconds``, or the env's."""
        return self.max_run_seconds if self.max_run_seconds is not None else max_run_seconds()

    def scores_window(self, now: datetime | None = None) -> ScoresWindow:
        """The window evaluator results for this window's traces are read over.

        From ``--since`` to ``--until`` plus how long results can trail their traces
        (:func:`score_wait_seconds`: an online evaluation scores a session once it has been idle
        for its session timeout, and its result takes a settle lag to land), never past ``now``.
        """
        current = now or datetime.now(tz=UTC)
        until = datetime.fromisoformat(self.window.end)
        lands_by = until + timedelta(seconds=score_wait_seconds())
        end = max(min(lands_by, current), until)
        return ScoresWindow(
            window=TimeWindow(start=self.window.start, end=end.isoformat()),
            still_landing_until=lands_by.isoformat() if lands_by > end else None,
        )

    @field_validator("log_group")
    @classmethod
    def _runtime_group(cls, value: str | None) -> str | None:
        from calibrated_agent_evaluation.agentcore.span_groups import is_runtime_log_group

        if value is not None and not is_runtime_log_group(value):
            raise ValueError(
                f"log group {value!r} is not a runtime's own log group "
                "(/aws/bedrock-agentcore/runtimes/<runtime id>-<endpoint>)"
            )
        return value

    @field_validator("runtime")
    @classmethod
    def _safe_runtime_name(cls, value: str) -> str:
        # The runtime name is interpolated into the Omni SQL (which has no bind parameters), so it
        # is restricted to the AgentCore runtime-name charset; a name with a quote or space cannot
        # reach the query and is refused here, closing the only free interpolation in the builder.
        if not value or any(c not in _RUNTIME_NAME_CHARS for c in value):
            raise ValueError(
                f"runtime name {value!r} must be non-empty and use only letters, digits, "
                "'.', '_' or '-'"
            )
        return value

    @property
    def uses_omni(self) -> bool:
        """Whether this config reads through the Omni SQL path."""
        return self.omni


# --- read-path helpers: pure, response-shaped, directly testable ---------------------------


@dataclass(frozen=True)
class ScoresWindow:
    """The window a score read covers, and until when results for its traces can still land.

    ``still_landing_until`` is ``None`` once the whole wait has passed; otherwise a read now misses
    the results that land later, and reading again after that time adds them.
    """

    window: TimeWindow
    still_landing_until: str | None = None


SCORE_WAIT_ENV_VAR = "CALIBRATED_AGENT_EVALUATION_AGENTCORE_SCORE_WAIT_SECONDS"
#: How long after ``--until`` an evaluator result can still land, by default: the 15-minute
#: session timeout an online evaluation config scores a session after, plus the 300 s settle lag.
DEFAULT_SCORE_WAIT_SECONDS = 15 * 60 + 300.0


def score_wait_seconds(environ: dict[str, str] | None = None) -> float:
    """How long results can trail their traces, from ``SCORE_WAIT_SECONDS`` or the default.

    Raises:
        AgentCoreError: The variable is set to something that is not a number of seconds >= 0.
    """
    import os

    env = environ if environ is not None else dict(os.environ)
    raw = env.get(SCORE_WAIT_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_SCORE_WAIT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not 0 <= value < float("inf"):
        raise AgentCoreError(
            f"{SCORE_WAIT_ENV_VAR}={raw!r} is not a number of seconds; set it to the online "
            "evaluation config's session timeout plus the settle lag, or unset it for "
            f"{DEFAULT_SCORE_WAIT_SECONDS:g}"
        )
    return value


_MAX_OMNI_WINDOW_DAYS = 365
MAX_RUN_ENV_VAR = "CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_RUN_SECONDS"
#: How long a run can last, by default: a window read reaches this far back before ``--since``.
DEFAULT_MAX_RUN_SECONDS = 900.0


def max_run_seconds(environ: dict[str, str] | None = None) -> float:
    """How long a run can last, from ``CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_RUN_SECONDS``.

    A trace belongs to the window its root span ended in, and its spans are stamped as they end, so
    a window read reaches this far back before ``--since`` to bring the run's earlier spans along.
    :data:`DEFAULT_MAX_RUN_SECONDS` when unset.

    Raises:
        AgentCoreError: The variable is set to something that is not a positive number.
    """
    import os

    env = environ if environ is not None else dict(os.environ)
    raw = env.get(MAX_RUN_ENV_VAR, "").strip()
    if not raw:
        return DEFAULT_MAX_RUN_SECONDS
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not value > 0 or value == float("inf"):
        raise AgentCoreError(
            f"{MAX_RUN_ENV_VAR}={raw!r} is not a positive number of seconds; set it to the longest "
            f"a run of this agent lasts, or unset it for {DEFAULT_MAX_RUN_SECONDS:g}"
        )
    return value


# The charset an AgentCore runtime name may use; enforced so it is safe to interpolate into SQL.
_RUNTIME_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
# Logs Insights returns at most this many rows per query; a match above it is a truncated read.
LOGS_INSIGHTS_RETRIEVAL_CAP = 100_000
# X-Ray retrieves traces in batches of at most this many ids.
XRAY_TRACE_BATCH = 100


def build_omni_sql(config: AgentCoreSourceConfig, *, session_name: str) -> str:
    """Build the Omni SQL that reads a runtime's spans in the window.

    Encodes the query rules the verified account needs: a ``@timestamp`` bound written with
    ``to_timestamp`` and shorter than 365 days, and ``attributes['session.id']`` map access (the
    backtick form returns an empty string with no error). ``session_name`` must be unique per
    in-flight query; the caller supplies it (and asserts uniqueness).
    """
    start = datetime.fromisoformat(config.window.start)
    end = datetime.fromisoformat(config.window.end)
    if (end - start).days >= _MAX_OMNI_WINDOW_DAYS:
        raise AgentCoreError(
            f"the Omni window {config.window.start}..{config.window.end} spans "
            f"{(end - start).days} days; it must be shorter than {_MAX_OMNI_WINDOW_DAYS} days"
        )
    # `session_name` is embedded by the caller in StartTelemetryQuerySession, not in the SQL; it is
    # accepted here so the builder can validate it is non-empty alongside the window.
    if not session_name:
        raise AgentCoreError("an Omni query session name is required and must be unique")
    # Interpolation is safe here: the window bounds are ISO-8601-validated (TimeWindow) so cannot
    # carry a quote, and the runtime name is charset-restricted (AgentCoreSourceConfig validator).
    # Omni's StartTelemetryQuery takes a query string with no bind-parameter facility.
    return (
        "SELECT traceId, spanId, parentSpanId, name, "  # noqa: S608
        "attributes['session.id'] AS session_id, `@message` "
        "FROM traces.default "
        f"WHERE `@timestamp` >= to_timestamp('{config.window.start}') "
        f"AND `@timestamp` < to_timestamp('{config.window.end}') "
        f"AND resource['attributes']['service.name'] = '{config.runtime}'"
    )


def refuse_partial_result(statistics: dict[str, Any]) -> None:
    """Raise :class:`AgentCorePartialResult` when an Omni result is partial."""
    partial = (statistics.get("partialResults") or {}).get("partialResultsDetected")
    if partial:
        raise AgentCorePartialResult(
            "the Omni query returned partialResultsDetected=true; the rows are an unknown subset "
            "of the match, so the read is refused rather than returned incomplete"
        )


def refuse_truncated_result(records_matched: int, rows_retrieved: int) -> None:
    """Raise :class:`AgentCoreTruncatedResult` when a Logs Insights match exceeds what was read."""
    if records_matched > rows_retrieved:
        raise AgentCoreTruncatedResult(
            f"Logs Insights matched {records_matched} records but returned only "
            f"{rows_retrieved} (cap {LOGS_INSIGHTS_RETRIEVAL_CAP}); the trace set would be "
            "incomplete, so the read is refused. Narrow the window and re-run"
        )


def refuse_indexing_below_full(indexing_rules: list[dict[str, Any]]) -> None:
    """Raise :class:`AgentCoreIndexingTooLow` when the X-Ray Default rule indexes below 100%."""
    for rule in indexing_rules:
        if rule.get("Name") == "Default":
            pct = (rule.get("Rule", {}).get("Probabilistic", {})).get("DesiredSamplingPercentage")
            if pct is not None and pct < 100:
                raise AgentCoreIndexingTooLow(
                    f"X-Ray indexes {pct}% of spans on the Default rule, not 100%; a read through "
                    "X-Ray or the trace list would see only the indexed fraction, so it is "
                    "refused. Raise the Default rule to 100% for the ingest, then restore it"
                )
            return


def xray_id_batches(trace_ids: list[str]) -> Iterator[list[str]]:
    """Yield ``trace_ids`` in batches of at most :data:`XRAY_TRACE_BATCH`."""
    for start in range(0, len(trace_ids), XRAY_TRACE_BATCH):
        yield trace_ids[start : start + XRAY_TRACE_BATCH]


# --- the pull-only source: orchestration over an injected reader --------------------------


@dataclass(frozen=True)
class RawTrace:
    """One trace as a reader decoded it from AWS, before Calibrated Agent Evaluation normalization.

    ``span_records`` are OTLP span dicts; ``log_records`` are the decoded ``otel-rt-logs`` content
    records (each a plain dict with ``spanId``/``eventName``/``body``) that the converter re-homes
    onto the spans (see :mod:`calibrated_agent_evaluation.agentcore.adot`); ``session_ids`` are the
    distinct ``session.id`` values the trace carried (more than one is a mixed-session trace);
    ``runtime_session_id`` is the runtime's own session id, used when a mixed-session trace is
    re-keyed.

    ``incomplete`` is why the reader could not read the trace whole (its root span was not read,
    or it began before the read did), ``None`` for a trace read whole; such a trace is reported by
    name and never stored. ``awaiting_root`` is set when the reason is a root span not read yet,
    which a later read of a young window can still find.
    """

    trace_id: str
    span_records: list[dict[str, Any]]
    log_records: list[dict[str, Any]]
    session_ids: tuple[str, ...] = ()
    runtime_session_id: str | None = None
    incomplete: str | None = None
    awaiting_root: bool = False


@runtime_checkable
class AgentCoreReader(Protocol):
    """Reads AgentCore telemetry from AWS and decodes it to :class:`RawTrace`s.

    The vendor seam: each concrete reader (Omni, or Logs Insights + X-Ray) does the AWS calls and
    response decoding. ``read_traces`` must raise ``BackendError`` before yielding anything if the
    account cannot be read, and must raise a whole-read completeness refusal (partial/truncated/
    indexing) before yielding anything, so nothing partial reaches the store.
    """

    def read_traces(self) -> Iterator[RawTrace]:
        """Yield each trace in the window as a :class:`RawTrace`."""
        ...

    def read_scores(self) -> Iterator[dict[str, Any]]:
        """Yield each evaluator result record (empty when there are none)."""
        ...


@dataclass(frozen=True)
class _WindowRead:
    """One read of a window: its traces, and the ids the Omni read was short of, if any."""

    raws: list[RawTrace]
    missing: tuple[str, ...] = ()


class AgentCoreTraceSource:
    """A read-only :class:`~calibrated_agent_evaluation.backends.base.TraceSource` for AgentCore.

    Satisfies the ``TraceSource`` protocol (``pull`` only); it is not a store and exposes no write.
    The AWS reads are the injected ``reader``; this class owns the Calibrated Agent Evaluation-side
    orchestration: wait for the window to settle, resolve session identity, convert to OTLP, and
    refuse (per trace) a trace whose content did not come back.
    """

    def __init__(
        self,
        reader: AgentCoreReader,
        config: AgentCoreSourceConfig,
        *,
        settle: SettlePolicy | None = None,
    ) -> None:
        from calibrated_agent_evaluation.agentcore.settle import SettlePolicy as _SettlePolicy

        self._reader = reader
        self._config = config
        self._settle = settle if settle is not None else _SettlePolicy.from_env()
        # Mixed-session traces re-keyed this pull: (original id, runtime-session id). The ingest
        # report reads this to record the re-key for each such trace.
        self.rekeyed: list[tuple[str, str]] = []
        # Set by a pull whose window was young and did not settle: what to tell the user.
        self.young_note: str | None = None

    def pull(self) -> Iterator[SourceTrace]:
        """Yield each AgentCore trace as a :class:`SourceTrace` carrying canonical OTLP-JSON.

        The window is read once its writes have settled. A read that comes sooner than the
        settle policy takes as final (the lag was lowered) is read again until two reads agree and
        every trace is whole (see :meth:`SettlePolicy.read_until_settled`). When the re-reads stop
        first, the last read is final: each whole trace is yielded, each trace still incomplete is
        yielded as an error naming why, as is each trace an Omni read was still short of, and
        ``young_note`` says the window was young and when to read it again, so an empty young
        window reads as one, not as a window with no traffic.
        """
        # Wait for the window's writes to settle (bounded); a window too recent to settle in time
        # raises before any trace is yielded, so a partial trace is never ingested.
        window = self._config.window
        self.young_note = None
        self._settle.wait_for_window(window)
        # The reader raises before its first yield when the account is unreachable or the read is
        # incomplete (partial/truncated/indexing), so those propagate out of pull untouched.
        read = self._settle.read_until_settled(window, self._read_window, self._check_read)
        if read.settled:
            for raw in read.value.raws:
                yield self._to_source_trace(raw)
            return
        rerun = self._settle.rerun_advice(window)
        self.young_note = (
            f"the window was first read {read.first_read_age_seconds:g}s after it ended, sooner "
            "than one read of it is final, and it had not settled when its re-reads stopped "
            f"({read.reads} reads over {read.rereads_seconds:g}s): {read.reason}; {rerun}"
        )
        for raw in read.value.raws:
            pending = self._pending(raw)
            if pending is None:
                yield self._to_source_trace(raw)
            else:
                yield SourceTrace(
                    source_id=raw.trace_id,
                    error=(
                        f"{pending} when the young window's re-reads stopped, so it was not "
                        f"stored; {rerun}"
                    ),
                )
        for trace_id in read.value.missing:
            yield SourceTrace(
                source_id=trace_id,
                error=(
                    f"trace {trace_id!r} is in Logs Insights' count of the window and was not yet "
                    "in the Omni read when the young window's re-reads stopped, so it was not "
                    f"stored; {rerun}"
                ),
            )

    def _read_window(self) -> _WindowRead:
        """One read of the window, with any trace the Omni read was short of Logs Insights' count.

        Omni's copy of a young window can trail the log groups by minutes, so while the window is
        young a shortfall is a read that has not settled, read again, and a read the settle policy
        takes as final is refused for it (:class:`AgentCoreCountShortfall`).
        """
        try:
            return _WindowRead(list(self._reader.read_traces()))
        except AgentCoreCountShortfall as exc:
            if not self._settle.is_young(self._config.window):
                raise
            return _WindowRead(list(exc.traces), exc.missing)

    def _check_read(self, read: _WindowRead) -> tuple[tuple[Any, ...], str | None]:
        """A read's signature, and why it is not yet whole (``None`` when it is).

        The signature is each trace's id with its span and content-record counts, so a trace still
        arriving changes it, with the traces the Omni read was short of. A read is not whole while
        the Omni read is short of Logs Insights' count, while it holds no trace (a window read this
        soon cannot tell no traffic from telemetry that has not landed), or while one of its traces
        is not (:meth:`_pending`).
        """
        raws = read.raws
        signature = (
            tuple(
                sorted((raw.trace_id, len(raw.span_records), len(raw.log_records)) for raw in raws)
            ),
            read.missing,
        )
        if read.missing:
            shown = ", ".join(read.missing[:5]) + (", ..." if len(read.missing) > 5 else "")
            return signature, (
                f"the Omni read was {len(read.missing)} trace(s) short of the ones Logs Insights "
                f"holds for the window ({shown})"
            )
        if not raws:
            return signature, (
                f"no trace of runtime {self._config.runtime!r} had been read; check that "
                "--runtime is the agent's service.name (<agent>.<endpoint>) and that the agent ran "
                "in the window"
            )
        return signature, next((p for raw in raws if (p := self._pending(raw)) is not None), None)

    @staticmethod
    def _pending(raw: RawTrace) -> str | None:
        """Why one trace of a young read is not whole yet, or ``None`` when it is.

        Its root span not read yet, no agent span (the runtime's HTTP span, or model and tool
        spans, can land first), or an agent that came back without its content. A trace the reader
        flagged for good (it began before the read did) is as whole as it will be, and is reported
        by its own reason.
        """
        if raw.awaiting_root:
            return f"the root span of trace {raw.trace_id!r} had not been read"
        if raw.incomplete is not None:
            return None
        if agent_spans_missing(raw.span_records):
            return f"trace {raw.trace_id!r} had no agent (invoke_agent) span"
        try:
            adot_to_otlp(raw.span_records, raw.log_records)
        except AgentCoreContentMissing as exc:
            return f"trace {raw.trace_id!r} came back without its content ({exc})"
        return None

    def read_scores(self) -> Iterator[dict[str, Any]]:
        """The reader's evaluator-result records (mapped to labels by the scores module)."""
        return self._reader.read_scores()

    @property
    def groups_read(self) -> tuple[str, ...]:
        """The log groups the last trace read read, in order; empty for a reader that reads none.

        A window that holds no trace is reported with these, so "no traffic" and "read the wrong
        place" can be told apart.
        """
        return tuple(getattr(self._reader, "groups_read", ()))

    @property
    def read_note(self) -> str | None:
        """What the last trace read says about the runtime groups it found, or ``None``.

        Set when the runtime's group was looked up by its service name and none was found (only
        ``aws/spans`` was read) or several were (one per runtime created under the name).
        """
        note = getattr(self._reader, "read_note", None)
        return note if isinstance(note, str) else None

    @property
    def skipped_score_groups(self) -> list[tuple[str, str]]:
        """The evaluation result groups the score read skipped, each with when it was created.

        A group created after the window ends holds no result for it. Empty for a reader that
        does not report them.
        """
        return list(getattr(self._reader, "skipped_score_groups", ()))

    def _to_source_trace(self, raw: RawTrace) -> SourceTrace:
        if raw.incomplete is not None:
            # Read without all its spans: named and skipped, never stored as if whole.
            return SourceTrace(source_id=raw.trace_id, error=raw.incomplete)
        try:
            trace_id, session_id = self._resolve_session(raw)
            otlp = adot_to_otlp(raw.span_records, raw.log_records)
        except (AgentCoreMixedSession, AgentCoreContentMissing) as exc:
            # One trace that is mixed-session (and not re-keyed) or missing content is reported as
            # its own error and skipped; it never fuses sessions or persists an empty-content span,
            # and the rest of the pull carries on.
            return SourceTrace(source_id=raw.trace_id, error=str(exc))
        return SourceTrace(source_id=trace_id, otlp=otlp, session_id=session_id)

    def _resolve_session(self, raw: RawTrace) -> tuple[str, str | None]:
        """The id to store the trace under, and the session it belongs to (``None`` if none).

        A blank ``session.id`` names no session, so it is dropped before sessions are counted: it
        neither makes a trace mixed-session nor reaches the stored trace, where it is refused.
        """
        distinct = {session for session in raw.session_ids if session.strip()}
        if len(distinct) <= 1:
            return raw.trace_id, next(iter(distinct), None)
        if not self._config.rekey_sessions:
            raise AgentCoreMixedSession(
                f"trace {raw.trace_id!r} carries {len(distinct)} session ids "
                f"({', '.join(sorted(distinct))}); AgentCore Evaluate rejects a mixed-session "
                "trace. Pass --rekey-sessions to collapse them to the runtime session id"
            )
        # The runtime session is the one the runtime's /invocations span names (the reader finds
        # it); a blank one names no session. Without it, which of the trace's ids is the runtime's
        # is a guess, and keying the trace to a guess stores it under the wrong session.
        runtime = raw.runtime_session_id if (raw.runtime_session_id or "").strip() else None
        if runtime is None:
            raise AgentCoreMixedSession(
                f"trace {raw.trace_id!r} carries {len(distinct)} session ids "
                f"({', '.join(sorted(distinct))}) and no /invocations server span names the "
                "runtime session it ran in, so which one is the runtime's is ambiguous; refused "
                "rather than re-keyed to a guess. Read the window again once the runtime's request "
                "span has landed, or ingest it without --rekey-sessions"
            )
        new_id = runtime
        # Two different mixed-session traces that collapse to the same runtime session id would be
        # stored under one id, silently overwriting one. Refuse the collision rather than lose a
        # trace; the re-keyed id is the runtime session's, so this is reproducible.
        collided_with = next(
            (old for old, new in self.rekeyed if new == new_id and old != raw.trace_id), None
        )
        if collided_with is not None:
            raise AgentCoreMixedSession(
                f"trace {raw.trace_id!r} re-keys to runtime session {new_id!r}, already used by "
                f"trace {collided_with!r}; collapsing both would overwrite one. Narrow the window "
                "so each runtime session appears once, or ingest them separately"
            )
        self.rekeyed.append((raw.trace_id, new_id))
        logger.info("re-keyed mixed-session trace %s to runtime session %s", raw.trace_id, new_id)
        return new_id, runtime
