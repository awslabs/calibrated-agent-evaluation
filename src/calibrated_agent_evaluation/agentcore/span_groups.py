# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where an AgentCore runtime's spans are written, and one read over every group that holds them.

AgentCore writes a runtime's spans to one of two places, depending on the runtime's telemetry
layout:

- **split**: the shared ``aws/spans`` log group, where CloudWatch Transaction Search writes every
  service's spans;
- **unified** (the default for agents created since July 2026): the ``spans`` log stream of the
  runtime's own log group, ``/aws/bedrock-agentcore/runtimes/<runtime id>-<endpoint>``.

The runtime's message content (its ``otel-rt-logs`` stream) is in its own group in both layouts.
A runtime that switched layouts has spans in both groups, since a switch moves no span already
written, and a run that calls tools through an AgentCore Gateway has the Gateway's and the Policy
engine's spans in ``aws/spans`` while the agent's own spans are in its group. So a reader that
wants a runtime's spans reads both groups and merges them.

The API, for every reader of a runtime's spans:

- :func:`runtime_log_group` / :func:`runtime_log_group_for_arn` name the runtime's own group when
  the caller knows the runtime (its id or ARN, and the endpoint);
- :func:`discover_runtime_log_groups` finds them from the ``service.name`` a window read is given
  (``<agent name>.<endpoint>``): every group of a runtime of that name on that endpoint, since a
  runtime deleted and created again under the same name leaves its old group behind, and
  :func:`discovered_groups_note` says what to tell the user when there are none or several;
- :func:`read_span_groups` reads ``aws/spans`` and the runtime's groups through Logs Insights (a
  window read, or one trace by id) and :func:`read_span_groups_from_store` reads one trace from
  their log store with ``FilterLogEvents``; each returns a :class:`SpanGroupRead`: the spans
  merged and deduplicated by ``(traceId, spanId)``, the content records, and the groups read, in
  order;
- :func:`split_by_stream` and :func:`merge_spans` are the two steps those reads share, for a
  caller that reads the groups itself;
- :func:`is_invocation_span` and :func:`root_span` pick out a run's ``/invocations`` server span,
  the runtime's own request span, which roots the run and names its runtime session.

``aws/spans`` stays the only group for the spans a Gateway writes about itself (its Policy
decisions), since those never go to a runtime's group.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from calibrated_agent_evaluation.agentcore.errors import (
    AgentCoreError,
    AgentCoreLogGroupMissing,
    AgentCoreLogGroupUnresolved,
    AgentCoreSettlingLag,
)
from calibrated_agent_evaluation.normalize.otlp_json import ATTR_OP, attributes

if TYPE_CHECKING:
    from calibrated_agent_evaluation.agentcore.sources import AgentCoreSourceConfig

__all__ = [
    "CONTENT_STREAM",
    "LOG_STREAM_KEY",
    "RUNTIME_LOG_GROUP_PREFIX",
    "SHARED_SPANS_GROUP",
    "SPANS_STREAM",
    "SpanGroupRead",
    "discover_runtime_log_groups",
    "discovered_groups_note",
    "is_invocation_span",
    "is_runtime_log_group",
    "merge_spans",
    "read_span_groups",
    "read_span_groups_from_store",
    "root_span",
    "runtime_log_group",
    "runtime_log_group_for_arn",
    "split_by_stream",
]

#: The shared group CloudWatch Transaction Search writes every service's spans to.
SHARED_SPANS_GROUP = "aws/spans"
#: Every runtime's own log group is under this prefix, named ``<runtime id>-<endpoint>``.
RUNTIME_LOG_GROUP_PREFIX = "/aws/bedrock-agentcore/runtimes/"
#: The stream of a runtime's own group that holds its spans under unified telemetry.
SPANS_STREAM = "spans"
#: The stream of a runtime's own group that holds its message content records.
CONTENT_STREAM = "otel-rt-logs"

# The runtime id and endpoint-name shapes of ``runtime.AGENT_RUNTIME_ARN`` and
# ``runtime.ENDPOINT_NAME`` (a test keeps them in step); kept here so the name checks import on a
# bare install.
_RUNTIME_ID = "[a-zA-Z][a-zA-Z0-9_]{0,47}-[a-zA-Z0-9]{10}"
_ENDPOINT = "[a-zA-Z][a-zA-Z0-9_]{0,47}"
_RUNTIME_GROUP = re.compile(re.escape(RUNTIME_LOG_GROUP_PREFIX) + f"({_RUNTIME_ID})-({_ENDPOINT})")
#: The key a read carries each record's log stream under, for :func:`split_by_stream` (and the
#: score reader's job id). The split removes it; nothing else should rely on it.
LOG_STREAM_KEY = "__agentcore_log_stream__"
_DISCOVERY_MAX_PAGES = 100
# How an OTLP exporter spells a server span's kind (name, proto name, or enum value).
_SERVER_KINDS: frozenset[object] = frozenset({"SERVER", "SPAN_KIND_SERVER", 2})
_INVOCATIONS_ROUTE = "/invocations"


def is_invocation_span(span: dict[str, Any]) -> bool:
    """Whether ``span`` is the runtime's own ``/invocations`` server span for a request.

    The runtime opens it around every invocation, so it encloses the run's other spans, and its
    ``session.id`` is the session the client sent (an agent's own spans can carry another).
    """
    return (
        span.get("kind") in _SERVER_KINDS
        and attributes(span).get("http.route") == _INVOCATIONS_ROUTE
    )


def root_span(
    spans: Iterable[dict[str, Any]], *, caller_span_id: str | None = None
) -> dict[str, Any] | None:
    """The span that roots a run's tree, or ``None`` when none was read.

    A runtime's ``/invocations`` server span roots the run though its parent is the caller's span,
    which the runtime never records; a span with no parent at all is a root too. Of several, the
    one that started first.

    A runtime without HTTP server instrumentation writes no ``/invocations`` span, and when it was
    invoked with a sampled ``traceparent`` its top span's parent is the caller's span, which is not
    among the trace's spans. A caller that knows the span it invoked from passes its id as
    ``caller_span_id``, and a span whose parent it is roots the run; a span whose parent is any
    other span not read is under a root still to come. A reader that does not know the caller
    takes, with no root above, the one span whose parent is not among the trace's spans as the
    root when it is the agent's own span (``invoke_agent``), as
    :func:`~calibrated_agent_evaluation.agentcore.adot.adot_to_otlp` re-roots it: every other span
    of the trace descends from it, and it holds the agent's whole run. A read of a run still going
    holds only spans under its agent's, and one of an inner agent holds the spans of the agent above
    it beside it, so neither has a root: ``None``, the root has not been read.
    """
    records = list(spans)
    candidates = [
        s
        for s in records
        if is_invocation_span(s)
        or not s.get("parentSpanId")
        or (caller_span_id is not None and s.get("parentSpanId") == caller_span_id)
    ]
    if candidates:
        return min(candidates, key=lambda s: _nanos(s.get("startTimeUnixNano")) or 0)
    return _agent_top_span(records) if caller_span_id is None else None


def _agent_top_span(spans: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The one span whose parent is not among ``spans``, when it is an ``invoke_agent`` span."""
    ids = {s.get("spanId") for s in spans if isinstance(s.get("spanId"), str)}
    tops = [s for s in spans if s.get("parentSpanId") not in ids]
    if len(tops) != 1 or attributes(tops[0]).get(ATTR_OP) != "invoke_agent":
        return None
    return tops[0]


def _nanos(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | str):
        return None
    try:
        return int(value)
    except ValueError:
        return None


@dataclass(frozen=True)
class SpanGroupRead:
    """What one read of a runtime's span groups found.

    Attributes:
        spans: The span records, from ``aws/spans`` first and then the runtime's own ``spans``
            stream, each ``(traceId, spanId)`` once.
        content: The runtime's ``otel-rt-logs`` content records, from its own group and from any
            other content group the spans name.
        groups: The log groups read, in the order they were read.
    """

    spans: list[dict[str, Any]] = field(default_factory=list)
    content: list[dict[str, Any]] = field(default_factory=list)
    groups: tuple[str, ...] = ()


def runtime_log_group(runtime_id: str, endpoint: str) -> str:
    """The runtime's own log group, ``/aws/bedrock-agentcore/runtimes/<runtime id>-<endpoint>``.

    Raises:
        AgentCoreError: The runtime id or the endpoint name is not one AgentCore accepts, so the
            name would point at no group or at the wrong one.
    """
    name = f"{RUNTIME_LOG_GROUP_PREFIX}{runtime_id}-{endpoint}"
    if not is_runtime_log_group(name):
        raise AgentCoreError(
            f"runtime id {runtime_id!r} and endpoint {endpoint!r} do not name a runtime log group: "
            "the id is <agent name>-<10 letters or digits> and the endpoint a letter followed by "
            "letters, digits or underscores, as GetAgentRuntime and the runtime's ARN give them"
        )
    return name


def runtime_log_group_for_arn(runtime_arn: str, qualifier: str) -> str:
    """The log group of the runtime ``runtime_arn`` names, on endpoint ``qualifier``.

    Raises:
        AgentCoreError: ``runtime_arn`` is not an AgentCore runtime ARN, or ``qualifier`` is not
            an endpoint name.
    """
    from calibrated_agent_evaluation.agentcore.runtime import AGENT_RUNTIME_ARN

    if not re.fullmatch(AGENT_RUNTIME_ARN, runtime_arn):
        raise AgentCoreError(
            f"{runtime_arn!r} is not an AgentCore runtime ARN "
            "(arn:aws:bedrock-agentcore:<region>:<account>:runtime/<runtime id>), so the runtime's "
            "log group can't be named from it; pass the ARN the runtime was invoked with"
        )
    return runtime_log_group(runtime_arn.rsplit("/", 1)[-1], qualifier)


def is_runtime_log_group(name: str) -> bool:
    """Whether ``name`` has the shape of a runtime's own log group."""
    return _RUNTIME_GROUP.fullmatch(name) is not None


def discover_runtime_log_groups(client: Any, service_name: str) -> tuple[str, ...]:
    """Find every log group of the runtime whose spans carry ``service_name``, sorted.

    A runtime's spans carry ``service.name`` ``<agent name>.<endpoint>``, and its group is
    ``/aws/bedrock-agentcore/runtimes/<agent name>-<10 characters>-<endpoint>``. The groups under
    that prefix are listed with ``DescribeLogGroups`` (``client`` is a CloudWatch Logs client).
    Neither an agent name nor an endpoint name can hold a hyphen, so every group of that shape is
    one runtime of that name on that endpoint: a runtime deleted and created again under the same
    name leaves its old group behind, and the spans of the window may be in either. So all are
    returned, for a reader to read them all (:func:`read_span_groups`); none is a runtime that
    wrote no telemetry this account can read, and :func:`discovered_groups_note` says so.

    Raises:
        AgentCoreLogGroupUnresolved: ``service_name`` is not ``<agent name>.<endpoint>``.
        AgentCoreError: The groups could not be listed.
    """
    agent, endpoint = _agent_and_endpoint(service_name)
    prefix = f"{RUNTIME_LOG_GROUP_PREFIX}{agent}-"
    shape = re.compile(re.escape(prefix) + "[a-zA-Z0-9]{10}-" + re.escape(endpoint))
    matches: list[str] = []
    token: str | None = None
    for _ in range(_DISCOVERY_MAX_PAGES):
        params: dict[str, Any] = {"logGroupNamePrefix": prefix}
        if token:
            params["nextToken"] = token
        try:
            response = client.describe_log_groups(**params)
        except Exception as exc:
            raise AgentCoreError(
                f"could not list the log groups under {prefix}* to find the runtime's own group: "
                f"{exc}"
            ) from exc
        matches.extend(
            name
            for group in response.get("logGroups", [])
            if isinstance(name := group.get("logGroupName"), str) and shape.fullmatch(name)
        )
        token = response.get("nextToken")
        if not token:
            break
    else:
        raise AgentCoreError(
            f"DescribeLogGroups paged past {_DISCOVERY_MAX_PAGES} pages under {prefix}*; refusing "
            "rather than looping"
        )
    return tuple(sorted(set(matches)))


def _agent_and_endpoint(service_name: str) -> tuple[str, str]:
    agent, _, endpoint = service_name.rpartition(".")
    if not re.fullmatch(r"[^\s/*]+", agent) or not re.fullmatch(_ENDPOINT, endpoint):
        raise AgentCoreLogGroupUnresolved(
            f"--runtime {service_name!r} is not the runtime's service.name, "
            "<agent name>.<endpoint> (for example orderbot.DEFAULT), so its log group can't be "
            "found"
        )
    return agent, endpoint


def discovered_groups_note(service_name: str, groups: Sequence[str]) -> str | None:
    """What a read should say about the groups :func:`discover_runtime_log_groups` found.

    ``None`` for exactly one. With none, only ``aws/spans`` is read, which holds no unified
    runtime's spans; with several, each is named, since each is read.
    """
    if len(groups) == 1:
        return None
    if not groups:
        agent, endpoint = _agent_and_endpoint(service_name)
        return (
            f"no log group of runtime {service_name!r} was found under "
            f"{RUNTIME_LOG_GROUP_PREFIX}{agent}-*-{endpoint}, so only {SHARED_SPANS_GROUP} was "
            "read, which holds a split runtime's spans and no unified runtime's. Check that "
            "--runtime is the runtime's service.name (<agent name>.<endpoint>) and that --region "
            "is the runtime's region"
        )
    return (
        f"{len(groups)} log groups match runtime {service_name!r}, one for each runtime created "
        f"under that name, and all of them were read: {', '.join(groups)}"
    )


def split_by_stream(records: Iterable[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split one runtime group's records into ``(spans, content)`` by the stream each came from.

    Each record carries its log stream (the read adds it); the ``spans`` stream's records are
    spans and the ``otel-rt-logs`` stream's are content. A record from any other stream (the
    runtime's application logs) is neither. Both kinds carry ``traceId`` and ``spanId``, so a
    record is never told apart by its fields.

    Raises:
        AgentCoreError: A record is not a JSON object, or does not say which stream it came from.
    """
    spans: list[dict[str, Any]] = []
    content: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            raise AgentCoreError(
                "a record in a runtime's log group is not a JSON object; the read is refused "
                "rather than guessed at"
            )
        record = dict(record)
        stream = record.pop(LOG_STREAM_KEY, None)
        if not isinstance(stream, str):
            raise AgentCoreError(
                "a record in a runtime's log group came back without its log stream, so it can't "
                "be told to be a span or a content record; the read is refused"
            )
        if stream == SPANS_STREAM:
            spans.append(record)
        elif stream == CONTENT_STREAM:
            content.append(record)
    return spans, content


def merge_spans(*reads: Iterable[Any]) -> list[dict[str, Any]]:
    """The spans of every read, in order, each ``(traceId, spanId)`` once.

    A span written to both groups (a window that crosses a layout switch can hold one twice) is
    kept as first read. A span without both ids is kept as it is.

    Raises:
        AgentCoreError: A record is not a JSON object.
    """
    seen: set[tuple[str, str]] = set()
    merged: list[dict[str, Any]] = []
    for read in reads:
        for span in read:
            if not isinstance(span, dict):
                raise AgentCoreError(
                    "a span record is not a JSON object; the read is refused rather than guessed at"
                )
            key = (span.get("traceId"), span.get("spanId"))
            if isinstance(key[0], str) and isinstance(key[1], str):
                if key in seen:
                    continue
                seen.add((key[0], key[1]))
            merged.append(span)
    return merged


def _named_content_groups(spans: list[dict[str, Any]], runtime_groups: Sequence[str]) -> list[str]:
    """The other content groups the spans name in ``aws.log.group.names``, sorted."""
    named: set[str] = set()
    for span in spans:
        names = ((span.get("resource") or {}).get("attributes") or {}).get("aws.log.group.names")
        if isinstance(names, str):
            named.add(names)
        elif isinstance(names, list):
            named.update(n for n in names if isinstance(n, str) and n)
    named.difference_update(runtime_groups)
    return sorted(named)


def _of_runtime_group(group: str, read: Callable[[], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """``read()`` of one runtime group, refused by type when the group does not exist.

    A group the caller named (an online record's, a run's qualifier's) can be gone, or never
    created; that is :class:`AgentCoreLogGroupMissing`, which the caller can explain, rather than
    the raw ``ResourceNotFoundException`` of the call.
    """
    try:
        return read()
    except AgentCoreError as exc:
        error = getattr(exc.__cause__, "response", None)
        code = (error.get("Error") or {}).get("Code") if isinstance(error, dict) else None
        if code == "ResourceNotFoundException":
            raise AgentCoreLogGroupMissing(group) from exc
        raise


def _as_groups(runtime_groups: str | Sequence[str]) -> tuple[str, ...]:
    """One runtime group, or several (each incarnation of a runtime), as a tuple."""
    return (runtime_groups,) if isinstance(runtime_groups, str) else tuple(runtime_groups)


def _service_name(span: dict[str, Any]) -> str | None:
    return ((span.get("resource") or {}).get("attributes") or {}).get("service.name")


def read_span_groups(
    client: Any,
    runtime_groups: str | Sequence[str],
    config: AgentCoreSourceConfig,
    *,
    service_name: str | None = None,
    trace_id: str | None = None,
    cross_check: bool = False,
    named_content: bool = True,
) -> SpanGroupRead:
    """Read a runtime's spans and content over ``config.window`` from both groups, Logs Insights.

    Reads ``aws/spans`` (keeping only the spans whose ``service.name`` is ``service_name``, when
    given, since that group holds every service's), then each of the runtime's own groups once
    (``runtime_groups`` is one group, or every group :func:`discover_runtime_log_groups` found,
    possibly none), splitting its records by stream (:func:`split_by_stream`), then any other
    content group the spans name. With ``trace_id`` every query filters to that one trace.
    ``named_content=False`` skips the other content groups, for a read that needs the spans only.

    With ``cross_check`` (a window read), an empty read is checked against the log store, because
    the Logs Insights index lags it: a read that found no record at all while the runtime's
    ``spans`` stream holds events, or found spans and no content while its ``otel-rt-logs``
    stream holds events, raises :class:`AgentCoreSettlingLag` to retry, rather than reading as no
    traffic or as spans without their content. A stream that does not exist (a split runtime has
    no ``spans`` stream) holds no events.

    Raises:
        AgentCoreError: A query failed, a record could not be read, or (as
            :class:`AgentCoreSettlingLag`) the index has not caught up with the log store.
    """
    from calibrated_agent_evaluation.agentcore.readers import run_logs_insights

    runtime = _as_groups(runtime_groups)
    shared = run_logs_insights(client, SHARED_SPANS_GROUP, config, trace_id=trace_id)
    if service_name is not None:
        shared = [s for s in shared if isinstance(s, dict) and _service_name(s) == service_name]
    reads: list[list[dict[str, Any]]] = [shared]
    content: list[dict[str, Any]] = []
    for group in runtime:
        own = _of_runtime_group(
            group,
            lambda g=group: run_logs_insights(
                client, g, config, trace_id=trace_id, carry_stream=True
            ),
        )
        own_spans, own_content = split_by_stream(own)
        reads.append(own_spans)
        content.extend(own_content)
    spans = merge_spans(*reads)
    groups = [SHARED_SPANS_GROUP, *runtime]
    for group in _named_content_groups(spans, runtime) if named_content else []:
        content.extend(
            run_logs_insights(
                client,
                group,
                config,
                trace_id=trace_id,
                cross_check=cross_check,
                stream=CONTENT_STREAM,
            )
        )
        groups.append(group)
    if cross_check:
        _refuse_if_index_behind(client, runtime, config, spans=spans, content=content)
    return SpanGroupRead(spans=spans, content=content, groups=tuple(groups))


def _refuse_if_index_behind(
    client: Any,
    runtime_groups: Sequence[str],
    config: AgentCoreSourceConfig,
    *,
    spans: list[dict[str, Any]],
    content: list[dict[str, Any]],
) -> None:
    from calibrated_agent_evaluation.agentcore.readers import group_has_events

    if not spans and not content:
        stream = SPANS_STREAM
    elif spans and not content:
        stream = CONTENT_STREAM
    else:
        return
    for group in runtime_groups:
        if group_has_events(client, group, config, stream, missing_ok=True):
            raise AgentCoreSettlingLag(
                f"Logs Insights returned no record from the {stream!r} stream of {group!r} in the "
                "window, but the log store already holds events there: the Insights index is "
                "lagging, not empty. Retry shortly"
            )


def read_span_groups_from_store(
    client: Any, runtime_groups: str | Sequence[str], config: AgentCoreSourceConfig, trace_id: str
) -> SpanGroupRead:
    """Read one trace's spans and content from both groups' log store, with ``FilterLogEvents``.

    The store is the reference for whether a Logs Insights read of the trace is whole: the index
    serves a run's records in batches minutes apart. Same groups, merge and split as
    :func:`read_span_groups`.

    Raises:
        AgentCoreError: A call failed, or a record could not be read.
    """
    from calibrated_agent_evaluation.agentcore.readers import read_trace_events

    runtime = _as_groups(runtime_groups)
    reads: list[list[dict[str, Any]]] = [
        read_trace_events(client, SHARED_SPANS_GROUP, config, trace_id)
    ]
    content: list[dict[str, Any]] = []
    for group in runtime:
        own_spans, own_content = split_by_stream(
            _of_runtime_group(
                group,
                lambda g=group: read_trace_events(client, g, config, trace_id, carry_stream=True),
            )
        )
        reads.append(own_spans)
        content.extend(own_content)
    spans = merge_spans(*reads)
    groups = [SHARED_SPANS_GROUP, *runtime]
    for group in _named_content_groups(spans, runtime):
        content.extend(read_trace_events(client, group, config, trace_id))
        groups.append(group)
    return SpanGroupRead(spans=spans, content=content, groups=tuple(groups))
