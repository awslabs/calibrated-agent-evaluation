# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only readiness checks for an AgentCore account: `doctor --agentcore`.

Each check reports pass, fail or unknown with a next step. Unknown means the check couldn't decide
(denied, throttled, unreachable); it is never reported as pass, and it fails the report unless it
is informational: it found nothing wrong and needs nothing, as an empty Omni domain listing in an
account whose Omni reads name no domain. Every client the checks use carries
a :class:`~calibrated_agent_evaluation.agentcore.guards.ReadOnlyGuard` built from the operations the
checks declare, so a check can't change the account even by mistake.
"""

from __future__ import annotations

import re
import socket
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol
from urllib.parse import urlparse

from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    EndpointResolutionError,
    ReadTimeoutError,
    UnknownEndpointError,
)
from pydantic import ConfigDict, Field, ValidationInfo, field_validator

from calibrated_agent_evaluation._model import CalibratedAgentEvaluationModel, replace
from calibrated_agent_evaluation.agentcore.errors import AgentCoreError
from calibrated_agent_evaluation.agentcore.guards import Operation, ReadOnlyGuard
from calibrated_agent_evaluation.agentcore.session import AwsClients

__all__ = [
    "DEFAULT_CHECKS",
    "CheckResult",
    "DoctorReport",
    "DoctorTarget",
    "allowed_operations",
    "run_checks",
]

CONTENT_EXTRACTION_VAR = "AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT"
SPAN_LOG_GROUP = "aws/spans"

CheckStatus = Literal["pass", "fail", "unknown"]

# The IAM namespace each client's actions live in, for "grant <action>" next steps.
_IAM_PREFIX = {
    "bedrock-agentcore-control": "bedrock-agentcore",
    "bedrock-agentcore": "bedrock-agentcore",
    "cloudwatchomni": "cloudwatch",
    "logs": "logs",
    "xray": "xray",
    "sts": "sts",
}
_DENIED = frozenset(
    {
        "AccessDenied",
        "AccessDeniedException",
        "UnauthorizedOperation",
        "UnrecognizedClientException",
    }
)
_THROTTLED = frozenset(
    {"Throttling", "ThrottlingException", "TooManyRequestsException", "RequestLimitExceeded"}
)


class _DoctorModel(CalibratedAgentEvaluationModel):
    model_config = ConfigDict(frozen=True, extra="forbid", defer_build=True)
    invalid_error: ClassVar[type[Exception]] = AgentCoreError


class CheckResult(_DoctorModel):
    """One check's outcome. ``next_step`` is required unless the check passed.

    ``finding`` is what a passing check found that the plain report names beside it, such as
    where an endpoint's spans land; ``observed`` stays the detail ``--explain`` adds.
    ``informational`` marks an unknown result that found nothing wrong and needs nothing done,
    such as an empty Omni domain listing in an account whose Omni reads name no domain: it does
    not fail the report. Only an unknown result can be informational.
    """

    name: str
    status: CheckStatus
    observed: str
    next_step: str | None = Field(default=None, validate_default=True)
    finding: str | None = None
    informational: bool = False

    @field_validator("next_step")
    @classmethod
    def _non_pass_says_what_to_do(cls, value: str | None, info: ValidationInfo) -> str | None:
        status = info.data.get("status")
        if status not in (None, "pass") and not value:
            raise ValueError(f"check {info.data.get('name')!r} is {status} but gives no next step")
        return value

    @field_validator("informational")
    @classmethod
    def _only_an_unknown_is_informational(cls, value: bool, info: ValidationInfo) -> bool:
        if value and info.data.get("status") != "unknown":
            raise ValueError(
                f"check {info.data.get('name')!r} is {info.data.get('status')}, and only an "
                "unknown result can be informational"
            )
        return value


class DoctorTarget(_DoctorModel):
    """The account slice to check, from the CLI flags.

    ``runtime_name`` is the runtime's name, its id (``<name>-<10 letters or digits>``) or its
    ARN, as ``--runtime`` takes any of them. ``endpoint`` is the runtime endpoint whose spans are
    checked, ``DEFAULT`` unless one is named: each endpoint of a runtime has its own log group.
    """

    region: str
    profile: str | None = None
    runtime_name: str | None = None
    omni_domain: str | None = None
    endpoint: str = "DEFAULT"

    @field_validator("endpoint")
    @classmethod
    def _endpoint_name(cls, value: str) -> str:
        from calibrated_agent_evaluation.agentcore.runtime import ENDPOINT_NAME

        if re.fullmatch(ENDPOINT_NAME, value) is None:
            raise ValueError(
                f"endpoint {value!r} is not an AgentCore endpoint name: a letter, then up to 47 "
                "letters, digits or underscores (for example DEFAULT)"
            )
        return value


class DoctorReport(_DoctorModel):
    """Every check's result for one target."""

    target: DoctorTarget
    identity: str
    results: tuple[CheckResult, ...]

    @property
    def ok(self) -> bool:
        """True when every check passed, or could not decide and found nothing wrong.

        An unknown check is otherwise a gap (a denied or throttled call, a value not set), so
        it fails the report as a failed check does; only an ``informational`` one does not.
        """
        return all(r.status == "pass" or r.informational for r in self.results)

    @property
    def informational(self) -> tuple[CheckResult, ...]:
        """The checks that could not decide and need nothing, in order."""
        return tuple(r for r in self.results if r.informational)


class Check(Protocol):
    """A read-only readiness check."""

    name: ClassVar[str]
    operations: ClassVar[frozenset[Operation]]

    def run(self, clients: AwsClients, target: DoctorTarget) -> CheckResult:
        """Inspect the account and report."""
        ...


def _pages(client: Any, method: str, key: str, **params: Any) -> Iterator[dict[str, Any]]:
    """Every item under ``key`` across all pages; never just the first page."""
    for page in client.get_paginator(method).paginate(**params):
        yield from page.get(key, [])


def _runtime_arn_parts(value: str) -> tuple[str, str] | None:
    """``(region, runtime id)`` of a runtime ARN, or ``None`` when ``value`` is not one."""
    from calibrated_agent_evaluation.agentcore.runtime import AGENT_RUNTIME_ARN

    if re.fullmatch(AGENT_RUNTIME_ARN, value) is None:
        return None
    return value.split(":")[3], value.rsplit("/", 1)[-1]


def _find_runtime(clients: AwsClients, name_or_id: str) -> dict[str, Any] | None:
    """The runtime ``--runtime`` names, by its name, its id or its ARN.

    An ARN names one runtime in one region and account, so it is matched whole, and one of
    another region than the clients' is not looked for (:func:`_no_runtime` names its region).
    """
    arn = _runtime_arn_parts(name_or_id)
    if arn is not None and arn[0] != clients.region:
        return None
    control = clients.client("bedrock-agentcore-control")
    for runtime in _pages(control, "list_agent_runtimes", "agentRuntimes"):
        names = (
            (runtime.get("agentRuntimeArn"),)
            if arn is not None
            else (runtime.get("agentRuntimeName"), runtime.get("agentRuntimeId"))
        )
        if name_or_id in names:
            return runtime
    return None


def _no_runtime(check: str, name: str | None, region: str) -> CheckResult:
    if name is None:
        return CheckResult(
            name=check,
            status="unknown",
            observed="no runtime named",
            next_step=(
                "pass --runtime NAME (or its id or ARN) to check a deployed AgentCore Runtime"
            ),
        )
    arn = _runtime_arn_parts(name)
    if arn is not None and arn[0] != region:
        return CheckResult(
            name=check,
            status="fail",
            observed=f"runtime {name} is in {arn[0]}, and the check reads {region}",
            next_step=f"pass --region {arn[0]}, the runtime ARN's region",
        )
    return CheckResult(
        name=check,
        status="fail",
        observed=f"no runtime with the name, id or ARN {name!r} in {region}",
        next_step="check the runtime's name, id or ARN, and --region",
    )


class RegionCheck:
    """AgentCore has an endpoint in the region."""

    name: ClassVar[str] = "region"
    operations: ClassVar[frozenset[Operation]] = frozenset(
        {("bedrock-agentcore-control", "ListEvaluators")}
    )

    def __init__(self, resolves: Callable[[str], bool] | None = None) -> None:
        self._resolves = resolves or _resolves

    def run(self, clients: AwsClients, target: DoctorTarget) -> CheckResult:
        """Probe ``ListEvaluators``; an answer of any kind, even a denial, means it exists."""
        control = clients.client("bedrock-agentcore-control")
        try:
            control.list_evaluators(maxResults=1)  # pyright: ignore[reportAttributeAccessIssue]
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in _DENIED:
                return self._available(target, f"endpoint answered ({code})")
            return CheckResult(
                name=self.name,
                status="unknown",
                observed=f"the endpoint returned {code or 'an error'}",
                next_step="retry; the service may be throttling",
            )
        except (UnknownEndpointError, EndpointResolutionError):
            return self._unavailable(target)
        except EndpointConnectionError:
            return self._classify_connection_failure(control.meta.endpoint_url, target)
        except (ConnectTimeoutError, ReadTimeoutError):
            return self._network_unknown("the endpoint timed out")
        return self._available(target, "endpoint answered")

    def _classify_connection_failure(self, endpoint_url: str, target: DoctorTarget) -> CheckResult:
        # An unsupported region and a dead network both surface as a connection error. STS exists in
        # every region, so if its host resolves and AgentCore's doesn't, AgentCore is absent.
        host = urlparse(endpoint_url).hostname or ""
        try:
            agentcore_resolves = self._resolves(host)
            sts_resolves = self._resolves(f"sts.{target.region}.amazonaws.com")
        except OSError:
            return self._network_unknown("DNS lookup failed")
        if sts_resolves and not agentcore_resolves:
            return self._unavailable(target)
        return self._network_unknown(f"could not reach {host}")

    def _available(self, target: DoctorTarget, observed: str) -> CheckResult:
        return CheckResult(name=self.name, status="pass", observed=f"{target.region}: {observed}")

    def _unavailable(self, target: DoctorTarget) -> CheckResult:
        return CheckResult(
            name=self.name,
            status="fail",
            observed=f"AgentCore has no endpoint in {target.region}",
            next_step="pick a region where AgentCore is offered and pass it with --region",
        )

    def _network_unknown(self, observed: str) -> CheckResult:
        return CheckResult(
            name=self.name, status="unknown", observed=observed, next_step="retry; network"
        )


def _resolves(host: str) -> bool:
    try:
        socket.getaddrinfo(host, 443)
    except socket.gaierror:
        return False
    return True


class TransactionSearchCheck:
    """X-Ray sends spans to CloudWatch Logs, which Transaction Search needs."""

    name: ClassVar[str] = "transaction_search"
    operations: ClassVar[frozenset[Operation]] = frozenset({("xray", "GetTraceSegmentDestination")})

    def run(self, clients: AwsClients, target: DoctorTarget) -> CheckResult:
        """Read the segment destination and its status."""
        out = clients.client("xray").get_trace_segment_destination()  # pyright: ignore[reportAttributeAccessIssue]
        destination, status = out.get("Destination"), out.get("Status")
        observed = f"Destination={destination} Status={status}"
        if destination == "CloudWatchLogs" and status == "ACTIVE":
            return CheckResult(name=self.name, status="pass", observed=observed)
        if destination == "CloudWatchLogs":
            return CheckResult(
                name=self.name,
                status="fail",
                observed=observed,
                next_step="Transaction Search is still turning on; check again in about 10 minutes",
            )
        return CheckResult(
            name=self.name,
            status="fail",
            observed=observed,
            next_step=(
                "turn on Transaction Search: "
                f"aws xray update-trace-segment-destination --destination CloudWatchLogs "
                f"--region {target.region}"
            ),
        )


class IndexingCheck:
    """The default X-Ray indexing rule indexes every span."""

    name: ClassVar[str] = "indexing"
    operations: ClassVar[frozenset[Operation]] = frozenset({("xray", "GetIndexingRules")})

    def run(self, clients: AwsClients, target: DoctorTarget) -> CheckResult:
        """Find the Default rule across all pages and read its sampling percentage."""
        xray = clients.client("xray")
        token: str | None = None
        while True:
            page = xray.get_indexing_rules(**({"NextToken": token} if token else {}))  # pyright: ignore[reportAttributeAccessIssue]
            for rule in page.get("IndexingRules", []):
                if rule.get("Name") == "Default":
                    return self._judge(rule, target)
            token = page.get("NextToken")
            if not token:
                break
        return CheckResult(
            name=self.name,
            status="fail",
            observed="no Default indexing rule",
            next_step="turn on Transaction Search, which creates the Default rule",
        )

    def _judge(self, rule: dict[str, Any], target: DoctorTarget) -> CheckResult:
        percent = rule.get("Rule", {}).get("Probabilistic", {}).get("DesiredSamplingPercentage")
        observed = f"Default rule indexes {percent}% of spans"
        if percent == 100:
            return CheckResult(name=self.name, status="pass", observed=observed)
        return CheckResult(
            name=self.name,
            status="fail",
            observed=observed,
            next_step=(
                "trace ingest through X-Ray sees only indexed spans; raise it with "
                "aws xray update-indexing-rule --name Default --rule "
                '\'{"Probabilistic":{"DesiredSamplingPercentage":100}}\' '
                f"--region {target.region}"
            ),
        )


class SpanLogGroupCheck:
    """The shared span log group exists."""

    name: ClassVar[str] = "span_log_group"
    operations: ClassVar[frozenset[Operation]] = frozenset({("logs", "DescribeLogGroups")})

    def run(self, clients: AwsClients, target: DoctorTarget) -> CheckResult:
        """Look for ``aws/spans`` by exact name across all pages."""
        groups = _pages(
            clients.client("logs"),
            "describe_log_groups",
            "logGroups",
            logGroupNamePrefix=SPAN_LOG_GROUP,
        )
        if any(g.get("logGroupName") == SPAN_LOG_GROUP for g in groups):
            return CheckResult(name=self.name, status="pass", observed=f"{SPAN_LOG_GROUP} exists")
        return CheckResult(
            name=self.name,
            status="fail",
            observed=f"no {SPAN_LOG_GROUP} log group in {target.region}",
            next_step="turn on Transaction Search; it creates the span log group",
        )


class RuntimeLogGroupCheck:
    """The ingest reader finds the endpoint's own log group, and where the endpoint's spans land.

    A runtime's spans land in ``aws/spans`` (split telemetry) or in the ``spans`` stream of the
    endpoint's own log group (unified telemetry); the Logs Insights ingest reads both, finding the
    endpoint's group from the runtime's service name. So the check passes only when that group
    exists and is among the groups the ingest's lookup finds (a runtime created again under the
    same name leaves its old group behind, which the ingest reads too, and which is named), and it
    says which layout the endpoint writes: a ``spans`` stream in the group means unified.
    """

    name: ClassVar[str] = "runtime_log_group"
    operations: ClassVar[frozenset[Operation]] = frozenset(
        {
            ("bedrock-agentcore-control", "ListAgentRuntimes"),
            ("logs", "DescribeLogGroups"),
            ("logs", "DescribeLogStreams"),
        }
    )

    def run(self, clients: AwsClients, target: DoctorTarget) -> CheckResult:
        """Find the runtime, its endpoint's group and the group's ``spans`` stream."""
        from calibrated_agent_evaluation.agentcore.errors import AgentCoreLogGroupUnresolved
        from calibrated_agent_evaluation.agentcore.span_groups import (
            SHARED_SPANS_GROUP,
            SPANS_STREAM,
            discover_runtime_log_groups,
            runtime_log_group,
        )

        runtime = _find_runtime(clients, target.runtime_name) if target.runtime_name else None
        if runtime is None:
            return _no_runtime(self.name, target.runtime_name, target.region)
        # agentRuntimeId and agentRuntimeName are required in the ListAgentRuntimes shape.
        endpoint = target.endpoint
        group = runtime_log_group(str(runtime["agentRuntimeId"]), endpoint)
        service = f"{runtime['agentRuntimeName']}.{endpoint}"
        logs = clients.client("logs")
        prefix = group.removesuffix(endpoint)
        groups = sorted(
            str(g.get("logGroupName", ""))
            for g in _pages(logs, "describe_log_groups", "logGroups", logGroupNamePrefix=prefix)
        )
        if group not in groups:
            others = [g.removeprefix(prefix) for g in groups if g.startswith(prefix)]
            ran = f"; the endpoints with a group are {', '.join(others)}" if others else ""
            return CheckResult(
                name=self.name,
                status="fail",
                observed=f"no log group {group} for endpoint {endpoint}{ran}",
                next_step=(
                    f"invoke endpoint {endpoint} once (AgentCore creates its log group on first "
                    "use), or pass --endpoint with an endpoint of the runtime that has run"
                ),
            )
        try:
            found = discover_runtime_log_groups(logs, service)
        except AgentCoreLogGroupUnresolved as exc:
            return CheckResult(
                name=self.name,
                status="fail",
                observed=str(exc),
                next_step=f"check that runtime {service} is named by a name AgentCore accepts",
            )
        except AgentCoreError as exc:
            _raise_aws_cause(exc)
            raise
        if group not in found:
            listed = ", ".join(found) or "none"
            return CheckResult(
                name=self.name,
                status="fail",
                observed=(
                    f"the ingest's lookup of {service} lists {listed}, not {group}, so it would "
                    "not read this runtime's group"
                ),
                next_step=f"check that --runtime names the runtime whose group is {group}",
            )
        # A runtime created again under the same name left its old group behind; the ingest reads
        # it too, so it is named, not refused.
        earlier = [g for g in found if g != group]
        also = (
            f", and {', '.join(earlier)}, the group of an earlier runtime of this name"
            if earlier
            else ""
        )
        streams = _pages(
            logs,
            "describe_log_streams",
            "logStreams",
            logGroupName=group,
            logStreamNamePrefix=SPANS_STREAM,
        )
        if any(s.get("logStreamName") == SPANS_STREAM for s in streams):
            where = f"the {SPANS_STREAM} stream of {group} (unified telemetry)"
        else:
            where = f"{SHARED_SPANS_GROUP} (split telemetry: {group} has no {SPANS_STREAM} stream)"
        finding = f"endpoint {endpoint}'s spans land in {where}"
        reads = f"the ingest reads {SHARED_SPANS_GROUP} and {group}{also}"
        return CheckResult(
            name=self.name,
            status="pass",
            observed=f"{finding}; {reads}",
            finding=f"{finding}; {reads}" if earlier else finding,
        )


def _raise_aws_cause(exc: AgentCoreError) -> None:
    """Raise the AWS error under ``exc``, so the check reports it as unknown with its action."""
    cause = exc.__cause__
    if isinstance(cause, ClientError | BotoCoreError):
        raise cause from exc


class OmniDomainCheck:
    """A CloudWatch Omni domain is active.

    The Omni reads query the account's default telemetry and name no domain, and an account they
    work in can list none, so an empty listing is unknown, not a failure. Telling it apart would
    take a billed query, which the doctor never sends.
    """

    name: ClassVar[str] = "omni_domain"
    operations: ClassVar[frozenset[Operation]] = frozenset({("cloudwatchomni", "ListDomains")})

    def run(self, clients: AwsClients, target: DoctorTarget) -> CheckResult:
        """Find the named domain (or any domain) across all pages."""
        domains = list(_pages(clients.client("cloudwatchomni"), "list_domains", "items"))
        if not domains:
            return CheckResult(
                name=self.name,
                status="unknown",
                observed=f"no Omni domain listed in {target.region}; Omni reads may still work",
                next_step=(
                    "no Omni domain listed; Omni reads may still work, since they read the "
                    "account's default telemetry and name no domain: try a read with --omni (each "
                    "query is billed)"
                ),
                informational=True,
            )
        wanted = [d for d in domains if target.omni_domain in (None, d.get("name"))]
        active = [d for d in wanted if d.get("status") == "ACTIVE"]
        if active:
            names = ", ".join(sorted(str(d.get("name")) for d in active))
            return CheckResult(name=self.name, status="pass", observed=f"active: {names}")
        if wanted:
            return CheckResult(
                name=self.name,
                status="fail",
                observed=f"{target.omni_domain or 'a domain'} exists but is not active",
                next_step="wait for the Omni domain to finish creating, then check again",
            )
        missing = (
            f"no Omni domain named {target.omni_domain!r}"
            if target.omni_domain
            else ("no Omni domain")
        )
        return CheckResult(
            name=self.name,
            status="fail",
            observed=f"{missing} in {target.region}",
            next_step="create an Omni domain in the CloudWatch console, or check --omni-domain",
        )


class ContentExtractionCheck:
    """The runtime keeps prompts and responses on its spans."""

    name: ClassVar[str] = "content_extraction"
    operations: ClassVar[frozenset[Operation]] = frozenset(
        {
            ("bedrock-agentcore-control", "ListAgentRuntimes"),
            ("bedrock-agentcore-control", "GetAgentRuntime"),
        }
    )

    def run(self, clients: AwsClients, target: DoctorTarget) -> CheckResult:
        """Read the runtime's environment for the content-extraction opt-out."""
        runtime = _find_runtime(clients, target.runtime_name) if target.runtime_name else None
        if runtime is None:
            result = _no_runtime(self.name, target.runtime_name, target.region)
            if result.status == "unknown":
                return replace(
                    result,
                    next_step=(
                        f"pass --runtime NAME, or make sure {CONTENT_EXTRACTION_VAR}=true is "
                        "set where the agent runs"
                    ),
                )
            return result
        runtime_id = runtime["agentRuntimeId"]
        detail = clients.client("bedrock-agentcore-control").get_agent_runtime(  # pyright: ignore[reportAttributeAccessIssue]
            agentRuntimeId=runtime_id
        )
        env: dict[str, str] = detail.get("environmentVariables") or {}
        fix = f"set {CONTENT_EXTRACTION_VAR}=true in the runtime's environment and redeploy"
        if CONTENT_EXTRACTION_VAR not in env:
            return CheckResult(
                name=self.name,
                status="unknown",
                observed=f"{CONTENT_EXTRACTION_VAR} is not set on the runtime",
                next_step=f"{fix} (unless the agent's image sets it)",
            )
        value = env[CONTENT_EXTRACTION_VAR]
        observed = f"{CONTENT_EXTRACTION_VAR}={value}"
        # The name reads inverted: "true" opts out of moving content into log events.
        if value.strip().lower() == "true":
            return CheckResult(name=self.name, status="pass", observed=observed)
        return CheckResult(name=self.name, status="fail", observed=observed, next_step=fix)


DEFAULT_CHECKS: tuple[Check, ...] = (
    RegionCheck(),
    TransactionSearchCheck(),
    IndexingCheck(),
    SpanLogGroupCheck(),
    RuntimeLogGroupCheck(),
    OmniDomainCheck(),
    ContentExtractionCheck(),
)


def allowed_operations(checks: Sequence[Check]) -> frozenset[Operation]:
    """Every operation ``checks`` declare, plus the identity call that runs first."""
    declared = {op for check in checks for op in check.operations}
    return frozenset({*declared, ("sts", "GetCallerIdentity")})


def read_only_guard(checks: Sequence[Check]) -> ReadOnlyGuard:
    """The guard every doctor client carries."""
    return ReadOnlyGuard(allowed_operations(checks))


# The services only an AgentCore account answers on. Once the region check finds AgentCore isn't
# offered, a check calling one of them can only fail to connect, so it is not run. Omni is read
# here only for AgentCore's traces.
_AGENTCORE_SERVICES = frozenset(
    {"bedrock-agentcore", "bedrock-agentcore-control", "cloudwatchomni"}
)


def run_checks(checks: Sequence[Check], clients: AwsClients, target: DoctorTarget) -> DoctorReport:
    """Confirm the identity, then run every check, isolating each one's AWS failures.

    When STS in the target region refuses the credentials as an invalid token, as it does in an
    opt-in region the account has not enabled, and the global STS endpoint accepts them, the
    region is what is wrong: the region check fails saying so, and no other check runs, since
    every regional call would be refused the same way. When STS answers that it is deactivated in
    the region (``RegionDisabledException``), the identity is confirmed through the global
    endpoint, the region check fails saying STS is turned off there in the account's settings,
    and the other checks run, since only STS is off. Once the region check finds AgentCore isn't
    offered in the region, the checks that call an AgentCore service are not run: each is
    unknown, saying AgentCore isn't offered there.

    Raises:
        AwsCredentialsMissing: No credentials were found, or both STS endpoints refused them.
        AgentCoreError: The identity could not be confirmed for another reason, a throttled
            call included.
    """
    identity, region_failure = _identity(clients, target)
    if region_failure is not None and not region_failure.others_run:
        return DoctorReport(
            target=target,
            identity=identity,
            results=tuple(
                region_failure.result
                if isinstance(c, RegionCheck)
                else _region_not_enabled(c, target)
                for c in checks
            ),
        )
    results: list[CheckResult] = []
    offered = True
    for check in checks:
        if not offered and any(service in _AGENTCORE_SERVICES for service, _ in check.operations):
            results.append(_not_offered(check, target))
            continue
        if isinstance(check, RegionCheck) and region_failure is not None:
            results.append(region_failure.result)
            continue
        result = _run_one(check, clients, target)
        if isinstance(check, RegionCheck) and result.status == "fail":
            offered = False
        results.append(result)
    return DoctorReport(target=target, identity=identity, results=tuple(results))


@dataclass(frozen=True)
class _RegionFailure:
    """The region check's failure found while confirming the identity, and whether to go on."""

    result: CheckResult
    others_run: bool


# What STS in an opt-in region the account has not enabled answers credentials valid elsewhere.
_INVALID_TOKEN = frozenset({"InvalidClientTokenId", "UnrecognizedClientException"})
# What STS answers in a region where the account has turned its regional endpoint off.
_STS_DEACTIVATED = "RegionDisabledException"


def _identity(clients: AwsClients, target: DoctorTarget) -> tuple[str, _RegionFailure | None]:
    """The caller's ARN, and the region check's failure when STS in the region is the fault.

    STS in a region the account has not enabled refuses credentials that work everywhere else as
    an invalid token, which reads as no credentials at all. So that answer, and STS's answer that
    it is deactivated in the region, are asked again of the global endpoint; when it accepts the
    credentials, the region is what is wrong, and the global identity is the caller's. Any other
    answer, a throttled call included, is the regional call's own failure and is raised.
    """
    from calibrated_agent_evaluation.agentcore.session import GLOBAL_STS_REGION

    try:
        return clients.caller_identity(), None
    except AgentCoreError as exc:
        refusal = exc.__cause__
        code = (
            refusal.response.get("Error", {}).get("Code")
            if isinstance(refusal, ClientError)
            else None
        )
        if code not in _INVALID_TOKEN and code != _STS_DEACTIVATED:
            raise
        regional = exc
    try:
        identity = clients.caller_identity(region=GLOBAL_STS_REGION)
    except AgentCoreError:
        # Refused everywhere: the credentials are what is wrong, as the regional answer said.
        raise regional from refusal
    region = target.region
    if code == _STS_DEACTIVATED:
        return identity, _RegionFailure(
            CheckResult(
                name=RegionCheck.name,
                status="fail",
                observed=(
                    f"STS answered {code} in {region}, and the global STS endpoint confirmed the "
                    f"caller as {identity}: STS is deactivated for {region} in this account's "
                    "settings"
                ),
                next_step=(
                    f"STS is deactivated for {region} in this account's settings, so commands "
                    "that confirm the identity there fail: activate the region's STS endpoint "
                    "(IAM account settings, Security Token Service), or pass --region another "
                    "region"
                ),
            ),
            others_run=True,
        )
    return identity, _RegionFailure(
        CheckResult(
            name=RegionCheck.name,
            status="fail",
            observed=(
                f"STS in {region} refused the credentials ({code}), and the global STS endpoint "
                f"accepted them as {identity}: {region} is not enabled for this account"
            ),
            next_step=(
                f"{region} isn't enabled for this account: enable it (an opt-in region, in the "
                "account's AWS Regions settings), or pass --region a region the account has "
                "enabled"
            ),
        ),
        others_run=False,
    )


def _region_not_enabled(check: Check, target: DoctorTarget) -> CheckResult:
    return CheckResult(
        name=check.name,
        status="unknown",
        observed=f"not checked: {target.region} isn't enabled for this account",
        next_step=(
            f"{target.region} isn't enabled for this account; enable it, or pass --region a "
            "region the account has enabled"
        ),
    )


def _not_offered(check: Check, target: DoctorTarget) -> CheckResult:
    return CheckResult(
        name=check.name,
        status="unknown",
        observed=f"not checked: AgentCore isn't offered in {target.region}",
        next_step=(
            f"AgentCore isn't offered in {target.region}; pick a region where it is and pass it "
            "with --region"
        ),
    )


def _run_one(check: Check, clients: AwsClients, target: DoctorTarget) -> CheckResult:
    # Only AWS errors are turned into "unknown"; a guard refusal (an AgentCoreError) is a bug in
    # the check and propagates.
    try:
        return check.run(clients, target)
    except ClientError as exc:
        return _client_error_result(check, exc)
    except (EndpointConnectionError, ConnectTimeoutError, ReadTimeoutError) as exc:
        return CheckResult(
            name=check.name, status="unknown", observed=str(exc), next_step="retry; network"
        )
    except BotoCoreError as exc:
        return CheckResult(
            name=check.name,
            status="unknown",
            observed=f"{type(exc).__name__}: {exc}",
            next_step="retry; if it persists, run with --explain and report it",
        )


def _client_error_result(check: Check, exc: ClientError) -> CheckResult:
    name = check.name
    code = exc.response.get("Error", {}).get("Code", "")
    operation = exc.operation_name
    # ClientError carries no service name; the check's own declared operations say which it was.
    service = next((svc for svc, op in check.operations if op == operation), "aws")
    action = f"{_IAM_PREFIX.get(service, service)}:{operation}"
    if code in _DENIED:
        return CheckResult(
            name=name, status="unknown", observed=f"{action} denied", next_step=f"grant {action}"
        )
    if code in _THROTTLED:
        return CheckResult(
            name=name,
            status="unknown",
            observed=f"{action} throttled",
            next_step="retry; network or throttling",
        )
    return CheckResult(
        name=name,
        status="unknown",
        observed=f"{action} failed: {code or 'unknown error'}",
        next_step="retry; if it persists, run with --explain and report it",
    )
