# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""`calibrated-agent-evaluation doctor --agentcore` checks report pass, fail or unknown from real
AWS response shapes."""

from __future__ import annotations

from contextlib import ExitStack
from datetime import UTC, datetime
from typing import Any

import pytest

pytest.importorskip("boto3")

import boto3
from botocore.exceptions import EndpointConnectionError, ReadTimeoutError, UnknownEndpointError
from botocore.stub import Stubber

from calibrated_agent_evaluation.agentcore import AgentCoreError, AwsClients
from calibrated_agent_evaluation.agentcore.doctor import (
    DEFAULT_CHECKS,
    CheckResult,
    ContentExtractionCheck,
    DoctorReport,
    DoctorTarget,
    IndexingCheck,
    OmniDomainCheck,
    RegionCheck,
    RuntimeLogGroupCheck,
    SpanLogGroupCheck,
    read_only_guard,
    run_checks,
)
from calibrated_agent_evaluation.schema.errors import CalibratedAgentEvaluationDataError

_REGION = "us-west-2"
_RUNTIME_ID = "nl_sql_agent-AbCdEf1234"
_NOW = datetime(2026, 10, 20, tzinfo=UTC)


def _runtime_summary(name: str = "nl_sql_agent", runtime_id: str = _RUNTIME_ID) -> dict[str, Any]:
    return {
        "agentRuntimeArn": f"arn:aws:bedrock-agentcore:{_REGION}:000000000000:runtime/{runtime_id}",
        "agentRuntimeId": runtime_id,
        "agentRuntimeVersion": "24",
        "agentRuntimeName": name,
        "description": "fixture runtime",
        "lastUpdatedAt": _NOW,
        "status": "READY",
    }


def _runtime_detail(env: dict[str, str] | None) -> dict[str, Any]:
    detail: dict[str, Any] = {
        "agentRuntimeArn": _runtime_summary()["agentRuntimeArn"],
        "agentRuntimeName": "nl_sql_agent",
        "agentRuntimeId": _RUNTIME_ID,
        "agentRuntimeVersion": "24",
        "createdAt": _NOW,
        "lastUpdatedAt": _NOW,
        "roleArn": "arn:aws:iam::000000000000:role/runtime",
        "networkConfiguration": {"networkMode": "PUBLIC"},
        "status": "READY",
        "lifecycleConfiguration": {"idleRuntimeSessionTimeout": 900, "maxLifetime": 28800},
    }
    if env is not None:
        detail["environmentVariables"] = env
    return detail


def _domain(name: str = "nl-sql-agent", status: str = "ACTIVE") -> dict[str, Any]:
    return {
        "domainId": "dom-1234567890",
        "domainArn": f"arn:aws:cloudwatch:{_REGION}:000000000000:domain/dom-1234567890",
        "name": name,
        "region": _REGION,
        "createdAt": _NOW,
        "updatedAt": _NOW,
        "status": status,
    }


def _group(endpoint: str = "DEFAULT", runtime_id: str = _RUNTIME_ID) -> str:
    return f"/aws/bedrock-agentcore/runtimes/{runtime_id}-{endpoint}"


def _indexing(percent: float) -> dict[str, Any]:
    return {
        "IndexingRules": [
            {"Name": "Default", "Rule": {"Probabilistic": {"DesiredSamplingPercentage": percent}}}
        ]
    }


class Account:
    """Stubbed AWS clients for one region, guarded exactly as the doctor command guards them."""

    def __init__(self, raises: dict[str, Exception] | None = None) -> None:
        session = boto3.Session(
            region_name=_REGION, aws_access_key_id="testing", aws_secret_access_key="testing"
        )
        failures = raises or {}

        def network(**kwargs: Any) -> None:
            # Stands in for the transport failing on these operations; runs before the stub.
            failure = failures.get(kwargs["model"].name)
            if failure is not None:
                raise failure

        self.clients = AwsClients(session, handlers=[read_only_guard(DEFAULT_CHECKS), network])
        self.stubs: dict[str, Stubber] = {}
        self.respond(
            "sts",
            "get_caller_identity",
            {
                "UserId": "AROA:live",
                "Account": "000000000000",
                "Arn": "arn:aws:sts::000000000000:assumed-role/calibrated-agent-evaluation-live/s",
            },
        )

    def stub(self, service: str) -> Stubber:
        if service not in self.stubs:
            self.stubs[service] = Stubber(self.clients.client(service))
        return self.stubs[service]

    def respond(self, service: str, method: str, response: dict[str, Any]) -> Account:
        self.stub(service).add_response(method, response)
        return self

    def fail(self, service: str, method: str, code: str) -> Account:
        self.stub(service).add_client_error(method, service_error_code=code, http_status_code=400)
        return self

    def healthy(
        self,
        *,
        runtime_pages: int = 1,
        domain_pages: int = 1,
        span_pages: int = 1,
        layout: str = "split",
        region_call: bool = True,
        omni_listed: bool = True,
    ) -> Account:
        if region_call:
            self.respond("bedrock-agentcore-control", "list_evaluators", {"evaluators": []})
        self.respond(
            "xray",
            "get_trace_segment_destination",
            {"Destination": "CloudWatchLogs", "Status": "ACTIVE"},
        )
        self.respond("xray", "get_indexing_rules", _indexing(100.0))
        self._paged(
            "logs",
            "describe_log_groups",
            "logGroups",
            {"logGroupName": "aws/spans"},
            {"logGroupName": "aws/spans-archive"},
            span_pages,
            "nextToken",
        )
        self._runtime_listing(runtime_pages)
        self.endpoint_groups({"DEFAULT": layout})
        if omni_listed:
            self._paged(
                "cloudwatchomni",
                "list_domains",
                "items",
                _domain(),
                _domain("other"),
                domain_pages,
                "nextToken",
            )
        else:
            self.respond("cloudwatchomni", "list_domains", {"items": []})
        self._runtime_listing(runtime_pages)
        self.respond(
            "bedrock-agentcore-control",
            "get_agent_runtime",
            _runtime_detail({"AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT": "true"}),
        )
        return self

    def endpoint_groups(
        self,
        layouts: dict[str, str],
        *,
        endpoint: str = "DEFAULT",
        found: tuple[str, ...] | None = None,
    ) -> None:
        """The runtime's log group listings, and the ``spans`` stream probe of ``endpoint``'s.

        ``layouts`` maps each endpoint that has run to ``split`` or ``unified``; a unified
        endpoint's group holds a ``spans`` stream. ``found`` is what the ingest's lookup by
        service name lists (the runtime's group for ``endpoint`` by default); an endpoint with
        no group, or a lookup that lists others only, ends the check before the stream probe.
        """
        group = _group(endpoint)
        self.respond(
            "logs",
            "describe_log_groups",
            {"logGroups": [{"logGroupName": _group(e)} for e in sorted(layouts)]},
        )
        if endpoint not in layouts:
            return
        listed = (group,) if found is None else found
        self.respond(
            "logs", "describe_log_groups", {"logGroups": [{"logGroupName": g} for g in listed]}
        )
        if group not in listed:
            return
        unified = layouts[endpoint] == "unified"
        self.stub("logs").add_response(
            "describe_log_streams",
            {"logStreams": [{"logStreamName": "spans"}] if unified else []},
            {"logGroupName": group, "logStreamNamePrefix": "spans"},
        )

    def _runtime_listing(self, pages: int) -> None:
        self._paged(
            "bedrock-agentcore-control",
            "list_agent_runtimes",
            "agentRuntimes",
            _runtime_summary(),
            _runtime_summary("other", "other-0000000001"),
            pages,
            "nextToken",
        )

    def _paged(
        self, service: str, method: str, key: str, target: Any, filler: Any, pages: int, token: str
    ) -> None:
        for page in range(1, pages):
            self.respond(service, method, {key: [filler], token: f"page-{page + 1}"})
        self.respond(service, method, {key: [target]})

    def run(self, target: DoctorTarget, checks: tuple[Any, ...] = DEFAULT_CHECKS) -> Any:
        with ExitStack() as stack:
            for stub in self.stubs.values():
                stack.enter_context(stub)
            return run_checks(checks, self.clients, target)


def _target(**kw: Any) -> DoctorTarget:
    base: dict[str, Any] = {
        "region": _REGION,
        "runtime_name": "nl_sql_agent",
        "omni_domain": "nl-sql-agent",
    }
    return DoctorTarget(**{**base, **kw})


def _by_name(report: Any) -> dict[str, CheckResult]:
    return {r.name: r for r in report.results}


_LANDS_IN = {
    "split": "endpoint DEFAULT's spans land in aws/spans",
    "unified": f"endpoint DEFAULT's spans land in the spans stream of {_group()}",
}


@pytest.mark.parametrize("layout", ["split", "unified"])
def test_a_healthy_account_passes_all_seven_checks_with_what_was_observed(layout: str) -> None:
    account = Account().healthy(layout=layout)
    report = account.run(_target())

    results = _by_name(report)
    assert report.ok
    assert list(results) == [
        "region",
        "transaction_search",
        "indexing",
        "span_log_group",
        "runtime_log_group",
        "omni_domain",
        "content_extraction",
    ]
    assert results["transaction_search"].observed == "Destination=CloudWatchLogs Status=ACTIVE"
    assert "100.0%" in results["indexing"].observed
    # Ready means the ingest reads this endpoint: its group is the one found, and where its spans
    # land is named, in either layout.
    assert _LANDS_IN[layout] in results["runtime_log_group"].observed
    assert f"the ingest reads aws/spans and {_group()}" in results["runtime_log_group"].observed
    assert results["content_extraction"].observed == "AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT=true"
    assert report.identity.endswith("assumed-role/calibrated-agent-evaluation-live/s")
    account.stub("logs").assert_no_pending_responses()


def test_a_runtime_with_split_and_unified_endpoints_is_checked_for_the_endpoint_named() -> None:
    account = Account()
    account.respond(
        "bedrock-agentcore-control",
        "list_agent_runtimes",
        {"agentRuntimes": [_runtime_summary()]},
    )
    account.endpoint_groups({"DEFAULT": "split", "live": "unified"}, endpoint="live")

    (result,) = account.run(_target(endpoint="live"), checks=(RuntimeLogGroupCheck(),)).results

    assert result.status == "pass", result
    assert result.finding == (
        f"endpoint live's spans land in the spans stream of {_group('live')} (unified telemetry)"
    )
    account.stub("logs").assert_no_pending_responses()


def test_an_endpoint_that_has_not_run_fails_naming_the_endpoints_that_have() -> None:
    account = Account()
    account.respond(
        "bedrock-agentcore-control",
        "list_agent_runtimes",
        {"agentRuntimes": [_runtime_summary()]},
    )
    account.endpoint_groups({"DEFAULT": "unified"}, endpoint="live")

    (result,) = account.run(_target(endpoint="live"), checks=(RuntimeLogGroupCheck(),)).results

    assert result.status == "fail"
    assert f"no log group {_group('live')} for endpoint live" in result.observed
    assert "the endpoints with a group are DEFAULT" in result.observed
    assert result.next_step is not None
    assert "invoke endpoint live once" in result.next_step


def test_a_recreated_runtimes_old_group_is_named_as_read_and_the_endpoint_is_ready() -> None:
    # A runtime deleted and created again under the same name leaves its old group behind; the
    # ingest reads every group of the name, so the endpoint is ready, and the old group is named,
    # with nothing to remove.
    old = _group(runtime_id="nl_sql_agent-ZzZzZz9876")
    account = Account()
    account.respond(
        "bedrock-agentcore-control",
        "list_agent_runtimes",
        {"agentRuntimes": [_runtime_summary()]},
    )
    account.endpoint_groups({"DEFAULT": "unified"}, found=(_group(), old))

    (result,) = account.run(_target(), checks=(RuntimeLogGroupCheck(),)).results

    assert result.status == "pass", result
    assert result.finding is not None
    assert old in result.finding
    assert f"the ingest reads aws/spans and {_group()}" in result.finding
    assert "remove" not in result.finding + result.observed
    account.stub("logs").assert_no_pending_responses()


def test_a_lookup_that_lists_only_another_runtimes_group_names_each_group() -> None:
    other = _group(runtime_id="nl_sql_agent-ZzZzZz9876")
    account = Account()
    account.respond(
        "bedrock-agentcore-control",
        "list_agent_runtimes",
        {"agentRuntimes": [_runtime_summary()]},
    )
    account.endpoint_groups({"DEFAULT": "unified"}, found=(other,))

    (result,) = account.run(_target(), checks=(RuntimeLogGroupCheck(),)).results

    assert result.status == "fail"
    assert other in result.observed
    assert _group() in result.observed
    assert result.next_step is not None
    assert "remove" not in result.next_step


def test_a_denied_stream_probe_is_unknown_naming_the_action() -> None:
    account = Account()
    account.respond(
        "bedrock-agentcore-control",
        "list_agent_runtimes",
        {"agentRuntimes": [_runtime_summary()]},
    )
    account.respond("logs", "describe_log_groups", {"logGroups": [{"logGroupName": _group()}]})
    account.respond("logs", "describe_log_groups", {"logGroups": [{"logGroupName": _group()}]})
    account.fail("logs", "describe_log_streams", "AccessDeniedException")

    (result,) = account.run(_target(), checks=(RuntimeLogGroupCheck(),)).results

    assert result.status == "unknown"
    assert result.next_step == "grant logs:DescribeLogStreams"


def test_a_target_endpoint_that_is_not_an_endpoint_name_is_refused() -> None:
    with pytest.raises(CalibratedAgentEvaluationDataError, match="not an AgentCore endpoint name"):
        _target(endpoint="live/../x")


def test_targets_on_the_second_page_of_a_listing_are_found() -> None:
    report = Account().healthy(runtime_pages=2, domain_pages=2, span_pages=2).run(_target())

    assert report.ok, [r for r in report.results if r.status != "pass"]


def test_a_denied_call_is_unknown_naming_the_action_and_the_rest_still_run() -> None:
    account = Account()
    account.respond("bedrock-agentcore-control", "list_evaluators", {"evaluators": []})
    account.respond(
        "xray",
        "get_trace_segment_destination",
        {"Destination": "CloudWatchLogs", "Status": "ACTIVE"},
    )
    account.fail("xray", "get_indexing_rules", "AccessDeniedException")

    report = account.run(_target(), checks=DEFAULT_CHECKS[:3])

    results = _by_name(report)
    assert results["indexing"].status == "unknown"
    assert results["indexing"].next_step == "grant xray:GetIndexingRules"
    assert results["region"].status == "pass"
    assert results["transaction_search"].status == "pass"


def test_network_and_throttling_failures_are_unknown_and_the_other_checks_still_pass() -> None:
    account = Account(
        raises={
            "GetIndexingRules": ReadTimeoutError(
                endpoint_url=f"https://xray.{_REGION}.amazonaws.com"
            ),
            "DescribeLogGroups": EndpointConnectionError(
                endpoint_url=f"https://logs.{_REGION}.amazonaws.com"
            ),
        }
    ).healthy()
    account.stubs["cloudwatchomni"] = Stubber(account.clients.client("cloudwatchomni"))
    account.fail("cloudwatchomni", "list_domains", "ThrottlingException")

    results = _by_name(account.run(_target()))

    for name, observed in (
        ("indexing", "timeout"),
        ("span_log_group", "could not connect"),
        ("runtime_log_group", "could not connect"),
        ("omni_domain", "throttled"),
    ):
        assert results[name].status == "unknown", results[name]
        assert observed in results[name].observed.lower()
        assert results[name].next_step
    for name in ("region", "transaction_search", "content_extraction"):
        assert results[name].status == "pass", results[name]


def test_after_the_region_check_fails_the_agentcore_checks_say_agentcore_is_not_offered_there() -> (
    None
):
    # AgentCore has no endpoint in the region, and its services' hosts don't answer there either.
    unreachable = {
        op: EndpointConnectionError(endpoint_url=f"https://{op.lower()}.{_REGION}.amazonaws.com")
        for op in ("ListAgentRuntimes", "GetAgentRuntime", "ListDomains")
    }
    account = Account(
        raises={
            "ListEvaluators": UnknownEndpointError(service_name="x", region_name=_REGION),
            **unreachable,
        }
    )
    account.respond(
        "xray",
        "get_trace_segment_destination",
        {"Destination": "CloudWatchLogs", "Status": "ACTIVE"},
    )
    account.respond("xray", "get_indexing_rules", _indexing(100.0))
    account.respond("logs", "describe_log_groups", {"logGroups": [{"logGroupName": "aws/spans"}]})

    results = _by_name(account.run(_target()))

    assert results["region"].status == "fail"
    for name in ("transaction_search", "indexing", "span_log_group"):
        assert results[name].status == "pass", results[name]
    for name in ("runtime_log_group", "omni_domain", "content_extraction"):
        result = results[name]
        assert result.status == "unknown", result
        assert f"AgentCore isn't offered in {_REGION}" in result.observed
        assert result.next_step is not None
        assert f"AgentCore isn't offered in {_REGION}" in result.next_step
        assert "--region" in result.next_step
        assert "network" not in result.next_step


_GLOBAL_ARN = "arn:aws:sts::000000000000:assumed-role/calibrated-agent-evaluation-live/g"


def _sts_refuses_in_the_region(account: Account, code: str, *, globally: bool) -> Account:
    """STS in the target region refuses with ``code``; the global endpoint does too, or answers."""
    from calibrated_agent_evaluation.agentcore.session import GLOBAL_STS_REGION

    account.stubs["sts"] = Stubber(account.clients.client("sts"))
    account.fail("sts", "get_caller_identity", code)
    worldwide = Stubber(account.clients.client("sts", region=GLOBAL_STS_REGION))
    if globally:
        worldwide.add_client_error(
            "get_caller_identity", service_error_code=code, http_status_code=403
        )
    else:
        worldwide.add_response(
            "get_caller_identity",
            {"UserId": "AROA:g", "Account": "000000000000", "Arn": _GLOBAL_ARN},
        )
    account.stubs["sts-global"] = worldwide
    return account


def test_a_disabled_opt_in_region_fails_the_region_check_not_the_credentials() -> None:
    # STS in an opt-in region the account has not enabled refuses credentials that work: seen
    # live as "no AWS credentials", with no check run.
    account = _sts_refuses_in_the_region(Account(), "InvalidClientTokenId", globally=False)

    report = account.run(_target())

    results = _by_name(report)
    assert report.identity == _GLOBAL_ARN
    assert results["region"].status == "fail"
    assert f"{_REGION} is not enabled for this account" in results["region"].observed
    assert results["region"].next_step is not None
    assert "--region" in results["region"].next_step
    # Every other check would be refused the same way, so none is run.
    for name, result in results.items():
        if name != "region":
            assert result.status == "unknown", result
            assert f"{_REGION} isn't enabled for this account" in result.observed
    for stub in account.stubs.values():
        stub.assert_no_pending_responses()


def test_credentials_both_sts_endpoints_refuse_are_reported_as_the_credentials() -> None:
    from calibrated_agent_evaluation.agentcore.errors import AwsCredentialsMissing

    account = _sts_refuses_in_the_region(Account(), "InvalidClientTokenId", globally=True)

    with pytest.raises(AwsCredentialsMissing, match="expired or invalid"):
        account.run(_target())


@pytest.mark.parametrize(
    ("code", "error"),
    [("ExpiredToken", "expired or invalid"), ("Throttling", "could not confirm the AWS identity")],
)
def test_a_regional_sts_failure_that_is_not_a_disabled_region_is_not_retried_globally(
    code: str, error: str
) -> None:
    # An expired token, or STS throttling in the region, says nothing about the region being
    # enabled: the global endpoint is not asked, and the regional failure is the one reported.
    account = _sts_refuses_in_the_region(Account(), code, globally=False)

    with pytest.raises(AgentCoreError, match=error):
        account.run(_target())

    with pytest.raises(AssertionError):  # the global answer queued was never asked for
        account.stubs["sts-global"].assert_no_pending_responses()


def test_sts_deactivated_in_the_region_gets_its_own_message_and_the_other_checks_run() -> None:
    account = _sts_refuses_in_the_region(Account(), "RegionDisabledException", globally=False)
    account.healthy(region_call=False)

    report = account.run(_target())

    results = _by_name(report)
    assert report.identity == _GLOBAL_ARN
    assert results["region"].status == "fail"
    assert results["region"].next_step is not None
    assert f"STS is deactivated for {_REGION} in this account's settings" in (
        results["region"].next_step
    )
    assert "isn't enabled" not in results["region"].next_step
    # Only STS is off in the region, so the rest are checked as ever.
    assert all(r.status == "pass" for name, r in results.items() if name != "region"), results
    for stub in account.stubs.values():
        stub.assert_no_pending_responses()


def test_a_disabled_region_is_named_in_the_plain_output_not_missing_credentials(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    account = _sts_refuses_in_the_region(Account(), "InvalidClientTokenId", globally=False)

    code, out = _cli(account, monkeypatch, capsys)

    assert code == 1
    assert f"[fail] region: {_REGION} isn't enabled for this account" in out.err
    assert "No AWS credentials" not in out.err


def test_an_expired_token_is_not_called_missing_credentials_in_the_plain_message(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_EXPLAIN", raising=False)
    account = _sts_refuses_in_the_region(Account(), "ExpiredToken", globally=True)

    code, out = _cli(account, monkeypatch, capsys)

    assert code == 1
    assert "expired or invalid" in out.err
    assert "No AWS credentials were found" not in out.err
    assert "aws sso login" in out.err


class _FakeEndpointClient:
    def __init__(self, error: Exception | None) -> None:
        self.error = error
        self.meta = type(
            "Meta",
            (),
            {"endpoint_url": f"https://bedrock-agentcore-control.{_REGION}.amazonaws.com"},
        )

    def list_evaluators(self, **_: Any) -> dict[str, Any]:
        if self.error is not None:
            raise self.error
        return {"evaluators": []}


class _FakeClients:
    def __init__(self, error: Exception | None) -> None:
        self._client = _FakeEndpointClient(error)

    def client(self, _service: str) -> _FakeEndpointClient:
        return self._client


def _region(error: Exception | None, resolves: dict[str, bool] | None = None) -> CheckResult:
    table = resolves or {}

    def resolve(host: str) -> bool:
        return table.get(host, True)

    check = RegionCheck(resolves=resolve)
    return check.run(_FakeClients(error), _target())  # type: ignore[arg-type]


_AGENTCORE_HOST = f"bedrock-agentcore-control.{_REGION}.amazonaws.com"
_STS_HOST = f"sts.{_REGION}.amazonaws.com"


def test_region_classification_separates_a_missing_endpoint_from_a_dead_network() -> None:
    from botocore.exceptions import ClientError, ConnectTimeoutError

    denied = ClientError({"Error": {"Code": "AccessDeniedException"}}, "ListEvaluators")
    throttled = ClientError({"Error": {"Code": "ThrottlingException"}}, "ListEvaluators")
    dns = EndpointConnectionError(endpoint_url=f"https://{_AGENTCORE_HOST}")

    assert _region(None).status == "pass"
    assert _region(denied).status == "pass"
    assert _region(throttled).status == "unknown"
    assert _region(UnknownEndpointError(service_name="x", region_name=_REGION)).status == "fail"
    assert _region(dns, {_AGENTCORE_HOST: False, _STS_HOST: True}).status == "fail"
    assert _region(dns, {_AGENTCORE_HOST: False, _STS_HOST: False}).status == "unknown"
    assert _region(ConnectTimeoutError(endpoint_url="https://x")).status == "unknown"


def test_a_dns_lookup_error_during_classification_is_unknown() -> None:
    dns = EndpointConnectionError(endpoint_url="https://raise")

    def resolver_down(_host: str) -> bool:
        raise OSError("resolver down")

    check = RegionCheck(resolves=resolver_down)
    result = check.run(_FakeClients(dns), _target())  # type: ignore[arg-type]

    assert result.status == "unknown"
    assert result.next_step == "retry; network"


def _indexing_result(response: dict[str, Any]) -> CheckResult:
    account = Account().respond("xray", "get_indexing_rules", response)
    (result,) = account.run(_target(), checks=(IndexingCheck(),)).results
    return result


def test_one_percent_indexing_fails_with_the_command_that_raises_it() -> None:
    result = _indexing_result(_indexing(1.0))

    assert result.status == "fail"
    assert "1.0%" in result.observed
    assert result.next_step is not None
    assert "update-indexing-rule --name Default" in result.next_step
    assert 'DesiredSamplingPercentage":100' in result.next_step


def test_full_indexing_passes_and_a_missing_default_rule_fails() -> None:
    assert _indexing_result(_indexing(100.0)).status == "pass"
    other = {
        "IndexingRules": [
            {"Name": "Custom", "Rule": {"Probabilistic": {"DesiredSamplingPercentage": 100.0}}}
        ]
    }
    assert _indexing_result(other).status == "fail"


def _content_result(
    env: dict[str, str] | None, runtime_name: str | None = "nl_sql_agent"
) -> CheckResult:
    account = Account()
    if runtime_name is not None:
        account.respond(
            "bedrock-agentcore-control",
            "list_agent_runtimes",
            {"agentRuntimes": [_runtime_summary()]},
        )
        account.respond("bedrock-agentcore-control", "get_agent_runtime", _runtime_detail(env))
    (result,) = account.run(
        _target(runtime_name=runtime_name), checks=(ContentExtractionCheck(),)
    ).results
    return result


def test_content_extraction_passes_only_when_the_runtime_keeps_content_on_spans() -> None:
    var = "AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT"

    assert _content_result({var: "true"}).status == "pass"
    off = _content_result({var: "false"})
    assert off.status == "fail"
    assert off.next_step is not None
    assert f"{var}=true" in off.next_step
    assert _content_result({}).status == "unknown"
    assert _content_result(None).status == "unknown"


def test_content_extraction_without_a_runtime_is_unknown_and_names_the_variable() -> None:
    result = _content_result(None, runtime_name=None)

    assert result.status == "unknown"
    assert result.next_step is not None
    assert "AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT=true" in result.next_step
    assert "--runtime" in result.next_step


def test_an_unknown_runtime_name_fails_the_runtime_checks() -> None:
    account = Account()
    account.respond(
        "bedrock-agentcore-control",
        "list_agent_runtimes",
        {"agentRuntimes": [_runtime_summary("other")]},
    )

    (result,) = account.run(_target(), checks=(RuntimeLogGroupCheck(),)).results

    assert result.status == "fail"
    assert "nl_sql_agent" in result.observed
    assert "name, id or ARN" in result.observed


def test_a_runtime_arn_given_to_runtime_finds_the_runtime() -> None:
    account = Account()
    account.respond(
        "bedrock-agentcore-control",
        "list_agent_runtimes",
        {"agentRuntimes": [_runtime_summary("other", "other-0000000001"), _runtime_summary()]},
    )
    account.respond(
        "bedrock-agentcore-control",
        "get_agent_runtime",
        _runtime_detail({"AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT": "true"}),
    )

    (result,) = account.run(
        _target(runtime_name=_runtime_summary()["agentRuntimeArn"]),
        checks=(ContentExtractionCheck(),),
    ).results

    assert result.status == "pass", result
    account.stub("bedrock-agentcore-control").assert_no_pending_responses()


def test_a_runtime_arn_of_another_region_says_to_pass_its_region() -> None:
    arn = f"arn:aws:bedrock-agentcore:eu-west-1:000000000000:runtime/{_RUNTIME_ID}"
    account = Account()

    (result,) = account.run(_target(runtime_name=arn), checks=(ContentExtractionCheck(),)).results

    # The ARN names a runtime of another region; the region read is not searched for it.
    assert result.status == "fail", result
    assert result.next_step == "pass --region eu-west-1, the runtime ARN's region"
    account.stub("bedrock-agentcore-control").assert_no_pending_responses()


def test_a_runtime_arn_of_another_account_is_not_matched_by_its_id() -> None:
    arn = f"arn:aws:bedrock-agentcore:{_REGION}:999999999999:runtime/{_RUNTIME_ID}"
    account = Account()
    account.respond(
        "bedrock-agentcore-control", "list_agent_runtimes", {"agentRuntimes": [_runtime_summary()]}
    )

    (result,) = account.run(_target(runtime_name=arn), checks=(ContentExtractionCheck(),)).results

    assert result.status == "fail", result
    assert "name, id or ARN" in result.observed


def test_a_runtime_id_given_to_runtime_finds_the_runtime() -> None:
    account = Account()
    account.respond(
        "bedrock-agentcore-control",
        "list_agent_runtimes",
        {"agentRuntimes": [_runtime_summary("other", "other-0000000001"), _runtime_summary()]},
    )
    account.respond(
        "bedrock-agentcore-control",
        "get_agent_runtime",
        _runtime_detail({"AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT": "true"}),
    )

    (result,) = account.run(
        _target(runtime_name=_RUNTIME_ID), checks=(ContentExtractionCheck(),)
    ).results

    assert result.status == "pass", result
    account.stub("bedrock-agentcore-control").assert_no_pending_responses()


def test_a_missing_span_log_group_fails_with_a_next_step() -> None:
    account = Account().respond(
        "logs", "describe_log_groups", {"logGroups": [{"logGroupName": "aws/spans-old"}]}
    )

    (result,) = account.run(_target(), checks=(SpanLogGroupCheck(),)).results

    assert result.status == "fail"
    assert result.next_step


def _omni(items: list[dict[str, Any]], **target: Any) -> CheckResult:
    account = Account().respond("cloudwatchomni", "list_domains", {"items": items})
    (result,) = account.run(_target(**target), checks=(OmniDomainCheck(),)).results
    account.stub("cloudwatchomni").assert_no_pending_responses()
    return result


def test_an_inactive_or_missing_omni_domain_fails() -> None:
    assert _omni([_domain()]).status == "pass"
    assert _omni([_domain("other")]).status == "fail"
    assert _omni([_domain(status="CREATING")]).status == "fail"


@pytest.mark.parametrize("named", ["nl-sql-agent", None])
def test_an_empty_omni_domain_listing_is_unknown_not_a_failure(named: str | None) -> None:
    # Seen live: ListDomains answered an empty list (HTTP 200) in an account where Omni reads
    # worked, since they read the default telemetry and name no domain. Telling the two apart
    # would take a billed query, which the doctor never makes.
    result = _omni([], omni_domain=named)

    assert result.status == "unknown"
    assert result.observed == f"no Omni domain listed in {_REGION}; Omni reads may still work"
    assert result.next_step is not None
    assert "no Omni domain listed; Omni reads may still work" in result.next_step


def test_a_non_pass_result_without_a_next_step_is_rejected() -> None:
    with pytest.raises(CalibratedAgentEvaluationDataError, match="no next step"):
        CheckResult(name="indexing", status="fail", observed="1%")
    with pytest.raises(CalibratedAgentEvaluationDataError):
        CheckResult(name="region", status="unknown", observed="?", next_step="")


def _cli(account: Account, monkeypatch: pytest.MonkeyPatch, capsys: Any, *extra: str) -> Any:
    from calibrated_agent_evaluation.cli import main

    monkeypatch.setattr(AwsClients, "from_profile", classmethod(lambda *_a, **_k: account.clients))
    with ExitStack() as stack:
        for stub in account.stubs.values():
            stack.enter_context(stub)
        argv = [
            "doctor",
            "--agentcore",
            "--runtime",
            "nl_sql_agent",
            "--omni-domain",
            "nl-sql-agent",
        ]
        code = main([*argv, *extra])
    return code, capsys.readouterr()


def test_the_cli_exits_zero_when_every_check_passes(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    code, out = _cli(Account().healthy(), monkeypatch, capsys)

    assert code == 0
    assert "7/7 checks passed" in out.out
    assert "[pass] indexing" in out.out


def test_an_informational_unknown_alone_leaves_the_exit_zero_and_says_so(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    # An empty Omni domain listing could not decide whether Omni reads work and found nothing
    # wrong, so it gates nothing: doctor still exits 0, and the summary names it.
    code, out = _cli(Account().healthy(omni_listed=False), monkeypatch, capsys)

    assert code == 0, out.err
    assert "[unknown] omni_domain: no Omni domain listed" in out.out
    assert "6/7 checks passed, and 1 could not decide but need nothing (omni_domain)" in out.out


def test_a_denied_unknown_still_fails_the_report_beside_an_informational_one() -> None:
    informational = CheckResult(
        name="omni_domain",
        status="unknown",
        observed="none listed",
        next_step="try",
        informational=True,
    )
    denied = CheckResult(
        name="indexing",
        status="unknown",
        observed="denied",
        next_step="grant xray:GetIndexingRules",
    )
    report = DoctorReport(target=_target(), identity="arn", results=(informational,))
    assert report.ok
    assert not DoctorReport(target=_target(), identity="arn", results=(informational, denied)).ok


def test_only_an_unknown_result_can_be_informational() -> None:
    with pytest.raises(CalibratedAgentEvaluationDataError, match="only an unknown result"):
        CheckResult(
            name="indexing", status="fail", observed="1%", next_step="x", informational=True
        )


@pytest.mark.parametrize("layout", ["split", "unified"])
def test_doctor_names_where_the_endpoints_spans_land(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, layout: str
) -> None:
    code, out = _cli(Account().healthy(layout=layout), monkeypatch, capsys)

    assert code == 0
    (line,) = [ln for ln in out.out.splitlines() if ln.startswith("[pass] runtime_log_group")]
    assert line.startswith(f"[pass] runtime_log_group: {_LANDS_IN[layout]}")


def test_the_cli_checks_the_endpoint_named(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    account = Account()
    account.respond("bedrock-agentcore-control", "list_evaluators", {"evaluators": []})
    account.respond(
        "xray",
        "get_trace_segment_destination",
        {"Destination": "CloudWatchLogs", "Status": "ACTIVE"},
    )
    account.respond("xray", "get_indexing_rules", _indexing(100.0))
    account.respond("logs", "describe_log_groups", {"logGroups": [{"logGroupName": "aws/spans"}]})
    account.respond(
        "bedrock-agentcore-control", "list_agent_runtimes", {"agentRuntimes": [_runtime_summary()]}
    )
    account.endpoint_groups({"DEFAULT": "split", "live": "unified"}, endpoint="live")

    _code, out = _cli(account, monkeypatch, capsys, "--endpoint", "live")

    assert (
        f"endpoint live's spans land in the spans stream of {_group('live')}" in out.out + out.err
    )
    account.stub("logs").assert_no_pending_responses()


def test_an_endpoint_flag_that_is_not_an_endpoint_name_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    from calibrated_agent_evaluation.cli.dispatch import EXIT_USAGE

    code, out = _cli(Account(), monkeypatch, capsys, "--endpoint", "live/x")

    assert code == EXIT_USAGE
    assert "--endpoint 'live/x' is not an AgentCore endpoint name" in out.err


def test_the_endpoint_flag_without_agentcore_is_refused(capsys: Any) -> None:
    from calibrated_agent_evaluation.cli import main
    from calibrated_agent_evaluation.cli.dispatch import EXIT_USAGE

    assert main(["doctor", "--endpoint", "live"]) == EXIT_USAGE
    assert "--endpoint" in capsys.readouterr().err


def _one_fail_one_unknown() -> Account:
    account = Account()
    account.respond("bedrock-agentcore-control", "list_evaluators", {"evaluators": []})
    account.respond(
        "xray",
        "get_trace_segment_destination",
        {"Destination": "CloudWatchLogs", "Status": "ACTIVE"},
    )
    account.respond("xray", "get_indexing_rules", _indexing(1.0))
    account.fail("logs", "describe_log_groups", "AccessDeniedException")
    account.respond(
        "bedrock-agentcore-control", "list_agent_runtimes", {"agentRuntimes": [_runtime_summary()]}
    )
    account.endpoint_groups({"DEFAULT": "split"})
    account.respond("cloudwatchomni", "list_domains", {"items": [_domain()]})
    account.respond(
        "bedrock-agentcore-control", "list_agent_runtimes", {"agentRuntimes": [_runtime_summary()]}
    )
    account.respond(
        "bedrock-agentcore-control",
        "get_agent_runtime",
        _runtime_detail({"AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT": "true"}),
    )
    return account


def test_a_failing_or_unknown_check_exits_one_and_each_carries_its_next_step(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.delenv(
        "CALIBRATED_AGENT_EVALUATION_EXPLAIN"
    )  # the suite turns --explain on; this reads the default
    code, out = _cli(_one_fail_one_unknown(), monkeypatch, capsys)

    assert code == 1
    lines = out.err.splitlines()
    indexing = next(line for line in lines if line.startswith("[fail] indexing"))
    span = next(line for line in lines if line.startswith("[unknown] span_log_group"))
    assert "update-indexing-rule" in indexing
    assert span.endswith("grant logs:DescribeLogGroups")
    assert all(": " in line for line in lines if line.startswith(("[fail]", "[unknown]")))
    assert "1.0%" not in out.err


def test_explain_adds_what_each_check_observed(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    _code, out = _cli(_one_fail_one_unknown(), monkeypatch, capsys, "--explain")

    assert "indexing: Default rule indexes 1.0% of spans" in out.err
    assert "transaction_search: Destination=CloudWatchLogs Status=ACTIVE" in out.err
