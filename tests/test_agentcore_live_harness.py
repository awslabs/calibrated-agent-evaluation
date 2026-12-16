# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The live AgentCore tests run only on request, and only as the scoped live-test role."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("boto3")

import boto3
from botocore.stub import Stubber

from calibrated_agent_evaluation.agentcore import (
    AwsClients,
    WrongAwsIdentity,
    caller_is_role,
    require_role,
)
from calibrated_agent_evaluation.agentcore.errors import AgentCoreError
from calibrated_agent_evaluation.agentcore.guards import BilledCallBudget

pytest_plugins = ["pytester"]

_REPO = Path(__file__).resolve().parents[1]
_LIVE_DIR = _REPO / "tests" / "integration" / "agentcore"
_ROLE = "arn:aws:iam::111122223333:role/calibrated-agent-evaluation-agentcore-live-test"


def _pytest(env_overrides: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("CALIBRATED_AGENT_EVALUATION_AGENTCORE_")
    }
    env.pop("CALIBRATED_AGENT_EVALUATION_EXPLAIN", None)
    env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-rs", *args],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )


@pytest.mark.parametrize("opt_in", [None, "true", "0"])
def test_live_tests_skip_naming_the_opt_in_unless_it_is_exactly_one(opt_in: str | None) -> None:
    env = {} if opt_in is None else {"CALIBRATED_AGENT_EVALUATION_AGENTCORE_LIVE": opt_in}

    result = _pytest(env, "-m", "integration and agentcore", str(_LIVE_DIR))

    assert result.returncode == 0, result.stdout[-2000:]
    assert " skipped" in result.stdout
    assert " passed" not in result.stdout
    assert "CALIBRATED_AGENT_EVALUATION_AGENTCORE_LIVE=1" in result.stdout


def test_the_default_run_deselects_the_live_tests_and_the_marker_selects_only_them() -> None:
    default = _pytest({}, "--collect-only", "-q", str(_LIVE_DIR))
    selected = _pytest(
        {}, "--collect-only", "-q", "-m", "integration and agentcore", "tests/integration"
    )

    assert "deselected" in default.stdout
    assert "test_doctor_live.py" not in default.stdout.split("deselected")[0]
    collected = [line for line in selected.stdout.splitlines() if "::" in line]
    assert collected
    assert all(line.startswith("tests/integration/agentcore/") for line in collected)


@pytest.mark.parametrize(
    ("caller", "expected"),
    [
        (
            "arn:aws:sts::111122223333:assumed-role/calibrated-agent-evaluation-agentcore-live-test/alice",
            True,
        ),
        ("arn:aws:sts::111122223333:assumed-role/Admin/alice", False),
        ("arn:aws:iam::111122223333:user/alice", False),
        (
            "arn:aws:sts::999999999999:assumed-role/calibrated-agent-evaluation-agentcore-live-test/alice",
            False,
        ),
        (
            "arn:aws-cn:sts::111122223333:assumed-role/calibrated-agent-evaluation-agentcore-live-test/alice",
            False,
        ),
        ("not-an-arn", False),
    ],
)
def test_only_a_session_of_the_configured_role_matches(caller: str, expected: bool) -> None:
    assert caller_is_role(caller, _ROLE) is expected


def test_a_role_with_a_path_matches_its_sessions() -> None:
    role = (
        "arn:aws:iam::111122223333:role/calibrated_agent_evaluation/ci/"
        "calibrated-agent-evaluation-agentcore-live-test"
    )
    caller = (
        "arn:aws:sts::111122223333:assumed-role/calibrated-agent-evaluation-agentcore-live-test/"
        "run-42"
    )

    assert caller_is_role(caller, role)


def _clients_reporting(caller_arn: str, seen: list[str]) -> tuple[AwsClients, Stubber]:
    def record(**kwargs: Any) -> None:
        seen.append(kwargs["model"].name)

    session = boto3.Session(
        region_name="us-west-2", aws_access_key_id="testing", aws_secret_access_key="testing"
    )
    clients = AwsClients(session, handlers=[record])
    stub = Stubber(clients.client("sts"))
    stub.add_response(
        "get_caller_identity", {"UserId": "AROA:x", "Account": "111122223333", "Arn": caller_arn}
    )
    return clients, stub


def test_running_as_admin_is_refused_after_only_the_identity_call() -> None:
    seen: list[str] = []
    clients, stub = _clients_reporting("arn:aws:sts::111122223333:assumed-role/Admin/alice", seen)

    with (
        stub,
        pytest.raises(WrongAwsIdentity, match="calibrated-agent-evaluation-agentcore-live-test"),
    ):
        require_role(clients, _ROLE)

    assert seen == ["GetCallerIdentity"]


def test_running_as_the_role_returns_the_caller() -> None:
    seen: list[str] = []
    caller = (
        "arn:aws:sts::111122223333:assumed-role/calibrated-agent-evaluation-agentcore-live-test/"
        "alice"
    )
    clients, stub = _clients_reporting(caller, seen)

    with stub:
        assert require_role(clients, _ROLE) == caller


# Stands in for an account reached through a profile that assumes the live-test role. Like real
# STS, every assume names a fresh role session, so two profile loads report two caller ARNs. Every
# call but the identity one is denied, which the doctor reports as unknown with a next step.
_FAKE_STS_CONFTEST = """
import itertools

import boto3
from botocore.awsrequest import AWSResponse

from calibrated_agent_evaluation.agentcore import session as _session

_ACCOUNT = "111122223333"
_ROLE_NAME = "calibrated-agent-evaluation-agentcore-live-test"
_ASSUMES = itertools.count(1)


def _account(session_name):
    def answer(model, **_kwargs):
        if model.name == "GetCallerIdentity":
            arn = f"arn:aws:sts::{_ACCOUNT}:assumed-role/{_ROLE_NAME}/{session_name}"
            identity = {"UserId": f"AROA:{session_name}", "Account": _ACCOUNT, "Arn": arn}
            return AWSResponse("https://sts.invalid", 200, {}, None), identity
        denied = {"Error": {"Code": "AccessDeniedException", "Message": "fake account"}}
        return AWSResponse("https://aws.invalid", 403, {}, None), denied

    return answer


def _from_profile(cls, *, region=None, profile=None, handlers=(), **kwargs):
    session_name = f"botocore-session-{next(_ASSUMES)}"
    session = boto3.Session(
        region_name=region, aws_access_key_id="testing", aws_secret_access_key="testing"
    )
    return cls(session, handlers=[*handlers, _account(session_name)], **kwargs)


_session.AwsClients.from_profile = classmethod(_from_profile)
"""


def test_two_sessions_of_the_live_role_pass_the_doctor_live_tests_identity_check(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytester.makeini("[pytest]\nmarkers =\n    integration: live\n    agentcore: live\n")
    pytester.makeconftest(_FAKE_STS_CONFTEST)
    live = pytester.mkpydir("live")
    for name in ("conftest.py", "test_doctor_live.py"):
        (live / name).write_text((_LIVE_DIR / name).read_text(encoding="utf-8"), encoding="utf-8")
    for name in [k for k in os.environ if k.startswith("CALIBRATED_AGENT_EVALUATION_AGENTCORE_")]:
        monkeypatch.delenv(name)
    for name in ("AWS_PROFILE", "AWS_DEFAULT_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(pytester.path / "no-aws-config"))
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_LIVE", "1")
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_LIVE_ROLE_ARN", _ROLE)
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_REGION", "us-west-2")

    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "live")

    result.assert_outcomes(passed=1)


@pytest.mark.parametrize(("raw", "limit"), [("", None), ("0", 0), (" 25 ", 25)])
def test_the_budget_comes_from_the_environment(raw: str, limit: int | None) -> None:
    env = {"CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS": raw} if raw else {}

    assert BilledCallBudget.from_env(env).limit == limit


@pytest.mark.parametrize("raw", ["ten", "-1", "2.5"])
def test_an_unusable_budget_value_is_a_typed_error(raw: str) -> None:
    with pytest.raises(
        AgentCoreError, match="CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS"
    ):
        BilledCallBudget.from_env({"CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS": raw})


def test_dataset_live_test_skips_without_opt_in() -> None:
    result = _pytest(
        {}, "-m", "integration and agentcore", str(_LIVE_DIR / "test_datasets_live.py")
    )

    assert result.returncode == 0, result.stdout[-2000:]
    assert "1 skipped" in result.stdout
    assert "CALIBRATED_AGENT_EVALUATION_AGENTCORE_LIVE=1" in result.stdout
