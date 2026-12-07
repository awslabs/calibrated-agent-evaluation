# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""`calibrated-agent-evaluation doctor` stays offline without --agentcore and refuses cleanly
without credentials."""

from __future__ import annotations

import socket
from typing import Any

import pytest

from calibrated_agent_evaluation.cli import main


def test_doctor_without_the_flag_makes_no_network_call(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    def no_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("doctor opened a network connection")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)

    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "Optional extras:" in out
    assert "AgentCore readiness" not in out


def _no_aws(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """No profile, keys or config anywhere, and the plain output a user sees."""
    for var in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_EXPLAIN", raising=False)


def test_missing_credentials_stop_before_any_check_and_name_the_fix(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, tmp_path: Any
) -> None:
    pytest.importorskip("boto3")
    _no_aws(monkeypatch, tmp_path)

    code = main(["doctor", "--agentcore", "--region", "us-west-2"])

    err = capsys.readouterr().err
    assert code == 1
    assert "No AWS credentials were found" in err
    assert "Next: set AWS_PROFILE to a profile that can reach the account, or pass --profile" in err
    assert "[pass]" not in err
    assert "Traceback" not in err


@pytest.mark.parametrize("source", ["--profile", "AWS_PROFILE"])
def test_a_nonexistent_profile_is_named_with_where_it_came_from(
    monkeypatch: pytest.MonkeyPatch, capsys: Any, tmp_path: Any, source: str
) -> None:
    pytest.importorskip("boto3")
    _no_aws(monkeypatch, tmp_path)
    argv = ["doctor", "--agentcore", "--region", "us-west-2"]
    if source == "--profile":
        argv += ["--profile", "calibrated-agent-evaluation-nope"]
    else:
        monkeypatch.setenv("AWS_PROFILE", "calibrated-agent-evaluation-nope")

    code = main(argv)

    err = capsys.readouterr().err
    assert code == 1
    assert "'calibrated-agent-evaluation-nope'" in err
    assert source in err.splitlines()[0]
    assert "doesn't exist in your AWS config" in err
    assert "No AWS credentials" not in err
    assert "None" not in err
    assert "[pass]" not in err
    assert "Traceback" not in err
