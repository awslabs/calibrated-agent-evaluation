# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Every AWS-backed command names a missing profile, and where its name came from, in plain output.

A profile that isn't in the AWS config used to read as "No AWS credentials were found", and the
name was shown only under ``--explain``, and as ``None`` when it came from ``AWS_PROFILE``. These
run the commands as a user does: the real SDK session, the plain output, no network.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("boto3")

from calibrated_agent_evaluation.cli import main

_PROFILE = "calibrated-agent-evaluation-no-such-profile"


@pytest.fixture
def plain(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An empty AWS config, no keys, no network, and the plain output a user sees."""
    for var in (
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "CALIBRATED_AGENT_EVALUATION_LOCAL_ROOT",
        "CALIBRATED_AGENT_EVALUATION_EXPLAIN",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")

    def no_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the command opened a network connection")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)


def _doctor(_tmp_path: Path) -> list[str]:
    return ["doctor", "--agentcore", "--region", "us-west-2"]


def _audit(_tmp_path: Path) -> list[str]:
    return ["audit", "abtest", "--ab-test-id", "fixture-abtest-stopped", "--region", "us-west-2"]


def _run(tmp_path: Path) -> list[str]:
    judge = tmp_path / "judge.agentcore.json"
    judge.write_text(
        json.dumps(
            {
                "backend": "agentcore",
                "judge_id": "orderbot-refund-policy",
                "evaluator_id": "orderbot_refund_policy-AbCdEf1234",
                "failure_mode": "refund_outside_window",
                "level": "workflow",
            }
        ),
        encoding="utf-8",
    )
    root = tmp_path / "store"
    return ["--root", str(root), "run", "--judge", str(judge), "--region", "us-west-2"]


@pytest.mark.parametrize("source", ["--profile", "AWS_PROFILE"])
@pytest.mark.parametrize("command", [_doctor, _audit, _run], ids=["doctor", "audit", "run"])
def test_a_missing_profile_names_the_profile_in_the_plain_error(
    plain: None,
    command: Callable[[Path], list[str]],
    source: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: Any,
) -> None:
    argv = command(tmp_path)
    if source == "--profile":
        argv += ["--profile", _PROFILE]
    else:
        monkeypatch.setenv("AWS_PROFILE", _PROFILE)

    code = main(argv)

    err = capsys.readouterr().err
    headline, *rest = err.splitlines()
    assert code == 1, err
    assert f"the AWS profile {_PROFILE!r}".lower() in headline.lower()
    assert source in headline
    assert "doesn't exist in your AWS config" in headline
    assert rest[0].startswith("Next: ")
    assert "No AWS credentials" not in err
    assert "None" not in err
    assert "Traceback" not in err
