# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""A command that finds no AWS region says how to give it one, and following that advice works.

botocore reads the region from ``AWS_DEFAULT_REGION`` or the profile, and ignores ``AWS_REGION``.
Each test follows the advice the command printed, through the real SDK session, and checks the
next run resolves the region. Nothing reaches the network: with no credentials, the next run stops
at its next refusal before a request is sent, and a socket guard fails the test if one is opened.
"""

from __future__ import annotations

import re
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("boto3")

from calibrated_agent_evaluation.backends.local import LocalBackend
from calibrated_agent_evaluation.cli import main
from calibrated_agent_evaluation.schema.types import Trace

_REGION = "eu-west-1"
_AWS_VARIABLES = (
    "AWS_PROFILE",
    "AWS_DEFAULT_PROFILE",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN",
)


@pytest.fixture
def regions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str | None]:
    """No region, profile or credentials anywhere; the region of every client set the CLI opens."""
    from calibrated_agent_evaluation.agentcore.session import AwsClients

    for variable in _AWS_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_LOCAL_ROOT", raising=False)
    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS", raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-aws-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")

    def no_network(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the command opened a network connection")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)

    opened: list[str | None] = []
    real = AwsClients.from_profile.__func__  # type: ignore[attr-defined]

    def recording(cls: type[AwsClients], **kwargs: Any) -> AwsClients:
        clients = real(cls, **kwargs)
        opened.append(clients.region)
        return clients

    monkeypatch.setattr(AwsClients, "from_profile", classmethod(recording))
    return opened


def _doctor(_tmp_path: Path) -> list[str]:
    return ["doctor", "--agentcore"]


def _dataset(tmp_path: Path) -> list[str]:
    out = tmp_path / "pulled.json"
    return ["dataset", "pull", "--dataset-id", "d", "--version", "1", "--out", str(out)]


def _score(tmp_path: Path) -> list[str]:
    root = tmp_path / "store"
    with LocalBackend(root=root) as backend:
        backend.put_trace(
            Trace(
                trace_id="c-1",
                frame="production-representative",
                ownership="probed",
                input={"task": "add"},
                output={"code": "def add(a, b):\n    return a + b\n"},
                taxonomy_cell={},
            )
        )
    # Tests for another trace only, so the run stops after building the sandbox, before scoring.
    expected = tmp_path / "expected.jsonl"
    expected.write_text(
        '{"trace_id": "c-other", "expected": {"tests": "assert add(2, 3) == 5"}}',
        encoding="utf-8",
    )
    return [
        "--root",
        str(root),
        "score",
        "--scorer",
        "code",
        "--mode",
        "wrong_code",
        "--expected",
        str(expected),
        "--sandbox",
        "agentcore",
    ]


@pytest.mark.parametrize("command", [_doctor, _dataset, _score], ids=["doctor", "dataset", "score"])
def test_following_the_no_region_advice_resolves_a_region(
    command: Callable[[Path], list[str]],
    regions: list[str | None],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: Any,
) -> None:
    argv = command(tmp_path)

    assert main(argv) == 1
    refused = capsys.readouterr().err
    assert regions == [None]
    assert "--region" in refused
    advised = re.search(r"set (AWS_[A-Z_]+)", refused)
    assert advised is not None, refused

    monkeypatch.setenv(advised.group(1), _REGION)
    main(argv)

    err = capsys.readouterr().err
    assert regions[-1] == _REGION, f"following {advised.group(0)!r} resolved no region"
    assert "AWS region" not in err
    assert "Traceback" not in err
