# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""A live Code Interpreter run scores the fixture the same as the local sandbox (opt-in)."""

from __future__ import annotations

import os
from typing import Any

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.agentcore]

_GOOD = {"code": "def add(a, b):\n    return a + b\n"}
_BAD = {"code": "def add(a, b):\n    return a - b\n"}
_ORACLE = {"tests": "assert add(2, 3) == 5\n"}
_REGION = "CALIBRATED_AGENT_EVALUATION_AGENTCORE_REGION"


@pytest.mark.parametrize(("output", "outcome"), [(_GOOD, "PASS"), (_BAD, "FAIL")])
def test_the_live_verdict_matches_the_local_sandbox(
    live_region: str | None, live_budget: Any, output: dict[str, str], outcome: str
) -> None:
    """A correct candidate passes and a wrong one fails on both backends, so the live run is shown
    to grade the code rather than to pass whatever it is sent. The live-test role grants the Code
    Interpreter in its stack's region only, so the test needs a region and never guesses one."""
    from calibrated_agent_evaluation.agentcore import AwsClients
    from calibrated_agent_evaluation.agentcore.code_interpreter import CodeInterpreterSandbox
    from calibrated_agent_evaluation.execute.sandbox import LocalSubprocessSandbox
    from calibrated_agent_evaluation.scorers import CodeExecutionScorer

    role = os.environ["CALIBRATED_AGENT_EVALUATION_AGENTCORE_LIVE_ROLE_ARN"]
    local = CodeExecutionScorer(LocalSubprocessSandbox()).score(output, _ORACLE, trace_id="live")
    with AwsClients.from_profile(region=live_region, handlers=[live_budget]) as clients:
        if not clients.region:
            pytest.skip(
                f"no AWS region is set; set {_REGION} to the region the live-test role was "
                "deployed in (or configure one on the profile)"
            )
        backend = CodeInterpreterSandbox(
            region=clients.region,
            clients=clients,
            budget=live_budget,
            role_arn=role,
        )
        agent = CodeExecutionScorer(backend).score(output, _ORACLE, trace_id="live")
    assert local.outcome == agent.outcome == outcome, (local.critique, agent.critique)
