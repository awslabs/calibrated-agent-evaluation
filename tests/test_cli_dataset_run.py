# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""``calibrated-agent-evaluation dataset run SLICE``: one stored conversation per scenario, and what
it refuses."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("boto3")
pytest.importorskip("strands_evals")

from _agentcore_runtime_fakes import (
    REGION,
    RUNTIME_ARN,
    FakeAgentCoreSpanReader,
    StubbedAwsClients,
    add_reader_response,
    register_fake_agentcore_span_reader,
    sse_body,
    stop_params,
)
from _agentcore_runtime_queue import queue_preflight
from calibrated_agent_evaluation.agentcore import AwsClients
from calibrated_agent_evaluation.agentcore.judge import judge_from_evaluator
from calibrated_agent_evaluation.backends.local import LocalBackend
from calibrated_agent_evaluation.cli import main
from calibrated_agent_evaluation.cli.dispatch import EXIT_DOMAIN_ERROR, EXIT_OK, EXIT_USAGE
from calibrated_agent_evaluation.judges import verdict_rater_id
from calibrated_agent_evaluation.scenarios.slicefile import read_slice, write_slice
from calibrated_agent_evaluation.scenarios.types import PublishedVersion
from calibrated_agent_evaluation.schema.types import Trace
from test_synth_helpers import FakeActorSimulator

_REPO = Path(__file__).resolve().parent.parent
_SLICE = _REPO / "fixtures" / "scenarios" / "orderbot-simulated.json"
_PREDEFINED = _REPO / "fixtures" / "expected" / "datasets" / "slice.json"
_ANSWER = "Your order A-7781 is outside the 30-day window."
_AGENTCORE = (
    "--executor",
    "agentcore",
    "--runtime-arn",
    RUNTIME_ARN,
    "--payload-format",
    "agentcore_sse",
)


@pytest.fixture(autouse=True)
def _no_ambient_aws(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in list(os.environ):
        if name.startswith("AWS_"):
            monkeypatch.delenv(name)
    for name in (
        "CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS",
        "CALIBRATED_AGENT_EVALUATION_CASSETTE_MODE",
        "CALIBRATED_AGENT_EVALUATION_LOCAL_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)
    empty = tmp_path / "empty-aws-config"
    empty.write_text("")
    monkeypatch.setenv("AWS_CONFIG_FILE", str(empty))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(empty))


class _Runtime:
    """Stands in for ``AwsClients.from_profile``: answers ``turns`` per conversation, each with a
    span read (through Omni with ``omni``), and stops each conversation's session once.
    ``fail_on`` fails that invocation; with ``stop_error``, the stop of the conversation that
    failed is answered with that error code, and so is the one more try the run makes on close,
    unless ``stopped_on_close`` has that one succeed."""

    def __init__(
        self,
        conversations: list[int],
        *,
        fail_on: int | None = None,
        omni: bool = False,
        stop_error: str | None = None,
        stopped_on_close: bool = False,
    ) -> None:
        self.conversations = conversations
        self.fail_on = fail_on
        self.omni = omni
        self.stop_error = stop_error
        self.stopped_on_close = stopped_on_close
        self.built: list[StubbedAwsClients] = []
        self.readers: list[FakeAgentCoreSpanReader] = []

    def __call__(self, *, region: str | None = None, **options: Any) -> StubbedAwsClients:
        options.pop("profile", None)
        clients = StubbedAwsClients(region=region or REGION, **options)
        queue_preflight(clients)
        sent = 0
        for turns in self.conversations:
            for _ in range(turns):
                sent += 1
                view = clients.stub("bedrock-agentcore", view=True)
                if sent == self.fail_on:
                    view.add_client_error(
                        "invoke_agent_runtime",
                        service_error_code="ValidationException",
                        service_message="bad payload",
                        http_status_code=400,
                    )
                    break
                view.add_response(
                    "invoke_agent_runtime",
                    {
                        "response": sse_body({"response": _ANSWER}),
                        "contentType": "text/event-stream",
                        "statusCode": 200,
                    },
                )
                add_reader_response(clients, omni=self.omni)
            failed = self.fail_on is not None and sent >= self.fail_on
            stops = clients.stub("bedrock-agentcore")
            if failed and self.stop_error is not None:
                for _ in range(1 if self.stopped_on_close else 2):
                    stops.add_client_error(
                        "stop_runtime_session",
                        service_error_code=self.stop_error,
                        http_status_code=404
                        if self.stop_error.startswith("ResourceNotFound")
                        else 400,
                    )
                if self.stopped_on_close:
                    stops.add_response("stop_runtime_session", {"statusCode": 200}, stop_params())
            else:
                stops.add_response("stop_runtime_session", {"statusCode": 200}, stop_params())
            if failed:
                break
        self.built.append(clients)
        return clients

    @property
    def invocations(self) -> int:
        return sum(len(c.calls_to("InvokeAgentRuntime")) for c in self.built)


def _actor(monkeypatch: pytest.MonkeyPatch, follow_ups: int) -> None:
    """Each conversation's strands actor sends ``follow_ups`` messages, then stops."""
    import calibrated_agent_evaluation.synth.borrow.simulator as simulator

    monkeypatch.setattr(
        simulator,
        "_load_actor_simulator",
        lambda: lambda **kw: FakeActorSimulator(n_turns=follow_ups, **kw),
    )


def _runtime(monkeypatch: pytest.MonkeyPatch, runtime: _Runtime) -> _Runtime:
    monkeypatch.setattr(AwsClients, "from_profile", runtime)
    runtime.readers = register_fake_agentcore_span_reader(monkeypatch)
    return runtime


def _run(root: Path, slice_path: Path, *flags: str) -> int:
    return main(["--root", str(root), "dataset", "run", str(slice_path), *flags])


def _stored(root: Path) -> list[Trace]:
    if not root.exists():
        return []
    with LocalBackend(root=root) as backend:
        return backend.query()


def test_dataset_run_stores_one_conversation_per_scenario(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = _runtime(monkeypatch, _Runtime([2, 2]))
    _actor(monkeypatch, follow_ups=1)
    root = tmp_path / "store"

    rc = _run(root, _SLICE, *_AGENTCORE, "--yes")

    out = capsys.readouterr().out
    assert rc == EXIT_OK, out
    assert runtime.invocations == 4
    stored = {t.input["scenario_id"]: t for t in _stored(root)}
    assert set(stored) == {"ORD-1001-sim", "ORD-1002-sim"}
    first = stored["ORD-1001-sim"]
    assert first.input["goal"] == (
        "Get a refund for order A-7781, and confirm which card it goes back to and when it "
        "will arrive."
    )
    assert first.input["assertions"] == ["Agent denies a refund outside the return window"]
    assert first.input["conversation"][0]["text"] == (
        "I want a refund for order A-7781, the blender just isn't for me."
    )
    assert first.input["turns"] == 2
    assert first.input["stop_reason"] == "actor_stopped"
    assert "dataset" not in first.input
    assert {s.span_id.split(":", 1)[0] for s in first.spans} == {"t1", "t2"}
    assert "ORD-1001-sim   2 agent turn(s)   actor_stopped" in out
    assert "ORD-1002-sim   2 agent turn(s)   actor_stopped" in out
    # Two conversations, two sessions, each stopped once.
    [clients] = runtime.built
    assert len({c.params["runtimeSessionId"] for c in clients.calls_to("InvokeAgentRuntime")}) == 2
    assert len(clients.calls_to("StopRuntimeSession")) == 2


def test_a_published_slice_is_named_on_its_conversations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    published = tmp_path / "published.json"
    slice_ = read_slice(_SLICE)
    pointer = PublishedVersion(
        dataset_arn="arn:aws:bedrock-agentcore:us-west-2:111122223333:dataset/orderbot_sim-abc",
        dataset_id="orderbot_sim-abc",
        dataset_name="orderbot_sim",
        version="2",
        region="us-west-2",
        content_digest="0" * 64,
        published_at="2026-11-05T12:00:00+00:00",
    )
    write_slice(published, slice_.model_copy(update={"published": pointer}))
    _runtime(monkeypatch, _Runtime([1, 1]))
    _actor(monkeypatch, follow_ups=0)
    root = tmp_path / "store"

    assert _run(root, published, *_AGENTCORE, "--yes") == EXIT_OK, capsys.readouterr().err
    assert {json.dumps(t.input["dataset"], sort_keys=True) for t in _stored(root)} == {
        json.dumps({"dataset_id": "orderbot_sim-abc", "version": "2"}, sort_keys=True)
    }


def test_a_predefined_slice_cannot_be_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = _run(tmp_path / "store", _PREDEFINED, "--agent", "corpus.agents.orderbot_strands:build")
    assert rc == EXIT_DOMAIN_ERROR
    assert "is a predefined slice" in capsys.readouterr().err
    assert _stored(tmp_path / "store") == []


def test_an_unreachable_store_is_refused_before_any_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = _runtime(monkeypatch, _Runtime([1, 1]))
    monkeypatch.setenv("LANGFUSE_HOST", "http://127.0.0.1:9")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    rc = main(["--backend", "langfuse", "dataset", "run", str(_SLICE), *_AGENTCORE, "--yes"])
    assert rc != EXIT_OK
    assert "Langfuse reachability check failed" in capsys.readouterr().err
    assert runtime.built == []


@pytest.mark.parametrize(
    ("flags", "complaint"),
    [
        ((), "needs --agent module:callable"),
        ((*_AGENTCORE, "--agent", "corpus.agents.orderbot_strands:build"), "--agent doesn't apply"),
        (
            ("--agent", "corpus.agents.orderbot_strands:build", "--runtime-arn", RUNTIME_ARN),
            "--runtime-arn is read only with --executor agentcore",
        ),
        (
            ("--agent", "corpus.agents.orderbot_strands:build", "--omni"),
            "--omni is read only with --executor agentcore",
        ),
    ],
)
def test_agent_flags_follow_the_generate_rules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...], complaint: str
) -> None:
    assert _run(tmp_path / "store", _SLICE, *flags) == EXIT_USAGE
    assert complaint in capsys.readouterr().err


def test_a_live_run_needs_yes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = _runtime(monkeypatch, _Runtime([1, 1]))
    rc = _run(tmp_path / "store", _SLICE, *_AGENTCORE)
    err = capsys.readouterr().err
    assert rc == EXIT_DOMAIN_ERROR
    assert "plan (nothing has run): 2 scenario(s), up to 8 agent turn(s)" in err
    assert "needs --yes" in err
    assert runtime.built == []
    assert _stored(tmp_path / "store") == []


def test_the_budget_must_cover_every_possible_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = _runtime(monkeypatch, _Runtime([1, 1]))
    _actor(monkeypatch, follow_ups=0)
    # The slice's two scenarios allow 4 turns each: 8 invocations at most.
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS", "7")
    assert _run(tmp_path / "a", _SLICE, *_AGENTCORE, "--yes") != EXIT_OK
    err = capsys.readouterr().err
    # It names only the calls this run makes: no --omni read, no judge.
    assert (
        "up to 8 billed AgentCore call(s) (InvokeAgentRuntime for each possible turn), and the "
        "billed-call budget allows 7; nothing was sent"
    ) in err
    assert "--omni" not in err
    assert "Evaluate" not in err
    assert runtime.built == []
    # A budget equal to the most invocations runs: the default span read bills nothing.
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS", "8")
    assert _run(tmp_path / "b", _SLICE, *_AGENTCORE, "--yes") == EXIT_OK, capsys.readouterr().err
    assert len(_stored(tmp_path / "b")) == 2


def test_under_omni_the_budget_must_also_cover_every_turns_billed_span_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = _runtime(monkeypatch, _Runtime([1, 1], omni=True))
    _actor(monkeypatch, follow_ups=0)
    # 8 possible turns, each an invocation and an Omni read of up to 62 billed queries: 504.
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS", "503")
    assert _run(tmp_path / "a", _SLICE, *_AGENTCORE, "--omni", "--yes") != EXIT_OK
    err = capsys.readouterr().err
    assert (
        "up to 504 billed AgentCore call(s) (InvokeAgentRuntime for each possible turn and each "
        "turn's span-read queries under --omni)"
    ) in err
    assert runtime.built == []
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS", "504")
    rc = _run(tmp_path / "b", _SLICE, *_AGENTCORE, "--omni", "--yes")
    assert rc == EXIT_OK, capsys.readouterr().err
    assert len(_stored(tmp_path / "b")) == 2


def test_with_a_judge_the_budget_refusal_names_the_evaluate_calls_and_no_omni_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = _runtime(monkeypatch, _Runtime([1, 1]))
    # 8 possible turns and one Evaluate for each of the 2 conversations: 10.
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS", "9")

    rc = _run(tmp_path / "store", _SLICE, *_AGENTCORE, "--judge", str(_JUDGE), "--yes")

    assert rc == EXIT_DOMAIN_ERROR
    err = capsys.readouterr().err
    assert (
        "up to 10 billed AgentCore call(s) (InvokeAgentRuntime for each possible turn and one "
        "Evaluate per conversation for --judge), and the billed-call budget allows 9"
    ) in err
    assert "--omni" not in err
    assert runtime.built == []


def test_the_plan_under_omni_names_the_billed_span_read_queries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = _runtime(monkeypatch, _Runtime([1, 1], omni=True))
    rc = _run(tmp_path / "store", _SLICE, *_AGENTCORE, "--omni")
    err = capsys.readouterr().err
    assert rc == EXIT_DOMAIN_ERROR
    assert "through CloudWatch Omni" in err
    assert "up to 62 StartTelemetryQuery call(s) per turn, 496 in all" in err
    assert runtime.built == []


@pytest.mark.parametrize("omni", [False, True], ids=["logs-insights", "omni"])
def test_dataset_run_with_omni_builds_the_omni_reader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    omni: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    runtime = _runtime(monkeypatch, _Runtime([1, 1], omni=omni))
    _actor(monkeypatch, follow_ups=0)

    rc = _run(tmp_path / "store", _SLICE, *_AGENTCORE, *(["--omni"] if omni else []), "--yes")

    assert rc == EXIT_OK, capsys.readouterr().err
    [reader] = runtime.readers
    assert reader.use_omni is omni
    [clients] = runtime.built
    assert len(clients.calls_to("StartTelemetryQuery")) == (2 if omni else 0)
    assert len(clients.calls_to("StartQuery")) == (0 if omni else 2)
    clients.assert_no_pending_responses()


def test_a_failed_conversation_stores_none_of_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The first conversation's two turns succeed; the second conversation's first turn fails.
    runtime = _runtime(monkeypatch, _Runtime([2, 2], fail_on=3))
    _actor(monkeypatch, follow_ups=1)
    root = tmp_path / "store"
    rc = _run(root, _SLICE, *_AGENTCORE, "--yes")
    err = capsys.readouterr().err
    assert rc != EXIT_OK
    assert "turn 1 of conversation 'ORD-1002-sim'" in err
    assert _stored(root) == []
    # Both sessions were stopped, the failed one included.
    [clients] = runtime.built
    assert len(clients.calls_to("StopRuntimeSession")) == 2


@pytest.mark.parametrize(
    ("stop_error", "said", "stops"),
    [
        (None, "The conversation's runtime session was stopped.", 2),
        ("ResourceNotFoundException", "The conversation's runtime session had already ended", 2),
        # A stop that failed is tried once more when the run closes.
        ("ValidationException", "Stopping the conversation's runtime session failed", 3),
    ],
    ids=["stopped", "already-gone", "stop-failed"],
)
def test_a_failed_runtime_conversation_says_whether_its_session_was_stopped(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stop_error: str | None,
    said: str,
    stops: int,
) -> None:
    runtime = _runtime(monkeypatch, _Runtime([2, 2], fail_on=3, stop_error=stop_error))
    _actor(monkeypatch, follow_ups=1)
    root = tmp_path / "store"

    rc = _run(root, _SLICE, *_AGENTCORE, "--yes")

    err = capsys.readouterr().err
    assert rc == EXIT_DOMAIN_ERROR
    assert "turn 1 of conversation 'ORD-1002-sim'" in err
    assert said in err
    assert _stored(root) == []
    [clients] = runtime.built
    assert len(clients.calls_to("StopRuntimeSession")) == stops
    if stop_error is None or stop_error.startswith("ResourceNotFound"):
        # Nothing was left open, so nothing is tried on close.
        assert "as the run closed" not in err


@pytest.mark.parametrize(
    ("stopped_on_close", "ended"),
    [
        (True, "it was stopped."),
        (False, "it still could not be stopped, so it may stay billed until its idle timeout"),
    ],
    ids=["stopped-on-close", "still-failing"],
)
def test_the_stop_tried_again_on_close_after_a_failed_conversation_says_how_it_ended(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    stopped_on_close: bool,
    ended: str,
) -> None:
    runtime = _Runtime(
        [2, 2], fail_on=3, stop_error="ValidationException", stopped_on_close=stopped_on_close
    )
    _runtime(monkeypatch, runtime)
    _actor(monkeypatch, follow_ups=1)

    rc = _run(tmp_path / "store", _SLICE, *_AGENTCORE, "--yes")

    err = capsys.readouterr().err
    assert rc == EXIT_DOMAIN_ERROR
    # The conversation's error says the stop is tried again, and the run then says how it went.
    assert "the stop is tried once more when the run closes" in err
    [clients] = runtime.built
    *_, failed_stop, close_stop = clients.calls_to("StopRuntimeSession")
    session = close_stop.params["runtimeSessionId"]
    assert failed_stop.params["runtimeSessionId"] == session
    assert (
        f"calibrated-agent-evaluation dataset run: runtime session {session}, which an earlier "
        f"stop did not end, was tried once more as the run closed: {ended}"
    ) in err
    assert err.count("as the run closed") == 1


# --- judging the conversations ------------------------------------------------------------------

_JUDGE = _REPO / "fixtures" / "judge-files" / "agentcore-goal-success.json"
_LIVE_GOAL_SUCCESS = json.loads(
    (
        _REPO / "fixtures" / "raw" / "agentcore" / "evaluate" / "goal-success-evaluator.json"
    ).read_text()
)
_LIVE_RUNGS = _LIVE_GOAL_SUCCESS["evaluatorConfig"]["llmAsAJudge"]["ratingScale"]["numerical"]
# The live GetEvaluator answer for a built-in leaves out the fields the service model marks
# required (its instructions, model and rung definitions), which a Stubber enforces; placeholders
# fill them, as in the committed Correctness replay fixture. Level and scale stay the live ones.
_GOAL_SUCCESS = {
    **_LIVE_GOAL_SUCCESS,
    "evaluatorConfig": {
        "llmAsAJudge": {
            "instructions": "Judge whether the conversation met the user's goal.",
            "modelConfig": {"bedrockEvaluatorModelConfig": {"modelId": "aws-managed"}},
            "ratingScale": {
                "numerical": [{**rung, "definition": f"{rung['label']}."} for rung in _LIVE_RUNGS]
            },
        }
    },
}


class _JudgedRuntime(_Runtime):
    """``_Runtime`` for the run's clients, between a set that answers the judge's ``GetEvaluator``
    with ``evaluator`` and one that answers its ``Evaluate`` calls.

    The judge is built from its evaluator before any conversation runs, on the first set. The
    second is the run's. The third is built after every conversation is stored, so each verdict is
    addressed to the session its conversation is sent as, read off the stored trace.
    """

    def __init__(
        self,
        conversations: list[int],
        verdicts: dict[str, tuple[float, str]],
        root: Path,
        *,
        evaluator: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(conversations)
        self.verdicts = verdicts
        self.root = root
        self.evaluator = _GOAL_SUCCESS if evaluator is None else evaluator

    def __call__(self, *, region: str | None = None, **options: Any) -> StubbedAwsClients:
        if len(self.built) == 1:
            return super().__call__(region=region, **options)
        from calibrated_agent_evaluation.agentcore.evaluate_payload import conversation_session_id

        options.pop("profile", None)
        clients = StubbedAwsClients(region=region or REGION, **options)
        if not self.built:
            clients.stub("bedrock-agentcore-control").add_response(
                "get_evaluator", self.evaluator, {"evaluatorId": "Builtin.GoalSuccessRate"}
            )
            self.built.append(clients)
            return clients
        with LocalBackend(root=self.root) as backend:
            stored = {t.input["scenario_id"]: t for t in backend.query()}
        for scenario_id in ("ORD-1001-sim", "ORD-1002-sim"):
            value, label = self.verdicts[scenario_id]
            session = conversation_session_id(stored[scenario_id])
            clients.stub("bedrock-agentcore", view=True).add_response(
                "evaluate",
                {
                    "evaluationResults": [
                        {
                            "evaluatorArn": _GOAL_SUCCESS["evaluatorArn"],
                            "evaluatorId": "Builtin.GoalSuccessRate",
                            "evaluatorName": "Builtin.GoalSuccessRate",
                            "explanation": "judged against the goal",
                            "value": value,
                            "label": label,
                            "context": {"spanContext": {"sessionId": session}},
                        }
                    ]
                },
            )
        self.built.append(clients)
        return clients


def _no_price_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_clients: Any) -> Any:
        raise RuntimeError("no price lookup offline")

    monkeypatch.setattr(
        "calibrated_agent_evaluation.agentcore.evaluate.lookup_evaluation_rates", refuse
    )


_VERDICTS = {"ORD-1001-sim": (0.0, "No"), "ORD-1002-sim": (1.0, "Yes")}


def test_judging_needs_yes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = _runtime(monkeypatch, _JudgedRuntime([1, 1], _VERDICTS, tmp_path / "store"))
    rc = _run(tmp_path / "store", _SLICE, *_AGENTCORE, "--judge", str(_JUDGE))
    err = capsys.readouterr().err
    assert rc == EXIT_DOMAIN_ERROR
    assert "up to 2 billed Evaluate call(s), one per conversation" in err
    assert runtime.built == []


def test_judging_stores_one_advisory_verdict_per_conversation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "store"
    _no_price_lookup(monkeypatch)
    runtime = _runtime(monkeypatch, _JudgedRuntime([1, 1], _VERDICTS, root))
    _actor(monkeypatch, follow_ups=0)

    rc = _run(root, _SLICE, *_AGENTCORE, "--judge", str(_JUDGE), "--yes")

    out = capsys.readouterr().out
    assert rc == EXIT_OK, out
    with LocalBackend(root=root) as backend:
        verdicts = {t.input["scenario_id"]: backend.get_scores(t.trace_id) for t in backend.query()}
    assert {
        sid: [(lb.outcome, lb.kind, lb.failure_mode) for lb in found]
        for sid, found in verdicts.items()
    } == {
        "ORD-1001-sim": [("FAIL", "llm-judge", "goal_not_met")],
        "ORD-1002-sim": [("PASS", "llm-judge", "goal_not_met")],
    }
    # Each verdict names the judge that made it, as `judge` stamps it, so `run --judge` finds it.
    judge = judge_from_evaluator("agentcore-goal-success", _GOAL_SUCCESS, level="session")
    assert {lb.rater_id for found in verdicts.values() for lb in found} == {verdict_rater_id(judge)}
    assert "ORD-1001-sim   FAIL" in out
    assert (
        "1 of 2 scenario(s) had no assertions and were judged on their goal alone: ORD-1002-sim"
        in out
    )
    [evaluator_clients, _run_clients, judge_clients] = runtime.built
    evaluator_clients.assert_no_pending_responses()
    judge_clients.assert_no_pending_responses()


def test_a_session_judge_over_a_trace_evaluator_is_refused_before_any_conversation_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "store"
    trace_level = {**_GOAL_SUCCESS, "level": "TRACE"}
    runtime = _runtime(monkeypatch, _JudgedRuntime([1, 1], _VERDICTS, root, evaluator=trace_level))
    _actor(monkeypatch, follow_ups=0)

    rc = _run(root, _SLICE, *_AGENTCORE, "--judge", str(_JUDGE), "--yes", "--explain")

    err = capsys.readouterr().err
    assert rc == EXIT_DOMAIN_ERROR
    assert "AgentCoreEvaluatorLevelUnsupported" in err
    assert "is a TRACE evaluator, and a session judge runs SESSION evaluators" in err
    # Only the judge's evaluator was read: the run's clients were never built.
    [evaluator_clients] = runtime.built
    evaluator_clients.assert_no_pending_responses()
    assert runtime.invocations == 0
    assert _stored(root) == []


def test_a_scenario_over_100_assertions_is_refused_before_any_conversation_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    slice_ = read_slice(_SLICE)
    first, *rest = slice_.scenarios
    crowded = first.model_copy(update={"assertions": [f"assertion {n}" for n in range(1, 102)]})
    path = tmp_path / "crowded.json"
    write_slice(path, slice_.model_copy(update={"scenarios": [crowded, *rest]}))
    root = tmp_path / "store"
    runtime = _runtime(monkeypatch, _JudgedRuntime([1, 1], _VERDICTS, root))
    _actor(monkeypatch, follow_ups=0)

    rc = _run(root, path, *_AGENTCORE, "--judge", str(_JUDGE), "--yes", "--explain")

    err = capsys.readouterr().err
    assert rc == EXIT_DOMAIN_ERROR
    assert "AgentCoreEvaluateLimitExceeded" in err
    assert "scenario 'ORD-1001-sim'" in err
    assert "has 101 assertions, and one Evaluate reference input takes at most 100" in err
    assert runtime.built == []
    assert runtime.invocations == 0
    assert _stored(root) == []


def test_judging_is_refused_in_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_CASSETTE_MODE", "replay")
    rc = _run(
        tmp_path / "store",
        _SLICE,
        *_AGENTCORE,
        "--cassette",
        str(tmp_path / "x.cassette.json"),
        "--judge",
        str(_JUDGE),
    )
    assert rc == EXIT_USAGE
    assert "judging is a live, billed Evaluate call" in capsys.readouterr().err


def test_omni_is_refused_in_replay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_aws(**_options: Any) -> Any:
        raise AssertionError("a refused replay built AWS clients")

    monkeypatch.setattr(AwsClients, "from_profile", no_aws)
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_CASSETTE_MODE", "replay")
    root = tmp_path / "store"
    cassette = tmp_path / "x.cassette.json"

    rc = _run(root, _SLICE, *_AGENTCORE, "--cassette", str(cassette), "--omni")

    assert rc == EXIT_USAGE
    err = capsys.readouterr().err
    assert "--omni has no effect in replay" in err
    assert "Replay without --omni" in err
    assert _stored(root) == []


def test_a_workflow_judge_file_is_refused_for_conversations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    workflow = _REPO / "fixtures" / "judge-files" / "agentcore-correctness.json"
    rc = _run(tmp_path / "store", _SLICE, *_AGENTCORE, "--judge", str(workflow))
    assert rc == EXIT_DOMAIN_ERROR
    assert 'needs a judge file with "level": "session"' in capsys.readouterr().err


# --- offline replay of the committed recording ----------------------------------------------------

_CASSETTE = _REPO / "fixtures" / "raw" / "cassettes" / "orderbot_simulated.cassette.json"
_ORACLE = _REPO / "fixtures" / "expected" / "simulated_runs" / "orderbot-simulated.traces.json"
# Made by the Strands executor on each run, so a replay's differ from the recording's.
_PER_RUN_SPAN_FIELDS = ("span_id", "parent", "started_at", "ended_at")


def _replay(monkeypatch: pytest.MonkeyPatch, root: Path, cassette: Path = _CASSETTE) -> int:
    pytest.importorskip("strands")
    # No usable credentials: a replay that tried AWS or Bedrock would fail.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "none")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "none")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_CASSETTE_MODE", "replay")
    return _run(
        root,
        _SLICE,
        "--agent",
        "corpus.agents.orderbot_strands:build",
        "--cassette",
        str(cassette),
    )


def _conversations(root: Path) -> list[dict[str, Any]]:
    from calibrated_agent_evaluation.schema.serde import to_dict

    traces = sorted((to_dict(t) for t in _stored(root)), key=lambda d: d["input"]["scenario_id"])
    for trace in traces:
        for span in trace["spans"]:
            for field in _PER_RUN_SPAN_FIELDS:
                span.pop(field, None)
    return traces


def test_dataset_run_replays_the_committed_conversations_offline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = _replay(monkeypatch, tmp_path / "store")
    out = capsys.readouterr().out
    assert rc == EXIT_OK, out
    assert "ORD-1001-sim   4 agent turn(s)   max_turns" in out
    assert "ORD-1002-sim   1 agent turn(s)   goal_completed" in out
    oracle = json.loads(_ORACLE.read_text())["traces"]
    for trace in oracle:
        for span in trace["spans"]:
            for field in _PER_RUN_SPAN_FIELDS:
                span.pop(field, None)
    assert _conversations(tmp_path / "store") == oracle


def test_a_replayed_run_is_offline_and_reproduces_the_conversations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _replay(monkeypatch, tmp_path / "a") == EXIT_OK
    assert _replay(monkeypatch, tmp_path / "b") == EXIT_OK
    capsys.readouterr()
    first, second = _conversations(tmp_path / "a"), _conversations(tmp_path / "b")
    assert first == second
    assert [t["trace_id"] for t in first] == [t["trace_id"] for t in second]


def test_an_edited_recording_is_refused_and_stores_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import shutil

    cassette = tmp_path / "edited.cassette.json"
    shutil.copy(_CASSETTE, cassette)
    actor = json.loads(_CASSETTE.with_name("orderbot_simulated.actor.json").read_text())
    # The customer's turn 2 now answers a different agent reply than the one the agent gives.
    for turn in actor["turns"]:
        if turn["scenario_id"] == "ORD-1001-sim" and turn["turn"] == 2:
            turn["agent_reply_sha256"] = "0" * 64
    (tmp_path / "edited.actor.json").write_text(json.dumps(actor))

    rc = _replay(monkeypatch, tmp_path / "store", cassette)

    assert rc != EXIT_OK
    err = capsys.readouterr().err
    assert "ORD-1001-sim" in err
    assert "diverged before turn 2" in err
    assert _stored(tmp_path / "store") == []
