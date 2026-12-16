# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""`calibrated-agent-evaluation score --scorer code|sql` grades a trace by *executing* it, under the
same command.

The execution scorers are two more `--scorer` choices beside the compare-to-expected ones: `code`
runs the trace's code against the `--expected` tests in a sandbox; `sql` executes the trace's query
and the `--expected` gold query on a seeded SQLite database. They write the same `kind="code"`
verdicts the run gate reads with `--verdicts scorer`, with no calibration. `--scorer code` runs
locally by default or on the AgentCore Code Interpreter with `--sandbox agentcore`, which is bounded
by a billed-call budget and an optional identity gate.
"""

from __future__ import annotations

import json
import re
from argparse import Namespace
from pathlib import Path

import pytest

from calibrated_agent_evaluation.backends.local import LocalBackend
from calibrated_agent_evaluation.cli import main
from calibrated_agent_evaluation.cli.dispatch import (
    EXIT_DOMAIN_ERROR,
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_USAGE,
)
from calibrated_agent_evaluation.execute.sandbox import SandboxResult
from calibrated_agent_evaluation.normalize.content import as_object
from calibrated_agent_evaluation.schema.types import Trace
from calibrated_agent_evaluation.scorers.execution import _RESULT_MARKER

_GOOD = "def add(a, b):\n    return a + b\n"
_BAD = "def add(a, b):\n    return a - b\n"
_TESTS = "assert add(2, 3) == 5\n"
_SCHEMA = "CREATE TABLE orders (id INTEGER, status TEXT);"
_SEED = "INSERT INTO orders VALUES (1, 'refunded'), (2, 'shipped');"
_GOLD = "SELECT id FROM orders WHERE status = 'refunded'"
_WRONG = "SELECT id FROM orders WHERE status = 'shipped'"


@pytest.fixture(autouse=True)
def _no_env_root(monkeypatch):
    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_LOCAL_ROOT", raising=False)
    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS", raising=False)


def _trace(trace_id: str, output: dict) -> Trace:
    return Trace(
        trace_id=trace_id,
        frame="production-representative",
        ownership="probed",
        input={"task": trace_id},
        output=output,
        taxonomy_cell={},
    )


def _seed(root: Path, *traces: Trace) -> None:
    with LocalBackend(root=root) as backend:
        for t in traces:
            backend.put_trace(t)


def _expected_file(path: Path, rows: list[dict]) -> str:
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(path)


def _code_scores(root: Path, trace_id: str):
    with LocalBackend(root=root) as backend:
        return [lb for lb in backend.get_scores(trace_id) if lb.kind == "code"]


def _pass_marker() -> str:
    """The stdout a sandbox returns when the harness reports all tests passed."""
    body = {"passed": True, "error": None, "tail": "", "timed_out": False}
    return _RESULT_MARKER + json.dumps(body) + "\n"


# What a collector stores for a coding agent's reply: ingest and the executors run it through the
# shared normalizer (``as_object``), which decodes a bare JSON object and keeps any other reply as
# prose under ``answer``; older AgentCore executor traces keep the whole reply under ``text``.
def _ingested(reply: str) -> dict:
    return as_object(reply)


def _old_executor(reply: str) -> dict:
    return {"text": reply}


def _prose(code: str) -> str:
    return f"This defines add.\n\n```python\n{code}```\n"


def _fenced_json(code: str) -> str:
    return "```json\n" + json.dumps({"code": code, "language": "python"}) + "\n```"


def _bare_json(code: str) -> str:
    return json.dumps({"code": code, "language": "python"})


def test_code_scorer_passes_good_and_fails_bad(tmp_path):
    root = tmp_path / "store"
    _seed(
        root,
        _trace("c-good", _ingested(_prose(_GOOD))),
        _trace("c-bad", _old_executor(_fenced_json(_BAD))),
    )
    spec = _expected_file(
        tmp_path / "e.jsonl",
        [
            {"trace_id": "c-good", "expected": {"tests": _TESTS}},
            {"trace_id": "c-bad", "expected": {"tests": _TESTS}},
        ],
    )
    rc = main(
        [
            "--root",
            str(root),
            "score",
            "--scorer",
            "code",
            "--mode",
            "wrong_code",
            "--expected",
            spec,
        ]
    )
    assert rc == EXIT_OK
    (good,) = _code_scores(root, "c-good")
    (bad,) = _code_scores(root, "c-bad")
    assert good.outcome == "PASS"
    assert bad.outcome == "FAIL"
    assert good.failure_mode == "wrong_code"
    assert good.rater_id is not None
    assert good.rater_id.startswith("scorer:code@")


def test_sql_scorer_matches_the_gold_result_set(tmp_path):
    root = tmp_path / "store"
    _seed(
        root,
        _trace("q-good", _ingested(f"The refunded orders:\n```sql\n{_GOLD}\n```")),
        _trace("q-bad", _old_executor(json.dumps({"sql": _WRONG}))),
    )
    oracle = {"sql": _GOLD, "schema_sql": _SCHEMA, "seed_sql": _SEED}
    spec = _expected_file(
        tmp_path / "e.jsonl",
        [{"trace_id": "q-good", "expected": oracle}, {"trace_id": "q-bad", "expected": oracle}],
    )
    rc = main(
        ["--root", str(root), "score", "--scorer", "sql", "--mode", "wrong_sql", "--expected", spec]
    )
    assert rc == EXIT_OK
    assert _code_scores(root, "q-good")[0].outcome == "PASS"
    assert _code_scores(root, "q-bad")[0].outcome == "FAIL"


_REPLY_SHAPES = {"bare json": _bare_json, "fenced json": _fenced_json, "prose": _prose}


@pytest.mark.parametrize("producer", [_ingested, _old_executor], ids=["ingested", "old executor"])
def test_score_reads_the_code_from_each_reply_shape_a_collector_stores(tmp_path, producer):
    """One reply gives the same verdict whichever collector stored it: the scorer reads the code
    from a bare JSON object, a json-fenced object or the last python block in the reply."""
    root = tmp_path / "store"
    traces = [
        _trace(f"{shape}-{verdict}", producer(make(code)))
        for shape, make in _REPLY_SHAPES.items()
        for verdict, code in (("good", _GOOD), ("bad", _BAD))
    ]
    _seed(root, *traces)
    spec = _expected_file(
        tmp_path / "e.jsonl",
        [{"trace_id": t.trace_id, "expected": {"tests": _TESTS}} for t in traces],
    )
    assert _score_code(root, spec) == EXIT_OK
    outcomes = {t.trace_id: [lb.outcome for lb in _code_scores(root, t.trace_id)] for t in traces}
    assert outcomes == {
        t.trace_id: ["PASS" if t.trace_id.endswith("good") else "FAIL"] for t in traces
    }


def test_code_verdicts_gate_with_run_and_need_no_calibration(tmp_path, capsys):
    root = tmp_path / "store"
    _seed(
        root,
        _trace("c1", {"code": _GOOD, "language": "python"}),
        _trace("c2", {"code": _GOOD, "language": "python"}),
    )
    spec = _expected_file(
        tmp_path / "e.jsonl",
        [
            {"trace_id": "c1", "expected": {"tests": _TESTS}},
            {"trace_id": "c2", "expected": {"tests": _TESTS}},
        ],
    )
    assert (
        main(
            [
                "--root",
                str(root),
                "score",
                "--scorer",
                "code",
                "--mode",
                "wrong_code",
                "--expected",
                spec,
            ]
        )
        == EXIT_OK
    )
    capsys.readouterr()
    assert not (root / "records" / "calibration").exists()
    assert main(["--root", str(root), "run", "--verdicts", "scorer"]) == EXIT_OK
    assert "code-scorer verdicts" in capsys.readouterr().out


def test_score_prints_the_run_gate_next_step_hint(tmp_path, capsys):
    root = tmp_path / "store"
    _seed(root, _trace("c1", {"code": _GOOD, "language": "python"}))
    spec = _expected_file(tmp_path / "e.jsonl", [{"trace_id": "c1", "expected": {"tests": _TESTS}}])
    assert (
        main(["--root", str(root), "score", "--scorer", "code", "--mode", "m", "--expected", spec])
        == EXIT_OK
    )
    assert "calibrated-agent-evaluation run --verdicts scorer" in capsys.readouterr().out


def test_a_refused_score_run_prints_no_gate_hint(tmp_path, capsys):
    # The hint fires only on completion: a run that refuses (no --expected) prints no gate hint.
    root = tmp_path / "store"
    _seed(root, _trace("c1", {"code": _GOOD, "language": "python"}))
    assert main(["--root", str(root), "score", "--scorer", "code", "--mode", "m"]) == EXIT_USAGE
    captured = capsys.readouterr()
    assert "calibrated-agent-evaluation run --verdicts scorer" not in (captured.out + captured.err)


def test_default_sandbox_is_local_and_never_builds_the_agentcore_backend(tmp_path, monkeypatch):
    # The complementary branch of the --sandbox choice: with no --sandbox, code runs on the local
    # sandbox and the agentcore path (which needs the extra + AWS) is never constructed.
    import calibrated_agent_evaluation.cli.stages.score as score_mod

    def _boom(*_a, **_k):
        raise AssertionError("the agentcore sandbox must not be built on the default local path")

    monkeypatch.setattr(score_mod, "_agentcore_sandbox", _boom)
    root = tmp_path / "store"
    _seed(root, _trace("c1", {"code": _GOOD, "language": "python"}))
    spec = _expected_file(tmp_path / "e.jsonl", [{"trace_id": "c1", "expected": {"tests": _TESTS}}])
    assert (
        main(["--root", str(root), "score", "--scorer", "code", "--mode", "m", "--expected", spec])
        == EXIT_OK
    )
    assert _code_scores(root, "c1")[0].outcome == "PASS"


def test_execution_scorers_require_expected(tmp_path, capsys):
    root = tmp_path / "store"
    _seed(root, _trace("c1", {"code": _GOOD, "language": "python"}))
    rc = main(["--root", str(root), "score", "--scorer", "code", "--mode", "m"])
    assert rc == EXIT_USAGE
    assert "--expected" in capsys.readouterr().err


def test_sql_with_agentcore_sandbox_is_refused(tmp_path, capsys):
    root = tmp_path / "store"
    _seed(root, _trace("q1", {"sql": _GOLD}))
    spec = _expected_file(
        tmp_path / "e.jsonl",
        [{"trace_id": "q1", "expected": {"sql": _GOLD, "schema_sql": _SCHEMA, "seed_sql": _SEED}}],
    )
    rc = main(
        [
            "--root",
            str(root),
            "score",
            "--scorer",
            "sql",
            "--mode",
            "m",
            "--expected",
            spec,
            "--sandbox",
            "agentcore",
        ]
    )
    assert rc == EXIT_USAGE
    assert "--sandbox" in capsys.readouterr().err


def test_key_and_threshold_refused_for_execution(tmp_path, capsys):
    root = tmp_path / "store"
    _seed(root, _trace("c1", {"code": _GOOD, "language": "python"}))
    spec = _expected_file(tmp_path / "e.jsonl", [{"trace_id": "c1", "expected": {"tests": _TESTS}}])
    rc = main(
        [
            "--root",
            str(root),
            "score",
            "--scorer",
            "code",
            "--mode",
            "m",
            "--expected",
            spec,
            "--threshold",
            "0.9",
        ]
    )
    assert rc == EXIT_USAGE
    assert "--threshold" in capsys.readouterr().err


def test_billed_budget_flag_beats_env_beats_one_per_trace(monkeypatch):
    from calibrated_agent_evaluation.cli.stages import score

    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS", raising=False)
    assert score._billed_budget(Namespace(max_billed_calls=None), 5).limit == 5
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS", "3")
    assert score._billed_budget(Namespace(max_billed_calls=None), 5).limit == 3
    assert score._billed_budget(Namespace(max_billed_calls=1), 5).limit == 1


def test_agentcore_sandbox_threads_profile_region_role_and_budget(monkeypatch):
    import calibrated_agent_evaluation.agentcore as ac
    from calibrated_agent_evaluation.cli.stages import score

    captured: dict = {}

    class _FakeClients:
        def __init__(self, region):
            self.region = region

        @classmethod
        def from_profile(cls, *, region=None, profile=None):
            captured["profile"] = profile
            return cls(region or "us-west-2")

    monkeypatch.setattr(ac, "AwsClients", _FakeClients, raising=False)
    monkeypatch.setattr(
        ac, "CodeInterpreterSandbox", lambda **kw: captured.update(kw), raising=False
    )
    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_BILLED_CALLS", raising=False)

    args = Namespace(
        region="us-west-2",
        profile="eval-framework",
        role_arn="arn:aws:iam::1:role/scoped",
        max_billed_calls=None,
    )
    score._agentcore_sandbox(args, n_traces=4)
    assert captured["profile"] == "eval-framework"
    assert captured["region"] == "us-west-2"
    assert captured["role_arn"] == "arn:aws:iam::1:role/scoped"
    assert captured["budget"].limit == 4
    # The CLI has no offline replay of the Code Interpreter: every scored trace is a live call.
    assert captured.get("cassette") is None


def test_score_has_no_cassette_flag_for_the_code_interpreter(tmp_path, monkeypatch, capsys):
    """A --cassette is refused by the parser before any sandbox is built, as the docs say: the
    Code Interpreter run has no offline replay."""
    _no_sandbox(monkeypatch)
    root, spec = _one_code_trace(tmp_path)
    with pytest.raises(SystemExit) as raised:
        _score_code(root, spec, "--sandbox", "agentcore", "--cassette", "ci.cassette.json")
    assert raised.value.code == EXIT_USAGE
    assert "unrecognized arguments: --cassette" in capsys.readouterr().err


def test_agentcore_routes_code_execution_to_the_injected_backend(tmp_path, monkeypatch):
    root = tmp_path / "store"
    _seed(root, _trace("c-bad", {"code": _BAD, "language": "python"}))  # fails locally
    spec = _expected_file(
        tmp_path / "e.jsonl", [{"trace_id": "c-bad", "expected": {"tests": _TESTS}}]
    )

    calls: list[str] = []

    class _FakeSandbox:
        def run_code(self, code, *, language="python", timeout_s, files=None):
            calls.append(code)
            return SandboxResult(
                stdout=_pass_marker(),
                stderr="",
                exit_code=0,
                timed_out=False,
                limits_applied=True,
                duration_s=0.0,
            )

    monkeypatch.setattr(
        "calibrated_agent_evaluation.cli.stages.score._agentcore_sandbox",
        lambda _args, _n: _FakeSandbox(),
    )
    rc = main(
        [
            "--root",
            str(root),
            "score",
            "--scorer",
            "code",
            "--mode",
            "m",
            "--expected",
            spec,
            "--sandbox",
            "agentcore",
        ]
    )
    assert rc == EXIT_OK
    assert calls, "the injected AgentCore sandbox was not used"
    # The fake reports a passing marker, so the locally-failing candidate PASSes — proving the
    # verdict came from the injected fake, not a real local run.
    assert _code_scores(root, "c-bad")[0].outcome == "PASS"


def _host_refuses_memory_cap(monkeypatch, refuse: bool) -> None:
    """Make the sandbox child's setrlimit refuse the address-space cap, as macOS does, or take it.

    The child inherits the patch through fork. Taking the cap means leaving it unset, so the run
    reads the same on every POSIX host; the CPU and file-size limits are applied for real.
    """
    resource = pytest.importorskip("resource")
    real = resource.setrlimit

    def setrlimit(which, limits):
        if which != resource.RLIMIT_AS:
            real(which, limits)
        elif refuse:
            raise ValueError("current limit exceeds maximum limit")

    monkeypatch.setattr(resource, "setrlimit", setrlimit)


_NO_MEMORY_CAP = (
    "The local sandbox could not apply its memory limit on this host, so the scored code ran "
    "without it; each run still had the 30s timeout. Run with --sandbox agentcore to score under "
    "the Code Interpreter's own limits."
)


def test_score_names_a_resource_limit_the_local_sandbox_could_not_apply(
    tmp_path, monkeypatch, capsys
):
    _host_refuses_memory_cap(monkeypatch, refuse=True)
    root, spec = _one_code_trace(tmp_path)
    assert _score_code(root, spec, "--explain") == EXIT_OK
    out = capsys.readouterr().out
    assert _NO_MEMORY_CAP in out
    assert "  local sandbox limits not applied: memory" in out
    assert [lb.outcome for lb in _code_scores(root, "c1")] == ["PASS"]


def test_score_mentions_no_limit_when_the_local_sandbox_applied_them_all(
    tmp_path, monkeypatch, capsys
):
    _host_refuses_memory_cap(monkeypatch, refuse=False)
    root, spec = _one_code_trace(tmp_path)
    assert _score_code(root, spec, "--explain") == EXIT_OK
    out = capsys.readouterr().out
    assert "could not apply" not in out
    assert "limits not applied" not in out


def test_score_on_the_code_interpreter_mentions_no_local_limit(tmp_path, monkeypatch, capsys):
    """The Code Interpreter applies its own limits, so the local sandbox's never come up."""

    class _Managed:
        def run_code(self, code, *, language="python", timeout_s, files=None):
            return SandboxResult(_pass_marker(), "", 0, False, True, 0.0)

    monkeypatch.setattr(
        "calibrated_agent_evaluation.cli.stages.score._agentcore_sandbox", lambda _a, _n: _Managed()
    )
    root, spec = _one_code_trace(tmp_path)
    assert _score_code(root, spec, "--sandbox", "agentcore", "--explain") == EXIT_OK
    out = capsys.readouterr().out
    assert "could not apply" not in out
    assert "limits not applied" not in out


def test_ctrl_c_during_score_prints_one_line_and_stores_no_verdict(tmp_path, monkeypatch, capsys):
    root = tmp_path / "store"
    ids = ("c1", "c2", "c3")
    _seed(root, *(_trace(i, {"code": _GOOD, "language": "python"}) for i in ids))
    spec = _expected_file(
        tmp_path / "e.jsonl", [{"trace_id": i, "expected": {"tests": _TESTS}} for i in ids]
    )

    class _InterruptedOnTheSecond:
        def __init__(self):
            self.n = 0

        def run_code(self, code, *, language="python", timeout_s, files=None):
            self.n += 1
            if self.n == 2:  # Ctrl-C while the second trace's code runs
                raise KeyboardInterrupt
            return SandboxResult(
                stdout=_pass_marker(),
                stderr="",
                exit_code=0,
                timed_out=False,
                limits_applied=True,
                duration_s=0.0,
            )

    sandbox = _InterruptedOnTheSecond()
    monkeypatch.setattr(
        "calibrated_agent_evaluation.cli.stages.score._agentcore_sandbox", lambda _a, _n: sandbox
    )
    argv = ["--root", str(root), "score", "--scorer", "code", "--mode", "m", "--expected", spec]

    rc = main([*argv, "--sandbox", "agentcore"])

    assert rc == EXIT_INTERRUPTED
    assert sandbox.n == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert err.splitlines() == [
        "calibrated-agent-evaluation score: interrupted (Ctrl-C) before it finished."
    ]
    assert all(_code_scores(root, i) == [] for i in ids)


def test_no_partial_verdict_set_when_scoring_fails_partway(tmp_path, monkeypatch):
    """If a billed-call budget (or any infra failure) trips mid-run, nothing is written — the
    handler scores every trace before it writes any (atomic write-back)."""
    from calibrated_agent_evaluation.agentcore.errors import BilledCallBudgetExceeded

    root = tmp_path / "store"
    _seed(
        root,
        _trace("c1", {"code": _GOOD, "language": "python"}),
        _trace("c2", {"code": _GOOD, "language": "python"}),
    )
    spec = _expected_file(
        tmp_path / "e.jsonl",
        [
            {"trace_id": "c1", "expected": {"tests": _TESTS}},
            {"trace_id": "c2", "expected": {"tests": _TESTS}},
        ],
    )

    class _BudgetTrips:
        def __init__(self):
            self.n = 0

        def run_code(self, code, *, language="python", timeout_s, files=None):
            self.n += 1
            if self.n >= 2:  # the second billed call is refused
                raise BilledCallBudgetExceeded("the billed-call budget of 1 is used up")
            return SandboxResult(
                stdout=_pass_marker(),
                stderr="",
                exit_code=0,
                timed_out=False,
                limits_applied=True,
                duration_s=0.0,
            )

    monkeypatch.setattr(
        "calibrated_agent_evaluation.cli.stages.score._code_sandbox", lambda _a, _n: _BudgetTrips()
    )
    rc = main(
        [
            "--root",
            str(root),
            "score",
            "--scorer",
            "code",
            "--mode",
            "m",
            "--expected",
            spec,
            "--sandbox",
            "agentcore",
        ]
    )
    assert rc == EXIT_DOMAIN_ERROR
    # Nothing written for EITHER trace — the first verdict was not persisted before the second
    # trace's scoring failed.
    assert _code_scores(root, "c1") == []
    assert _code_scores(root, "c2") == []


# A run over real replies: two the scorer can run, and two whose output holds nothing it can run
# (code declared as JavaScript, and a reply with no code at all).
_MIXED = {
    "t-good": _ingested(_prose(_GOOD)),
    "t-js": _ingested(json.dumps({"code": "function add(a, b) {}", "language": "javascript"})),
    "t-prose": _ingested("I could not work out how to add the numbers."),
    "t-bad": _old_executor(_bare_json(_BAD)),
}


def _seed_mixed(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "store"
    _seed(root, *(_trace(trace_id, output) for trace_id, output in _MIXED.items()))
    spec = _expected_file(
        tmp_path / "e.jsonl", [{"trace_id": t, "expected": {"tests": _TESTS}} for t in _MIXED]
    )
    return root, spec


def test_a_mixed_score_run_names_the_trace_it_could_not_score(tmp_path, capsys):
    """A trace whose output holds nothing the scorer can run is counted, named with the reason and
    left unscored, the way a trace with no expected value is; the other traces are stored."""
    root, spec = _seed_mixed(tmp_path)
    assert _score_code(root, spec, "--explain") == EXIT_OK
    stored = {t: [lb.outcome for lb in _code_scores(root, t)] for t in _MIXED}
    assert stored == {"t-good": ["PASS"], "t-js": [], "t-prose": [], "t-bad": ["FAIL"]}
    out = capsys.readouterr().out
    assert "Scored 2 trace(s) for m with the code scorer: 1 FAIL, 1 PASS." in out
    assert (
        "2 trace(s) in scope held no output the code scorer can run and were not scored; "
        "--explain names them and says why."
    ) in out
    assert (
        "  not scored: 1 trace(s) whose output the scorer cannot run ('t-js'): the code scorer "
        "runs Python only in v1, got language='javascript'"
    ) in out
    assert (
        "  not scored: 1 trace(s) whose output the scorer cannot run ('t-prose'): "
        "CodeExecutionScorer found no 'code' to run in the output (got keys ['answer'])"
    ) in out


def test_a_sql_run_scores_the_traces_with_a_query_and_names_the_one_without(tmp_path, capsys):
    root = tmp_path / "store"
    _seed(
        root,
        _trace("q-good", _ingested(f"```sql\n{_GOLD}\n```")),
        _trace("q-none", _ingested("Every refunded order, as asked.")),
    )
    oracle = {"sql": _GOLD, "schema_sql": _SCHEMA, "seed_sql": _SEED}
    spec = _expected_file(
        tmp_path / "e.jsonl", [{"trace_id": t, "expected": oracle} for t in ("q-good", "q-none")]
    )
    argv = ["--root", str(root), "score", "--scorer", "sql", "--mode", "m", "--expected", spec]
    assert main([*argv, "--explain"]) == EXIT_OK
    assert [lb.outcome for lb in _code_scores(root, "q-good")] == ["PASS"]
    assert _code_scores(root, "q-none") == []
    out = capsys.readouterr().out
    assert "('q-none'): SqlExecutionScorer found no 'sql' to run in the output" in out


def test_a_run_with_no_trace_the_scorer_can_run_is_refused_naming_each(tmp_path, capsys):
    root = tmp_path / "store"
    outputs = {t: _MIXED[t] for t in ("t-js", "t-prose")}
    _seed(root, *(_trace(t, output) for t, output in outputs.items()))
    spec = _expected_file(
        tmp_path / "e.jsonl", [{"trace_id": t, "expected": {"tests": _TESTS}} for t in outputs]
    )
    assert _score_code(root, spec) == EXIT_DOMAIN_ERROR
    err = capsys.readouterr().err
    assert "holds output the code scorer can run, so nothing was stored" in err
    assert "('t-js'): the code scorer runs Python only" in err
    assert "('t-prose'): CodeExecutionScorer found no 'code' to run" in err
    assert "have the agent reply in one of those shapes" in err


def test_a_sandbox_that_cannot_run_still_refuses_the_whole_mixed_run_naming_the_trace(
    tmp_path, monkeypatch, capsys
):
    """An infrastructure failure is not about one trace's output, so it stops the run and stores
    nothing, even beside traces the scorer left unscored; the refusal names the trace."""
    from calibrated_agent_evaluation.execute import SandboxError

    class _Unstartable:
        def run_code(self, code, *, language="python", timeout_s, files=None):
            raise SandboxError("could not start the sandbox subprocess: no such file")

    monkeypatch.setattr(
        "calibrated_agent_evaluation.cli.stages.score._code_sandbox", lambda _a, _n: _Unstartable()
    )
    root, spec = _seed_mixed(tmp_path)
    assert _score_code(root, spec) == EXIT_DOMAIN_ERROR
    assert all(_code_scores(root, t) == [] for t in _MIXED)
    err = capsys.readouterr().err
    # The store decides which runnable trace is tried first; either one names itself.
    assert re.search(
        r"could not score trace 't-(good|bad)', so nothing was stored: code execution could not "
        r"be run: could not start the sandbox subprocess",
        err,
    ), err


def test_a_spent_budget_still_refuses_the_whole_mixed_run(tmp_path, monkeypatch):
    from calibrated_agent_evaluation.agentcore.errors import BilledCallBudgetExceeded

    calls: list[str] = []

    class _OneCall:
        def run_code(self, code, *, language="python", timeout_s, files=None):
            calls.append(code)
            if len(calls) > 1:
                raise BilledCallBudgetExceeded("the billed-call budget of 1 is used up")
            return SandboxResult(_pass_marker(), "", 0, False, True, 0.0)

    monkeypatch.setattr(
        "calibrated_agent_evaluation.cli.stages.score._code_sandbox", lambda _a, _n: _OneCall()
    )
    root, spec = _seed_mixed(tmp_path)
    assert _score_code(root, spec, "--sandbox", "agentcore") == EXIT_DOMAIN_ERROR
    assert len(calls) == 2  # the unscorable traces were never sent
    assert all(_code_scores(root, t) == [] for t in _MIXED)


def test_a_trace_whose_oracle_has_no_tests_refuses_the_run_naming_it(tmp_path, capsys):
    """A row of --expected without the tests is the oracle's fault, not the output's, so the run
    stops and stores nothing."""
    root = tmp_path / "store"
    _seed(root, _trace("c1", _ingested(_prose(_GOOD))), _trace("c2", _ingested(_prose(_GOOD))))
    spec = _expected_file(
        tmp_path / "e.jsonl",
        [
            {"trace_id": "c1", "expected": {"tests": _TESTS}},
            {"trace_id": "c2", "expected": {"test": _TESTS}},
        ],
    )
    assert _score_code(root, spec) == EXIT_DOMAIN_ERROR
    assert _code_scores(root, "c1") == []
    err = capsys.readouterr().err
    assert (
        "could not score trace 'c2', so nothing was stored: CodeExecutionScorer needs the tests"
    ) in err


def test_code_scorer_does_not_require_the_scorers_extra(tmp_path, monkeypatch):
    """code/sql are stdlib-only, so the handler must not gate them behind autoevals ([scorers])."""
    import calibrated_agent_evaluation.cli.config as cfg

    required: list[str] = []
    real = cfg.require_extras

    def _spy(*modules: str) -> None:
        required.extend(modules)
        real(*modules)

    monkeypatch.setattr(cfg, "require_extras", _spy)
    root = tmp_path / "store"
    _seed(root, _trace("c1", {"code": _GOOD, "language": "python"}))
    spec = _expected_file(tmp_path / "e.jsonl", [{"trace_id": "c1", "expected": {"tests": _TESTS}}])
    assert (
        main(["--root", str(root), "score", "--scorer", "code", "--mode", "m", "--expected", spec])
        == EXIT_OK
    )
    assert "autoevals" not in required


def _score_code(root: Path, spec: str, *extra: str) -> int:
    argv = ["--root", str(root), "score", "--scorer", "code", "--mode", "m", "--expected", spec]
    return main([*argv, *extra])


def _one_code_trace(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "store"
    _seed(root, _trace("c1", {"code": _GOOD, "language": "python"}))
    spec = _expected_file(tmp_path / "e.jsonl", [{"trace_id": "c1", "expected": {"tests": _TESTS}}])
    return root, spec


def _no_sandbox(monkeypatch) -> None:
    """Fail the test if the handler gets as far as building any code sandbox."""
    import calibrated_agent_evaluation.cli.stages.score as score_mod

    def _boom(*_a, **_k):
        raise AssertionError("the refusal must come before any sandbox or AWS client is built")

    monkeypatch.setattr(score_mod, "_code_sandbox", _boom)


@pytest.mark.parametrize("value", ["-1", "abc", "1.5"])
def test_a_negative_max_billed_calls_is_refused_with_a_message(
    tmp_path, monkeypatch, capsys, value
):
    """A budget that is not a whole number of calls at or above zero is a one-line usage error
    naming the value, before any sandbox is built."""
    _no_sandbox(monkeypatch)
    root, spec = _one_code_trace(tmp_path)
    with pytest.raises(SystemExit) as raised:
        _score_code(root, spec, "--sandbox", "agentcore", "--max-billed-calls", value)
    assert raised.value.code == EXIT_USAGE
    err = capsys.readouterr().err
    assert "--max-billed-calls" in err
    assert repr(value) in err
    assert "Traceback" not in err


@pytest.mark.parametrize(
    "value",
    [
        "not-an-arn",
        "arn:aws:iam::111122223333:user/someone",
        "arn:aws:sts::111122223333:assumed-role/Scoped/session",
        "arn:aws:iam::1:role/Scoped",
    ],
)
def test_a_malformed_role_arn_is_refused_before_any_sts_call(tmp_path, monkeypatch, capsys, value):
    """--role-arn must be an IAM role ARN. Anything else is refused as malformed by the parser,
    before AWS clients exist, so no identity call is sent only to report a wrong identity."""
    _no_sandbox(monkeypatch)
    root, spec = _one_code_trace(tmp_path)
    with pytest.raises(SystemExit) as raised:
        _score_code(root, spec, "--sandbox", "agentcore", "--role-arn", value)
    assert raised.value.code == EXIT_USAGE
    err = capsys.readouterr().err
    assert "--role-arn" in err
    assert repr(value) in err
    assert "is not an IAM role ARN" in err


def test_a_well_formed_role_arn_and_budget_reach_the_sandbox(tmp_path, monkeypatch):
    import calibrated_agent_evaluation.cli.stages.score as score_mod

    seen: dict = {}

    class _Sandbox:
        def run_code(self, code, *, language="python", timeout_s, files=None):
            return SandboxResult(_pass_marker(), "", 0, False, True, 0.0)

    def _capture(args, _n):
        seen.update(role_arn=args.role_arn, max_billed_calls=args.max_billed_calls)
        return _Sandbox()

    monkeypatch.setattr(score_mod, "_agentcore_sandbox", _capture)
    root, spec = _one_code_trace(tmp_path)
    role = "arn:aws:iam::111122223333:role/service-role/Scoped"
    rc = _score_code(
        root, spec, "--sandbox", "agentcore", "--role-arn", role, "--max-billed-calls", "0"
    )
    assert rc == EXIT_OK
    assert seen == {"role_arn": role, "max_billed_calls": 0}


_AGENTCORE_ONLY = [
    ("--role-arn", "arn:aws:iam::111122223333:role/Scoped"),
    ("--max-billed-calls", "5"),
    ("--region", "us-east-1"),
    ("--profile", "some-profile"),
]


@pytest.mark.parametrize(("flag", "value"), _AGENTCORE_ONLY)
def test_agentcore_only_flags_are_refused_without_sandbox_agentcore(
    tmp_path, monkeypatch, capsys, flag, value
):
    """A Code Interpreter flag on a local run would be ignored, so a user who forgot
    --sandbox agentcore would get a local run with no identity check. It is refused instead,
    naming the flag, before any sandbox is built and with nothing stored."""
    _no_sandbox(monkeypatch)
    root, spec = _one_code_trace(tmp_path)
    assert _score_code(root, spec, flag, value) == EXIT_USAGE
    err = capsys.readouterr().err
    assert (
        f"{flag} applies only to --sandbox agentcore (the Code Interpreter run of --scorer "
        "code), and this run scores on the local sandbox; add --sandbox agentcore to run there, "
        f"or drop {flag}\n"
    ) in err
    assert _code_scores(root, "c1") == []


@pytest.mark.parametrize(("flag", "value"), _AGENTCORE_ONLY)
@pytest.mark.parametrize("scorer", ["sql", "exact"])
def test_agentcore_only_flags_are_refused_for_a_scorer_that_never_calls_aws(
    tmp_path, capsys, flag, value, scorer
):
    """The refusal reads as one sentence: why the flag does nothing, then to drop it."""
    if scorer == "exact":
        pytest.importorskip("autoevals")
    root = tmp_path / "store"
    _seed(root, _trace("q1", {"sql": _GOLD}))
    oracle = {"sql": _GOLD, "schema_sql": _SCHEMA, "seed_sql": _SEED}
    spec = _expected_file(tmp_path / "e.jsonl", [{"trace_id": "q1", "expected": oracle}])
    argv = ["--root", str(root), "score", "--scorer", scorer, "--mode", "m", "--expected", spec]
    assert main([*argv, flag, value]) == EXIT_USAGE
    err = capsys.readouterr().err
    assert (
        f"{flag} applies only to --sandbox agentcore (the Code Interpreter run of --scorer "
        f"code), and --scorer {scorer} runs locally and never calls AWS; drop {flag}\n"
    ) in err
    assert ", or drop" not in err
    assert _code_scores(root, "q1") == []


def _discovery(trace_id: str, output: dict) -> Trace:
    return Trace(
        trace_id=trace_id,
        frame="discovery",
        ownership="probed",
        input={"task": trace_id},
        output=output,
        taxonomy_cell={},
    )


_GATE_HINT = "Next: gate these verdicts with `calibrated-agent-evaluation run --verdicts scorer`"


def test_score_on_discovery_frame_traces_does_not_suggest_the_gate(tmp_path, capsys):
    """The run gate reads only production-representative traces, so on discovery-frame traces the
    verdicts are written but the gate is not offered as the next step; the output says why."""
    root = tmp_path / "store"
    _seed(root, _discovery("d1", {"code": _GOOD}), _discovery("d2", {"code": _BAD}))
    spec = _expected_file(
        tmp_path / "e.jsonl",
        [{"trace_id": t, "expected": {"tests": _TESTS}} for t in ("d1", "d2")],
    )
    assert _score_code(root, spec) == EXIT_OK
    out = capsys.readouterr().out
    assert [lb.outcome for lb in _code_scores(root, "d1")] == ["PASS"]
    assert _GATE_HINT not in out
    assert "the 2 scored trace(s) are all in the discovery frame" in out
    assert "the gate reads only production-representative traces" in out


def test_score_on_a_mix_of_frames_suggests_the_gate_and_counts_what_it_skips(tmp_path, capsys):
    root = tmp_path / "store"
    _seed(root, _trace("p1", {"code": _GOOD}), _discovery("d1", {"code": _GOOD}))
    spec = _expected_file(
        tmp_path / "e.jsonl",
        [{"trace_id": t, "expected": {"tests": _TESTS}} for t in ("p1", "d1")],
    )
    assert _score_code(root, spec) == EXIT_OK
    out = capsys.readouterr().out
    assert _GATE_HINT in out
    assert "reads the 1 production-representative verdict(s) and skips the 1 discovery" in out


@pytest.mark.parametrize("scorer", ["code", "sql"])
def test_the_error_analysis_warning_does_not_call_a_code_scorer_a_judge(tmp_path, capsys, scorer):
    """With no human labels in the store, score warns that error analysis comes first, naming the
    scorer that ran by its rater id; no judge ran, so the warning does not say one did."""
    root = tmp_path / "store"
    if scorer == "code":
        _seed(root, _trace("t1", {"code": _GOOD}))
        expected = {"tests": _TESTS}
    else:
        _seed(root, _trace("t1", {"sql": _GOLD}))
        expected = {"sql": _GOLD, "schema_sql": _SCHEMA, "seed_sql": _SEED}
    spec = _expected_file(tmp_path / "e.jsonl", [{"trace_id": "t1", "expected": expected}])
    argv = ["--root", str(root), "score", "--scorer", scorer, "--mode", "m", "--expected", spec]
    assert main(argv) == EXIT_OK
    (label,) = _code_scores(root, "t1")
    warning = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("Warning:")
    )
    assert f"scoring with {label.rater_id!r} before any human labels exist" in warning
    assert "judge" not in warning
