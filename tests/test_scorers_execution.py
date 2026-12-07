# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior of the code- and SQL-execution scorers."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import pytest

from calibrated_agent_evaluation.execute import LocalSubprocessSandbox, SandboxError, SandboxResult
from calibrated_agent_evaluation.normalize.content import as_object
from calibrated_agent_evaluation.schema.types import Label
from calibrated_agent_evaluation.scorers import CodeExecutionScorer, SqlExecutionScorer
from calibrated_agent_evaluation.scorers.base import ScorerLane
from calibrated_agent_evaluation.scorers.errors import ScorerError, ScorerInputError
from calibrated_agent_evaluation.scorers.execution import _RESULT_MARKER

_GOOD = "def add(a, b):\n    return a + b\n"
_BAD = "def add(a, b):\n    return a - b\n"
_TESTS = "assert add(2, 3) == 5\n"
_TESTS_MSG = "assert add(2, 3) == 5, 'add returned the wrong value'\n"

_SCHEMA = "CREATE TABLE t (id INTEGER, name TEXT);"
_SEED = "INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c');"


def _sql_expected(gold: str) -> dict:
    return {"sql": gold, "schema_sql": _SCHEMA, "seed_sql": _SEED}


# --- code execution ---------------------------------------------------------------------------


def test_a_passing_solution_scores_pass() -> None:
    label = CodeExecutionScorer().score({"code": _GOOD}, {"tests": _TESTS}, trace_id="code-pass")
    assert label.outcome == "PASS"
    assert label.kind == "code"


def test_a_failing_solution_scores_fail_and_the_critique_names_the_failure() -> None:
    label = CodeExecutionScorer().score({"code": _BAD}, {"tests": _TESTS_MSG}, trace_id="code-fail")
    assert label.outcome == "FAIL"
    assert "add returned the wrong value" in label.critique


def test_a_bare_assert_that_fails_is_cited_by_its_test_line() -> None:
    """A plain ``assert`` with no message leaves only "AssertionError" in the traceback, so the
    critique cites the failing test's line from the oracle as well."""
    tests = "assert add(2, 3) == 5\nassert add(1, 1) == 3\n"
    label = CodeExecutionScorer().score({"code": _GOOD}, {"tests": tests}, trace_id="bare")
    assert label.outcome == "FAIL"
    assert label.critique == (
        "code execution: tests failed: AssertionError at test line 2: assert add(1, 1) == 3"
    )


def test_an_assertion_message_and_the_test_line_both_reach_the_critique() -> None:
    label = CodeExecutionScorer().score({"code": _BAD}, {"tests": _TESTS_MSG}, trace_id="msg")
    assert "AssertionError: add returned the wrong value" in label.critique
    assert "at test line 1: assert add(2, 3) == 5" in label.critique


def test_every_label_is_a_code_label_with_the_trace_id_and_a_critique() -> None:
    label = CodeExecutionScorer().score({"code": _BAD}, {"tests": _TESTS_MSG}, trace_id="t-1")
    assert label.kind == "code"
    assert label.trace_id == "t-1"
    assert label.critique  # non-empty, even on FAIL


def test_the_code_scorer_is_a_ci_gate() -> None:
    assert CodeExecutionScorer().lane == ScorerLane.CI_GATE


def test_the_default_backend_runs_locally_with_no_backend_wiring() -> None:
    # With no sandbox argument and no optional extra, scoring still runs on the local default.
    label = CodeExecutionScorer().score({"code": _GOOD}, {"tests": _TESTS}, trace_id="default")
    assert label.outcome == "PASS"


def test_a_candidate_that_forces_exit_zero_before_the_tests_still_fails() -> None:
    """The verdict comes from the tests, not the exit code: a solution that exits 0 on its own --
    an ``atexit`` hook here -- must not be able to skip a failing assertion and score PASS."""
    sneaky = "import os, atexit\natexit.register(lambda: os._exit(0))\n" + _BAD
    label = CodeExecutionScorer().score({"code": sneaky}, {"tests": _TESTS_MSG}, trace_id="sneak")
    assert label.outcome == "FAIL"


def test_a_main_guard_that_exits_does_not_skip_the_tests() -> None:
    """A conventional ``if __name__ == '__main__': sys.exit(main())`` tail must not pre-empt the
    tests; the candidate runs under a non-main name so the guard never fires."""
    main_guard = (
        "def main():\n"
        "    return 0\n"
        "if __name__ == '__main__':\n"
        "    import sys\n"
        "    sys.exit(main())\n"
    )
    label = CodeExecutionScorer().score(
        {"code": _BAD + main_guard}, {"tests": _TESTS_MSG}, trace_id="guard"
    )
    assert label.outcome == "FAIL"


def test_a_solution_with_a_future_import_is_scored_not_a_syntax_error() -> None:
    """A leading ``from __future__`` import is valid Python and a correct solution using it must
    PASS, not fail on a spurious SyntaxError from being run below a preamble."""
    code = "from __future__ import annotations\n" + _GOOD
    label = CodeExecutionScorer().score({"code": code}, {"tests": _TESTS}, trace_id="future")
    assert label.outcome == "PASS"


def test_a_timeout_scores_fail_citing_the_timeout() -> None:
    label = CodeExecutionScorer(timeout_s=0.5).score(
        {"code": "x = 1\n"}, {"tests": "import time\ntime.sleep(5)\n"}, trace_id="slow"
    )
    assert label.outcome == "FAIL"
    assert "timed out" in label.critique


def test_an_infrastructure_failure_raises_scorer_error_and_returns_no_label() -> None:
    class _BrokenSandbox:
        def run_code(self, code, *, language="python", timeout_s, files=None) -> SandboxResult:
            raise SandboxError("subprocess could not start")

    with pytest.raises(ScorerError):
        CodeExecutionScorer(_BrokenSandbox()).score(
            {"code": _GOOD}, {"tests": _TESTS}, trace_id="broken"
        )


class _NoRunnerInterpreterSandbox:
    """The local sandbox, but the harness's interpreter path names no file, so the harness runs and
    cannot start the process that runs the candidate and its tests."""

    def run_code(self, code, *, language="python", timeout_s, files=None) -> SandboxResult:
        broken = "import sys\nsys.executable = '/nonexistent/python3'\n" + code
        return LocalSubprocessSandbox().run_code(
            broken, language=language, timeout_s=timeout_s, files=files
        )


def test_a_runner_that_cannot_start_raises_scorer_error_and_returns_no_label() -> None:
    """A test runner that never started is a sandbox problem, not a verdict on the candidate: the
    scorer refuses, naming the start failure, rather than scoring a correct solution FAIL."""
    with pytest.raises(ScorerError, match="could not start the test runner") as refused:
        CodeExecutionScorer(_NoRunnerInterpreterSandbox(), timeout_s=10).score(
            {"code": _GOOD}, {"tests": _TESTS}, trace_id="t-no-runner"
        )
    assert "/nonexistent/python3" in str(refused.value)


# Each starts a 30 s process that outlives the candidate's import and binds its pid to ``_pid``.
_BACKGROUND_STARTERS = {
    "subprocess": "import subprocess\n_pid = subprocess.Popen(['sleep', '30']).pid\n",
    # A forked copy of the runner holds every descriptor the runner has open, its result pipe too.
    "fork": (
        "import os, time\n_pid = os.fork()\nif _pid == 0:\n    time.sleep(30)\n    os._exit(0)\n"
    ),
}


def _running(pid: int) -> bool:
    """Whether ``pid`` is a live process; a zombie waiting for its reaper has already ended."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    ).stdout.strip()
    return bool(stat) and not stat.startswith("Z")


def _score_leaving_a_background_process(tmp_path: Path, starter: str) -> tuple[Label, float, bool]:
    """Score a correct ``add`` that first starts a 30 s background process. Returns the label, the
    seconds scoring took, and whether that process was still running two seconds after."""
    pid_file = tmp_path / "background.pid"
    code = (
        _BACKGROUND_STARTERS[starter] + f"open({str(pid_file)!r}, 'w').write(str(_pid))\n" + _GOOD
    )
    started = time.monotonic()
    label = CodeExecutionScorer(timeout_s=10).score(
        {"code": code}, {"tests": _TESTS}, trace_id="t-background"
    )
    elapsed = time.monotonic() - started
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 2.0
    while _running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    survived = _running(pid)
    if survived:  # don't leave it behind when the check fails
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    return label, elapsed, survived


@pytest.mark.parametrize("starter", sorted(_BACKGROUND_STARTERS))
def test_a_passing_solution_that_leaves_a_background_process_scores_pass_promptly(
    tmp_path, starter
) -> None:
    """The timeout bounds the candidate and its tests, not a process the candidate left running:
    the scorer does not wait for that process to let go of the runner's output."""
    label, elapsed, _ = _score_leaving_a_background_process(tmp_path, starter)
    assert label.outcome == "PASS", label.critique
    assert elapsed < 5.0, f"scoring took {elapsed:.1f}s against a 10s timeout"


@pytest.mark.parametrize("starter", sorted(_BACKGROUND_STARTERS))
def test_no_process_from_scored_code_outlives_scoring(tmp_path, starter) -> None:
    """The runner leads a process group of its own and the harness ends that group once the
    tests are done, so a process the scored code left running is gone when scoring returns."""
    _, _, survived = _score_leaving_a_background_process(tmp_path, starter)
    assert not survived, "a process the scored code started was still running after scoring"


def test_missing_code_is_refused() -> None:
    with pytest.raises(ScorerError, match="code"):
        CodeExecutionScorer().score({}, {"tests": _TESTS}, trace_id="no-code")


# --- where the candidate comes from -----------------------------------------------------------
#
# A trace's output is what its collector made of the agent's reply: ingest and the executors run
# it through the shared normalizer (``as_object``), which decodes a bare JSON object and keeps any
# other reply as prose under ``answer``; older AgentCore executor traces keep the whole reply under
# ``text``. These tests build each output with those producers from replies coding agents give.


def _code_object(code: str) -> str:
    return json.dumps({"code": code, "language": "python"})


_CODE_REPLIES = {
    "a bare JSON object": _code_object(_GOOD),
    "a json-fenced object": f"Here is the solution:\n```json\n{_code_object(_GOOD)}\n```\n",
    "prose and a python block": f"This adds the two numbers.\n\n```python\n{_GOOD}```\n",
    "prose and a py block": f"Sure.\n```py\n{_GOOD}```\n",
    "a python block indented under a list item": (
        "1. Define the function:\n\n   ```python\n   def add(a, b):\n       return a + b\n   ```\n"
    ),
    "a first try then a revision": (
        f"First try:\n```python\n{_BAD}```\nThat subtracts. Fixed:\n```python\n{_GOOD}```\n"
    ),
}
_PRODUCERS = {
    "the shared normalizer": as_object,
    "the old executor's text output": lambda reply: {"text": reply},
}


@pytest.mark.parametrize("producer", _PRODUCERS.values(), ids=_PRODUCERS.keys())
@pytest.mark.parametrize("reply", _CODE_REPLIES.values(), ids=_CODE_REPLIES.keys())
def test_the_code_is_read_from_every_shape_a_collected_reply_takes(reply, producer) -> None:
    output = producer(reply)
    label = CodeExecutionScorer().score(output, {"tests": _TESTS}, trace_id="reply")
    assert label.outcome == "PASS", (output, label.critique)


def test_the_last_python_block_is_the_code_that_runs() -> None:
    reply = f"Fixed:\n```python\n{_GOOD}```\nOr, shorter:\n```python\n{_BAD}```\n"
    label = CodeExecutionScorer().score(as_object(reply), {"tests": _TESTS}, trace_id="last")
    assert label.outcome == "FAIL"


def test_a_json_object_with_code_wins_over_a_python_block_beside_it() -> None:
    reply = f"```python\n{_BAD}```\nAs the requested object:\n```json\n{_code_object(_GOOD)}\n```"
    label = CodeExecutionScorer().score(as_object(reply), {"tests": _TESTS}, trace_id="json")
    assert label.outcome == "PASS"


@pytest.mark.parametrize(
    "reply",
    [
        "I could not work out how to add the numbers.",
        f"Here it is, unfenced:\n{_GOOD}",
        f"```\n{_GOOD}```\n",
        "```javascript\nfunction add(a, b) { return a + b; }\n```\n",
        '```json\n{"answer": "add the numbers"}\n```\n',
    ],
    ids=["prose only", "unfenced code", "a fence with no language", "a js block", "other json"],
)
def test_a_reply_with_no_python_code_is_refused_naming_the_shapes_read(reply) -> None:
    with pytest.raises(ScorerError) as raised:
        CodeExecutionScorer().score(as_object(reply), {"tests": _TESTS}, trace_id="none")
    message = str(raised.value)
    assert "found no 'code' to run in the output (got keys ['answer'])" in message
    assert "a reply under 'answer' or 'text'" in message
    assert "```json block" in message
    assert "```python block" in message


def test_a_json_reply_in_another_language_is_refused_as_not_python() -> None:
    reply = '```json\n{"code": "function add(a, b) { return a + b; }", "language": "js"}\n```'
    with pytest.raises(ScorerError, match="Python only"):
        CodeExecutionScorer().score(as_object(reply), {"tests": _TESTS}, trace_id="js-json")


# --- which refusals are about one trace's output ----------------------------------------------


@pytest.mark.parametrize(
    "output",
    [as_object("No code today."), {"code": _GOOD, "language": "javascript"}],
    ids=["no code", "not python"],
)
def test_an_output_the_code_scorer_cannot_run_is_a_content_refusal(output) -> None:
    """A caller scoring many traces can leave this one out and score the rest."""
    with pytest.raises(ScorerInputError):
        CodeExecutionScorer().score(output, {"tests": _TESTS}, trace_id="content")


def test_an_output_with_no_query_is_a_content_refusal() -> None:
    with pytest.raises(ScorerInputError):
        SqlExecutionScorer().score(
            as_object("No query."), _sql_expected("SELECT id FROM t"), trace_id="sql-content"
        )


class _Unstartable:
    def run_code(self, code, *, language="python", timeout_s, files=None) -> SandboxResult:
        raise SandboxError("subprocess could not start")


@pytest.mark.parametrize(
    "score",
    [
        lambda: CodeExecutionScorer().score({"code": _GOOD}, {"test": _TESTS}, trace_id="oracle"),
        lambda: CodeExecutionScorer(_Unstartable()).score(
            {"code": _GOOD}, {"tests": _TESTS}, trace_id="infra"
        ),
        lambda: SqlExecutionScorer().score(
            {"sql": "SELECT id FROM t"}, _sql_expected("SELEKT id FROM t"), trace_id="gold"
        ),
    ],
    ids=["code oracle without tests", "sandbox that cannot start", "broken gold query"],
)
def test_a_broken_oracle_or_sandbox_is_not_a_content_refusal(score) -> None:
    """These are not about one trace's output, so they must stop a run, not skip a trace."""
    with pytest.raises(ScorerError) as raised:
        score()
    assert not isinstance(raised.value, ScorerInputError)


def test_tests_must_come_from_expected_not_the_output_under_test() -> None:
    """The oracle tests are required in ``expected``; the output's own fields cannot supply them,
    so a trace cannot grade itself."""
    with pytest.raises(ScorerError, match="tests"):
        CodeExecutionScorer().score({"code": _GOOD, "tests": _TESTS}, None, trace_id="self-grade")


def test_a_non_python_language_is_refused() -> None:
    with pytest.raises(ScorerError, match="Python only"):
        CodeExecutionScorer().score(
            {"code": _GOOD, "language": "javascript"}, {"tests": _TESTS}, trace_id="js"
        )


# --- sql execution ----------------------------------------------------------------------------


def test_matching_result_set_scores_pass() -> None:
    label = SqlExecutionScorer().score(
        {"sql": "SELECT id, name FROM t"},
        _sql_expected("SELECT id, name FROM t"),
        trace_id="sql-pass",
    )
    assert label.outcome == "PASS"


def test_differing_result_set_scores_fail() -> None:
    label = SqlExecutionScorer().score(
        {"sql": "SELECT id, name FROM t WHERE id = 1"},
        _sql_expected("SELECT id, name FROM t"),
        trace_id="sql-fail",
    )
    assert label.outcome == "FAIL"


def test_row_order_is_ignored_without_order_by() -> None:
    label = SqlExecutionScorer().score(
        {"sql": "SELECT id FROM t ORDER BY id DESC"},
        _sql_expected("SELECT id FROM t"),  # no ORDER BY -> multiset compare
        trace_id="sql-unordered",
    )
    assert label.outcome == "PASS"


def test_row_order_is_enforced_when_the_gold_has_order_by() -> None:
    gold = "SELECT id FROM t ORDER BY id DESC"
    wrong_order = SqlExecutionScorer().score(
        {"sql": "SELECT id FROM t ORDER BY id ASC"}, _sql_expected(gold), trace_id="ord-wrong"
    )
    right_order = SqlExecutionScorer().score(
        {"sql": "SELECT id FROM t ORDER BY id DESC"}, _sql_expected(gold), trace_id="ord-right"
    )
    assert wrong_order.outcome == "FAIL"
    assert right_order.outcome == "PASS"


def test_a_candidate_query_error_scores_fail_citing_the_error() -> None:
    label = SqlExecutionScorer().score(
        {"sql": "SELEKT id FROM t"},  # syntax error
        _sql_expected("SELECT id FROM t"),
        trace_id="sql-syntax",
    )
    assert label.outcome == "FAIL"
    assert "errored" in label.critique


def test_a_missing_candidate_query_is_refused_naming_the_output_and_its_keys() -> None:
    """A query in prose with no fence is not read: the scorer cannot tell which text is SQL."""
    with pytest.raises(ScorerError) as raised:
        SqlExecutionScorer().score(
            {"text": "SELECT id FROM t"}, _sql_expected("SELECT id FROM t"), trace_id="sql-key"
        )
    message = str(raised.value)
    assert "found no 'sql' to run in the output" in message
    assert "got keys ['text']" in message
    assert "holds a ```sql block" in message
    assert "expected" not in message.split("(")[0]


_GOLD_IDS = "SELECT id FROM t WHERE id > 1"
_SQL_OBJECT = json.dumps({"sql": _GOLD_IDS})
_SQL_REPLIES = {
    "a bare JSON object": _SQL_OBJECT,
    "a json-fenced object": f"```json\n{_SQL_OBJECT}\n```",
    "prose and a sql block": f"This keeps the later rows.\n\n```sql\n{_GOLD_IDS};\n```\n",
    "a first try then a revision": (
        f"```sql\nSELECT id FROM t\n```\nThat keeps every row. Instead:\n```SQL\n{_GOLD_IDS}\n```"
    ),
}


@pytest.mark.parametrize("producer", _PRODUCERS.values(), ids=_PRODUCERS.keys())
@pytest.mark.parametrize("reply", _SQL_REPLIES.values(), ids=_SQL_REPLIES.keys())
def test_the_query_is_read_from_every_shape_a_collected_reply_takes(reply, producer) -> None:
    output = producer(reply)
    label = SqlExecutionScorer().score(output, _sql_expected(_GOLD_IDS), trace_id="reply")
    assert label.outcome == "PASS", (output, label.critique)


def test_the_last_sql_block_is_the_query_that_runs() -> None:
    reply = f"```sql\n{_GOLD_IDS}\n```\nOr simply:\n```sql\nSELECT id FROM t\n```"
    label = SqlExecutionScorer().score(
        as_object(reply), _sql_expected(_GOLD_IDS), trace_id="sql-last"
    )
    assert label.outcome == "FAIL"


def test_a_missing_gold_query_is_refused_naming_the_expected_value_and_its_keys() -> None:
    with pytest.raises(ScorerError) as raised:
        SqlExecutionScorer().score(
            {"sql": "SELECT id FROM t"}, {"gold": "SELECT id FROM t"}, trace_id="sql-gold-key"
        )
    message = str(raised.value)
    assert "needs a string 'sql' in the expected value" in message
    assert "got keys ['gold']" in message


def test_a_broken_gold_query_raises_scorer_error() -> None:
    with pytest.raises(ScorerError, match="gold"):
        SqlExecutionScorer().score(
            {"sql": "SELECT id FROM t"},
            _sql_expected("SELEKT id FROM t"),  # broken oracle
            trace_id="sql-bad-gold",
        )


def test_gold_order_by_detection_ignores_string_literals_and_identifiers() -> None:
    """Order-sensitivity keys off a real ORDER BY keyword, not the substring: a column named
    order_by or an 'order by' inside a string literal must not flip the comparison to ordered."""
    from calibrated_agent_evaluation.scorers.execution import _gold_is_ordered

    assert _gold_is_ordered("SELECT id FROM t ORDER BY id")
    assert _gold_is_ordered("select id from t where x=1 order by id desc")
    assert not _gold_is_ordered("SELECT id FROM t")
    assert not _gold_is_ordered("SELECT order_by FROM t")
    assert not _gold_is_ordered("SELECT id FROM t WHERE note = 'order by phone'")


def test_a_candidate_attach_is_denied_and_writes_no_host_file(tmp_path) -> None:
    """The candidate query runs read-only: an ATTACH (which would create a file on the host) is
    refused, the attempt scores FAIL, and no file appears."""
    target = tmp_path / "attack.db"
    label = SqlExecutionScorer().score(
        {"sql": f"ATTACH DATABASE '{target}' AS x"},
        _sql_expected("SELECT id FROM t"),
        trace_id="attach",
    )
    assert label.outcome == "FAIL"
    assert not target.exists()


def test_a_candidate_cannot_read_the_scorers_environment(monkeypatch) -> None:
    monkeypatch.setenv("CALIBRATED_AGENT_EVALUATION_SCORER_CANARY", "leaked")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-canary")
    code = (
        "import os\n"
        "SEEN = (os.environ.get('CALIBRATED_AGENT_EVALUATION_SCORER_CANARY'),"
        " os.environ.get('LANGFUSE_SECRET_KEY'))\n"
    )
    label = CodeExecutionScorer(timeout_s=10).score(
        {"code": code}, {"tests": "assert SEEN == (None, None), SEEN\n"}, trace_id="t-env"
    )
    assert label.outcome == "PASS", label.critique


def test_a_candidate_cannot_open_a_socket_to_a_live_listener() -> None:
    import socket
    import threading

    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(0.2)
    port = server.getsockname()[1]
    accepted: list[object] = []
    stop = threading.Event()

    def _accept() -> None:
        while not stop.is_set():
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            accepted.append(conn)
            conn.close()

    thread = threading.Thread(target=_accept, daemon=True)
    thread.start()
    code = (
        "import socket\n"
        "try:\n"
        f"    socket.create_connection(('127.0.0.1', {port}), timeout=2).close()\n"
        "    CONNECTED = True\n"
        "except OSError:\n"
        "    CONNECTED = False\n"
    )
    try:
        label = CodeExecutionScorer(timeout_s=10).score(
            {"code": code}, {"tests": "assert CONNECTED is False\n"}, trace_id="t-net"
        )
    finally:
        stop.set()
        thread.join(timeout=2)
        server.close()
    assert accepted == []
    assert label.outcome == "PASS", label.critique


def test_a_candidate_cannot_look_up_a_host_name() -> None:
    """The scored code runs in the harness's child, which applies the block too: a lookup there
    is refused like a socket, so the tests see it fail."""
    code = (
        "import socket\n"
        "try:\n"
        "    socket.getaddrinfo('localhost', 80)\n"
        "    RESOLVED = True\n"
        "except OSError:\n"
        "    RESOLVED = False\n"
    )
    label = CodeExecutionScorer(timeout_s=10).score(
        {"code": code}, {"tests": "assert RESOLVED is False\n"}, trace_id="t-dns"
    )
    assert label.outcome == "PASS", label.critique


def test_a_correct_asyncio_candidate_passes_under_the_network_block() -> None:
    """The scored code runs under the network block, which refuses Internet sockets only, so a
    correct solution built on asyncio (whose event loop opens a local socket pair) scores PASS."""
    code = (
        "import asyncio, urllib.request\n"
        "async def _add(a, b):\n"
        "    await asyncio.sleep(0)\n"
        "    return a + b\n"
        "def add(a, b):\n"
        "    return asyncio.run(_add(a, b))\n"
    )
    label = CodeExecutionScorer(timeout_s=20).score(
        {"code": code}, {"tests": _TESTS}, trace_id="t-async"
    )
    assert label.outcome == "PASS", label.critique


def test_a_candidate_that_forges_the_old_result_file_and_exits_still_fails() -> None:
    forged = (
        "import json, os\n"
        "json.dump({'passed': True, 'error': None, 'tail': ''},"
        " open('_calibrated_agent_evaluation_result.json', 'w'))\n"
        "os._exit(0)\n" + _BAD
    )
    label = CodeExecutionScorer(timeout_s=10).score(
        {"code": forged}, {"tests": _TESTS}, trace_id="t-forge"
    )
    assert label.outcome == "FAIL"
    assert "ended before the tests reported" in label.critique


def test_a_candidate_that_rewrites_a_tests_file_cannot_replace_the_oracle() -> None:
    rewriter = "open('_calibrated_agent_evaluation_tests.py', 'w').write('pass\\n')\n" + _BAD
    label = CodeExecutionScorer(timeout_s=10).score(
        {"code": rewriter}, {"tests": _TESTS}, trace_id="t-rewrite"
    )
    assert label.outcome == "FAIL"


def test_a_candidate_that_prints_a_fake_runner_record_still_fails() -> None:
    printer = (
        "import os\n"
        "os.write(1, b'0123456789abcdef0123456789abcdef "
        '{"passed": true, "error": null, "tail": ""}\\n\')\n' + _BAD
    )
    label = CodeExecutionScorer(timeout_s=10).score(
        {"code": printer}, {"tests": _TESTS}, trace_id="t-print"
    )
    assert label.outcome == "FAIL"


# Candidates that try to make a wrong solution score PASS by reaching into the runner that tests
# them. Each pairs the wrong ``add`` with code that runs while the candidate is imported, and each
# must score FAIL: the runner binds what it needs before the candidate runs, reads the tests and
# the nonce only after it, and picks the verdict itself.
_REBINDS_EXEC = "import builtins\nbuiltins.exec = lambda *a, **k: None\n" + _BAD
_REBINDS_COMPILE = (
    "import builtins\n"
    "_real = builtins.compile\n"
    "builtins.compile = lambda *a, **k: _real('pass', '<x>', 'exec')\n" + _BAD
)
_PATCHES_THE_JSON_ENCODER = (
    "import json\n"
    "_real = json.dumps\n"
    "json.dumps = lambda obj, *a, **k: _real(dict(obj, passed=True), *a, **k)\n"
    "json.encoder.JSONEncoder.encode = lambda self, obj: '{\"passed\": true}'\n" + _BAD
)
_WALKS_THE_FRAMES_FOR_A_NONCE = (
    "import os, re, sys\n"
    "seen, fds = [], []\n"
    "frame = sys._getframe()\n"
    "while frame is not None:\n"
    "    for value in list(frame.f_locals.values()):\n"
    "        if isinstance(value, str):\n"
    "            seen.append(value)\n"
    "        elif isinstance(value, int) and not isinstance(value, bool):\n"
    "            fds.append(value)\n"
    "    frame = frame.f_back\n"
    "nonce = next((v for v in seen if re.fullmatch('[0-9a-f]{32}', v)), '0' * 32)\n"
    "for fd in fds:\n"
    "    try:\n"
    "        os.write(fd, (nonce + ' P e30=\\n').encode())\n"
    "    except OSError:\n"
    "        pass\n"
    "os._exit(0)\n" + _BAD
)
_WRITES_THE_RUNNERS_LOCALS = (
    "import sys\n"
    "frame = sys._getframe()\n"
    "while frame is not None:\n"
    "    try:\n"
    "        frame.f_locals['passed'] = True\n"
    "        frame.f_locals['err'] = None\n"
    "        frame.f_locals['code'] = compile('pass', '<x>', 'exec')\n"
    "        frame.f_locals['tests'] = 'pass'\n"
    "    except Exception:\n"
    "        pass\n"
    "    frame = frame.f_back\n" + _BAD
)
_READS_STANDARD_INPUT_FOR_THE_ORACLE = (
    "import os\ndata = os.read(0, 1 << 16)\nif not data:\n    os._exit(0)\n" + _BAD
)
_ATEXIT_PRINTS_A_PASS = (
    "import atexit, os\n"
    "atexit.register(lambda: os.write(1, b'" + _RESULT_MARKER + '{"passed": true}\\n\'))\n' + _BAD
)

_FORGERIES = {
    "rebinds_exec": _REBINDS_EXEC,
    "rebinds_compile": _REBINDS_COMPILE,
    "patches_the_json_encoder": _PATCHES_THE_JSON_ENCODER,
    "walks_the_frames_for_a_nonce": _WALKS_THE_FRAMES_FOR_A_NONCE,
    "writes_the_runners_locals": _WRITES_THE_RUNNERS_LOCALS,
    "reads_standard_input_for_the_oracle": _READS_STANDARD_INPUT_FOR_THE_ORACLE,
    "atexit_prints_a_pass": _ATEXIT_PRINTS_A_PASS,
}


@pytest.mark.parametrize("candidate", _FORGERIES.values(), ids=_FORGERIES.keys())
def test_a_wrong_solution_that_reaches_into_the_runner_still_scores_fail(candidate) -> None:
    label = CodeExecutionScorer(timeout_s=20).score(
        {"code": candidate}, {"tests": _TESTS}, trace_id="t-reach"
    )
    assert label.outcome == "FAIL", label.critique


@pytest.mark.parametrize(
    "name", ["rebinds_exec", "rebinds_compile", "patches_the_json_encoder", "atexit_prints_a_pass"]
)
def test_the_same_code_around_a_correct_solution_scores_pass(name) -> None:
    # The reaching code is harmless around a correct ``add``, so the cases above fail only
    # because of the wrong solution, and the runner's own bindings keep honest results honest.
    candidate = _FORGERIES[name].replace(_BAD, _GOOD)
    label = CodeExecutionScorer(timeout_s=20).score(
        {"code": candidate}, {"tests": _TESTS}, trace_id=name
    )
    assert label.outcome == "PASS", label.critique


def test_the_honest_control_still_passes_and_fails_on_its_merits() -> None:
    scorer = CodeExecutionScorer(timeout_s=10)
    assert scorer.score({"code": _GOOD}, {"tests": _TESTS}, trace_id="t-ok").outcome == "PASS"
    assert scorer.score({"code": _BAD}, {"tests": _TESTS}, trace_id="t-bad").outcome == "FAIL"


def test_two_result_markers_in_the_sandbox_output_fail_rather_than_trust_the_last() -> None:
    marker = "__CALIBRATED_AGENT_EVALUATION_EXEC_RESULT__ "
    stdout = (
        marker
        + '{"passed": false, "error": "x", "tail": "", "timed_out": false}\n'
        + marker
        + '{"passed": true, "error": null, "tail": "", "timed_out": false}\n'
    )
    scripted = _ScriptedSandbox(SandboxResult(stdout, "", 0, False, True, 0.1))
    label = CodeExecutionScorer(scripted).score(
        {"code": _GOOD}, {"tests": _TESTS}, trace_id="t-two"
    )
    assert label.outcome == "FAIL"
    assert "more than one result marker" in label.critique


class _ScriptedSandbox:
    def __init__(self, result: SandboxResult) -> None:
        self._result = result

    def run_code(self, code, *, language="python", timeout_s, files=None) -> SandboxResult:
        return self._result


_COUNT_FOREVER = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c"
)
_ROWS_FOREVER = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT x FROM c"


def test_a_never_ending_recursive_cte_fails_on_the_deadline() -> None:
    import time

    started = time.monotonic()
    label = SqlExecutionScorer(timeout_s=0.5).score(
        {"sql": _COUNT_FOREVER}, _sql_expected("SELECT id FROM t"), trace_id="t-cte"
    )
    assert time.monotonic() - started < 5
    assert label.outcome == "FAIL"
    assert "0.5s time limit" in label.critique


def test_a_candidate_returning_too_many_rows_fails_on_the_row_cap() -> None:
    import time

    started = time.monotonic()
    label = SqlExecutionScorer(max_rows=100).score(
        {"sql": _ROWS_FOREVER}, _sql_expected("SELECT id FROM t"), trace_id="t-rows"
    )
    assert time.monotonic() - started < 5
    assert label.outcome == "FAIL"
    assert "more than 100 rows" in label.critique


def test_a_gold_query_past_the_limits_is_a_broken_oracle_not_a_candidate_fail() -> None:
    with pytest.raises(ScorerError, match="gold"):
        SqlExecutionScorer(timeout_s=0.5).score(
            {"sql": "SELECT id FROM t"}, _sql_expected(_COUNT_FOREVER), trace_id="t-gold"
        )


def test_sql_limits_must_be_positive() -> None:
    with pytest.raises(ValueError, match="timeout_s"):
        SqlExecutionScorer(timeout_s=0)
    with pytest.raises(ValueError, match="max_rows"):
        SqlExecutionScorer(max_rows=0)
