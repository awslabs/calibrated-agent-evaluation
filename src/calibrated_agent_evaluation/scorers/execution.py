# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution-based scorers: judge an output by running it, not by matching its text.

``CodeExecutionScorer`` runs an output's code against the task's tests in a :class:`SandboxBackend`
(the local default, or the AgentCore Code Interpreter). ``SqlExecutionScorer`` executes the
candidate and gold queries against a seeded in-memory ``sqlite3`` database and compares their
result sets; SQL always runs locally and takes no sandbox (there is no remote-SQL path in v1).

Both implement the existing ``Scorer`` protocol (``lane=CI_GATE``, a ``Label`` with ``kind="code"``,
a binary outcome and a non-empty critique) with no change to it. An *infrastructure* failure
(sandbox or test runner cannot start, backend unreachable) is re-wrapped as ``ScorerError`` and no
Label is returned; an output with nothing to run (no candidate, or code that is not Python) raises
the ``ScorerInputError`` subclass, so a caller can leave that one trace unscored; a program that
runs and fails its tests, or a candidate query that errors, is a normal FAIL verdict.
"""

from __future__ import annotations

import base64
import json
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from typing import Any

from calibrated_agent_evaluation.execute.errors import ExecutionError
from calibrated_agent_evaluation.execute.sandbox import (
    NETWORK_BLOCK_SOURCE,
    LocalSubprocessSandbox,
    SandboxBackend,
)
from calibrated_agent_evaluation.schema.types import Label, Outcome
from calibrated_agent_evaluation.scorers._candidate import (
    code_candidate,
    no_candidate,
    sql_candidate,
)
from calibrated_agent_evaluation.scorers.base import ScorerLane
from calibrated_agent_evaluation.scorers.errors import ScorerError, ScorerInputError

_DEFAULT_TIMEOUT_S = 30.0
_DEFAULT_SQL_TIMEOUT_S = 10.0
_DEFAULT_SQL_MAX_ROWS = 100_000
# SQLite VM instructions between deadline checks: frequent enough to stop within milliseconds.
_SQL_PROGRESS_STEPS = 1_000
# The sandbox wall-clock is only a backstop: the harness enforces the real timeout in-process (so
# it behaves the same on the local and AgentCore backends), and this grace lets the harness win the
# race and emit a clean timed-out result before the sandbox kills the whole process.
_TIMEOUT_GRACE_S = 5.0

# One line the harness writes to the real stdout AFTER the tests finish, carrying the verdict as
# JSON. The verdict rides on this sentinel, never on the process exit code: a candidate can force
# exit 0 (``sys.exit(0)``, ``os._exit(0)``, an ``atexit`` hook) but that only ends its runner early,
# which the harness reports as a FAIL. Exactly one marker must be present; a second one (a candidate
# that found the harness's stdout file and appended to it) makes the result untrustworthy, so it
# FAILs.
_RESULT_MARKER = "__CALIBRATED_AGENT_EVALUATION_EXEC_RESULT__ "

# The runner (run as a CHILD process by the harness below). Before any candidate code runs it
# binds every function it needs afterwards (``exec``, ``os.read``, ``json.dumps``, ...), so a
# candidate that rebinds a builtin or patches a module changes nothing the runner uses. It also
# moves stdin to a private descriptor and points descriptor 0 at /dev/null, and reads nothing from
# it yet: the tests and the per-run nonce are still in that pipe, so the candidate's code has
# neither in memory to rewrite or read. It imports the candidate under a non-``__main__`` name from
# its own file (so an ``if __name__ == "__main__"`` block never fires and a leading
# ``from __future__`` import stays valid), and captures the candidate's output into a bounded
# tail. Only then does it read the tests and the nonce, compile the tests and run them in the
# candidate's namespace, and write ONE nonce-tagged record to a private copy of its stdout. The
# record starts with a one-letter verdict (``P`` or ``F``) that the runner picks by its own control
# flow and never passes through a JSON encoder, followed by the details (error, test line, output
# tail) encoded for the harness. The harness trusts only that record; a missing or extra record,
# or an early exit, is a FAIL.
#
# This raises the bar; it is not a proof. The tests share the candidate's interpreter, so a
# candidate that reaches into the runner (frame inspection, ``gc``, a trace hook, scanning
# descriptors for the one the nonce waits on, or an object whose ``__eq__`` always answers
# True) can in principle still subvert them, on either backend. The AgentCore sandbox protects
# the host and its credentials from untrusted model output; it does not make the verdict
# unforgeable. The runner is a fresh interpreter, so it applies the network block itself: a block
# in the harness would not reach it.
_RUNNER_SRC = (
    NETWORK_BLOCK_SOURCE
    + r"""
import base64, io, json, os, runpy, sys, traceback

sys.path.insert(0, os.getcwd())

# Bound before any candidate code runs: what the runner calls after it is these references, not the
# names a candidate may have rebound by then.
_exec, _compile = exec, compile
_read, _write, _dup, _dup2, _open, _close = (
    os.read, os.write, os.dup, os.dup2, os.open, os.close
)
_dumps, _b64encode = json.dumps, base64.b64encode
_format_exc, _extract_tb = traceback.format_exc, traceback.extract_tb
_run_path = runpy.run_path
_BaseException = BaseException

_LIMIT = 8000
_TESTS_FILE = "_calibrated_agent_evaluation_tests.py"


class _Tail(io.TextIOBase):
    def __init__(self):
        self._buf = ""

    def write(self, s):
        self._buf = (self._buf + s)[-_LIMIT:]
        return len(s)

    def value(self):
        return self._buf


def _read_line(fd):
    out = b""
    while True:
        byte = _read(fd, 1)
        if not byte or byte == b"\n":
            return out
        out += byte


def _read_exact(fd, size):
    out = b""
    while len(out) < size:
        chunk = _read(fd, size - len(out))
        if not chunk:
            raise EOFError("the harness closed the runner's input before sending the tests")
        out += chunk
    return out


def _failing_test_line(lines, tb):
    # The innermost frame in the tests is the failing test; its source is not on disk, so the
    # traceback can't show it. Cite it from the oracle text, numbered as the user wrote it.
    lineno = None
    for frame in _extract_tb(tb):
        if frame.filename == _TESTS_FILE:
            lineno = frame.lineno
    if not lineno or lineno > len(lines):
        return None
    return "test line %d: %s" % (lineno, lines[lineno - 1].strip()[:200])


def _main():
    # The harness sends the tests' byte length, the tests, then the nonce line. None of it is read
    # until the candidate has been imported: the pipe is moved to a private descriptor and
    # descriptor 0 pointed at /dev/null, so while the candidate's code runs neither the tests
    # nor the nonce is in this process's memory.
    inbox = _dup(0)
    null_in = _open(os.devnull, os.O_RDONLY)
    _dup2(null_in, 0)
    _close(null_in)
    # The record leaves on a private copy of the result pipe, which a program the candidate runs
    # does not inherit (os.dup's copy is closed on exec). The candidate's descriptors 1 and 2 point
    # at /dev/null, so a process it leaves running holds nothing the harness reads, and what it
    # writes there is dropped rather than buffered.
    out_fd = _dup(1)
    sink = _open(os.devnull, os.O_WRONLY)
    _dup2(sink, 1)
    _dup2(sink, 2)
    _close(sink)
    real_out, real_err = sys.stdout, sys.stderr
    cap = _Tail()
    passed, err, test_line, ns = False, None, None, None
    sys.stdout = sys.stderr = cap
    try:
        try:
            ns = _run_path(
                "_calibrated_agent_evaluation_solution.py",
                run_name="_calibrated_agent_evaluation_candidate",
            )
        except _BaseException:
            err = _format_exc()
        # The candidate is imported. Only now are the tests and the nonce read, and the tests are
        # compiled before they run, with the references bound above.
        tests = _read_exact(inbox, int(_read_line(inbox))).decode("utf-8")
        nonce = _read_line(inbox).decode("ascii", "replace")
        lines = tuple(tests.splitlines())
        code = _compile(tests, _TESTS_FILE, "exec")
        del tests
        # Set here, not before the import: the verdict is decided by the tests returning.
        passed = False
        if ns is not None:
            try:
                _exec(code, ns)
                passed = True
            except _BaseException:
                err = _format_exc()
                test_line = _failing_test_line(lines, sys.exc_info()[2])
    finally:
        sys.stdout, sys.stderr = real_out, real_err
    if not nonce:
        # Something else read the nonce first: report nothing, so the harness sees a runner that
        # ended without a record.
        return
    details = _dumps({"error": err, "test_line": test_line, "tail": cap.value()})
    verdict = "P" if passed else "F"
    packed = _b64encode(details.encode("utf-8")).decode("ascii")
    # A descriptor and os.write, not a file object a candidate could have swapped for one that
    # rewrites the line it is handed.
    line = (nonce + " " + verdict + " " + packed + "\n").encode("ascii")
    while line:
        line = line[_write(out_fd, line):]


_main()
"""
)

# The harness, identical on both sandboxes. It runs the candidate + tests as a CHILD process (the
# runner) and enforces the timeout by killing that child, so a wedged candidate never takes THIS
# process down. The harness therefore always exits cleanly and its result marker on stdout is
# delivered reliably (the managed Code Interpreter drops a kernel's stdout when it dies on a hard
# ``os._exit``, which an in-process watchdog would have required). The nonce is generated here at
# run time and handed to the runner over stdin only, never written to a file.
#
# The runner leads a session and process group of its own. The harness waits for the runner to
# exit, never for its output pipe to close (a forked copy of the runner holds that pipe too), then
# kills the whole group, so nothing the candidate started outlives scoring. A process that moved
# itself into a new session of its own escapes the group kill; closing that gap takes an OS-level
# boundary such as a cgroup. A runner that cannot be started is reported as a harness error, which
# the scorer raises as an infrastructure failure: the candidate never ran, so there is no verdict.
_HARNESS_TEMPLATE = r"""
import base64, json, os, secrets, signal, subprocess, sys, threading

_MARKER = @@MARKER@@
_TIMEOUT = @@TIMEOUT@@
# Once the runner's group is killed, how long its output may take to finish arriving. The record
# was written before the runner exited; only a process that left the group can hold the pipe open.
_DRAIN_S = 2.0
_TESTS_BYTES = base64.b64decode(@@TESTS_B64@@)


def _read_all(fd, chunks):
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            return
        chunks.append(chunk)


def _kill_group(proc):
    # The group outlives its reaped leader while any member lives, and its id is not reused until
    # then, so this reaches what the candidate left behind and nothing else.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # nothing of the group is left
    except (AttributeError, OSError):
        # No process groups on this platform, or the group can't be signalled: end the runner.
        if proc.poll() is None:
            proc.kill()


_nonce = secrets.token_hex(16)
_timed_out = False
_start_error = None
_chunks = []
try:
    for _name, _b64 in (
        ("_calibrated_agent_evaluation_solution.py", @@CODE_B64@@),
        ("_calibrated_agent_evaluation_runner.py", @@RUNNER_B64@@),
    ):
        with open(_name, "w", encoding="utf-8") as _f:
            _f.write(base64.b64decode(_b64).decode("utf-8"))
    _runner = subprocess.Popen(
        [sys.executable, "-I", "_calibrated_agent_evaluation_runner.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
except Exception as _exc:
    _start_error = "%s: %s" % (type(_exc).__name__, _exc)

if _start_error is None:
    _reader = threading.Thread(
        target=_read_all, args=(_runner.stdout.fileno(), _chunks), daemon=True
    )
    _reader.start()
    # A runner that ended before reading its input reports no record, which reads as a FAIL below.
    try:
        _runner.stdin.write(
            str(len(_TESTS_BYTES)).encode("ascii")
            + b"\n"
            + _TESTS_BYTES
            + _nonce.encode("ascii")
            + b"\n"
        )
    except BrokenPipeError:
        pass
    try:
        _runner.stdin.close()
    except BrokenPipeError:
        pass
    try:
        _runner.wait(timeout=_TIMEOUT)
    except subprocess.TimeoutExpired:
        _timed_out = True
    _kill_group(_runner)
    _runner.wait()
    if not _timed_out:
        _reader.join(_DRAIN_S)

_result = {
    "passed": False, "error": None, "test_line": None, "tail": "", "timed_out": _timed_out,
    "harness_error": _start_error,
}
if _start_error is None and not _timed_out:
    _tag = _nonce + " "
    _records = [
        _line[len(_tag):]
        for _line in b"".join(list(_chunks)).decode("utf-8", "replace").splitlines()
        if _line.startswith(_tag)
    ]
    if not _records:
        # The runner died before reporting (e.g. the candidate called os._exit): not a pass.
        _result["error"] = "the candidate ended before the tests reported a result"
    elif len(_records) > 1:
        _result["error"] = "the runner reported more than one result; refusing to trust any"
    else:
        _status, _, _details = _records[0].partition(" ")
        if _status not in ("P", "F"):
            _result["error"] = "the runner's result record was malformed"
        else:
            # The verdict is the status letter alone; the details only explain a FAIL, so a
            # record whose details can't be read still has its verdict.
            _result["passed"] = _status == "P"
            try:
                _inner = json.loads(base64.b64decode(_details).decode("utf-8"))
                _result["error"] = _inner.get("error")
                _result["test_line"] = _inner.get("test_line")
                _result["tail"] = _inner.get("tail", "")
            except (ValueError, AttributeError):
                if not _result["passed"]:
                    _result["error"] = "the runner reported a failure with unreadable details"

sys.stdout.write(_MARKER + json.dumps(_result) + "\n")
sys.stdout.flush()
"""


def _build_code_harness(code: str, tests: str, timeout_s: float) -> str:
    """Render the harness program for one candidate + its oracle tests."""

    def _b64(text: str) -> str:
        return repr(base64.b64encode(text.encode("utf-8")).decode("ascii"))

    return (
        _HARNESS_TEMPLATE.replace("@@MARKER@@", repr(_RESULT_MARKER))
        .replace("@@CODE_B64@@", _b64(code))
        .replace("@@TESTS_B64@@", _b64(tests))
        .replace("@@RUNNER_B64@@", _b64(_RUNNER_SRC))
        .replace("@@TIMEOUT@@", repr(float(timeout_s)))
    )


def _parse_result_marker(stdout: str) -> dict[str, Any] | None:
    """Pull the harness's verdict line out of captured stdout, or ``None`` if it never ran.

    More than one marker line means something other than the harness wrote one, so the result is
    a FAIL rather than whichever line came last.
    """
    markers = [line for line in stdout.splitlines() if line.startswith(_RESULT_MARKER)]
    if len(markers) > 1:
        return {
            "passed": False,
            "error": "the sandbox output carried more than one result marker; trusting none",
        }
    if not markers:
        return None
    try:
        parsed = json.loads(markers[0][len(_RESULT_MARKER) :])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class CodeExecutionScorer:
    """Score an output's code by executing the task's tests against it in a sandbox.

    The candidate code comes from the trace's output: ``output["code"]`` (in
    ``output["language"]``, default ``"python"``), or the agent's reply under ``answer`` or
    ``text`` when it is a JSON object carrying ``code``, holds a ```` ```json ```` block with one,
    or holds a ```` ```python ```` block (the last one counts; see ``_candidate``). The tests are
    the oracle and come from ``expected`` (``expected["tests"]`` -- from ``--expected``), not from
    the output: the thing under test must not supply the assertions it is graded by. The scorer
    wraps both in a harness (see ``_HARNESS_TEMPLATE``) and runs it through the sandbox, so the
    program is identical on the local and AgentCore backends. The verdict is read from the
    harness's result marker, never from the process exit code.

    The tests run in the same interpreter as the candidate, so a determined candidate can in
    principle subvert them (see ``_RUNNER_SRC``). The harness closes the cheap forgeries: the tests
    and a per-run nonce reach the runner over stdin before the candidate runs, and only one
    nonce-tagged record counts. Run untrusted model output on the AgentCore sandbox so that what
    it does cannot reach this machine.
    """

    lane = ScorerLane.CI_GATE

    def __init__(
        self, sandbox: SandboxBackend | None = None, *, timeout_s: float = _DEFAULT_TIMEOUT_S
    ) -> None:
        # Default to the local sandbox so the common path needs no backend wiring and no extra.
        self._sandbox: SandboxBackend = sandbox if sandbox is not None else LocalSubprocessSandbox()
        self._timeout_s = timeout_s

    def score(
        self,
        output: dict[str, Any],
        expected: dict[str, Any] | None,
        *,
        trace_id: str,
    ) -> Label:
        """Run the oracle tests against the output's code and return a PASS/FAIL Label.

        Raises:
            ScorerInputError: the output carries no code, or its code is not Python: this trace's
                content cannot be scored, and other traces can be.
            ScorerError: the expected value does not carry the string ``tests`` oracle, or the
                sandbox could not run the program or start its test runner (an infrastructure
                failure, not a test failure).
        """
        found = code_candidate(output)
        if found is None:
            raise ScorerInputError(no_candidate("CodeExecutionScorer", output, "code", "python"))
        code, language = found
        if language != "python":
            raise ScorerInputError(
                f"the code scorer runs Python only in v1, got language={language!r}; score only "
                "traces whose code is Python"
            )
        tests = expected.get("tests") if isinstance(expected, dict) else None
        if not isinstance(tests, str):
            raise ScorerError(
                "CodeExecutionScorer needs the tests in the expected value (pass --expected "
                'carrying {"tests": <assertions>}); the output under test must not supply the '
                "tests it is graded by"
            )
        harness = _build_code_harness(code, tests, self._timeout_s)
        try:
            result = self._sandbox.run_code(
                harness, language="python", timeout_s=self._timeout_s + _TIMEOUT_GRACE_S
            )
        except ExecutionError as exc:
            # Infrastructure failure (sandbox/ backend), not a test result: no verdict.
            raise ScorerError(f"code execution could not be run: {exc}") from exc
        return self._verdict(result, trace_id)

    def _verdict(self, result: Any, trace_id: str) -> Label:
        marker = _parse_result_marker(result.stdout)
        if marker is None:
            # The harness never reported: a wall-clock backstop trip, or the candidate took the
            # process down before the tests completed (e.g. os._exit). Either way it did not pass.
            if result.timed_out:
                return _label(trace_id, "FAIL", self._timeout_critique())
            tail = _last_line(result.stderr or result.stdout) or "no result reported"
            return _label(
                trace_id, "FAIL", f"code execution ended before the tests completed: {tail}"
            )
        harness_error = marker.get("harness_error")
        if harness_error:
            # The candidate never ran, so a FAIL would blame it for a broken sandbox.
            raise ScorerError(
                f"code execution could not be run: the harness could not start the test runner "
                f"({harness_error}), so the candidate never ran and gets no verdict. Check that "
                "the sandbox's Python can write its working directory and start a child process, "
                "then score again"
            )
        if marker.get("timed_out"):
            return _label(trace_id, "FAIL", self._timeout_critique())
        if marker.get("passed"):
            return _label(trace_id, "PASS", "code execution: all tests passed")
        tail = _last_line(marker.get("error")) or "tests failed"
        test_line = marker.get("test_line")
        if isinstance(test_line, str) and test_line:
            tail = f"{tail} at {test_line}"
        return _label(trace_id, "FAIL", f"code execution: tests failed: {tail}")

    def _timeout_critique(self) -> str:
        return f"code execution timed out after {self._timeout_s:g}s before the tests finished"


class SqlExecutionScorer:
    """Score a candidate SQL query by executing it against a seeded SQLite database.

    ``output`` carries the candidate as ``{"sql": <candidate>}``, or as the agent's reply under
    ``answer`` or ``text`` when it is a JSON object carrying ``sql``, holds a ```` ```json ````
    block with one, or holds a ```` ```sql ```` block (the last one counts); ``expected`` carries
    ``{"sql": <gold>, "schema_sql": <DDL>, "seed_sql": <inserts>}``. PASS iff the candidate's result
    set equals the gold's. Comparison is order-insensitive unless the gold query has an ``ORDER BY``
    (then row order must match too). SQL runs locally on stdlib ``sqlite3`` regardless of any code
    sandbox selection. The candidate query runs under a read-only authorizer, so it cannot
    ``ATTACH`` a database (which would create a file on the host) or write to the database.

    Each query runs under a wall-clock deadline (``timeout_s``) and may return at most ``max_rows``
    rows. A candidate past either limit is a FAIL; a gold query past either is a broken oracle and
    raises :class:`ScorerError`.
    """

    lane = ScorerLane.CI_GATE

    def __init__(
        self, *, timeout_s: float = _DEFAULT_SQL_TIMEOUT_S, max_rows: int = _DEFAULT_SQL_MAX_ROWS
    ) -> None:
        if not timeout_s > 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s!r}")
        if max_rows < 1:
            raise ValueError(f"max_rows must be at least 1, got {max_rows!r}")
        self._timeout_s = timeout_s
        self._max_rows = max_rows

    def score(
        self,
        output: dict[str, Any],
        expected: dict[str, Any] | None,
        *,
        trace_id: str,
    ) -> Label:
        """Execute the candidate and gold queries and compare result sets.

        Raises:
            ScorerInputError: the output carries no query: this trace's content cannot be scored,
                and other traces can be.
            ScorerError: the expected value is missing, or the GOLD query errors (a broken oracle,
                not a candidate failure).
        """
        if expected is None:
            raise ScorerError("SqlExecutionScorer requires an expected value with the gold query")
        candidate = sql_candidate(output)
        if candidate is None:
            raise ScorerInputError(no_candidate("SqlExecutionScorer", output, "sql", "sql"))
        gold = _sql_of(expected, "expected value")
        schema_sql = expected.get("schema_sql", "")
        seed_sql = expected.get("seed_sql", "")

        with closing(sqlite3.connect(":memory:")) as conn:
            try:
                if schema_sql:
                    conn.executescript(schema_sql)
                if seed_sql:
                    conn.executescript(seed_sql)
            except sqlite3.Error as exc:
                raise ScorerError(f"SQL fixture schema/seed failed to load: {exc}") from exc
            try:
                gold_rows = self._bounded_fetch(conn, gold)
            except _SqlLimitExceeded as exc:
                raise ScorerError(
                    f"gold SQL query {exc} (broken oracle, or raise the limit)"
                ) from exc
            except sqlite3.Error as exc:
                # A broken oracle is not a candidate failure; refuse rather than score against it.
                raise ScorerError(f"gold SQL query errored (broken oracle): {exc}") from exc
            # From here on the UNTRUSTED candidate runs: restrict it to reads so it cannot ATTACH a
            # file (which would write to the host), or write/alter the database. The fixture and the
            # trusted gold query ran above, before the restriction is installed.
            conn.set_authorizer(_read_only_authorizer)
            try:
                candidate_rows = self._bounded_fetch(conn, candidate)
            except _SqlLimitExceeded as exc:
                return _label(trace_id, "FAIL", f"SQL execution: candidate query {exc}")
            except sqlite3.Error as exc:
                return _label(trace_id, "FAIL", f"SQL execution: candidate query errored: {exc}")

        ordered = _gold_is_ordered(gold)
        if ordered:
            matched = candidate_rows == gold_rows
        else:
            matched = Counter(map(tuple, candidate_rows)) == Counter(map(tuple, gold_rows))
        if matched:
            how = "ordered" if ordered else "as a multiset"
            return _label(trace_id, "PASS", f"SQL execution: result set matches the gold ({how})")
        critique = (
            f"SQL execution: result set differs from gold "
            f"(candidate {len(candidate_rows)} rows, gold {len(gold_rows)} rows)"
        )
        return _label(trace_id, "FAIL", critique)

    def _bounded_fetch(self, conn: sqlite3.Connection, sql: str) -> list[Any]:
        """Run ``sql`` and fetch its rows, aborting past the deadline or the row cap.

        Raises:
            _SqlLimitExceeded: the query ran past ``timeout_s`` or returned over ``max_rows`` rows.
            sqlite3.Error: the query itself errored.
        """
        deadline = time.monotonic() + self._timeout_s
        expired = False

        def _check() -> int:
            nonlocal expired
            expired = time.monotonic() > deadline
            return 1 if expired else 0

        # SQLite evaluates lazily, so the deadline must cover the fetch as well as the execute.
        conn.set_progress_handler(_check, _SQL_PROGRESS_STEPS)
        try:
            rows = conn.execute(sql).fetchmany(self._max_rows + 1)
        except sqlite3.OperationalError as exc:
            if expired:
                raise _SqlLimitExceeded(
                    f"ran past the {self._timeout_s:g}s time limit and was stopped"
                ) from exc
            raise
        finally:
            conn.set_progress_handler(None, 0)
        if len(rows) > self._max_rows:
            raise _SqlLimitExceeded(f"returned more than {self._max_rows} rows, the row cap")
        return rows


def _sql_of(side: dict[str, Any], name: str) -> str:
    """The string ``sql`` one side carries, or a refusal naming the side and the keys it has."""
    sql = side.get("sql")
    if not isinstance(sql, str):
        raise ScorerError(
            f"SqlExecutionScorer needs a string 'sql' in the {name} (got keys {sorted(side)}); "
            "the output carries the candidate query and --expected carries the gold query"
        )
    return sql


class _SqlLimitExceeded(Exception):
    """A query hit the SQL scorer's time limit or row cap."""


# The only sqlite actions a candidate SELECT needs. Everything else -- ATTACH/DETACH, any write or
# DDL, PRAGMA, loading an extension -- is denied, so the candidate cannot touch the host or mutate
# the fixture. A denied action makes sqlite raise, which the scorer records as a candidate FAIL.
_SQL_READ_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)


def _read_only_authorizer(action: int, *_: Any) -> int:
    """Allow read actions for the candidate query; deny everything else."""
    return sqlite3.SQLITE_OK if action in _SQL_READ_ACTIONS else sqlite3.SQLITE_DENY


def _last_line(text: str | None) -> str:
    """The last non-empty line of ``text`` (a traceback or captured output), or ``""``."""
    lines = (text or "").strip().splitlines()
    return lines[-1] if lines else ""


_STRING_LITERAL = re.compile(r"'(?:''|[^'])*'")
_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


def _gold_is_ordered(gold: str) -> bool:
    """Whether the gold query asks for a specific row order (an ``ORDER BY`` clause).

    Heuristic, not a SQL parser: string literals are stripped first (so ``WHERE note = 'order by
    x'`` does not count) and the match is on the ``order by`` keyword as a whole token (so a column
    named ``order_by`` does not count). Known v1 limitation: an ``ORDER BY`` inside a subquery or a
    window function (``... OVER (ORDER BY ...)``) still reads as ordered even though it does not
    order the outer result set; such a query would be compared order-sensitively. Use a candidate
    whose outer query carries the ``ORDER BY`` to avoid the ambiguity.
    """
    return bool(_ORDER_BY.search(_STRING_LITERAL.sub("", gold)))


def _label(trace_id: str, outcome: Outcome, critique: str) -> Label:
    return Label(trace_id=trace_id, span_id=None, kind="code", outcome=outcome, critique=critique)
