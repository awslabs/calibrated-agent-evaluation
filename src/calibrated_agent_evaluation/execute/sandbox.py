# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sandboxed code execution: the ``SandboxBackend`` seam and the stdlib local default.

The execution scorers (``calibrated_agent_evaluation.scorers``) run agent-authored code through this
seam and never see a vendor type. Only CODE execution is pluggable; SQL execution is always local
``sqlite3`` and is deliberately not on this protocol.

``LocalSubprocessSandbox`` is the default: an isolated-mode (``python -I``) subprocess under a
wall-clock timeout, in a per-execution temporary working directory, with a minimal environment that
inherits none of the caller's variables, Python-level Internet sockets and host-name lookups refused
inside the child and POSIX CPU/memory limits applied where the platform offers them. It is
best-effort resource and accident isolation for benchmark code and is not a security boundary: the
network block and the working directory are Python-level measures that code can bypass (it can
restore the socket module, call the OS directly, or write to any absolute path the user can write).
Untrusted model-written code should run on the managed AgentCore Code Interpreter backend instead.
On a platform without POSIX ``resource`` limits, or one that refuses a limit (macOS refuses the
memory cap), the run still proceeds under the limits it has (always the timeout and the network
block) and its result records that limits were not applied, rather than refusing.
"""

from __future__ import annotations

import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Protocol, runtime_checkable

from calibrated_agent_evaluation.execute.errors import SandboxError

# Source that refuses Internet sockets (IPv4 and IPv6) in the process that runs it. The local
# sandbox prepends it to every program; a program that runs further Python children (the code
# scorer's harness does) must apply it in them too, since a fresh interpreter starts unpatched.
# Best-effort only: code can undo it. The check sits in the constructor of the C socket type, which
# ``socket.socket`` calls on every construction, so the socket classes stay classes (``ssl``
# subclasses them) and local sockets still open: asyncio's event loop and multiprocessing pipes use
# AF_UNIX socket pairs, which are not the network. A socket wrapped from an existing descriptor is
# checked by the family it turns out to have. ``create_connection`` is refused outright, before it
# resolves a host name, and so are the host-name lookups (``getaddrinfo``, ``gethostbyname``,
# ``gethostbyname_ex``, in ``socket`` and ``_socket`` both), which query DNS without a Python
# socket. On Windows, where socket pairs are built from loopback TCP, asyncio and multiprocessing
# pipes are refused too.
NETWORK_BLOCK_SOURCE = (
    "import socket as _cae_socket, _socket as _cae_csocket\n"
    "def _cae_network_block(socket_mod, c_mod):\n"
    "    c_socket = c_mod.socket\n"
    "    c_init = c_socket.__init__\n"
    "    names = ('AF_INET', 'AF_INET6')\n"
    "    inet = frozenset(getattr(c_mod, n) for n in names if hasattr(c_mod, n))\n"
    "    def refuse(*a, **k):\n"
    "        raise OSError('network disabled in the sandbox')\n"
    "    def guarded_init(self, family=-1, type=-1, proto=-1, fileno=None):\n"
    "        if fileno is None and (family == -1 or family in inet):\n"
    "            refuse()\n"
    "        c_init(self, family, type, proto, fileno)\n"
    "        if self.family in inet:\n"
    "            self.detach()\n"
    "            refuse()\n"
    "    body = {'__init__': guarded_init, '__module__': '_socket'}\n"
    "    guarded = type('socket', (c_socket,), body)\n"
    "    c_mod.socket = c_mod.SocketType = socket_mod.SocketType = guarded\n"
    "    socket_mod.create_connection = refuse\n"
    "    for name in ('getaddrinfo', 'gethostbyname', 'gethostbyname_ex'):\n"
    "        setattr(socket_mod, name, refuse)\n"
    "        setattr(c_mod, name, refuse)\n"
    "_cae_network_block(_cae_socket, _cae_csocket)\n"
    "del _cae_socket, _cae_csocket, _cae_network_block\n"
)

# ``python -I`` leaves the script's directory off ``sys.path``; put the sandbox dir back so seeded
# files stay importable.
_PREAMBLE = "import os as _cae_os, sys as _cae_sys\n_cae_sys.path.insert(0, _cae_os.getcwd())\n" + (
    NETWORK_BLOCK_SOURCE
)

# 2 GiB address-space cap: generous enough not to kill CPython itself.
_DEFAULT_MAX_MEMORY_BYTES = 2 * 1024 * 1024 * 1024
# 1 MiB of stdout/stderr each; a runaway printer is truncated (with a marker, never silently).
_OUTPUT_CAP_BYTES = 1024 * 1024
# 128 MiB cap on any single file the child writes (its captured stdout/stderr included): bounds the
# disk a runaway writer can consume, while staying generous enough for a legitimate output file.
_MAX_FILE_BYTES = 128 * 1024 * 1024

# The resource limits the local sandbox sets on its child, by the names it reports them under.
_CPU_TIME, _MEMORY, _FILE_SIZE = "CPU time", "memory", "file size"
_ALL_LIMITS = (_CPU_TIME, _MEMORY, _FILE_SIZE)
# Opens the child's report of the limits it could not apply, so a pipe with no report reads as one.
_REPORT_TAG = "limits-refused:"


@dataclass(frozen=True)
class SandboxResult:
    """The normalized outcome of one sandboxed execution, free of any vendor type.

    ``exit_code`` is 0 on clean completion; ``timed_out`` is True when the wall-clock limit fired
    (``exit_code`` is then non-zero and undefined). ``limits_applied`` is False when any of the
    sandbox's resource limits was not applied to the run: on a host with no POSIX limits, or one
    that refuses a limit (macOS refuses the memory cap), so a partly limited run is auditable too.
    :attr:`LocalSubprocessSandbox.limits_not_applied` names the missing limits.
    """

    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    limits_applied: bool
    duration_s: float


@runtime_checkable
class SandboxBackend(Protocol):
    """Run a snippet of code and return a normalized :class:`SandboxResult`.

    The methodology plane programs against this; it never imports a vendor SDK type.
    Implementations raise :class:`SandboxError` when the execution could not be carried out (as
    opposed to a program that ran and exited non-zero, which is a normal ``SandboxResult``).
    """

    def run_code(
        self,
        code: str,
        *,
        language: str = "python",
        timeout_s: float,
        files: dict[str, str] | None = None,
    ) -> SandboxResult:
        """Execute ``code`` (seeded with ``files`` in its working directory) and return the result.

        Raises :class:`SandboxError` if the execution could not be carried out.
        """
        ...


def _posix_limit_setter(
    timeout_s: float, max_memory_bytes: int, report_fd: int
) -> Callable[[], None] | None:
    """Return a ``preexec_fn`` applying POSIX CPU-time, address-space and file-size limits.

    Each limit is tried on its own, since a platform can refuse one and take the others (macOS
    refuses an address-space cap). Before the child execs, the setter writes the names of the
    limits it could not apply to ``report_fd``, after :data:`_REPORT_TAG`, so the parent records
    what the child actually runs under. Returns ``None`` when the platform has no ``resource``
    module (e.g. Windows): the caller then records that no limit was applied.
    """
    try:
        import resource
    except ImportError:
        return None

    cpu_seconds = max(1, math.ceil(timeout_s) + 1)
    limits = (
        (_CPU_TIME, resource.RLIMIT_CPU, cpu_seconds),
        (_MEMORY, resource.RLIMIT_AS, max_memory_bytes),
        # Bounds the bytes the child can write to any file (its captured stdout/stderr too), so a
        # runaway printer fills disk no further than this before SIGXFSZ stops it.
        (_FILE_SIZE, resource.RLIMIT_FSIZE, _MAX_FILE_BYTES),
    )
    # Bound here, in the parent, so the forked child imports nothing before it execs.
    setrlimit, write = resource.setrlimit, os.write

    def _apply() -> None:  # pragma: no cover - runs in the forked child, not measurable by coverage
        refused = []
        for name, which, value in limits:
            try:
                setrlimit(which, (value, value))
            except (ValueError, OSError):
                refused.append(name)
        write(report_fd, (_REPORT_TAG + ",".join(refused)).encode("ascii"))

    return _apply


def _start_limited(
    argv: list[str],
    *,
    cwd: Path,
    stdout: IO[bytes],
    stderr: IO[bytes],
    timeout_s: float,
    max_memory_bytes: int,
) -> tuple[subprocess.Popen[bytes], tuple[str, ...]]:
    """Start the child under the resource limits; return it and the limits it runs without.

    Raises:
        OSError: the child could not be started.
    """
    read_fd, write_fd = os.pipe()
    try:
        setter = _posix_limit_setter(timeout_s, max_memory_bytes, write_fd)
        proc = subprocess.Popen(  # noqa: S603 - executing benchmark code is the feature
            argv,
            cwd=str(cwd),
            env=_child_env(cwd),
            stdout=stdout,
            stderr=stderr,
            preexec_fn=setter,
            # Own session/process group, so a timeout can kill grandchildren too, not just the
            # direct child (PID == PGID on POSIX).
            start_new_session=True,
        )
        if setter is None:
            return proc, _ALL_LIMITS
        return proc, _refused_limits(read_fd)
    finally:
        os.close(write_fd)
        os.close(read_fd)


def _refused_limits(read_fd: int) -> tuple[str, ...]:
    """The limits the child's setter reported it could not apply; every limit if it never reported.

    ``Popen`` returns only once the child has exec'd, and the setter writes before the exec, so the
    report is already in the pipe: the read does not wait for anything.
    """
    os.set_blocking(read_fd, False)
    try:
        report = os.read(read_fd, 4096).decode("ascii", "replace")
    except BlockingIOError:
        report = ""
    if not report.startswith(_REPORT_TAG):
        return _ALL_LIMITS
    refused = set(report[len(_REPORT_TAG) :].split(","))
    return tuple(name for name in _ALL_LIMITS if name in refused)


class LocalSubprocessSandbox:
    """The default, dependency-free sandbox: a timed, isolated-mode subprocess with a minimal env.

    See the module docstring for the threat model: this is best-effort resource and accident
    isolation, not a security boundary. ``max_memory_bytes`` caps the child's address space where
    POSIX allows it.
    """

    def __init__(self, *, max_memory_bytes: int = _DEFAULT_MAX_MEMORY_BYTES) -> None:
        self._max_memory_bytes = max_memory_bytes
        self._not_applied: set[str] = set()

    @property
    def limits_not_applied(self) -> tuple[str, ...]:
        """The resource limits this sandbox could not apply on at least one of its runs so far.

        Named ``"CPU time"``, ``"memory"`` and ``"file size"``, in that order; empty while every
        run had all three. Each result's ``limits_applied`` says whether that run had them all;
        this names the missing ones, for a caller that reports them once for many runs.
        """
        return tuple(name for name in _ALL_LIMITS if name in self._not_applied)

    def run_code(
        self,
        code: str,
        *,
        language: str = "python",
        timeout_s: float,
        files: dict[str, str] | None = None,
    ) -> SandboxResult:
        """Run ``code`` as a Python program in a temp cwd seeded with ``files``.

        Raises :class:`SandboxError` for an unsupported language, a ``files`` name that resolves
        outside the sandbox directory (absolute, or escaping through ``..``), or if the child
        cannot be started.
        """
        if language != "python":
            raise SandboxError(
                f"the local sandbox runs Python only, got language={language!r}; use the "
                "AgentCore Code Interpreter backend for other languages"
            )
        program = _PREAMBLE + code

        with tempfile.TemporaryDirectory(prefix="calibrated_agent_evaluation_sandbox_") as tmp:
            cwd = Path(tmp).resolve()
            seeded = [
                (_resolve_inside(cwd, name), content) for name, content in (files or {}).items()
            ]
            for dest, content in seeded:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")
            main = cwd / "_calibrated_agent_evaluation_main.py"
            main.write_text(program, encoding="utf-8")
            out_path = cwd / "_calibrated_agent_evaluation_stdout"
            err_path = cwd / "_calibrated_agent_evaluation_stderr"
            started = time.monotonic()
            # Stream the child's output straight to files rather than PIPEs: communicate() would
            # buffer an unbounded amount in THIS process's memory, so a candidate stuck in a print
            # loop could exhaust the scorer's RAM long before the timeout fired. The files are read
            # back capped, and RLIMIT_FSIZE bounds what the child can write to them.
            try:
                with out_path.open("wb") as out_f, err_path.open("wb") as err_f:
                    proc, not_applied = _start_limited(
                        [sys.executable, "-I", str(main)],
                        cwd=cwd,
                        stdout=out_f,
                        stderr=err_f,
                        timeout_s=timeout_s,
                        max_memory_bytes=self._max_memory_bytes,
                    )
                    self._not_applied.update(not_applied)
                    try:
                        proc.wait(timeout=timeout_s)
                        timed_out = False
                    except subprocess.TimeoutExpired:
                        _kill_process_group(proc)
                        proc.wait()
                        timed_out = True
            except OSError as exc:
                raise SandboxError(f"could not start the sandbox subprocess: {exc}") from exc
            return SandboxResult(
                stdout=_read_capped(out_path),
                stderr=_read_capped(err_path),
                exit_code=-1 if timed_out else proc.returncode,
                timed_out=timed_out,
                limits_applied=not not_applied,
                duration_s=time.monotonic() - started,
            )


def _resolve_inside(root: Path, name: str) -> Path:
    """Resolve a seeded file name under ``root``, refusing one that would land outside it."""
    dest = (root / name).resolve()
    if not dest.is_relative_to(root) or dest == root:
        raise SandboxError(
            f"seeded file name {name!r} resolves outside the sandbox directory; use a relative "
            "path without '..'"
        )
    return dest


def _child_env(workdir: Path) -> dict[str, str]:
    """The child's whole environment: nothing inherited but PATH (and SYSTEMROOT on Windows).

    Credentials such as AWS_* or LANGFUSE_* never reach the program. HOME and the temp-dir
    variables point at the sandbox directory so well-behaved code writes there.
    """
    env = {"PATH": os.environ.get("PATH", os.defpath)}
    for key in ("HOME", "TMPDIR", "TEMP", "TMP"):
        env[key] = str(workdir)
    if sys.platform == "win32" and "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    """SIGKILL the child's whole process group so grandchildren die too; fall back to the child.

    ``start_new_session=True`` made the child a session/group leader (PID == PGID on POSIX), so the
    group can be signalled directly. On a platform without ``killpg`` (Windows) only the child is
    killed, which matches the pre-existing single-process behavior there.
    """
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (AttributeError, ProcessLookupError, PermissionError, OSError):
        proc.kill()


def _read_capped(path: Path) -> str:
    """Read back a captured-output file, truncated to the cap and marked (never a silent drop).

    Reads at most one byte past the cap, so a huge file never pulls more than ~1 MiB into memory
    here regardless of how much the child wrote to disk.
    """
    try:
        with path.open("rb") as f:
            raw = f.read(_OUTPUT_CAP_BYTES + 1)
    except OSError:
        return ""
    decoded = raw.decode("utf-8", "replace")
    if len(decoded) <= _OUTPUT_CAP_BYTES:
        return decoded
    return decoded[:_OUTPUT_CAP_BYTES] + "\n...[output truncated at 1 MiB]"
