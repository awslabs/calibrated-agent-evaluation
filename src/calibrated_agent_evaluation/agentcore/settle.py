# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-after-write settling policy for AgentCore reads.

AgentCore telemetry is written asynchronously: a trace that finished moments ago is not yet fully
readable, so a window whose end is too recent returns a partial trace. This mirrors the pattern in
``calibrated_agent_evaluation.cli.consistency``: wait a bounded interval for the window to settle,
and refuse when it cannot settle in time rather than return a mid-write trace.

A fixed lag cannot tell a complete window from an incomplete one, so a read that comes sooner than
:data:`DEFAULT_LAG_SECONDS` after the window ended (the lag was lowered) is not trusted on its own:
:meth:`SettlePolicy.read_until_settled` reads it again until two reads agree and every trace is
whole, and refuses at a deadline.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Hashable
from datetime import UTC, datetime, timedelta
from typing import TypeVar

from calibrated_agent_evaluation.agentcore.errors import AgentCoreSettlingLag
from calibrated_agent_evaluation.agentcore.sources import TimeWindow

SETTLE_ENV_VAR = "CALIBRATED_AGENT_EVALUATION_AGENTCORE_SETTLE_SECONDS"
# On a live account a trace became fully readable within about five minutes; that is the default
# lag, and the age at which one read of a window is taken as final.
DEFAULT_LAG_SECONDS = 300.0
_POLL_SECONDS = 5.0
# A read sooner than that is read again every ten seconds for up to five minutes, as the per-run
# span reader polls (span_reader.py).
_REREAD_SECONDS = 300.0
_REREAD_POLL_SECONDS = 10.0

_Read = TypeVar("_Read")


def _parse_end(window: TimeWindow) -> datetime:
    return datetime.fromisoformat(window.end)


class SettlePolicy:
    """Decides whether a window has settled, waiting a bounded interval when it has not."""

    def __init__(
        self,
        lag_seconds: float = DEFAULT_LAG_SECONDS,
        *,
        max_wait_seconds: float | None = None,
        reread_seconds: float = _REREAD_SECONDS,
        reread_poll_seconds: float = _REREAD_POLL_SECONDS,
        now: Callable[[], datetime] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        if reread_poll_seconds <= 0 or reread_seconds < reread_poll_seconds:
            raise AgentCoreSettlingLag(
                f"reread_poll_seconds must be > 0 and reread_seconds at least that long (got "
                f"{reread_poll_seconds:g}s and {reread_seconds:g}s): two reads in a row must fit"
            )
        self.lag_seconds = lag_seconds
        # Without an explicit bound, wait at most one full lag — long enough for a window that just
        # entered the lag to clear it, bounded so a far-future window cannot block forever.
        self.max_wait_seconds = lag_seconds if max_wait_seconds is None else max_wait_seconds
        self.reread_seconds = reread_seconds
        self.reread_poll_seconds = reread_poll_seconds
        self._now = now or (lambda: datetime.now(tz=UTC))
        self._sleep = sleep or time.sleep

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> SettlePolicy:
        """A policy whose lag is the one the environment sets, when set.

        The variable is ``CALIBRATED_AGENT_EVALUATION_AGENTCORE_SETTLE_SECONDS``.
        """
        env = environ if environ is not None else dict(os.environ)
        raw = env.get(SETTLE_ENV_VAR, "").strip()
        if not raw:
            return cls()
        try:
            return cls(float(raw))
        except ValueError as exc:
            raise AgentCoreSettlingLag(
                f"{SETTLE_ENV_VAR}={raw!r} is not a number of seconds"
            ) from exc

    def is_settled(self, window: TimeWindow, *, now: datetime | None = None) -> bool:
        """Whether the window ended at least ``lag_seconds`` before ``now``."""
        current = now or self._now()
        return (current - _parse_end(window)).total_seconds() >= self.lag_seconds

    def settles_at(self, window: TimeWindow) -> datetime:
        """When the window has settled: its end plus the lag."""
        return _parse_end(window) + timedelta(seconds=self.lag_seconds)

    def refuse_if_unsettled(self, window: TimeWindow, *, now: datetime | None = None) -> None:
        """Raise :class:`AgentCoreSettlingLag` when the window ends inside the lag."""
        if not self.is_settled(window, now=now):
            raise AgentCoreSettlingLag(
                f"the window ends at {window.end}, inside the {self.lag_seconds:g}s settling lag, "
                f"so it settles at {self.settles_at(window).isoformat()}; reading it sooner could "
                f"return a partial trace. {self._advice()}"
            )

    def wait_for_window(self, window: TimeWindow) -> None:
        """Wait up to ``max_wait_seconds`` for the window to settle, else refuse.

        Returns as soon as the window has settled. Raises :class:`AgentCoreSettlingLag` before
        sleeping at all when the window cannot settle within the bounded wait (its end plus the lag
        falls after the wait's deadline), so a window too recent to settle in time is refused at
        once rather than after the whole wait.
        """
        deadline = self._now() + timedelta(seconds=self.max_wait_seconds)
        settles_at = self.settles_at(window)
        if settles_at > deadline:
            raise AgentCoreSettlingLag(
                f"the window ends at {window.end} and, with the {self.lag_seconds:g}s settling "
                f"lag, settles at {settles_at.isoformat()}, after the {self.max_wait_seconds:g}s "
                f"this read may wait; refused now rather than after waiting. {self._advice()}"
            )
        while not self.is_settled(window):
            if self._now() >= deadline:
                self.refuse_if_unsettled(window)
            self._sleep(_POLL_SECONDS)

    def _advice(self) -> str:
        """What to do about a window that has not settled, naming the setting and its risk."""
        return (
            f"Retry once it has settled, or, if this account's telemetry lands sooner, lower "
            f"{SETTLE_ENV_VAR} (now {SETTLE_ENV_VAR}={self.lag_seconds:g}). A value shorter than "
            "the account's real lag reads the window before all its spans and content records "
            "have landed, which can return a partial trace, so a read sooner than "
            f"{DEFAULT_LAG_SECONDS:g}s after the window ends is read again until it settles, and "
            "refused if it does not"
        )

    def final_at(self, window: TimeWindow) -> datetime:
        """When one read of the window is taken as final: its end plus the default lag."""
        return _parse_end(window) + timedelta(seconds=max(self.lag_seconds, DEFAULT_LAG_SECONDS))

    def is_young(self, window: TimeWindow, *, now: datetime | None = None) -> bool:
        """Whether a read now comes before :meth:`final_at`, so it must settle on its own."""
        return (now or self._now()) < self.final_at(window)

    def read_until_settled(
        self,
        window: TimeWindow,
        read: Callable[[], _Read],
        check: Callable[[_Read], tuple[Hashable, str | None]],
    ) -> _Read:
        """Read the window; read it again until it settles when the first read is young.

        ``check`` gives a read's signature (what two reads must agree on) and why it is not yet
        whole, or ``None`` when it is. A read of a window past :meth:`final_at` is returned as it
        is. A young read is returned once a whole read has the same signature as the read before
        it; until then the window is read again every ``reread_poll_seconds``. If it has not
        settled ``reread_seconds`` after the first read, :class:`AgentCoreSettlingLag` is raised
        with the last read's reason, so a read too early to trust never passes as a smaller or an
        empty window.
        """
        first_read_at = self._now()
        result = read()
        if not self.is_young(window, now=first_read_at):
            return result
        deadline = first_read_at + timedelta(seconds=self.reread_seconds)
        previous: Hashable | None = None
        reads = 0
        while True:
            reads += 1
            signature, pending = check(result)
            if pending is None and reads > 1 and signature == previous:
                return result
            if self._now() >= deadline:
                reason = pending or "the window's traces were still changing between reads"
                age = (first_read_at - _parse_end(window)).total_seconds()
                raise AgentCoreSettlingLag(
                    f"the window {window.start}..{window.end} was first read {age:g}s after it "
                    f"ended, sooner than the {DEFAULT_LAG_SECONDS:g}s after which one read of it "
                    f"is taken as final, so it was read again every {self.reread_poll_seconds:g}s "
                    f"until two reads agreed and every trace was whole. It had not settled "
                    f"{self.reread_seconds:g}s later ({reads} reads): {reason}. Refused rather "
                    f"than returned; re-run after {self.final_at(window).isoformat()}, when one "
                    "read of the window is final"
                )
            previous = signature
            self._sleep(self.reread_poll_seconds)
            result = read()
