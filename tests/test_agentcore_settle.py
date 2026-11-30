# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The read-after-write settling policy."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from calibrated_agent_evaluation.agentcore.errors import AgentCoreSettlingLag
from calibrated_agent_evaluation.agentcore.settle import SETTLE_ENV_VAR, SettlePolicy
from calibrated_agent_evaluation.agentcore.sources import TimeWindow

_END = datetime(2026, 10, 1, 0, 0, 0, tzinfo=UTC)


def _window(end: datetime = _END) -> TimeWindow:
    return TimeWindow(start=(end - timedelta(hours=1)).isoformat(), end=end.isoformat())


class _Clock:
    """A fake wall clock whose ``sleep`` advances time, so a poll loop makes progress."""

    def __init__(self, start: datetime) -> None:
        self.t = start
        self.slept: list[float] = []

    def now(self) -> datetime:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.t += timedelta(seconds=seconds)


def test_wait_returns_once_the_window_has_settled() -> None:
    # Start 100s after the window end (inside the 300s lag); each polled sleep advances the clock
    # until it clears the lag, within the 600s bound.
    clock = _Clock(_END + timedelta(seconds=100))
    policy = SettlePolicy(lag_seconds=300, max_wait_seconds=600, now=clock.now, sleep=clock.sleep)
    policy.wait_for_window(_window())
    assert clock.slept, "expected the wait to poll at least once before settling"
    assert policy.is_settled(_window(), now=clock.now())


def test_wait_refuses_a_window_that_cannot_settle_within_the_bound_before_sleeping() -> None:
    # The window end is now, so it needs a full 300s lag, but the wait is bounded to 10s: the
    # refusal is certain from the start, so nothing is slept first.
    clock = _Clock(_END)
    policy = SettlePolicy(lag_seconds=300, max_wait_seconds=10, now=clock.now, sleep=clock.sleep)
    with pytest.raises(AgentCoreSettlingLag, match="settles at"):
        policy.wait_for_window(_window())
    assert clock.slept == []


def test_a_window_ending_in_the_future_is_refused_at_once() -> None:
    # A window that ends 30 minutes from now cannot settle within the default wait of one lag.
    clock = _Clock(_END)
    policy = SettlePolicy(lag_seconds=300, now=clock.now, sleep=clock.sleep)
    with pytest.raises(AgentCoreSettlingLag, match="300s"):
        policy.wait_for_window(_window(_END + timedelta(minutes=30)))
    assert clock.slept == []


def test_refuse_fires_when_the_window_ends_inside_the_lag() -> None:
    policy = SettlePolicy(lag_seconds=300)
    inside = _END + timedelta(seconds=120)
    with pytest.raises(AgentCoreSettlingLag) as refused:
        policy.refuse_if_unsettled(_window(), now=inside)
    advice = str(refused.value)
    # The advice names the setting and its current value, tells a faster account to lower it, and
    # says what a value that is too low risks.
    assert f"{SETTLE_ENV_VAR}=300" in advice
    assert "lower" in advice
    assert "raise" not in advice
    assert "partial" in advice
    # Following the advice works: a lower value from the environment settles the same window.
    lowered = SettlePolicy.from_env({SETTLE_ENV_VAR: "60"})
    assert lowered.is_settled(_window(), now=inside)
    lowered.refuse_if_unsettled(_window(), now=inside)  # does not raise


def test_a_window_safely_in_the_past_is_settled() -> None:
    policy = SettlePolicy(lag_seconds=300)
    well_past = _END + timedelta(seconds=3600)
    assert policy.is_settled(_window(), now=well_past) is True
    policy.refuse_if_unsettled(_window(), now=well_past)  # does not raise


def test_a_young_window_that_settles_on_its_third_read_reports_three_reads() -> None:
    # Read 30s after the window ended, with the lag lowered to 10: young, so it is read again.
    clock = _Clock(_END + timedelta(seconds=30))
    policy = SettlePolicy(lag_seconds=10, now=clock.now, sleep=clock.sleep)
    results = iter(["partial", "whole", "whole"])

    read = policy.read_until_settled(
        _window(), lambda: next(results), lambda r: (r, None if r == "whole" else "partial")
    )

    assert (read.value, read.young, read.settled) == ("whole", True, True)
    assert read.reads == 3
    assert read.first_read_age_seconds == 30.0
    # Ten seconds, then twice as long.
    assert clock.slept == [10.0, 20.0]
    assert read.rereads_seconds == 30.0


def test_one_read_of_a_window_old_enough_to_be_final_reports_one_read_and_its_age() -> None:
    clock = _Clock(_END + timedelta(seconds=400))
    policy = SettlePolicy(lag_seconds=300, now=clock.now, sleep=clock.sleep)

    read = policy.read_until_settled(_window(), lambda: "whole", lambda r: (r, None))

    assert (read.young, read.settled, read.reads) == (False, True, 1)
    assert read.first_read_age_seconds == 400.0
    assert read.rereads_seconds == 0.0
    assert clock.slept == []
