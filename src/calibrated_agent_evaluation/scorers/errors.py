# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed error family for the scorers module.

Every failure that crosses the ``scorers/`` boundary surfaces as a ``ScorerError`` or
``ScorerLaneError``; never a raw ``autoevals`` exception, ``TypeError``, or ``ValueError``.
"""

from __future__ import annotations


class ScorerError(Exception):
    """A typed error from the scorers module.

    Wraps vendor/input-validation exceptions via chaining (``raise ScorerError(...) from exc``).
    """


class ScorerInputError(ScorerError):
    """The trace's own output holds nothing this scorer can score.

    Raised by the execution scorers for a content refusal: the output carries no code or query to
    run, or code in a language the scorer does not run. It says nothing about the scorer, its oracle
    or its sandbox, so a caller scoring many traces can leave this one unscored, name it, and score
    the rest. Any other ``ScorerError`` (a broken oracle, a sandbox that could not run) is not
    about one trace's content and should stop the run.
    """


class ScorerLaneError(Exception):
    """Raised when an EXPLORATION scorer is used in a CI-gate context.

    The two-lane rule: generic generation-quality metrics are banned from CI; only structured-target
    scorers with ``lane=CI_GATE`` may gate deployments.
    """
