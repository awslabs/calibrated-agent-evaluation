# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an AWS-backed command says when it can't reach AWS as asked.

Every command that reaches AWS builds these refusals here, so they all name the same settings, and
only settings that work: botocore reads the region from ``AWS_DEFAULT_REGION`` (or the profile),
never from ``AWS_REGION``. Vendor-free, so it imports on a bare install.
"""

from __future__ import annotations

__all__ = ["REGION_ADVICE", "no_region"]

REGION_ADVICE = "pass --region or set AWS_DEFAULT_REGION (or configure a region on the profile)"
"""How to give a command its AWS region, in the words every no-region refusal uses."""


def no_region(needs: str | None = None) -> str:
    """The refusal for a command that resolved no AWS region.

    Args:
        needs: What needs the region, such as ``"--sandbox agentcore"``; ``None`` for the command
            as a whole.

    Returns:
        The message, ending with :data:`REGION_ADVICE`.
    """
    lead = (
        f"{needs} needs an AWS region, and none is configured"
        if needs
        else "no AWS region is configured"
    )
    return f"{lead}; {REGION_ADVICE}"
