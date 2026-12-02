# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""What an AWS-backed command says when it has no region, no such profile, or no credentials.

Every command that reaches AWS builds these refusals here, so they all name the same settings, and
only settings that work: botocore reads the region from ``AWS_DEFAULT_REGION`` (or the profile),
never from ``AWS_REGION``. Vendor-free, so it imports on a bare install.
"""

from __future__ import annotations

from collections.abc import Mapping

from calibrated_agent_evaluation.agentcore.errors import AwsCredentialsMissing

__all__ = [
    "NO_CREDENTIALS_NEXT_STEP",
    "REGION_ADVICE",
    "expired_credentials",
    "missing_profile",
    "no_credentials",
    "no_region",
    "profile_variable",
]

REGION_ADVICE = "pass --region or set AWS_DEFAULT_REGION (or configure a region on the profile)"
"""How to give a command its AWS region, in the words every no-region refusal uses."""

NO_CREDENTIALS_NEXT_STEP = (
    "set AWS_PROFILE to a profile that can reach the account, or pass --profile"
)
"""How to give a command AWS credentials when none were found."""

_LIST_PROFILES = "`aws configure list-profiles` lists them"

# The variables botocore reads a profile name from, in the order it reads them.
_PROFILE_VARIABLES = ("AWS_DEFAULT_PROFILE", "AWS_PROFILE")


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


def profile_variable(name: str, environ: Mapping[str, str]) -> str:
    """The environment variable a profile name came from, as botocore reads them.

    Args:
        name: The profile name botocore used.
        environ: The process environment.

    Returns:
        ``AWS_DEFAULT_PROFILE`` when that variable holds ``name``, otherwise ``AWS_PROFILE``.
    """
    for variable in _PROFILE_VARIABLES:
        if environ.get(variable) == name:
            return variable
    return "AWS_PROFILE"


def missing_profile(name: str, source: str) -> AwsCredentialsMissing:
    """The refusal for a profile name that is not in the AWS config.

    Args:
        name: The profile that does not exist.
        source: Where the name came from: ``"--profile"``, or the environment variable that holds
            it (see :func:`profile_variable`).

    Returns:
        The error, naming the profile and its source, with the fix for that source.
    """
    if source == "--profile":
        reason = f"the AWS profile {name!r} given with --profile doesn't exist in your AWS config"
        step = f"pass --profile a profile that exists ({_LIST_PROFILES})"
    else:
        reason = f"the AWS profile {name!r} named by {source} doesn't exist in your AWS config"
        step = (
            f"set {source} to a profile that exists ({_LIST_PROFILES}), unset it, or pass --profile"
        )
    return AwsCredentialsMissing(reason, next_step=step)


def _call(operation: str | None, resource: str | None) -> str:
    if operation is None:
        return ""
    return f" for {operation}" + (f" on {resource!r}" if resource is not None else "")


def no_credentials(
    operation: str | None = None, resource: str | None = None
) -> AwsCredentialsMissing:
    """The refusal for a call that found no AWS credentials at all.

    Args:
        operation: The AWS operation that needed them, such as ``"GetABTest"``.
        resource: The id the operation was for.

    Returns:
        The error, naming the operation and id when given, with :data:`NO_CREDENTIALS_NEXT_STEP`.
    """
    return AwsCredentialsMissing(
        f"no AWS credentials were found{_call(operation, resource)}",
        next_step=NO_CREDENTIALS_NEXT_STEP,
    )


def expired_credentials(
    cause: object, operation: str | None = None, resource: str | None = None
) -> AwsCredentialsMissing:
    """The refusal for credentials that were found but are expired, invalid or can't refresh.

    Args:
        cause: The SDK's error, quoted in the message.
        operation: The AWS operation that used them.
        resource: The id the operation was for.

    Returns:
        The error, saying how to refresh the credentials.
    """
    return AwsCredentialsMissing(
        f"the AWS credentials{_call(operation, resource)} are expired or invalid ({cause})",
        next_step=(
            "refresh them (for an SSO profile, `aws sso login --profile <name>`) and run again"
        ),
    )
