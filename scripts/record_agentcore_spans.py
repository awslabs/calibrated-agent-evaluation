#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record, redacted, a window of an AgentCore runtime's span reads, or an A/B test, for replays.

The span readers' tests build their spans with helpers. A recording made here is the real read
those spans stand for, so a test can replay it through the shipped readers with botocore's
``Stubber``. Run it with read access to a test account: it makes only the read-only calls it lists
(a ``ReadOnlyGuard`` refuses any other), and it writes nothing unless given ``--write``. Without
``--write`` it makes the reads, redacts them, checks them and prints the files it would write.

Two recordings:

``spans CAPTURE``, where CAPTURE is ``split``, ``unified`` or ``multi-agent``. One window of a
runtime's traces, read from both groups an ``ingest --source agentcore`` window read reads
(``calibrated_agent_evaluation.agentcore.span_groups``): ``aws/spans`` and the runtime's own log
group, found with ``DescribeLogGroups`` unless ``--log-group`` names it. The read spans the window
that read spans: back from ``--since`` by the longest run
(``CALIBRATED_AGENT_EVALUATION_AGENTCORE_MAX_RUN_SECONDS``, 900 s by default) and 60 s past
``--until``. It writes, under ``<out>/spans/<CAPTURE>/``:

- ``groups.json.gz``: per group, in the order read, the records Logs Insights returned, each
  ``@message`` decoded. Each record of the runtime's group carries the log stream it was written to
  (``spans`` or ``otel-rt-logs``) under ``__agentcore_log_stream__``. ``aws/spans`` holds every
  split runtime's and Gateway's spans in the account, so only the records of the runtime's own
  traces are kept from it (a Gateway's spans of those traces included);
- ``capture.json``: the runtime, the window asked for and the window read, the groups read, how
  many records each group and stream held, and how many ``aws/spans`` records were left out.

A capture must be what its name says, or nothing is written: ``split`` has the runtime's spans in
``aws/spans`` and none in its group's ``spans`` stream, ``unified`` the reverse, and
``multi-agent`` a trace whose spans name two or more agents (``gen_ai.agent.name``). Content
groups other than the runtime's own are not read.

``abtest NAME AB_TEST_ID``. ``GetABTest``, then ``GetConfigurationBundleVersion`` for each arm that
names a bundle version, written under ``<out>/abtest/recorded/<NAME>/`` as ``abtest.json`` and
``bundle_version_<arm>.json``.

Redaction, before anything is checked or written: the scrub ``record_agentcore_online.py`` applies
(the account-id field of every ARN becomes ``111122223333``, every access key id a placeholder,
every AWS-internal ``*.aws.dev`` host ``agentcore-runtime.invalid``), and the value of an attribute
that is the account id (``aws.account.id``, ``cloud.account.id``) becomes ``111122223333``. Trace,
span and session ids are kept. A file that would still hold the account's own id anywhere (read
with ``sts:GetCallerIdentity``), an access key id, an STS session token, or a field naming a secret
key or a session token is refused, and then no file is written. Message content, prompts and
bundle configurations are kept as recorded: read a capture before committing it.

Logs Insights bills queries by the data they scan.

Usage (credentials for the test account; read-only calls only):
    uv run --all-extras python scripts/record_agentcore_spans.py spans unified \\
        --runtime NAME.ENDPOINT --since 2026-11-20T10:00:00+00:00 --until 2026-11-20T10:15:00+00:00
    uv run --all-extras python scripts/record_agentcore_spans.py abtest NAME AB_TEST_ID --write
"""

from __future__ import annotations

import argparse
import functools
import gzip
import importlib.util
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = _REPO / "fixtures" / "raw" / "agentcore"
CAPTURES = ("split", "unified", "multi-agent")
_PLACEHOLDER = "111122223333"
# Attributes whose value is the account id itself, outside any ARN.
_ACCOUNT_KEYS = frozenset({"aws.account.id", "cloud.account.id"})
_ACCOUNT_ID = re.compile(r"\d{12}")
# What a credential looks like in text: an access key id, an STS session token, or a field that
# names a secret key or a session token. Anything matching is refused, never written.
_CREDENTIAL = re.compile(
    r"(?<![A-Z0-9])(?:AKIA|ASIA|AROA|AIDA)[A-Z0-9]{16}(?![A-Z0-9])"
    r"|(?:IQoJb3JpZ2lu|FwoGZXIvYXdz)[A-Za-z0-9+/=]{16,}"
    r"|(?i:secret_?access_?key|session_?token|x-amz-security-token)"
)
_AGENT_NAME = "gen_ai.agent.name"
_FILE_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_SPANS_OPERATIONS = frozenset(
    {
        ("sts", "GetCallerIdentity"),
        ("logs", "DescribeLogGroups"),
        ("logs", "StartQuery"),
        ("logs", "GetQueryResults"),
    }
)
_ABTEST_OPERATIONS = frozenset(
    {
        ("sts", "GetCallerIdentity"),
        ("bedrock-agentcore", "GetABTest"),
        ("bedrock-agentcore-control", "GetConfigurationBundleVersion"),
    }
)


@functools.cache
def _online_recorder() -> ModuleType:
    """``record_agentcore_online.py``, whose scrub this recorder shares."""
    path = Path(__file__).with_name("record_agentcore_online.py")
    spec = importlib.util.spec_from_file_location("record_agentcore_online", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}, whose scrub this recorder uses")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _iso_times(value: Any) -> Any:
    """``value`` with each timestamp botocore parsed written back as ISO-8601, as AWS sent it."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, list):
        return [_iso_times(item) for item in value]
    if isinstance(value, dict):
        return {key: _iso_times(item) for key, item in value.items()}
    return value


def _account_attributes(value: Any) -> Any:
    """``value`` with each account-id attribute's value replaced, flat or OTLP wire form."""
    if isinstance(value, list):
        return [_account_attributes(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("key") in _ACCOUNT_KEYS and isinstance(value.get("value"), dict):
        wire = dict(value["value"])
        if _ACCOUNT_ID.fullmatch(str(wire.get("stringValue", ""))):
            wire["stringValue"] = _PLACEHOLDER
        return {**value, "value": wire}
    return {
        key: (
            _PLACEHOLDER
            if key in _ACCOUNT_KEYS and _ACCOUNT_ID.fullmatch(str(item))
            else _account_attributes(item)
        )
        for key, item in value.items()
    }


def scrub(value: Any) -> Any:
    """``value`` with the account ids, access key ids and AWS-internal hosts in it replaced."""
    return _online_recorder().scrub(_account_attributes(_iso_times(value)))


def render(path: Path, value: Any, *, account_id: str) -> bytes:
    """The bytes ``path`` would hold: ``value`` scrubbed, gzipped for a ``.gz`` path.

    Raises:
        SystemExit: The scrubbed text still holds ``account_id`` anywhere, or a credential.
    """
    scrubbed = scrub(value)
    gzipped = path.suffix == ".gz"
    text = json.dumps(scrubbed, indent=None if gzipped else 2, sort_keys=True, default=str)
    if account_id in text:
        raise SystemExit(f"refusing to write {path}: it would hold the AWS account id")
    credential = _CREDENTIAL.search(text)
    if credential is not None:
        raise SystemExit(
            f"refusing to write {path}: it would hold a credential or a field named for one "
            f"(at character {credential.start()})"
        )
    if gzipped:
        return gzip.compress(text.encode("utf-8"), mtime=0)
    return (text + "\n").encode("utf-8")


def emit(files: Mapping[Path, Any], *, account_id: str, write: bool) -> list[str]:
    """Render every file, then write them all if ``write``; the lines to print either way.

    Every file is rendered, and so checked, before the first is written, so a refusal leaves no
    file behind.
    """
    rendered = {path: render(path, value, account_id=account_id) for path, value in files.items()}
    lines = []
    for path, data in rendered.items():
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        lines.append(f"{'wrote' if write else 'would write'} {_shown(path)} ({len(data)} bytes)")
    if not write:
        lines.append("nothing was written: pass --write to write these files")
    return lines


def _shown(path: Path) -> str:
    try:
        return str(path.relative_to(_REPO))
    except ValueError:
        return str(path)


def _service_name(record: Mapping[str, Any]) -> Any:
    return ((record.get("resource") or {}).get("attributes") or {}).get("service.name")


def check_capture(
    capture: str,
    runtime: str,
    group: str,
    shared: Sequence[dict[str, Any]],
    own: Sequence[dict[str, Any]],
) -> None:
    """Refuse a capture that is not what its name says.

    ``shared`` is the ``aws/spans`` records kept and ``own`` the runtime group's records, each
    carrying its log stream.

    Raises:
        SystemExit: The window holds no span of ``runtime``, or not the layout ``capture`` names.
    """
    from calibrated_agent_evaluation.agentcore.span_groups import LOG_STREAM_KEY, SPANS_STREAM
    from calibrated_agent_evaluation.normalize.otlp_json import attributes

    in_shared = [s for s in shared if _service_name(s) == runtime]
    in_own = [r for r in own if r.get(LOG_STREAM_KEY) == SPANS_STREAM]
    if not in_shared and not in_own:
        raise SystemExit(
            f"the window holds no span of runtime {runtime!r} in aws/spans or {group}; check "
            "--runtime and the window"
        )
    if capture == "split" and (in_own or not in_shared):
        raise SystemExit(
            f"not a split capture: aws/spans holds {len(in_shared)} span(s) of {runtime!r} and "
            f"the spans stream of {group} holds {len(in_own)}. Record a split runtime, or a "
            "window before the runtime moved to unified telemetry"
        )
    if capture == "unified" and (in_shared or not in_own):
        raise SystemExit(
            f"not a unified capture: the spans stream of {group} holds {len(in_own)} span(s) of "
            f"{runtime!r} and aws/spans holds {len(in_shared)}. Record a unified runtime, or a "
            "window after the runtime moved to unified telemetry"
        )
    if capture == "multi-agent":
        agents: dict[Any, set[Any]] = {}
        for span in [*in_shared, *in_own]:
            name = attributes(span).get(_AGENT_NAME)
            if name:
                agents.setdefault(span.get("traceId"), set()).add(name)
        most = max((len(names) for names in agents.values()), default=0)
        if most < 2:
            raise SystemExit(
                f"not a multi-agent capture: no trace of {runtime!r} in the window has spans of "
                f"two or more agents ({_AGENT_NAME}); the most any has is {most}"
            )


def capture_spans(
    client: Any,
    capture: str,
    runtime: str,
    since: str,
    until: str,
    *,
    log_group: str | None,
    root: Path,
) -> dict[Path, Any]:
    """Read one window of ``runtime``'s spans from both groups; the files to write, unscrubbed.

    Raises:
        AgentCoreError: The window, the runtime or the group is malformed, the group was not
            found, or a read failed.
        SystemExit: The capture is not what ``capture`` names (:func:`check_capture`).
    """
    from calibrated_agent_evaluation.agentcore.errors import AgentCoreError
    from calibrated_agent_evaluation.agentcore.readers import WINDOW_PAD_SECONDS, run_logs_insights
    from calibrated_agent_evaluation.agentcore.sources import AgentCoreSourceConfig, TimeWindow
    from calibrated_agent_evaluation.agentcore.span_groups import (
        LOG_STREAM_KEY,
        SHARED_SPANS_GROUP,
        discover_runtime_log_groups,
    )

    if capture not in CAPTURES:
        raise SystemExit(f"capture {capture!r} is not one of {', '.join(CAPTURES)}")
    asked = AgentCoreSourceConfig(
        runtime=runtime, window=TimeWindow(start=since, end=until), log_group=log_group
    )
    group = asked.log_group
    if group is None:
        found = discover_runtime_log_groups(client, runtime)
        if len(found) != 1:
            # A capture is of one runtime's group; with several of the name, say which.
            raise AgentCoreError(
                f"{len(found)} log groups of runtime {runtime!r} were found "
                f"({', '.join(found) or 'none'}); pass the one to record with --log-group"
            )
        (group,) = found
    back = timedelta(seconds=asked.run_lookback_seconds())
    read_window = TimeWindow(
        start=(datetime.fromisoformat(since) - back).isoformat(),
        end=(datetime.fromisoformat(until) + timedelta(seconds=WINDOW_PAD_SECONDS)).isoformat(),
    )
    read = asked.model_copy(update={"window": read_window})
    shared = run_logs_insights(client, SHARED_SPANS_GROUP, read)
    own = run_logs_insights(client, group, read, carry_stream=True)
    traces = {r.get("traceId") for r in own} | {
        s.get("traceId") for s in shared if _service_name(s) == runtime
    }
    traces.discard(None)
    kept = [s for s in shared if s.get("traceId") in traces]
    check_capture(capture, runtime, group, kept, own)
    streams = Counter(str(r.get(LOG_STREAM_KEY) or "(no stream)") for r in own)
    directory = root / "spans" / capture
    return {
        directory / "groups.json.gz": {SHARED_SPANS_GROUP: kept, group: own},
        directory / "capture.json": {
            "capture": capture,
            "runtime": runtime,
            "asked": {"since": since, "until": until},
            "read": {"start": read_window.start, "end": read_window.end},
            "groups": [SHARED_SPANS_GROUP, group],
            "group_found_by_discovery": log_group is None,
            "records": {
                SHARED_SPANS_GROUP: {"kept": len(kept), "left_out": len(shared) - len(kept)},
                group: dict(sorted(streams.items())),
            },
            "traces": len(traces),
        },
    }


def _without_metadata(response: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in response.items() if key != "ResponseMetadata"}


def capture_ab_test(clients: Any, name: str, ab_test_id: str, *, root: Path) -> dict[Path, Any]:
    """Read an A/B test and each bundle arm's version; the files to write, unscrubbed.

    Raises:
        SystemExit: ``name`` or an arm's name cannot name a file.
        botocore.exceptions.ClientError: A read failed.
    """
    if not _FILE_PART.fullmatch(name):
        raise SystemExit(f"recording name {name!r} must be letters, digits, '.', '_' or '-'")
    ab_test = _without_metadata(
        clients.client("bedrock-agentcore").get_ab_test(abTestId=ab_test_id)
    )
    directory = root / "abtest" / "recorded" / name
    files: dict[Path, Any] = {directory / "abtest.json": ab_test}
    for variant in ab_test.get("variants") or []:
        bundle = (variant.get("variantConfiguration") or {}).get("configurationBundle")
        if not bundle:
            continue
        arm = str(variant.get("name"))
        if not _FILE_PART.fullmatch(arm):
            raise SystemExit(f"arm name {arm!r} cannot name a file; rename the file by hand")
        version = clients.client("bedrock-agentcore-control").get_configuration_bundle_version(
            bundleId=str(bundle["bundleArn"]).rsplit("/", 1)[-1],
            versionId=str(bundle["bundleVersion"]),
        )
        files[directory / f"bundle_version_{arm}.json"] = _without_metadata(version)
    return files


def _account_id(clients: Any) -> str:
    account = str(clients.client("sts").get_caller_identity().get("Account", ""))
    if not _ACCOUNT_ID.fullmatch(account):
        raise SystemExit(
            f"sts:GetCallerIdentity named account {account!r}, not 12 digits, so a recording "
            "cannot be checked for it; nothing was read"
        )
    return account


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--profile", help="the AWS profile (default: the default credential chain)")
    common.add_argument("--region", help="the region (default: the profile's)")
    common.add_argument(
        "--out",
        type=Path,
        default=FIXTURE_ROOT,
        help="the directory the recording goes under (default: fixtures/raw/agentcore)",
    )
    common.add_argument(
        "--write", action="store_true", help="write the files; without it nothing is written"
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    recordings = parser.add_subparsers(dest="recording", required=True)
    spans = recordings.add_parser(
        "spans", parents=[common], help="one window of a runtime's span reads"
    )
    spans.add_argument("capture", choices=CAPTURES, help="the layout the window shows")
    spans.add_argument("--runtime", required=True, help="the runtime's service name, NAME.ENDPOINT")
    spans.add_argument("--since", required=True, help="the window's start, ISO-8601 with an offset")
    spans.add_argument("--until", required=True, help="the window's end, ISO-8601 with an offset")
    spans.add_argument("--log-group", help="the runtime's own log group (default: found)")
    abtest = recordings.add_parser(
        "abtest", parents=[common], help="an A/B test and its arms' bundle versions"
    )
    abtest.add_argument("name", help="the recording's directory name under abtest/recorded/")
    abtest.add_argument("ab_test_id", help="the A/B test to read")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Record what the arguments name, and write it with ``--write``."""
    args = _parser().parse_args(argv)
    from botocore.exceptions import BotoCoreError, ClientError

    from calibrated_agent_evaluation.agentcore import AwsClients, ReadOnlyGuard
    from calibrated_agent_evaluation.agentcore.errors import AgentCoreError

    allowed = _SPANS_OPERATIONS if args.recording == "spans" else _ABTEST_OPERATIONS
    try:
        with AwsClients.from_profile(
            region=args.region, profile=args.profile, handlers=[ReadOnlyGuard(allowed)]
        ) as clients:
            account_id = _account_id(clients)
            if args.recording == "spans":
                files = capture_spans(
                    clients.client("logs"),
                    args.capture,
                    args.runtime,
                    args.since,
                    args.until,
                    log_group=args.log_group,
                    root=args.out,
                )
            else:
                files = capture_ab_test(clients, args.name, args.ab_test_id, root=args.out)
    except (AgentCoreError, BotoCoreError, ClientError) as exc:
        raise SystemExit(f"recording stopped, nothing was written: {exc}") from exc
    for line in emit(files, account_id=account_id, write=args.write):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
