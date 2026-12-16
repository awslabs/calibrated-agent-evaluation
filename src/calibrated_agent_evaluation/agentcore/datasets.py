# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish scenario slices as AgentCore dataset versions, and pull a version back.

Every call goes through :class:`~calibrated_agent_evaluation.agentcore.session.AwsClients` with
:func:`dataset_guard`, which refuses any operation outside :data:`DATASET_OPERATIONS` before it is
sent. Dataset writes return before they finish (the dataset goes ``CREATING``/``UPDATING``), so
nothing is reported as published until a bounded ``GetDataset`` poll sees ``ACTIVE`` after the last
write and the draft matches the new version. Republishing replaces the draft wholesale and then
versions it; published versions are never touched. A slice unchanged since its version, over a
draft that no longer matches that version, refills the draft and creates no version. A slice
that records no version of the same-name dataset, whose newest version holds its examples, records
that version and writes nothing. Reads use ``ListDatasetExamples`` (not the presigned download
URL), so they stay on the guarded client and need no HTTP library.

A slice whose examples encode to more than AgentCore's 5 MB inline limit is refused before any
call. Every write keeps the SDK's retries, so a throttled or unavailable call is sent again; each
write carries a client token, so AgentCore applies a write it receives twice only once.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    ConnectTimeoutError,
    EndpointConnectionError,
    NoCredentialsError,
    ReadTimeoutError,
    SSOError,
    TokenRetrievalError,
)

from calibrated_agent_evaluation._errors import Interrupted
from calibrated_agent_evaluation.agentcore.datasets_codec import (
    VERSION_PATTERN,
    content_digest,
    decode_example,
    encode_example,
    form_for_schema,
    schema_for_form,
    schema_of_examples,
    validate_dataset_name,
    validate_version,
)
from calibrated_agent_evaluation.agentcore.errors import (
    AgentCoreError,
    AwsCredentialsMissing,
    DatasetDecodeError,
    DatasetNameConflict,
    DatasetPublishError,
    DatasetVersionNotFound,
)
from calibrated_agent_evaluation.agentcore.guards import Operation, ReadOnlyGuard
from calibrated_agent_evaluation.agentcore.session import AwsClients
from calibrated_agent_evaluation.scenarios.errors import ScenarioError
from calibrated_agent_evaluation.scenarios.types import (
    DatasetSlice,
    PredefinedScenario,
    PublishedVersion,
)

__all__ = [
    "DATASET_OPERATIONS",
    "MAX_EXAMPLES_PER_REQUEST",
    "MAX_INLINE_BYTES",
    "DatasetPlan",
    "dataset_guard",
    "plan_publish",
    "publish",
    "pull",
    "validate_dataset_name",
    "validate_version",
]

_SERVICE = "bedrock-agentcore-control"
MAX_EXAMPLES_PER_REQUEST = 1000
MAX_INLINE_BYTES = 5_000_000
"""The most example JSON one request carries inline: AgentCore's documented 5 MB, in bytes."""
_FAILED = frozenset({"CREATE_FAILED", "UPDATE_FAILED", "DELETE_FAILED"})

DATASET_OPERATIONS: frozenset[Operation] = frozenset(
    (_SERVICE, name)
    for name in (
        "ListDatasets",
        "GetDataset",
        "ListDatasetVersions",
        "ListDatasetExamples",
        "CreateDataset",
        "DeleteDatasetExamples",
        "AddDatasetExamples",
        "CreateDatasetVersion",
    )
)


class _WaitFailed(DatasetPublishError):
    """A bounded wait ended without the dataset ready; its message already says the state."""


class _TooLarge(DatasetPublishError):
    """AgentCore refused a write's inline examples as too large; publishing again can't help."""


# The writes that carry the slice's examples inline, so a "Request Too Long" answer to one is about
# the slice's size.
_INLINE_WRITES = frozenset({"CreateDataset", "AddDatasetExamples"})


def dataset_guard() -> ReadOnlyGuard:
    """The allowlist every publish and pull client carries: the dataset operations, nothing else.

    It is a :class:`ReadOnlyGuard` used as a plain allowlist: the listed operations include the
    dataset writes ``publish`` makes, and every other operation is refused before it is sent.
    """
    return ReadOnlyGuard(DATASET_OPERATIONS)


@dataclass(frozen=True)
class DatasetPlan:
    """What a publish would do, worked out from reads only.

    ``unchanged`` means the slice holds what the version it records holds and the dataset's draft
    still matches that version, so the publish writes nothing. ``refills_draft`` means the slice
    is unchanged since its version but the draft no longer matches it (a publish that stopped part
    way can leave it so), so the publish replaces the draft with the slice and creates no version.
    ``existing_version`` is the dataset's newest version when the slice does not record it but
    that version already holds the slice's examples (a publish stopped after AgentCore created the
    version leaves it so): the publish records it and writes nothing to AgentCore.
    ``differing_newest`` is the dataset's newest version when the slice records another version of
    this dataset and the newest holds other examples than the slice: the publish creates a new
    version, and the plan says the newest differs from the one the slice records.
    """

    name: str
    region: str
    schema_type: str
    n_scenarios: int
    n_with_assertions: int
    n_with_trajectory: int
    digest: str
    existing_id: str | None
    unchanged: bool
    refills_draft: bool
    existing_version: PublishedVersion | None
    differing_newest: str | None = None

    @property
    def creates_dataset(self) -> bool:
        """Whether the publish creates a new dataset rather than versioning an existing one."""
        return self.existing_id is None


def plan_publish(clients: AwsClients, slice_: DatasetSlice, name: str) -> DatasetPlan:
    """The publish plan for ``slice_`` under ``name``; checks that need no call come first."""
    validate_dataset_name(name)
    n = len(slice_.scenarios)
    if n > MAX_EXAMPLES_PER_REQUEST:
        raise DatasetPublishError(
            f"the slice holds {n} scenarios, more than the {MAX_EXAMPLES_PER_REQUEST} examples "
            "AgentCore accepts in one request; split the slice (S3 uploads are not supported yet)"
        )
    _inline_source(slice_)
    region = _region(clients)
    schema = schema_for_form(slice_.form)
    digest = content_digest(slice_)
    control = clients.client(_SERVICE)
    existing = _find_dataset(control, name)
    existing_id: str | None = None
    existing_version: PublishedVersion | None = None
    differing_newest: str | None = None
    unchanged = refills_draft = False
    if existing is not None:
        existing_id = str(existing["datasetId"])
        held = existing.get("schemaType") or _schema_held(control, existing_id, name)
        if held is not None and held != schema:
            raise DatasetNameConflict(
                f"dataset {name!r} ({existing_id}) holds {held} examples, but this slice is "
                f"{schema}"
            )
        versions = {
            str(v["datasetVersion"]): v
            for page in _pages(control, "list_dataset_versions", datasetId=existing_id)
            for v in page.get("versions", [])
            if VERSION_PATTERN.fullmatch(str(v.get("datasetVersion", "")))
        }
        pointer = slice_.published
        # No version number is planned: AgentCore numbers the version when it creates it, and
        # skips the number of a deleted one, which no read lists.
        if versions and (pointer is None or pointer.dataset_id != existing_id):
            # A dataset with no version yet is what a first publish that stopped part way leaves
            # behind; publishing again picks it up instead of refusing the name. One whose newest
            # version holds the slice is what a publish stopped before the slice file recorded
            # the version leaves; publishing again records that version.
            existing_version = _newest_holding(control, existing, versions, slice_, region, digest)
            if existing_version is None:
                raise DatasetNameConflict(_conflict(name, existing, versions, pointer))
        elif pointer is not None and versions:
            # Here the pointer names this dataset.
            newest = max(versions, key=int)
            if pointer.version == newest:
                if pointer.content_digest == digest:
                    # Unchanged since the newest version: only the draft can need writing.
                    unchanged = _draft_matches(existing, versions, newest)
                    refills_draft = not unchanged
            else:
                # The slice records an older version, or one since deleted. A newest version that
                # holds the slice is what a new version stopped before the slice file recorded it
                # leaves; publishing again records it. Any other newest version is not the
                # slice's, so the slice is published as a new version.
                existing_version = _newest_holding(
                    control, existing, versions, slice_, region, digest
                )
                if existing_version is None:
                    differing_newest = newest
    return DatasetPlan(
        name=name,
        region=region,
        schema_type=schema,
        n_scenarios=n,
        n_with_assertions=sum(1 for s in slice_.scenarios if s.assertions),
        n_with_trajectory=sum(
            1
            for s in slice_.scenarios
            if isinstance(s, PredefinedScenario) and s.expected_trajectory
        ),
        digest=digest,
        existing_id=existing_id,
        unchanged=unchanged,
        refills_draft=refills_draft,
        existing_version=existing_version,
        differing_newest=differing_newest,
    )


def _newest_holding(
    control: Any,
    summary: dict[str, Any],
    versions: dict[str, dict[str, Any]],
    slice_: DatasetSlice,
    region: str,
    digest: str,
) -> PublishedVersion | None:
    """The dataset's newest version when it holds the slice's examples in any order, else ``None``.

    The listed example count is checked first, so a version of another size costs no read. The
    examples are compared as the codec reads and writes them, so the order AgentCore lists them in
    and the ids it gives them don't count.
    """
    newest = max(versions, key=int)
    if versions[newest].get("exampleCount") not in (None, len(slice_.scenarios)):
        return None
    dataset_id = str(summary["datasetId"])
    documents = [
        doc
        for page in _pages(
            control,
            "list_dataset_examples",
            datasetId=dataset_id,
            datasetVersion=newest,
            PaginationConfig={"PageSize": MAX_EXAMPLES_PER_REQUEST},
        )
        for doc in page.get("examples", [])
    ]
    schema = schema_for_form(slice_.form)
    try:
        held = Counter(_canonical(encode_example(decode_example(d, schema))) for d in documents)
    except DatasetDecodeError:
        # An example the codec can't read is none of this slice's, which the codec wrote.
        return None
    if held != Counter(_canonical(encode_example(s)) for s in slice_.scenarios):
        return None
    return PublishedVersion(
        dataset_arn=str(summary["datasetArn"]),
        dataset_id=dataset_id,
        dataset_name=str(summary["datasetName"]),
        version=newest,
        region=region,
        content_digest=digest,
        published_at=_version_time(versions[newest].get("createdAt")),
    )


def _canonical(example: dict[str, Any]) -> str:
    return json.dumps(example, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _conflict(
    name: str,
    summary: dict[str, Any],
    versions: dict[str, dict[str, Any]],
    pointer: PublishedVersion | None,
) -> str:
    """The refusal of a name whose dataset's newest version holds other examples than the slice."""
    records = (
        "records no version"
        if pointer is None
        else f"records version {pointer.version} of {pointer.dataset_name} ({pointer.dataset_id})"
    )
    return (
        f"a dataset named {name!r} already exists ({summary['datasetId']}, "
        f"{summary.get('schemaType')}), and its newest version {max(versions, key=int)} holds "
        f"other examples than this slice, which {records}; choose another --name, or pull that "
        "dataset to start from it"
    )


def _draft_matches(
    summary: dict[str, Any], versions: dict[str, dict[str, Any]], version: str
) -> bool:
    """Whether the ``ListDatasets`` summary shows the draft matching ``version``, without a call.

    AgentCore reports the draft ``UNMODIFIED`` when it matches the newest version, and only while
    the dataset is ``ACTIVE``, so the draft matches ``version`` only when that is the newest one
    and the draft holds as many examples as it does.
    """
    return (
        version == max(versions, key=int)
        and summary.get("status") == "ACTIVE"
        and summary.get("draftStatus") == "UNMODIFIED"
        and summary.get("exampleCount") == versions[version].get("exampleCount")
    )


def publish(
    clients: AwsClients,
    slice_: DatasetSlice,
    plan: DatasetPlan,
    *,
    poll_seconds: float = 2.0,
    max_wait_seconds: float = 120.0,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> PublishedVersion:
    """Create or version the dataset the plan names and return where the slice now lives.

    Raises:
        Interrupted: Ctrl-C stopped the publish; its message says what AgentCore may hold at that
            point and that publishing again finishes it.
    """
    if plan.unchanged and slice_.published is not None:
        return slice_.published
    if plan.existing_version is not None:
        # The newest version already holds the slice; the caller records it.
        return plan.existing_version
    source = _inline_source(slice_)
    examples = source["inlineExamples"]["examples"]
    control = clients.client(_SERVICE)

    def wait(
        dataset_id: str,
        step: str,
        *,
        draft_touched: bool,
        count: int | None = None,
        unmodified: bool = False,
    ) -> dict[str, Any]:
        return _wait_active(
            control,
            dataset_id,
            step,
            draft_touched,
            count,
            unmodified,
            poll_seconds,
            max_wait_seconds,
            sleep,
            clock,
        )

    named = repr(plan.name)
    # What AgentCore holds if Ctrl-C stops the publish here, and how to finish. Each write moves
    # it on before it is sent, since a write cut off in flight may still be applied.
    held = "nothing was written to AgentCore; publish again"
    try:
        if plan.existing_id is None:
            held = (
                f"AgentCore may now hold a new dataset {named} with no version yet; publish "
                "again to finish (the same --name picks it up)"
            )
            created = _call(
                "CreateDataset",
                control.create_dataset,
                datasetName=plan.name,
                schemaType=plan.schema_type,
                source=source,
                clientToken=_token(),
            )
            dataset_id = str(created["datasetId"])
            held = (
                f"dataset {named} ({dataset_id}) was created but holds no version yet; publish "
                "again to finish (the same --name picks it up)"
            )
            try:
                wait(dataset_id, "creating the dataset", draft_touched=False, count=len(examples))
            except _WaitFailed:
                raise
            except AgentCoreError as exc:
                raise DatasetPublishError(
                    f"{exc}; dataset {dataset_id} was created but holds no version yet; publish "
                    "again to finish (the same --name picks it up)"
                ) from exc
        else:
            dataset_id = plan.existing_id
            draft_ids = [
                str(e["exampleId"])
                for page in _pages(
                    control, "list_dataset_examples", datasetId=dataset_id, datasetVersion="DRAFT"
                )
                for e in page.get("examples", [])
                if isinstance(e, dict) and "exampleId" in e
            ]
            held = (
                f"dataset {named} ({dataset_id})'s draft may now differ from the slice, and its "
                "published versions are unchanged; publish again to finish"
            )
            try:
                for chunk in _chunks(draft_ids, MAX_EXAMPLES_PER_REQUEST):
                    _call(
                        "DeleteDatasetExamples",
                        control.delete_dataset_examples,
                        datasetId=dataset_id,
                        exampleIds=chunk,
                        clientToken=_token(),
                    )
                if draft_ids:
                    wait(dataset_id, "clearing the draft", draft_touched=True, count=0)
                _call(
                    "AddDatasetExamples",
                    control.add_dataset_examples,
                    datasetId=dataset_id,
                    source=source,
                    clientToken=_token(),
                )
                wait(
                    dataset_id,
                    "adding the slice's examples",
                    draft_touched=True,
                    count=len(examples),
                )
            except _WaitFailed:
                raise
            except AgentCoreError as exc:
                # Publishing the same slice again would be refused the same way; its message
                # already says to split it.
                then = "" if isinstance(exc, _TooLarge) else "; publish again to finish"
                raise DatasetPublishError(
                    f"{exc}; dataset {dataset_id}'s draft may now differ from its last version, "
                    f"which is unchanged{then}"
                ) from exc
            if plan.refills_draft and slice_.published is not None:
                # The draft holds the slice again, which its version already holds: no version.
                return slice_.published

        held = (
            f"dataset {named} ({dataset_id}) may now hold a new version of the slice's examples "
            "that the slice file does not record; publish again to finish"
        )
        try:
            versioned = _call(
                "CreateDatasetVersion",
                control.create_dataset_version,
                datasetId=dataset_id,
                clientToken=_token(),
            )
        except AgentCoreError as exc:
            raise DatasetPublishError(
                f"{exc}; dataset {dataset_id} holds the slice's examples in its draft but no new "
                "version was created; publish again to finish (the same --name picks it up)"
            ) from exc
        # Done only when the draft matches the new version; a poll right after the call can still
        # show the old draft as MODIFIED, so keep polling until the bound instead of failing on it.
        wait(dataset_id, "creating the version", draft_touched=True, unmodified=True)
        return PublishedVersion(
            dataset_arn=str(versioned["datasetArn"]),
            dataset_id=dataset_id,
            dataset_name=plan.name,
            version=str(versioned["datasetVersion"]),
            region=plan.region,
            content_digest=plan.digest,
            # Read back from the version list, as pull does: CreateDatasetVersion's own createdAt
            # is a few seconds earlier than the time AgentCore lists for the finished version.
            published_at=_version_time(
                _version_created(control, dataset_id, str(versioned["datasetVersion"]))
            ),
        )
    except KeyboardInterrupt as exc:
        raise Interrupted(held) from exc


def _schema_held(control: Any, dataset_id: str, name: str) -> str | None:
    """The schema an existing dataset holds, read from its draft's examples.

    For when AgentCore's summary leaves the schema type out; ``None`` when the draft holds no
    example to read it from.
    """
    documents = [
        doc
        for page in _pages(
            control,
            "list_dataset_examples",
            datasetId=dataset_id,
            PaginationConfig={
                "PageSize": MAX_EXAMPLES_PER_REQUEST,
                "MaxItems": MAX_EXAMPLES_PER_REQUEST,
            },
        )
        for doc in page.get("examples", [])
    ]
    if not documents:
        return None
    return schema_of_examples(documents, f"dataset {name!r} ({dataset_id})")


def pull(clients: AwsClients, dataset_id: str, version: str) -> DatasetSlice:
    """The slice one published version of a dataset holds, decoded strictly."""
    validate_version(version)
    region = _region(clients)
    control = clients.client(_SERVICE)
    got = _call("GetDataset", control.get_dataset, datasetId=dataset_id, datasetVersion=version)
    reported = got.get("schemaType")
    if reported:
        form_for_schema(str(reported))  # refuse an unsupported schema before reading its examples
    documents = [
        doc
        for page in _pages(
            control,
            "list_dataset_examples",
            datasetId=dataset_id,
            datasetVersion=version,
            PaginationConfig={"PageSize": MAX_EXAMPLES_PER_REQUEST},
        )
        for doc in page.get("examples", [])
    ]
    if not documents:
        raise DatasetDecodeError(
            f"dataset {dataset_id} version {version} has no examples, and a slice needs one"
        )
    # AgentCore's read calls can leave the schema type out; the examples then say which it is.
    schema = (
        str(reported)
        if reported
        else schema_of_examples(documents, f"dataset {dataset_id} version {version}")
    )
    form = form_for_schema(schema)
    scenarios = [decode_example(doc, schema) for doc in documents]
    # The version's own creation time, the one publish recorded; the dataset's updatedAt moves
    # every time a later version is published.
    version_time = _version_created(control, dataset_id, version)
    try:
        slice_ = DatasetSlice(form=form, scenarios=scenarios)
        pointer = PublishedVersion(
            dataset_arn=str(got["datasetArn"]),
            dataset_id=dataset_id,
            dataset_name=str(got["datasetName"]),
            version=version,
            region=region,
            content_digest=content_digest(slice_),
            published_at=_version_time(version_time),
        )
        return DatasetSlice(form=form, scenarios=slice_.scenarios, published=pointer)
    except ScenarioError as exc:
        raise DatasetDecodeError(f"dataset {dataset_id} version {version}: {exc}") from exc


def _region(clients: AwsClients) -> str:
    from calibrated_agent_evaluation.agentcore.aws_messages import no_region

    if not clients.region:
        raise AgentCoreError(no_region())
    return clients.region


def _utc(moment: datetime) -> str:
    """One timestamp format for both publish and pull: UTC, seconds, ``Z``."""
    return moment.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _version_created(control: Any, dataset_id: str, version: str) -> object:
    """The creation time AgentCore lists for one version of a dataset."""
    for page in _pages(control, "list_dataset_versions", datasetId=dataset_id):
        for listed in page.get("versions", []):
            if str(listed.get("datasetVersion")) == version:
                return listed.get("createdAt")
    raise DatasetVersionNotFound(f"dataset {dataset_id} lists no version {version}")


def _version_time(created: object) -> str:
    """A version's creation time in the one format both publish and pull record."""
    if isinstance(created, datetime):
        return _utc(created)
    raise DatasetPublishError(f"AgentCore returned no usable version creation time ({created!r})")


def _token() -> str:
    return "calibrated-agent-evaluation-" + uuid.uuid4().hex


def _chunks(items: Sequence[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def _find_dataset(control: Any, name: str) -> dict[str, Any] | None:
    for page in _pages(control, "list_datasets"):
        for summary in page.get("datasets", []):
            if summary.get("datasetName") == name:
                return dict(summary)
    return None


def _pages(control: Any, method: str, **kwargs: Any) -> Iterator[dict[str, Any]]:
    operation = _operation_name(method)
    try:
        yield from control.get_paginator(method).paginate(**kwargs)
    except (ClientError, BotoCoreError) as exc:
        raise _translate(operation, exc) from exc


def _call(operation: str, fn: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
    try:
        return dict(fn(**kwargs))
    except (ClientError, BotoCoreError) as exc:
        raise _translate(operation, exc) from exc


def _inline_source(slice_: DatasetSlice) -> dict[str, Any]:
    """The slice's examples as a write sends them inline, refused over :data:`MAX_INLINE_BYTES`."""
    source: dict[str, Any] = {
        "inlineExamples": {"examples": [encode_example(s) for s in slice_.scenarios]}
    }
    # Measured as botocore encodes the request body (`json.dumps` with its defaults, so non-ASCII
    # text counts as its escapes), so the size is the one sent.
    size = len(json.dumps(source).encode("utf-8"))
    if size > MAX_INLINE_BYTES:
        raise DatasetPublishError(
            f"the slice's {len(slice_.scenarios)} scenario(s) encode to {size:,} bytes, more than "
            f"the 5 MB ({MAX_INLINE_BYTES:,} bytes) AgentCore accepts inline in one request; split "
            "the slice (S3 uploads are not supported yet)"
        )
    return source


def _wait_active(
    control: Any,
    dataset_id: str,
    step: str,
    draft_touched: bool,
    count: int | None,
    unmodified: bool,
    poll_seconds: float,
    max_wait_seconds: float,
    sleep: Callable[[float], None],
    clock: Callable[[], float],
) -> dict[str, Any]:
    deadline = clock() + max_wait_seconds
    while True:
        got = _call("GetDataset", control.get_dataset, datasetId=dataset_id)
        status = str(got.get("status", ""))
        # A poll right after a write can still see the old ACTIVE; the example count and, after
        # a version, the draft status tell.
        ready = (count is None or got.get("exampleCount") == count) and (
            not unmodified or got.get("draftStatus") == "UNMODIFIED"
        )
        if status == "ACTIVE" and ready:
            return got
        if status in _FAILED or clock() >= deadline:
            if status in _FAILED:
                why = f"it reached {status}"
            elif status == "ACTIVE" and unmodified:
                why = f"after {max_wait_seconds:g}s its draft still differed from the new version"
            elif status == "ACTIVE":
                why = (
                    f"after {max_wait_seconds:g}s it held {got.get('exampleCount')} example(s), "
                    f"not {count}"
                )
            else:
                why = f"it was still {status} after {max_wait_seconds:g}s"
            reason = got.get("failureReason")
            draft = (
                " Its draft may now differ from its last version, which is unchanged."
                if draft_touched or got.get("draftStatus") == "MODIFIED"
                else ""
            )
            raise _WaitFailed(
                f"{step} for dataset {dataset_id} did not finish: {why}"
                + (f" ({reason})" if reason else "")
                + f". The slice file was not updated.{draft}"
            )
        sleep(poll_seconds)


def _operation_name(method: str) -> str:
    return "".join(part.title() for part in method.split("_"))


_NOT_FOUND_MEANS_MISSING_VERSION = frozenset({"GetDataset", "ListDatasetExamples"})
_WRITES = frozenset(
    {"CreateDataset", "DeleteDatasetExamples", "AddDatasetExamples", "CreateDatasetVersion"}
)


def _translate(operation: str, exc: ClientError | BotoCoreError) -> AgentCoreError:
    if isinstance(exc, ClientError):
        error = exc.response.get("Error", {})
        code = str(error.get("Code", ""))
        message = str(error.get("Message", "")) or str(exc)
        if code == "ResourceNotFoundException" and operation in _NOT_FOUND_MEANS_MISSING_VERSION:
            return DatasetVersionNotFound(f"{operation}: {message}")
        # Seen live: an oversized inline write comes back as AuthorizerConfigurationException,
        # "Request Too Long", which points at authorization rather than at the slice's size.
        if operation in _INLINE_WRITES and "request too long" in message.lower():
            return _TooLarge(
                f"AgentCore refused {operation} as too large ({code}: {message}): it accepts at "
                "most 5 MB of examples inline in one request; split the slice (S3 uploads are "
                "not supported yet)"
            )
        if code in {"AccessDeniedException", "AccessDenied", "UnauthorizedOperation"}:
            return AgentCoreError(
                f"{operation} was denied ({message}); the credentials need "
                f"bedrock-agentcore:{operation}"
            )
        if code in {"ThrottlingException", "TooManyRequestsException"}:
            return AgentCoreError(f"{operation} was throttled ({message}); wait a minute and retry")
        if code == "ServiceQuotaExceededException":
            return AgentCoreError(
                f"{operation} hit an AgentCore service quota ({message}); delete datasets you no "
                "longer need or request a quota increase"
            )
        if code == "ValidationException":
            kind = DatasetPublishError if operation in _WRITES else AgentCoreError
            return kind(f"AgentCore rejected {operation}: {message}")
        return AgentCoreError(f"{operation} failed ({code}): {message}")
    if isinstance(exc, NoCredentialsError | SSOError | TokenRetrievalError):
        return AwsCredentialsMissing(
            f"{operation} found no usable AWS credentials ({exc}); set AWS_PROFILE or pass "
            "--profile, and refresh an SSO login if it expired"
        )
    if isinstance(exc, EndpointConnectionError | ConnectTimeoutError | ReadTimeoutError):
        return AgentCoreError(
            f"{operation} could not reach AgentCore ({exc}); check the network and the region, "
            "then retry"
        )
    return AgentCoreError(f"{operation} failed before reaching AgentCore: {exc}")
