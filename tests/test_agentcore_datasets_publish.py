# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publishing a slice plans from reads, writes only when told to, and versions without loss."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from botocore.exceptions import StubResponseError

from _agentcore_runtime_fakes import (
    CountingAwsClients,
    Scripted,
    ScriptedSends,
    json_answer,
    zero_retry_backoff,
)
from agentcore_dataset_stubs import (
    ARN,
    DATASET_ID,
    NAME,
    PREDEFINED,
    Account,
    a_slice,
    listed,
    pointer,
    scenario,
)
from calibrated_agent_evaluation.agentcore.datasets import (
    MAX_INLINE_BYTES,
    dataset_guard,
    plan_publish,
    publish,
)
from calibrated_agent_evaluation.agentcore.datasets_codec import content_digest, encode_example
from calibrated_agent_evaluation.agentcore.errors import (
    AgentCoreError,
    AwsCredentialsMissing,
    DatasetInputError,
    DatasetNameConflict,
    DatasetPublishError,
    ReadOnlyViolation,
)
from calibrated_agent_evaluation.scenarios.types import DatasetSlice, PublishedVersion, Turn
from calibrated_agent_evaluation.schema.errors import Interrupted

_NO_SLEEP: dict[str, Any] = {"sleep": lambda _s: None}


class _Clock:
    """A clock that advances by one poll each time it's read."""

    def __init__(self, step: float = 2.0) -> None:
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def test_plan_reports_what_a_first_publish_would_create() -> None:
    account = Account().no_datasets()

    plan = plan_publish(account.clients, a_slice(3), NAME)

    assert plan.creates_dataset
    assert (plan.region, plan.schema_type) == ("us-west-2", "AGENTCORE_EVALUATION_PREDEFINED_V1")
    assert (plan.n_scenarios, plan.n_with_assertions, plan.n_with_trajectory) == (3, 1, 3)
    account.done()


def test_first_publish_creates_the_dataset_and_version_one() -> None:
    slice_ = a_slice()
    account = Account().no_datasets().create().get("CREATING").get("ACTIVE").version("1")
    account.get("UPDATING").get("ACTIVE").versions(1)
    plan = plan_publish(account.clients, slice_, NAME)

    published = publish(account.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP)

    assert (published.dataset_id, published.version, published.dataset_name) == (
        DATASET_ID,
        "1",
        NAME,
    )
    assert published.content_digest == content_digest(slice_)
    account.done()


def test_republishing_a_changed_slice_creates_the_next_version() -> None:
    slice_ = a_slice(3, published=pointer("1"))
    account = Account().existing().versions(1)
    account.examples([{"exampleId": "old-0"}, {"exampleId": "old-1"}])
    account.delete(2).get("ACTIVE", count=0).add(3).get("ACTIVE", count=3)
    account.version("2").get("ACTIVE").versions(2, 1)
    plan = plan_publish(account.clients, slice_, NAME)
    assert (plan.creates_dataset, plan.existing_id, plan.unchanged) == (False, DATASET_ID, False)

    published = publish(account.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP)

    assert published.version == "2"
    account.done()


def test_large_drafts_are_cleared_in_several_calls() -> None:
    slice_ = a_slice(1, published=pointer("1"))
    account = Account().existing().versions(1)
    account.examples([{"exampleId": f"old-{i}"} for i in range(1000)], next_token="page-2")
    account.examples([{"exampleId": f"old-{i}"} for i in range(1000, 1500)])
    account.delete(1000).delete(500).get("ACTIVE", count=0).add(1).get("ACTIVE", count=1)
    account.version("2").get("ACTIVE").versions(2, 1)
    plan = plan_publish(account.clients, slice_, NAME)

    assert publish(account.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP).version == "2"
    account.done()


def test_empty_drafts_skip_the_delete_and_a_modified_draft_is_not_published() -> None:
    slice_ = a_slice(1, published=pointer("1"))
    # An empty draft: no delete call is queued, so making one would fail the stub. The first poll
    # after the version call still shows the draft as MODIFIED; the next shows it settled.
    account = Account().existing().versions(1).examples([])
    account.add(1).get("ACTIVE", count=1).version("2")
    account.get("ACTIVE", draft="MODIFIED").get("ACTIVE", draft="UNMODIFIED").versions(2, 1)
    plan = plan_publish(account.clients, slice_, NAME)

    assert publish(account.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP).version == "2"
    account.done()

    stuck = Account().existing().versions(1).examples([]).add(1).get("ACTIVE", count=1)
    stuck.version("2")
    for _ in range(4):
        stuck.get("ACTIVE", draft="MODIFIED")
    plan = plan_publish(stuck.clients, slice_, NAME)
    with pytest.raises(DatasetPublishError, match="draft still differed from the new version"):
        publish(stuck.clients, slice_, plan, clock=_Clock(), max_wait_seconds=6, **_NO_SLEEP)


def test_wait_stops_at_its_bound() -> None:
    slice_ = a_slice()
    account = Account().no_datasets().create()
    for _ in range(4):
        account.get("CREATING")
    plan = plan_publish(account.clients, slice_, NAME)

    with pytest.raises(DatasetPublishError, match="still CREATING after 6s"):
        publish(account.clients, slice_, plan, clock=_Clock(), max_wait_seconds=6, **_NO_SLEEP)


def test_a_thousand_scenarios_is_within_the_limit() -> None:
    account = Account().no_datasets()

    assert plan_publish(account.clients, a_slice(1000), NAME).n_scenarios == 1000


def test_more_than_a_thousand_scenarios_is_refused_before_any_call() -> None:
    account = Account()  # nothing queued: any call fails the stub

    with pytest.raises(DatasetPublishError, match="1001 scenarios.*1000"):
        plan_publish(account.clients, a_slice(1001), NAME)


def _encoded_size(slice_: DatasetSlice) -> int:
    """The bytes of the slice's inline examples as botocore writes them into the request body."""
    examples = [encode_example(s) for s in slice_.scenarios]
    return len(json.dumps({"inlineExamples": {"examples": examples}}).encode("utf-8"))


def _sized_slice(n_bytes: int, *, published: PublishedVersion | None = None) -> DatasetSlice:
    """A one-scenario slice whose inline examples encode to exactly ``n_bytes``."""
    base = scenario("ORD-0000")
    padding = n_bytes - _encoded_size(DatasetSlice(form="predefined", scenarios=[base]))
    turn = Turn(input={"message": f"refund ORD-0000{'x' * padding}"}, expected_response='{"a":1}')
    sized = base.model_copy(update={"turns": [turn]})
    return DatasetSlice(form="predefined", scenarios=[sized], published=published)


def test_a_slice_at_the_5_mb_inline_limit_is_accepted() -> None:
    at_limit = _sized_slice(MAX_INLINE_BYTES)
    assert _encoded_size(at_limit) == MAX_INLINE_BYTES == 5_000_000

    assert plan_publish(Account().no_datasets().clients, at_limit, NAME).n_scenarios == 1


def test_a_slice_over_the_5_mb_inline_limit_is_refused_before_creating_or_clearing() -> None:
    over = _sized_slice(MAX_INLINE_BYTES + 1, published=pointer("1"))

    # Nothing queued: any call, a read included, fails the stub.
    with pytest.raises(DatasetPublishError, match="5,000,001 bytes") as refused:
        plan_publish(Account().clients, over, NAME)
    assert "5 MB" in str(refused.value)
    assert "split the slice" in str(refused.value)

    # Handed a plan made before the slice grew, publish still sends nothing: no CreateDataset for
    # a new dataset, and no draft read or clear for an existing one.
    new = Account().no_datasets()
    new_plan = plan_publish(new.clients, a_slice(1), NAME)
    existing = Account().existing().versions(1)
    existing_plan = plan_publish(existing.clients, a_slice(1, published=pointer("1")), NAME)
    for account, plan in ((new, new_plan), (existing, existing_plan)):
        with pytest.raises(DatasetPublishError, match="5,000,001 bytes.*5 MB"):
            publish(account.clients, over, plan, clock=_Clock(), **_NO_SLEEP)
        account.done()


_WHEN = datetime(2026, 10, 27, 19, 0, tzinfo=UTC).timestamp()
# AgentCore answers an oversized write with a server error the SDK's standard retries resend.
_TOO_LONG: Scripted = (
    500,
    {"x-amzn-errortype": "AuthorizerConfigurationException", "content-type": "application/json"},
    b'{"message": "Request Too Long"}',
)
_THROTTLED: Scripted = (
    400,
    {"x-amzn-errortype": "ThrottlingException", "content-type": "application/json"},
    b'{"message": "Rate exceeded"}',
)
_UNAVAILABLE: Scripted = (
    503,
    {"x-amzn-errortype": "ServiceUnavailableException", "content-type": "application/json"},
    b'{"message": "Service unavailable"}',
)


def _wire_before(operation: str) -> dict[str, list[Scripted]]:
    """The reads a publish makes on the wire before ``operation``, its first write."""
    if operation == "CreateDataset":
        return {"ListDatasets": [json_answer({"datasets": []})]}
    summary = {
        "datasetArn": ARN,
        "datasetId": DATASET_ID,
        "datasetName": NAME,
        "status": "ACTIVE",
        "schemaType": PREDEFINED,
        "exampleCount": 0,
        "createdAt": _WHEN,
        "updatedAt": _WHEN,
    }
    version = {"datasetVersion": "1", "exampleCount": 0, "createdAt": _WHEN}
    # An empty draft, so the publish's next call is the add.
    draft = {"datasetArn": ARN, "datasetId": DATASET_ID, "datasetVersion": "DRAFT", "examples": []}
    return {
        "ListDatasets": [json_answer({"datasets": [summary]})],
        "ListDatasetVersions": [json_answer({"versions": [version]})],
        "ListDatasetExamples": [json_answer(draft)],
    }


def _wire_after(operation: str, n_examples: int) -> dict[str, list[Scripted]]:
    """``operation``'s answer and every answer the rest of a successful publish reads."""
    written = {"datasetArn": ARN, "datasetId": DATASET_ID, "status": "UPDATING"}
    if operation == "CreateDataset":
        answer = {**written, "status": "CREATING", "createdAt": _WHEN}
        version, listed = "1", ["1"]
    else:
        ids = [f"ex-{i}" for i in range(n_examples)]
        answer = {**written, "addedCount": n_examples, "updatedAt": _WHEN, "exampleIds": ids}
        version, listed = "2", ["2", "1"]
    dataset = {
        "datasetArn": ARN,
        "datasetId": DATASET_ID,
        "datasetVersion": "DRAFT",
        "datasetName": NAME,
        "status": "ACTIVE",
        "schemaType": PREDEFINED,
        "exampleCount": n_examples,
        "createdAt": _WHEN,
        "updatedAt": _WHEN,
    }
    versions = [
        {"datasetVersion": v, "exampleCount": n_examples, "createdAt": _WHEN} for v in listed
    ]
    return {
        operation: [json_answer(answer)],
        "GetDataset": [
            json_answer({**dataset, "draftStatus": "MODIFIED"}),
            json_answer({**dataset, "draftStatus": "UNMODIFIED"}),
        ],
        "CreateDatasetVersion": [json_answer({**written, "datasetVersion": version})],
        "ListDatasetVersions": [json_answer({"versions": versions})],
    }


class _BodiesSent(ScriptedSends):
    """Scripted sends that also keep the body of each one, so a test can compare two attempts."""

    def __init__(self, script: dict[str, list[Scripted]]) -> None:
        super().__init__(script)
        self.bodies: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, request: Any, event_name: str = "", **kwargs: Any) -> Any:
        self.bodies.append((event_name.rpartition(".")[2], json.loads(request.body or b"{}")))
        return super().__call__(request, event_name, **kwargs)

    def tokens(self, operation: str) -> list[str]:
        return [body["clientToken"] for name, body in self.bodies if name == operation]


@pytest.mark.parametrize("operation", ["CreateDataset", "AddDatasetExamples"])
@pytest.mark.parametrize("busy", [_THROTTLED, _UNAVAILABLE], ids=["throttled", "unavailable"])
def test_a_throttled_or_unavailable_write_is_sent_again_with_its_token_and_the_publish_finishes(
    monkeypatch: pytest.MonkeyPatch, operation: str, busy: Scripted
) -> None:
    zero_retry_backoff(monkeypatch)
    existing = operation == "AddDatasetExamples"
    slice_ = a_slice(published=pointer("1") if existing else None)
    script = _wire_before(operation)
    for name, answers in _wire_after(operation, len(slice_.scenarios)).items():
        script.setdefault(name, []).extend(answers)
    script[operation].insert(0, busy)
    sends = _BodiesSent(script)
    with CountingAwsClients(sends, handlers=[dataset_guard()]) as clients:
        plan = plan_publish(clients, slice_, NAME)

        published = publish(clients, slice_, plan, clock=_Clock(), **_NO_SLEEP)

    assert published.version == ("2" if existing else "1")
    assert sends.count(operation) == 2
    # The resent write carries the first attempt's token, so AgentCore applies it once.
    first, again = sends.tokens(operation)
    assert first == again
    assert all(not answers for answers in sends.script.values())


@pytest.mark.parametrize("operation", ["CreateDataset", "AddDatasetExamples"])
def test_a_request_too_long_rejection_names_the_5_mb_inline_limit_and_says_to_split_the_slice(
    monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    zero_retry_backoff(monkeypatch)
    # Enough answers for every attempt the SDK's default retries make.
    sends = ScriptedSends({**_wire_before(operation), operation: [_TOO_LONG] * 4})
    slice_ = a_slice(published=pointer("1") if operation == "AddDatasetExamples" else None)
    with CountingAwsClients(sends, handlers=[dataset_guard()]) as clients:
        plan = plan_publish(clients, slice_, NAME)

        with pytest.raises(DatasetPublishError) as refused:
            publish(clients, slice_, plan, clock=_Clock(), **_NO_SLEEP)

    # The 5 MB check passed, so the write went out; AgentCore's rejection is the one translated.
    assert sends.count(operation) >= 1
    message = str(refused.value)
    assert message.startswith(f"AgentCore refused {operation} as too large")
    assert "(AuthorizerConfigurationException: Request Too Long)" in message
    assert "5 MB" in message
    assert "split the slice" in message
    # Publishing the same slice again would be refused the same way.
    assert "publish again to finish" not in message


@pytest.mark.parametrize("name", ["a", "orderbot_regressions", "A" + "b" * 47])
def test_valid_dataset_names_are_accepted(name: str) -> None:
    assert plan_publish(Account().no_datasets().clients, a_slice(), name).name == name


@pytest.mark.parametrize("name", ["orderbot-regressions", "A" + "b" * 48, "1orderbot", ""])
def test_invalid_dataset_names_are_refused_before_any_call(name: str) -> None:
    with pytest.raises(DatasetInputError, match="letters, digits and underscores"):
        plan_publish(Account().clients, a_slice(), name)


def _documents(*scenario_ids: str) -> list[dict[str, Any]]:
    """Listed example documents, as ``ListDatasetExamples`` returns them, for these scenarios."""
    return listed([encode_example(scenario(i)) for i in scenario_ids])


def test_name_conflicts_are_refused_before_any_write() -> None:
    # The name exists, and its newest version holds other examples than this slice.
    taken = Account().existing().versions(1).examples(_documents("CLM-1", "CLM-2"), version="1")
    with pytest.raises(DatasetNameConflict, match=DATASET_ID) as refused:
        plan_publish(taken.clients, a_slice(), NAME)
    assert "its newest version 1 holds other examples than this slice" in str(refused.value)
    assert "which records no version" in str(refused.value)
    assert "was not published to it" not in str(refused.value)
    taken.done()
    # The slice names the dataset, but its schema differs.
    simulated = Account().existing(schema="AGENTCORE_EVALUATION_SIMULATED_V1").versions(1)
    with pytest.raises(DatasetNameConflict, match="SIMULATED_V1"):
        plan_publish(simulated.clients, a_slice(published=pointer()), NAME)


def test_failed_dataset_states_are_reported_and_leave_the_slice_unchanged() -> None:
    slice_ = a_slice()
    created = Account().no_datasets().create().get("CREATE_FAILED", reason="KMS key not usable")
    plan = plan_publish(created.clients, slice_, NAME)
    with pytest.raises(DatasetPublishError, match="CREATE_FAILED.*KMS key not usable") as first:
        publish(created.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP)
    assert "may now differ" not in str(first.value)

    republished = a_slice(published=pointer())
    cleared = Account().existing().versions(1).examples([{"exampleId": "old-0"}]).delete(1)
    cleared.get("UPDATE_FAILED", draft="MODIFIED", reason="internal error")
    plan = plan_publish(cleared.clients, republished, NAME)
    with pytest.raises(DatasetPublishError, match="UPDATE_FAILED") as second:
        publish(cleared.clients, republished, plan, clock=_Clock(), **_NO_SLEEP)
    assert "draft may now differ from its last version" in str(second.value)
    assert DATASET_ID in str(second.value)


def test_failure_midway_through_republish_reports_the_draft_state() -> None:
    slice_ = a_slice(published=pointer())
    account = Account().existing().versions(1).examples([{"exampleId": "old-0"}])
    account.delete(1).get("ACTIVE", count=0)
    account.error("add_dataset_examples", "InternalServerException", 500)
    plan = plan_publish(account.clients, slice_, NAME)

    with pytest.raises(DatasetPublishError, match="draft may now differ") as refused:
        publish(account.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP)
    assert "AddDatasetExamples" in str(refused.value)


def test_only_listed_dataset_operations_are_sent() -> None:
    # A response is queued, so only the guard can stop the call; it is never consumed.
    account = Account().respond(
        "delete_dataset",
        {
            "datasetArn": "arn",
            "datasetId": DATASET_ID,
            "status": "DELETING",
            "datasetVersion": "1",
            "updatedAt": "2026-10-27T19:00:00Z",
        },
    )

    with pytest.raises(ReadOnlyViolation, match="DeleteDataset"):
        account.clients.client("bedrock-agentcore-control").delete_dataset(datasetId=DATASET_ID)  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(AssertionError):
        account.done()  # the queued response is still waiting: the call was never sent


def test_unlisted_operations_are_refused_before_sending() -> None:
    account = Account().respond("list_agent_runtimes", {"agentRuntimes": []})

    with pytest.raises(ReadOnlyViolation, match="ListAgentRuntimes"):
        account.clients.client("bedrock-agentcore-control").list_agent_runtimes()  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(AssertionError):
        account.done()


def test_plan_for_an_existing_dataset_versions_it_without_writing() -> None:
    account = Account().existing().versions(1)

    plan = plan_publish(account.clients, a_slice(published=pointer("1")), NAME)

    assert (plan.creates_dataset, plan.existing_id, plan.unchanged) == (False, DATASET_ID, False)
    # AgentCore numbers the version when it creates it, so the plan names no number.
    assert not hasattr(plan, "next_version")
    account.done()
    # Nothing else was queued, so any write here would have raised.
    with pytest.raises(StubResponseError):
        account.clients.client("bedrock-agentcore-control").get_dataset(datasetId=DATASET_ID)  # pyright: ignore[reportAttributeAccessIssue]


def test_an_existing_dataset_whose_schema_agentcore_leaves_out_is_checked_by_its_examples() -> None:
    # Seen live: the ListDatasets summary carries no schemaType, so the draft's examples are read.
    simulated = {
        "scenario_id": "angry-late-refund",
        "actor_profile": {"context": "Order A-7781 arrived 51 days ago", "goal": "Get a refund"},
        "input": "Where is my refund?!",
        "max_turns": 6,
    }
    other = Account().without_schema_type().existing().examples(listed([simulated])).versions(1)
    with pytest.raises(DatasetNameConflict, match="holds AGENTCORE_EVALUATION_SIMULATED_V1"):
        plan_publish(other.clients, a_slice(published=pointer("1")), NAME)

    same = Account().without_schema_type().existing()
    same.examples(listed([encode_example(s) for s in a_slice().scenarios])).versions(1)
    plan = plan_publish(same.clients, a_slice(published=pointer("1")), NAME)
    assert (plan.creates_dataset, plan.existing_id) == (False, DATASET_ID)
    same.done()


def test_unchanged_slice_creates_no_new_version() -> None:
    unchanged = a_slice()
    slice_ = a_slice(published=pointer("1", digest=content_digest(unchanged)))
    account = Account().existing().versions(1)

    plan = plan_publish(account.clients, slice_, NAME)
    published = publish(account.clients, slice_, plan, **_NO_SLEEP)

    assert plan.unchanged
    assert published == slice_.published
    account.done()


def test_access_denied_names_the_iam_action() -> None:
    account = Account().error("list_datasets", "AccessDeniedException", 403, "not authorized")

    with pytest.raises(AgentCoreError, match="bedrock-agentcore:ListDatasets"):
        plan_publish(account.clients, a_slice(), NAME)


def test_a_stale_active_right_after_a_write_is_not_taken_as_done() -> None:
    slice_ = a_slice(3, published=pointer("1"))
    account = Account().existing().versions(1).examples([])
    # The first poll after the add still shows the old draft (2 examples) as ACTIVE.
    account.add(3).get("ACTIVE", count=2).get("ACTIVE", count=3).version("2").get("ACTIVE")
    account.versions(2, 1)
    plan = plan_publish(account.clients, slice_, NAME)

    assert publish(account.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP).version == "2"
    account.done()


def test_a_version_failure_after_the_draft_changed_says_to_publish_again() -> None:
    slice_ = a_slice(1, published=pointer("1"))
    account = Account().existing().versions(1).examples([]).add(1).get("ACTIVE", count=1)
    account.error("create_dataset_version", "ConflictException", 409, "busy")
    plan = plan_publish(account.clients, slice_, NAME)

    with pytest.raises(DatasetPublishError, match="no new version was created; publish again"):
        publish(account.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP)


def test_an_existing_dataset_on_a_later_page_is_found() -> None:
    account = Account().no_datasets(next_token="page-2").existing().versions(1, 2)

    plan = plan_publish(account.clients, a_slice(published=pointer("2")), NAME)

    assert (plan.creates_dataset, plan.existing_id) == (False, DATASET_ID)
    account.done()


def test_missing_credentials_are_a_typed_error_chained_to_the_cause() -> None:
    from botocore.exceptions import NoCredentialsError

    account = Account(fail={"ListDatasets": NoCredentialsError()}).no_datasets()

    with pytest.raises(AwsCredentialsMissing, match="AWS_PROFILE") as refused:
        plan_publish(account.clients, a_slice(), NAME)
    assert isinstance(refused.value.__cause__, NoCredentialsError)


def test_a_first_publish_that_stopped_part_way_is_finished_by_publishing_again() -> None:
    slice_ = a_slice()
    first = Account().no_datasets().create().get("ACTIVE")
    first.error("create_dataset_version", "InternalServerException", 500, "try later")
    plan = plan_publish(first.clients, slice_, NAME)
    with pytest.raises(DatasetPublishError, match="publish again to finish") as stopped:
        publish(first.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP)
    assert DATASET_ID in str(stopped.value)

    # The retry finds the dataset with no version, picks it up and versions it.
    retry = Account().existing().versions().examples([{"exampleId": "ex-0"}, {"exampleId": "ex-1"}])
    retry.delete(2).get("ACTIVE", count=0).add(2).get("ACTIVE", count=2)
    retry.version("1").get("ACTIVE").versions(1)
    plan = plan_publish(retry.clients, slice_, NAME)
    assert (plan.creates_dataset, plan.existing_id) == (False, DATASET_ID)

    assert publish(retry.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP).version == "1"
    retry.done()


def _interrupted(_seconds: float) -> None:
    """A poll's wait that Ctrl-C interrupts."""
    raise KeyboardInterrupt


def test_a_publish_interrupted_after_create_dataset_version_is_picked_up_by_the_next_publish() -> (
    None
):
    slice_ = a_slice(3)
    first = Account().no_datasets().create().get("ACTIVE", count=3).version("1")
    first.get("ACTIVE", draft="MODIFIED", count=3)
    plan = plan_publish(first.clients, slice_, NAME)
    # Ctrl-C while waiting for the new version: AgentCore holds version 1, the slice records none.
    with pytest.raises(Interrupted, match="may now hold a new version") as stopped:
        publish(first.clients, slice_, plan, clock=_Clock(), sleep=_interrupted)
    # Still a KeyboardInterrupt, so anything that stops on Ctrl-C stops on it.
    assert isinstance(stopped.value, KeyboardInterrupt)
    assert "publish again to finish" in str(stopped.value)
    first.done()

    # The version lists the slice's examples in another order, each with a service id. Nothing
    # else is queued, so any write would fail the stub.
    held = listed([encode_example(s) for s in reversed(slice_.scenarios)])
    retry = Account().existing(count=3).versions(1, count=3).examples(held, version="1")
    plan = plan_publish(retry.clients, slice_, NAME)
    found = plan.existing_version
    assert found is not None
    assert (found.dataset_id, found.dataset_name, found.version) == (DATASET_ID, NAME, "1")
    assert (found.dataset_arn, found.content_digest) == (ARN, content_digest(slice_))
    assert found.published_at == "2026-10-27T19:00:00Z"

    assert publish(retry.clients, slice_, plan, **_NO_SLEEP) == found
    retry.done()

    # Recorded, the slice is unchanged since that version.
    recorded = slice_.model_copy(update={"published": found})
    after = Account().existing(count=3).versions(1, count=3)
    assert plan_publish(after.clients, recorded, NAME).unchanged
    after.done()


def test_a_slice_recording_another_dataset_records_this_ones_matching_version() -> None:
    slice_ = a_slice(2)
    # The slice was published, unchanged since, to another dataset under the same version number.
    elsewhere = pointer("1", digest=content_digest(slice_)).model_copy(
        update={"dataset_id": "orderbot_old-XyZ9876543", "dataset_name": "orderbot_old"}
    )
    moved = a_slice(2, published=elsewhere)
    held = listed([encode_example(s) for s in reversed(slice_.scenarios)])
    account = Account().existing().versions(1).examples(held, version="1")

    plan = plan_publish(account.clients, moved, NAME)

    assert (plan.unchanged, plan.refills_draft) == (False, False)
    assert plan.existing_version is not None
    assert plan.existing_version.dataset_id == DATASET_ID
    assert publish(account.clients, moved, plan, **_NO_SLEEP) == plan.existing_version
    account.done()


def test_a_newest_version_holding_other_examples_is_refused_naming_it() -> None:
    slice_ = a_slice(2)
    # Another size: refused from the version list alone, with no read of its examples.
    resized = Account().existing().versions(1, 2, count=3)
    with pytest.raises(DatasetNameConflict, match="newest version 2 holds other examples"):
        plan_publish(resized.clients, slice_, NAME)
    resized.done()

    # One of the slice's examples, and one the codec can't read.
    unreadable = _documents("ORD-0000", "ORD-0001")
    unreadable[1]["surprise"] = 1
    odd = Account().existing().versions(1).examples(unreadable, version="1")
    with pytest.raises(DatasetNameConflict, match="holds other examples"):
        plan_publish(odd.clients, slice_, NAME)
    odd.done()

    # A slice that records another dataset's version is refused naming that dataset.
    elsewhere = pointer("4").model_copy(
        update={"dataset_id": "orderbot_old-XyZ9876543", "dataset_name": "orderbot_old"}
    )
    moved = a_slice(2, published=elsewhere)
    other = Account().existing().versions(1).examples(_documents("CLM-1", "CLM-2"), version="1")
    with pytest.raises(DatasetNameConflict) as refused:
        plan_publish(other.clients, moved, NAME)
    assert "which records version 4 of orderbot_old (orderbot_old-XyZ9876543)" in str(refused.value)
    other.done()


def test_a_create_wait_failure_names_the_new_dataset() -> None:
    slice_ = a_slice()
    account = Account().no_datasets().create().error("get_dataset", "ThrottlingException", 429)
    plan = plan_publish(account.clients, slice_, NAME)

    with pytest.raises(
        DatasetPublishError, match="was created but holds no version yet"
    ) as refused:
        publish(account.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP)
    assert DATASET_ID in str(refused.value)


@pytest.mark.parametrize(
    ("code", "status", "message", "named"),
    [
        ("ValidationException", 400, "", "rejected AddDatasetExamples"),
        # The error AgentCore was seen to answer an oversized add with.
        ("AuthorizerConfigurationException", 500, "Request Too Long", "too large"),
    ],
)
def test_a_rejected_add_after_clearing_the_draft_is_repaired_by_publishing_the_slice_again(
    code: str, status: int, message: str, named: str
) -> None:
    small = a_slice(2)
    version_1 = pointer("1", digest=content_digest(small))
    # A rebuilt slice that AgentCore rejects after the draft holding version 1 was cleared.
    grown = a_slice(3, published=version_1)
    account = Account().existing().versions(1)
    account.examples([{"exampleId": "old-0"}, {"exampleId": "old-1"}]).delete(2)
    account.get("ACTIVE", count=0).error("add_dataset_examples", code, status, message)
    plan = plan_publish(account.clients, grown, NAME)

    with pytest.raises(DatasetPublishError, match="draft may now differ") as refused:
        publish(account.clients, grown, plan, clock=_Clock(), **_NO_SLEEP)
    assert named in str(refused.value)
    account.done()

    # The slice rebuilt as it was is unchanged since version 1, but the draft is now empty, so
    # publishing it again refills the draft. No version call is queued: one would fail the stub.
    again = a_slice(2, published=version_1)
    retry = Account().existing(draft="MODIFIED", count=0).versions(1).examples([])
    retry.add(2).get("ACTIVE", count=2)
    plan = plan_publish(retry.clients, again, NAME)
    assert (plan.unchanged, plan.refills_draft) == (False, True)

    assert publish(retry.clients, again, plan, clock=_Clock(), **_NO_SLEEP) == version_1
    retry.done()


@pytest.mark.parametrize(
    ("status", "draft", "count", "listed"),
    [
        ("ACTIVE", "MODIFIED", 2, (1,)),
        ("ACTIVE", "UNMODIFIED", 1, (1,)),
        ("ACTIVE", "MODIFIED", 0, (1,)),
        # The draft status is AgentCore's only while the dataset is ACTIVE.
        ("UPDATE_FAILED", "UNMODIFIED", 2, (1,)),
    ],
    ids=["modified", "short", "emptied", "not-active"],
)
def test_an_unchanged_slice_over_a_draft_that_differs_refills_it_without_a_new_version(
    status: str, draft: str, count: int, listed: tuple[int, ...]
) -> None:
    slice_ = a_slice(2, published=pointer("1", digest=content_digest(a_slice(2))))
    account = Account().existing(status=status, draft=draft, count=count).versions(*listed)
    account.examples([{"exampleId": f"old-{i}"} for i in range(count)])
    if count:
        account.delete(count).get("ACTIVE", count=0)
    # No version call is queued, so creating a version would fail the stub.
    account.add(2).get("ACTIVE", count=2)

    plan = plan_publish(account.clients, slice_, NAME)

    assert (plan.unchanged, plan.refills_draft) == (False, True)
    assert publish(account.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP) == slice_.published
    account.done()


def test_a_slice_whose_recorded_version_was_deleted_is_published_as_a_new_version() -> None:
    slice_ = a_slice(2, published=pointer("1", digest=content_digest(a_slice(2))))
    account = Account().existing().versions(2).examples(_documents("CLM-1", "CLM-2"), version="2")

    plan = plan_publish(account.clients, slice_, NAME)

    assert (plan.creates_dataset, plan.unchanged, plan.refills_draft) == (False, False, False)
    assert (plan.existing_version, plan.differing_newest) == (None, "2")
    account.done()


def test_an_unchanged_slice_of_an_older_version_is_published_as_a_new_version() -> None:
    # The slice is unchanged since version 1, but someone published other examples as version 2.
    slice_ = a_slice(2, published=pointer("1", digest=content_digest(a_slice(2))))
    account = Account().existing().versions(2, 1)
    account.examples(_documents("CLM-1", "CLM-2"), version="2")
    account.examples([{"exampleId": "other-0"}, {"exampleId": "other-1"}])
    account.delete(2).get("ACTIVE", count=0).add(2).get("ACTIVE", count=2)
    account.version("3").get("ACTIVE").versions(3, 2, 1)

    plan = plan_publish(account.clients, slice_, NAME)

    # Not a draft to refill: the draft matches version 2, which is not this slice's.
    assert (plan.unchanged, plan.refills_draft, plan.existing_version) == (False, False, None)
    assert plan.differing_newest == "2"
    published = publish(account.clients, slice_, plan, clock=_Clock(), **_NO_SLEEP)
    assert published.version == "3"
    assert published.content_digest == content_digest(slice_)
    account.done()


def test_a_new_version_interrupted_before_the_slice_recorded_it_is_picked_up_not_repeated() -> None:
    grown = a_slice(3, published=pointer("1", digest=content_digest(a_slice(2))))
    first = Account().existing().versions(1)
    first.examples([{"exampleId": "old-0"}, {"exampleId": "old-1"}])
    first.delete(2).get("ACTIVE", count=0).add(3).get("ACTIVE", count=3)
    first.version("2").get("ACTIVE", draft="MODIFIED", count=3)
    plan = plan_publish(first.clients, grown, NAME)
    # Ctrl-C while waiting for version 2: AgentCore holds it, the slice still records version 1.
    with pytest.raises(Interrupted, match="may now hold a new version"):
        publish(first.clients, grown, plan, clock=_Clock(), sleep=_interrupted)
    first.done()

    # Version 2 lists the slice's examples in another order. Nothing else is queued, so a write,
    # such as a third version of the same examples, would fail the stub.
    held = listed([encode_example(s) for s in reversed(grown.scenarios)])
    retry = Account().existing(count=3).versions(2, 1, count=3).examples(held, version="2")
    plan = plan_publish(retry.clients, grown, NAME)
    found = plan.existing_version
    assert found is not None
    assert (found.dataset_id, found.version, found.content_digest) == (
        DATASET_ID,
        "2",
        content_digest(grown),
    )
    assert plan.differing_newest is None
    assert publish(retry.clients, grown, plan, **_NO_SLEEP) == found
    retry.done()

    # A newest version of another size is not read: the slice is published as a new version.
    resized = Account().existing(count=4).versions(2, 1, count=4)
    assert plan_publish(resized.clients, grown, NAME).differing_newest == "2"
    resized.done()
