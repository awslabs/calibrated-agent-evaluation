# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""``calibrated-agent-evaluation dataset answers`` and ``build`` on the seeded fixture corpus."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from _helpers import load_corpus_labels, load_corpus_trace
from calibrated_agent_evaluation.backends.local import LocalBackend
from calibrated_agent_evaluation.cli import main
from calibrated_agent_evaluation.cli.dispatch import EXIT_OK
from calibrated_agent_evaluation.scenarios.slicefile import read_slice, write_slice
from calibrated_agent_evaluation.scenarios.types import DatasetSlice, PublishedVersion
from calibrated_agent_evaluation.schema.types import Label
from cli_store_helpers import trace

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
CORPUS = ("ORD-1001", "ORD-1002", "CLM-4471", "CLM-4473", "CLM-4475", "CLM-4477")
ANSWER_KEY = FIXTURES / "labels" / "answer-key.json"
ORACLE = FIXTURES / "expected" / "datasets" / "slice.json"


@pytest.fixture(autouse=True)
def _no_env_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CALIBRATED_AGENT_EVALUATION_LOCAL_ROOT", raising=False)


@pytest.fixture
def corpus_root(tmp_path: Path) -> Path:
    """A local store holding the whole fixture corpus and its gold labels."""
    root = tmp_path / "store"
    with LocalBackend(root=root) as backend:
        for trace_id in CORPUS:
            backend.put_trace(load_corpus_trace(trace_id))
        for label in load_corpus_labels():
            backend.put_score(label)
    return root


def _dataset(root: Path, *argv: str) -> int:
    return main(["--root", str(root), "dataset", *argv])


def test_starter_key_lists_trace_level_failure_modes_only(corpus_root, tmp_path, capsys):
    out = tmp_path / "key.json"

    assert _dataset(corpus_root, "answers", "--out", str(out)) == EXIT_OK

    key = json.loads(out.read_text())
    assert list(key["by_failure_mode"]) == [
        "dropped_material_fact",
        "trusted_broken_policy_tool",
        "vacancy_threshold_margin_mishandled",
    ]
    assert all(
        entry == {"assertions": [], "expected_trajectory": []}
        for entry in key["by_failure_mode"].values()
    )
    assert key["by_trace"] == {}
    # misread_amount is only ever a span-level FAIL (CLM-4475's trace-level label is PASS).
    assert "misread_amount" not in key["by_failure_mode"]
    assert "Wrote an answer key for 3 failure mode(s)" in capsys.readouterr().out


def test_build_from_the_corpus_matches_the_oracle_slice(corpus_root, tmp_path, capsys):
    out = tmp_path / "slice.json"

    code = _dataset(corpus_root, "build", "--answers", str(ANSWER_KEY), "--out", str(out))

    assert code == EXIT_OK
    assert read_slice(out) == DatasetSlice.model_validate(json.loads(ORACLE.read_text()))
    ord_1001 = next(s for s in read_slice(out).scenarios if s.scenario_id == "ORD-1001")
    assert ord_1001.form == "predefined"
    gold = next(lb for lb in load_corpus_labels() if lb.trace_id == "ORD-1001")
    assert ord_1001.turns[0].input == load_corpus_trace("ORD-1001").input
    assert json.loads(ord_1001.turns[0].expected_response or "") == gold.expected
    printed = capsys.readouterr().out
    assert "Built 4 scenario(s)" in printed
    assert "2 with assertions, 2 with an expected tool order" in printed
    assert f"fill in their failure modes in {ANSWER_KEY}" in printed


def test_build_summary_reports_counts_and_left_out_traces(corpus_root, tmp_path, capsys):
    out = tmp_path / "slice.json"

    assert _dataset(corpus_root, "build", "--out", str(out)) == EXIT_OK

    printed = capsys.readouterr().out
    assert "0 with assertions, 0 with an expected tool order" in printed
    assert "4 scenario(s) have no assertions" in printed
    assert "calibrated-agent-evaluation dataset answers" in printed
    assert "Left out" not in printed


def test_build_summary_names_traces_it_left_out(corpus_root, tmp_path, capsys):
    with LocalBackend(root=corpus_root) as backend:
        backend.put_score(
            Label(
                trace_id="ORD-1001",
                span_id=None,
                kind="human",
                outcome="PASS",
                critique="A second reviewer thinks the refund was fine.",
                rater_id="second-reviewer",
            )
        )

    assert _dataset(corpus_root, "build", "--out", str(tmp_path / "s.json")) == EXIT_OK

    printed = capsys.readouterr().out
    assert "Built 3 scenario(s)" in printed
    assert "Left out 1 trace(s): 1 because their raters disagree on PASS or FAIL" in printed
    assert "ORD-1001" in printed


def test_failure_mode_filter_limits_scope(corpus_root, tmp_path):
    key_out, slice_out = tmp_path / "key.json", tmp_path / "slice.json"
    mode = "trusted_broken_policy_tool"

    assert _dataset(corpus_root, "answers", "--failure-mode", mode, "--out", str(key_out)) == 0
    assert _dataset(corpus_root, "build", "--failure-mode", mode, "--out", str(slice_out)) == 0

    assert list(json.loads(key_out.read_text())["by_failure_mode"]) == [mode]
    assert [s.scenario_id for s in read_slice(slice_out).scenarios] == ["CLM-4473", "ORD-1001"]


def test_filter_with_no_matching_failures_is_refused(corpus_root, tmp_path, capsys):
    out = tmp_path / "none.json"

    code = _dataset(corpus_root, "build", "--failure-mode", "misread_amount", "--out", str(out))

    assert code != EXIT_OK
    err = capsys.readouterr().err
    assert "'misread_amount'" in err
    assert "check the mode name" in err
    # Every stored trace is named with the reason it was left out: the four agreed FAILs carry
    # other modes (misread_amount is only ever span-level), and the other two are PASS.
    assert "Left out 6 trace(s):" in err
    assert "4 because no FAIL label on them names that failure mode (" in err
    assert "2 because their raters' newest trace-level labels are PASS (" in err
    assert all(trace_id in err for trace_id in CORPUS)
    assert not out.exists()


@pytest.mark.parametrize("action", ["answers", "build"])
def test_build_refuses_when_no_failure_is_in_scope(tmp_path, capsys, action):
    root = tmp_path / "store"
    with LocalBackend(root=root) as backend:
        backend.put_trace(trace("ORD-OK"))
        backend.put_trace(trace("ORD-NEW"))
        backend.put_score(
            Label(trace_id="ORD-OK", span_id=None, kind="human", outcome="PASS", critique="fine")
        )

    assert _dataset(root, action, "--out", str(tmp_path / "out.json")) != EXIT_OK

    err = capsys.readouterr().err
    assert "nothing to build" in err
    assert "on 2 stored trace(s)" in err
    assert "Left out 2 trace(s):" in err
    assert "1 because their raters' newest trace-level labels are PASS (ORD-OK)" in err
    assert "1 because they have no trace-level human label (ORD-NEW)" in err
    assert not (tmp_path / "out.json").exists()


@pytest.mark.parametrize("action", ["answers", "build"])
def test_a_trace_with_nothing_to_build_is_named_under_the_trace_flag(
    corpus_root, tmp_path, capsys, action
):
    out = tmp_path / "out.json"

    assert _dataset(corpus_root, action, "--trace", "ORD-1002", "--out", str(out)) != EXIT_OK

    err = capsys.readouterr().err
    assert "on trace 'ORD-1002' is agreed by every rater" in err
    assert "stored trace(s)" not in err
    assert "1 because their raters' newest trace-level labels are PASS (ORD-1002)" in err
    assert not out.exists()


def test_an_answer_key_with_no_failure_mode_names_the_fails_that_carry_none(tmp_path, capsys):
    root = tmp_path / "store"
    with LocalBackend(root=root) as backend:
        backend.put_trace(trace("ORD-BAD"))
        backend.put_score(
            Label(trace_id="ORD-BAD", span_id=None, kind="human", outcome="FAIL", critique="wrong")
        )

    assert _dataset(root, "answers", "--out", str(tmp_path / "key.json")) != EXIT_OK

    assert "1 because their FAIL labels name no failure mode" in capsys.readouterr().err
    assert not (tmp_path / "key.json").exists()


@pytest.mark.parametrize(
    ("content", "named"),
    [('{"by_failure_mode": {}, "by_mode": {}}', "by_mode"), ('{"by_failure_mode": ', "line 1")],
)
def test_malformed_answer_keys_are_refused(corpus_root, tmp_path, capsys, content, named):
    key = tmp_path / "key.json"
    key.write_text(content)

    code = _dataset(corpus_root, "build", "--answers", str(key), "--out", str(tmp_path / "s.json"))

    assert code != EXIT_OK
    err = capsys.readouterr().err
    assert named in err
    assert str(key) in err


def test_existing_output_is_kept_unless_forced(corpus_root, tmp_path, capsys):
    out = tmp_path / "slice.json"
    out.write_text("keep me")

    assert _dataset(corpus_root, "answers", "--out", str(out)) != EXIT_OK
    assert _dataset(corpus_root, "build", "--out", str(out)) != EXIT_OK
    assert "already exists" in capsys.readouterr().err
    assert out.read_text() == "keep me"

    # A non-slice file is not silently replaced by `build --force` either...
    assert _dataset(corpus_root, "build", "--out", str(out), "--force") != EXIT_OK
    assert out.read_text() == "keep me"
    # ...but `answers --force` replaces it.
    assert _dataset(corpus_root, "answers", "--out", str(out), "--force") == EXIT_OK
    assert "by_failure_mode" in json.loads(out.read_text())


def test_rebuild_keeps_the_published_pointer(corpus_root, tmp_path):
    out = tmp_path / "slice.json"
    assert _dataset(corpus_root, "build", "--out", str(out)) == EXIT_OK
    pointer = PublishedVersion(
        dataset_arn="arn:aws:bedrock-agentcore:us-west-2:111122223333:dataset/orderbot-AbCdEf1234",
        dataset_id="orderbot-AbCdEf1234",
        dataset_name="orderbot_regressions",
        version="1",
        region="us-west-2",
        content_digest="0" * 64,
        published_at="2026-10-27T19:00:00Z",
    )
    published = read_slice(out).model_copy(update={"published": pointer})
    write_slice(out, published, force=True)

    code = _dataset(
        corpus_root, "build", "--answers", str(ANSWER_KEY), "--out", str(out), "--force"
    )

    assert code == EXIT_OK
    rebuilt = read_slice(out)
    assert rebuilt.published == pointer
    assert sum(1 for s in rebuilt.scenarios if s.assertions) == 2


@pytest.mark.parametrize(
    ("argv", "named"),
    [
        (["build", "--out", "s.json", "--yes"], "--yes"),
        (["answers", "--out", "k.json", "--answers", "k2.json"], "--answers"),
        (["build"], "--out"),
    ],
)
def test_flags_an_action_does_not_take_are_refused(corpus_root, capsys, argv, named):
    assert _dataset(corpus_root, *argv) != EXIT_OK
    assert named in capsys.readouterr().err


def test_offline_commands_run_without_the_agentcore_extra(corpus_root, tmp_path, monkeypatch):
    for module in ("boto3", "botocore", "bedrock_agentcore"):
        monkeypatch.setitem(sys.modules, module, None)

    assert _dataset(corpus_root, "answers", "--out", str(tmp_path / "k.json")) == EXIT_OK
    assert _dataset(corpus_root, "build", "--out", str(tmp_path / "s.json")) == EXIT_OK


def test_trace_flag_builds_only_that_trace(corpus_root, tmp_path):
    out = tmp_path / "slice.json"

    assert _dataset(corpus_root, "build", "--trace", "ORD-1001", "--out", str(out)) == EXIT_OK

    assert [s.scenario_id for s in read_slice(out).scenarios] == ["ORD-1001"]


@pytest.fixture
def two_frame_root(corpus_root: Path) -> Path:
    """The corpus, all production-representative, and one labeled failure in the discovery frame."""
    with LocalBackend(root=corpus_root) as backend:
        backend.put_trace(trace("ORD-DISC", frame="discovery"))
        backend.put_score(
            Label(
                trace_id="ORD-DISC",
                span_id=None,
                kind="human",
                outcome="FAIL",
                critique="Refunded an order outside the return window.",
                failure_mode="refund_outside_window",
            )
        )
    return corpus_root


def test_build_with_frame_reads_only_that_frames_traces(two_frame_root, tmp_path, capsys):
    discovery, production = tmp_path / "discovery.json", tmp_path / "production.json"

    assert _dataset(two_frame_root, "build", "--frame", "discovery", "--out", str(discovery)) == 0
    discovery_summary = capsys.readouterr().out
    argv = ["build", "--frame", "production-representative", "--out", str(production)]
    assert _dataset(two_frame_root, *argv) == EXIT_OK

    assert [s.scenario_id for s in read_slice(discovery).scenarios] == ["ORD-DISC"]
    built = [s.scenario_id for s in read_slice(production).scenarios]
    assert "ORD-DISC" not in built
    assert len(built) == 4
    assert "on 1 stored trace(s) in the discovery frame" in discovery_summary


def test_answers_with_frame_lists_only_that_frames_failure_modes(two_frame_root, tmp_path):
    out = tmp_path / "key.json"

    assert _dataset(two_frame_root, "answers", "--frame", "discovery", "--out", str(out)) == 0

    assert list(json.loads(out.read_text())["by_failure_mode"]) == ["refund_outside_window"]


@pytest.mark.parametrize("action", ["answers", "build"])
def test_a_frame_with_nothing_to_build_is_named_in_the_refusal(
    corpus_root, tmp_path, capsys, action
):
    out = tmp_path / "out.json"

    assert _dataset(corpus_root, action, "--frame", "discovery", "--out", str(out)) != EXIT_OK

    assert "on 0 stored trace(s) in the discovery frame" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("action", ["answers", "build"])
def test_a_trace_outside_the_frame_is_refused_naming_its_frame(
    two_frame_root, tmp_path, capsys, action
):
    out = tmp_path / "out.json"
    argv = [action, "--trace", "ORD-DISC", "--frame", "production-representative"]

    assert _dataset(two_frame_root, *argv, "--out", str(out)) != EXIT_OK

    err = capsys.readouterr().err
    assert (
        "trace 'ORD-DISC' is in the discovery frame, not the production-representative frame "
        "--frame names, so there is nothing to read; drop --frame, or pass --frame discovery"
    ) in err
    assert "label failures" not in err
    assert not out.exists()

    # In its own frame the trace is read as --trace alone reads it.
    argv = [action, "--trace", "ORD-DISC", "--frame", "discovery", "--out", str(out)]
    assert _dataset(two_frame_root, *argv) == EXIT_OK


def test_frame_is_refused_by_the_actions_that_read_no_store(capsys):
    argv = ["dataset", "publish", "s.json", "--name", "n1", "--frame", "discovery"]

    assert main(argv) != EXIT_OK

    assert "does not take --frame" in capsys.readouterr().err


# --- publish and pull, against a stubbed AgentCore account -----------------------------------


@pytest.fixture
def aws(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Route the CLI's AWS clients to a stubbed account, recording the profile and region."""
    from agentcore_dataset_stubs import Account

    for var in ("AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-aws-config"))
    asked: dict[str, object] = {}
    holder: dict[str, Account] = {}

    def from_profile(cls, *, region=None, profile=None, handlers=(), **_kw):
        asked.update(region=region, profile=profile)
        account = holder.get("account") or Account(region=region)
        holder["account"] = account
        return account.clients

    monkeypatch.setattr(
        "calibrated_agent_evaluation.agentcore.session.AwsClients.from_profile",
        classmethod(from_profile),
    )

    class Handle:
        def __init__(self) -> None:
            self.asked = asked

        def account(self, region: str | None = "us-west-2") -> Account:
            holder["account"] = Account(region=region)
            return holder["account"]

    return Handle()


@pytest.fixture
def slice_file(tmp_path: Path) -> Path:
    from agentcore_dataset_stubs import a_slice

    path = tmp_path / "slice.json"
    write_slice(path, a_slice(2))
    return path


def test_plan_without_yes_writes_nothing(aws, slice_file, capsys):
    account = aws.account()
    account.no_datasets()
    before = slice_file.read_text()

    code = main(
        [
            "dataset",
            "publish",
            str(slice_file),
            "--name",
            "orderbot_regressions",
            "--region",
            "us-west-2",
        ]
    )

    assert code == EXIT_OK
    out = capsys.readouterr().out
    assert "creates a new dataset 'orderbot_regressions'" in out
    assert "dataset: orderbot_regressions in us-west-2" in out
    assert "scenarios: 2 (1 with assertions, 2 with an expected tool order)" in out
    assert "Nothing was written" in out
    assert slice_file.read_text() == before
    account.done()


def test_a_plan_after_the_newest_version_was_deleted_names_no_version_aws_would_skip(
    aws, tmp_path, capsys
):
    from agentcore_dataset_stubs import a_slice, pointer

    # Versions 1 and 2 were published and version 2 deleted: AgentCore lists only version 1 and
    # numbers the next one 3, so highest-plus-one would name a version it never creates.
    path = tmp_path / "slice.json"
    write_slice(path, a_slice(3, published=pointer("1")))
    account = aws.account()
    account.existing().versions(1)

    argv = ["dataset", "publish", str(path), "--name", "orderbot_regressions"]
    assert main([*argv, "--region", "us-west-2"]) == EXIT_OK

    out = capsys.readouterr().out
    assert "creates a new version of dataset 'orderbot_regressions'" in out
    assert "version 2" not in out
    assert "Nothing was written" in out
    account.done()


def test_an_unchanged_slice_is_reported_unchanged_only_while_the_draft_matches_its_version(
    aws, tmp_path, capsys
):
    from agentcore_dataset_stubs import a_slice, pointer
    from calibrated_agent_evaluation.agentcore.datasets_codec import content_digest

    path = tmp_path / "slice.json"
    write_slice(path, a_slice(2, published=pointer("1", digest=content_digest(a_slice(2)))))
    before = path.read_text()
    argv = ["dataset", "publish", str(path), "--name", "orderbot_regressions"]
    argv += ["--region", "us-west-2"]

    matching = aws.account()
    matching.existing().versions(1)
    assert main(argv) == EXIT_OK
    out = capsys.readouterr().out
    assert "unchanged since version 1" in out
    assert "draft still matches it, so nothing was written" in out
    matching.done()

    # A publish that stopped part way left the draft empty: the plan refills it.
    emptied = aws.account()
    emptied.existing(draft="MODIFIED", count=0).versions(1)
    assert main(argv) == EXIT_OK
    out = capsys.readouterr().out
    assert "refills the draft of dataset 'orderbot_regressions'" in out
    assert "no longer matches version 1" in out
    assert "no new version is created" in out
    assert "unchanged since version 1 of" not in out
    assert "Nothing was written" in out
    emptied.done()

    refill = aws.account()
    refill.existing(draft="MODIFIED", count=0).versions(1).examples([])
    refill.add(2).get("ACTIVE", count=2)  # no version call queued: one would fail the stub
    assert main([*argv, "--yes"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "Refilled the draft of dataset orderbot_regressions" in out
    assert "so no new version was created" in out
    assert path.read_text() == before
    refill.done()


def test_a_slice_of_an_older_version_is_published_as_a_new_version_saying_the_newest_differs(
    aws, tmp_path, capsys
):
    from agentcore_dataset_stubs import DATASET_ID, a_slice, listed, pointer, scenario
    from calibrated_agent_evaluation.agentcore.datasets_codec import content_digest, encode_example

    # The slice is unchanged since version 1, and version 2 holds other examples.
    path = tmp_path / "slice.json"
    write_slice(path, a_slice(2, published=pointer("1", digest=content_digest(a_slice(2)))))
    other = listed([encode_example(scenario(i)) for i in ("CLM-1", "CLM-2")])
    argv = ["dataset", "publish", str(path), "--name", "orderbot_regressions"]
    argv += ["--region", "us-west-2"]

    planned = aws.account()
    planned.existing().versions(2, 1).examples(other, version="2")
    assert main(argv) == EXIT_OK
    out = capsys.readouterr().out
    assert (
        f"creates a new version of dataset 'orderbot_regressions' ({DATASET_ID}): the dataset's "
        "newest version, 2, differs from version 1, which this slice records, and holds other "
        "examples than the slice" in out
    )
    assert "refills" not in out
    planned.done()

    published = aws.account()
    published.existing().versions(2, 1).examples(other, version="2")
    published.examples([{"exampleId": "other-0"}])
    published.delete(1).get("ACTIVE", count=0).add(2).get("ACTIVE", count=2)
    published.version("3").get("ACTIVE").versions(3, 2, 1)
    assert main([*argv, "--yes"]) == EXIT_OK
    assert "as version 3 of dataset orderbot_regressions" in capsys.readouterr().out
    recorded = read_slice(path).published
    assert recorded is not None
    assert recorded.version == "3"
    published.done()


def test_publish_with_yes_records_the_version_in_the_slice_file(aws, slice_file, capsys):
    account = aws.account()
    account.no_datasets().create().get("ACTIVE").version("1").get("ACTIVE").versions(1)

    argv = ["dataset", "publish", str(slice_file), "--name", "orderbot_regressions", "--yes"]
    assert main([*argv, "--region", "us-west-2"]) == EXIT_OK

    published = read_slice(slice_file).published
    assert published is not None
    assert (published.version, published.dataset_name) == ("1", "orderbot_regressions")
    assert "as version 1 of dataset orderbot_regressions" in capsys.readouterr().out
    account.done()


def test_publishing_again_records_a_version_that_already_holds_the_slice(aws, slice_file, capsys):
    from agentcore_dataset_stubs import listed
    from calibrated_agent_evaluation.agentcore.datasets_codec import encode_example

    # A publish stopped after AgentCore created version 1 and before the slice file recorded it.
    held = listed([encode_example(s) for s in reversed(read_slice(slice_file).scenarios)])
    before = slice_file.read_text()
    argv = ["dataset", "publish", str(slice_file), "--name", "orderbot_regressions"]
    argv += ["--region", "us-west-2"]

    planned = aws.account()
    planned.existing().versions(1).examples(held, version="1")
    assert main(argv) == EXIT_OK
    out = capsys.readouterr().out
    assert "records version 1 of dataset 'orderbot_regressions'" in out
    assert "nothing is written to AgentCore" in out
    assert "Nothing was written" in out
    assert slice_file.read_text() == before
    planned.done()

    # With --yes only the slice file is written: no AgentCore write is queued.
    recorded = aws.account()
    recorded.existing().versions(1).examples(held, version="1")
    assert main([*argv, "--yes"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "already held" in out
    assert "so no new version was created" in out
    published = read_slice(slice_file).published
    assert published is not None
    assert (published.version, published.dataset_name) == ("1", "orderbot_regressions")
    recorded.done()


def test_profile_and_region_flags_choose_the_account(aws, slice_file, capsys):
    aws.account(region="eu-west-1").no_datasets()

    argv = [
        "dataset",
        "publish",
        str(slice_file),
        "--name",
        "n1",
        "--profile",
        "evals",
        "--region",
        "eu-west-1",
    ]
    assert main(argv) == EXIT_OK

    assert aws.asked == {"region": "eu-west-1", "profile": "evals"}
    assert "in eu-west-1" in capsys.readouterr().out


def test_missing_region_is_refused_not_defaulted(aws, slice_file, tmp_path, capsys):
    aws.account(region=None)

    publish_code = main(["dataset", "publish", str(slice_file), "--name", "n1"])
    pull_code = main(
        [
            "dataset",
            "pull",
            "--dataset-id",
            "d",
            "--version",
            "1",
            "--out",
            str(tmp_path / "p.json"),
        ]
    )

    assert publish_code != EXIT_OK
    assert pull_code != EXIT_OK
    err = capsys.readouterr().err
    # botocore reads AWS_DEFAULT_REGION; AWS_REGION would be ignored.
    assert err.count("pass --region or set AWS_DEFAULT_REGION") == 2
    assert "AWS_REGION " not in err
    assert not (tmp_path / "p.json").exists()


@pytest.mark.parametrize(
    ("code", "status", "named"),
    [
        ("AccessDeniedException", 403, "bedrock-agentcore:ListDatasets"),
        ("ThrottlingException", 429, "throttled"),
    ],
)
def test_aws_failures_are_typed_errors_without_tracebacks(
    aws, slice_file, capsys, code, status, named
):
    aws.account().error("list_datasets", code, status, "nope")

    assert (
        main(["dataset", "publish", str(slice_file), "--name", "n1", "--region", "us-west-2"]) == 1
    )

    err = capsys.readouterr().err
    assert named in err
    assert "Traceback" not in err


def test_an_unreachable_endpoint_on_the_first_write_is_a_typed_error(
    monkeypatch, slice_file, capsys
):
    from botocore.exceptions import EndpointConnectionError

    from agentcore_dataset_stubs import Account

    account = Account(fail={"CreateDataset": EndpointConnectionError(endpoint_url="https://x")})
    account.no_datasets().create()
    monkeypatch.setattr(
        "calibrated_agent_evaluation.agentcore.session.AwsClients.from_profile",
        classmethod(lambda cls, **_kw: account.clients),
    )

    argv = ["dataset", "publish", str(slice_file), "--name", "n1", "--yes", "--region", "us-west-2"]
    assert main(argv) == 1

    err = capsys.readouterr().err
    assert "CreateDataset could not reach AgentCore" in err
    assert "Traceback" not in err
    assert read_slice(slice_file).published is None


def test_publish_and_pull_without_the_extra_print_the_install_command(
    slice_file, tmp_path, monkeypatch, capsys
):
    import calibrated_agent_evaluation.agentcore as agentcore

    for module in ("boto3", "botocore", "bedrock_agentcore"):
        monkeypatch.setitem(sys.modules, module, None)
    for name in ("AwsClients", "dataset_guard", "plan_publish", "publish", "pull"):
        monkeypatch.delitem(vars(agentcore), name, raising=False)
    monkeypatch.delitem(
        sys.modules, "calibrated_agent_evaluation.agentcore.datasets", raising=False
    )
    monkeypatch.delitem(sys.modules, "calibrated_agent_evaluation.agentcore.session", raising=False)

    assert main(["dataset", "publish", str(slice_file), "--name", "n1"]) == 1
    pull_argv = [
        "dataset",
        "pull",
        "--dataset-id",
        "d",
        "--version",
        "1",
        "--out",
        str(tmp_path / "p.json"),
    ]
    assert main(pull_argv) == 1

    err = capsys.readouterr().err
    assert err.count("agentcore") >= 2
    assert "Traceback" not in err


@pytest.mark.parametrize("version", ["DRAFT", "1.0"])
def test_only_published_versions_can_be_pulled(aws, tmp_path, capsys, version):
    account = aws.account()  # nothing queued: any call would fail the stub

    argv = [
        "dataset",
        "pull",
        "--dataset-id",
        "d",
        "--version",
        version,
        "--out",
        str(tmp_path / "p.json"),
    ]
    assert main([*argv, "--region", "us-west-2"]) == 1

    assert "only published versions" in capsys.readouterr().err
    account.done()


def test_a_publish_that_cannot_record_its_version_names_it(aws, slice_file, monkeypatch, capsys):
    from calibrated_agent_evaluation.scenarios.errors import ScenarioError

    account = aws.account()
    account.no_datasets().create().get("ACTIVE").version("1").get("ACTIVE").versions(1)

    def refuse_write(*_args, **_kwargs):
        raise ScenarioError("cannot write the slice file: read-only file system")

    monkeypatch.setattr("calibrated_agent_evaluation.scenarios.slicefile.write_slice", refuse_write)
    argv = ["dataset", "publish", str(slice_file), "--name", "orderbot_regressions", "--yes"]

    assert main([*argv, "--region", "us-west-2"]) == 1

    err = capsys.readouterr().err
    assert "published version 1 of orderbot_regressions" in err
    assert "arn:aws:bedrock-agentcore:us-west-2:111122223333:dataset/" in err
    assert "pull that version" in err
    assert read_slice(slice_file).published is None


# --- Ctrl-C during publish --------------------------------------------------------------------


# The stub takes only a queued call, so each builder queues the interrupted call's answer too; the
# interrupt comes before the stub answers it, as Ctrl-C cuts off a call in flight.


def _stopped_before_any_write():
    from agentcore_dataset_stubs import Account

    return Account(fail={"ListDatasets": KeyboardInterrupt()}).no_datasets(), None


def _stopped_sending_create_dataset():
    from agentcore_dataset_stubs import Account

    return Account(fail={"CreateDataset": KeyboardInterrupt()}).no_datasets().create(), None


def _stopped_waiting_for_the_new_dataset():
    from agentcore_dataset_stubs import Account

    account = Account(fail={"GetDataset": KeyboardInterrupt()})
    return account.no_datasets().create().get("ACTIVE", count=3), None


def _stopped_changing_the_draft():
    from agentcore_dataset_stubs import Account, pointer

    account = Account(fail={"AddDatasetExamples": KeyboardInterrupt()})
    return account.existing().versions(1).examples([]).add(3), pointer("1")


def _stopped_creating_the_version():
    from agentcore_dataset_stubs import Account

    account = Account(fail={"CreateDatasetVersion": KeyboardInterrupt()})
    return account.no_datasets().create().get("ACTIVE", count=3).version("1"), None


@pytest.mark.parametrize(
    ("stopped", "held"),
    [
        (_stopped_before_any_write, "nothing was written to AgentCore or {slice}; publish again"),
        (
            _stopped_sending_create_dataset,
            "AgentCore may now hold a new dataset 'orderbot_regressions' with no version yet; "
            "publish again to finish (the same --name picks it up)",
        ),
        (
            _stopped_waiting_for_the_new_dataset,
            "dataset 'orderbot_regressions' (orderbot_regressions-AbCdEf1234) was created but "
            "holds no version yet; publish again to finish (the same --name picks it up)",
        ),
        (
            _stopped_changing_the_draft,
            "dataset 'orderbot_regressions' (orderbot_regressions-AbCdEf1234)'s draft may now "
            "differ from the slice, and its published versions are unchanged; publish again to "
            "finish",
        ),
        (
            _stopped_creating_the_version,
            "dataset 'orderbot_regressions' (orderbot_regressions-AbCdEf1234) may now hold a new "
            "version of the slice's examples that the slice file does not record; publish again "
            "to finish",
        ),
    ],
    ids=["plan", "create-dataset", "dataset-wait", "draft", "create-version"],
)
def test_ctrl_c_during_publish_exits_without_a_traceback_naming_what_aws_holds(
    monkeypatch, tmp_path, capsys, stopped, held
):
    from agentcore_dataset_stubs import a_slice
    from calibrated_agent_evaluation.cli.dispatch import EXIT_INTERRUPTED

    account, recorded = stopped()
    path = tmp_path / "slice.json"
    write_slice(path, a_slice(3, published=recorded))
    monkeypatch.setattr(
        "calibrated_agent_evaluation.agentcore.session.AwsClients.from_profile",
        classmethod(lambda cls, **_kw: account.clients),
    )
    argv = ["dataset", "publish", str(path), "--name", "orderbot_regressions", "--yes"]

    assert main([*argv, "--region", "us-west-2"]) == EXIT_INTERRUPTED

    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert err.splitlines() == [
        "calibrated-agent-evaluation dataset: interrupted (Ctrl-C) before it finished; "
        + held.format(slice=path)
    ]
    assert read_slice(path).published == recorded


def test_ctrl_c_while_recording_the_new_version_names_it(aws, slice_file, monkeypatch, capsys):
    from calibrated_agent_evaluation.cli.dispatch import EXIT_INTERRUPTED

    account = aws.account()
    account.no_datasets().create().get("ACTIVE").version("1").get("ACTIVE").versions(1)

    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("calibrated_agent_evaluation.scenarios.slicefile.write_slice", interrupted)
    argv = ["dataset", "publish", str(slice_file), "--name", "orderbot_regressions", "--yes"]

    assert main([*argv, "--region", "us-west-2"]) == EXIT_INTERRUPTED

    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert err.splitlines() == [
        "calibrated-agent-evaluation dataset: interrupted (Ctrl-C) before it finished; AgentCore "
        "holds version 1 of dataset 'orderbot_regressions' (orderbot_regressions-AbCdEf1234), "
        f"which {slice_file} may not record yet; publish again to finish"
    ]
    account.done()
