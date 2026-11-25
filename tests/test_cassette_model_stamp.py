# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""A cassette entry remembers the model that produced it, and refuses to replay for another.

Entry keys hash request content only, so a recording replayed under a different model id or
decoding config used to hand that model the old model's answers. Entries recorded before they
carried a model still replay, so existing cassettes keep working.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from calibrated_agent_evaluation.execute import (
    Cassette,
    CassetteError,
    CassetteJudgeModel,
    CassetteModelMismatch,
    Mode,
    model_stamp,
)
from calibrated_agent_evaluation.execute.cassette import fingerprint

_REQUEST = {"system": "s", "user": "u"}


def test_a_hit_recorded_under_another_model_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    sonnet = model_stamp("bedrock/claude-sonnet", {"temperature": 0.0})
    Cassette(path, mode=Mode.AUTO).record("fp", _REQUEST, {"x": 1}, model=sonnet)

    reloaded = Cassette(path, mode=Mode.REPLAY)
    assert reloaded.lookup("fp", model=sonnet) == {"x": 1}
    with pytest.raises(CassetteModelMismatch, match="claude-haiku"):
        reloaded.lookup("fp", model=model_stamp("bedrock/claude-haiku", {"temperature": 0.0}))
    with pytest.raises(CassetteModelMismatch, match="temperature=1.0"):
        reloaded.lookup("fp", model=model_stamp("bedrock/claude-sonnet", {"temperature": 1.0}))


def test_an_entry_recorded_without_a_model_still_replays(tmp_path: Path) -> None:
    path = tmp_path / "legacy.json"
    path.write_text(
        json.dumps(
            {"version": 1, "entries": [{"fingerprint": "fp", "request": {}, "response": {"x": 2}}]}
        ),
        encoding="utf-8",
    )
    cassette = Cassette(path, mode=Mode.REPLAY)
    assert cassette.lookup("fp", model=model_stamp("any/model")) == {"x": 2}


def test_recording_into_an_old_cassette_leaves_its_entries_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "legacy.json"
    old = {"fingerprint": "fp", "request": {}, "response": {"x": 2}}
    path.write_text(json.dumps({"version": 1, "entries": [old]}), encoding="utf-8")

    Cassette(path, mode=Mode.AUTO).record("fp2", {}, {"y": 3}, model=model_stamp("m"))

    entries = {e["fingerprint"]: e for e in json.loads(path.read_text())["entries"]}
    assert entries["fp"] == old
    assert entries["fp2"]["model"] == {"id": "m", "config": {}}


def _entries(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["entries"]


def test_recording_a_second_model_on_one_prompt_keeps_the_first(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    sonnet = model_stamp("bedrock/claude-sonnet", {"temperature": 0.0})
    haiku = model_stamp("bedrock/claude-haiku", {"temperature": 0.0})
    recorder = Cassette(path, mode=Mode.RECORD)

    recorder.record("fp", _REQUEST, {"x": "sonnet"}, model=sonnet)
    recorder.record("fp", _REQUEST, {"x": "haiku"}, model=haiku)

    assert [(e["fingerprint"], e["model"]["id"]) for e in _entries(path)] == [
        ("fp", "bedrock/claude-sonnet"),
        ("fp", "bedrock/claude-haiku"),
    ]
    reloaded = Cassette(path, mode=Mode.REPLAY)
    assert reloaded.lookup("fp", model=sonnet) == {"x": "sonnet"}
    assert reloaded.lookup("fp", model=haiku) == {"x": "haiku"}
    # A third model still has no answer of its own, and the refusal names both recorded ones.
    with pytest.raises(CassetteModelMismatch) as refused:
        reloaded.lookup("fp", model=model_stamp("bedrock/claude-opus"))
    assert "claude-sonnet" in str(refused.value)
    assert "claude-haiku" in str(refused.value)
    assert "claude-opus" in str(refused.value)


def test_recording_one_model_again_replaces_its_own_answer_and_an_unstamped_one(
    tmp_path: Path,
) -> None:
    path = tmp_path / "c.json"
    old = {"fingerprint": "fp", "request": {}, "response": {"x": "before stamps"}}
    path.write_text(json.dumps({"version": 1, "entries": [old]}), encoding="utf-8")
    sonnet = model_stamp("bedrock/claude-sonnet")
    recorder = Cassette(path, mode=Mode.RECORD)

    recorder.record("fp", {}, {"x": "first"}, model=sonnet)
    recorder.record("fp", {}, {"x": "second"}, model=sonnet)

    # The entry from before stamps may be this model's own, so the recording takes its place.
    assert [(e["response"], e["model"]) for e in _entries(path)] == [
        ({"x": "second"}, {"id": "bedrock/claude-sonnet", "config": {}})
    ]


def test_a_run_naming_no_model_is_refused_where_two_models_answered_one_prompt(
    tmp_path: Path,
) -> None:
    path = tmp_path / "c.json"
    recorder = Cassette(path, mode=Mode.RECORD)
    recorder.record("fp", _REQUEST, {"x": "a"}, model=model_stamp("model-a"))
    recorder.record("fp", _REQUEST, {"x": "b"}, model=model_stamp("model-b"))

    with pytest.raises(CassetteModelMismatch) as refused:
        Cassette(path, mode=Mode.REPLAY).lookup("fp")

    assert "'model-a'" in str(refused.value)
    assert "'model-b'" in str(refused.value)
    assert "names no model" in str(refused.value)


def test_a_cassette_written_before_entries_were_keyed_by_model_replays_unchanged(
    tmp_path: Path,
) -> None:
    # One entry per fingerprint, stamped or not, as every committed cassette holds them.
    path = tmp_path / "c.json"
    stamped = {"id": "m", "config": {}}
    entries = [
        {"fingerprint": "fp1", "request": {}, "response": {"x": 1}, "model": stamped},
        {"fingerprint": "fp2", "request": {}, "response": {"x": 2}},
    ]
    path.write_text(json.dumps({"version": 1, "entries": entries}), encoding="utf-8")
    before = path.read_bytes()

    cassette = Cassette(path, mode=Mode.REPLAY)

    assert cassette.lookup("fp1", model=model_stamp("m")) == {"x": 1}
    assert cassette.lookup("fp2", model=model_stamp("any/model")) == {"x": 2}
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("config", "problem"),
    [
        ({"client": object()}, "TypeError: Object of type object is not JSON serializable"),
        ({"temperature": float("nan")}, "ValueError"),
        ({"stop": {("a", "b"): 1}}, "TypeError: keys must be"),
    ],
    ids=["an-object", "nan", "a-tuple-key"],
)
def test_a_model_stamp_refuses_a_config_that_is_not_json(
    config: dict[str, Any], problem: str
) -> None:
    # Recorded as text, an object would carry a memory address that no later process matches.
    with pytest.raises(CassetteError) as refused:
        model_stamp("m", config)

    message = str(refused.value)
    assert f"a cassette entry cannot record the model's config ({problem}" in message
    assert "configure the model with plain JSON data under string keys" in message


def test_the_strands_cassette_refuses_a_config_that_is_not_json_before_the_call(
    tmp_path: Path,
) -> None:
    pytest.importorskip("strands")
    import asyncio

    from _detector_fakes import ScriptedModel
    from calibrated_agent_evaluation.execute.strands_cassette_model import CassetteModel

    path = tmp_path / "strands.json"
    inner = ScriptedModel(["never sent"], config={"model_id": "a", "client": object()})
    prompt = [{"role": "user", "content": [{"text": "name the failure"}]}]

    async def drain() -> list[Any]:
        stream = CassetteModel(inner, Cassette(path, mode=Mode.AUTO)).stream(prompt, None, None)
        return [event async for event in stream]

    with pytest.raises(CassetteError, match="cannot record the model's config"):
        asyncio.run(drain())
    assert inner.calls == []
    assert not path.exists()


def test_the_judge_cassette_refuses_a_verdict_recorded_by_another_model(tmp_path: Path) -> None:
    path = tmp_path / "judge.json"
    schema = {"type": "object"}
    request = {"system": "sys", "user": "usr", "schema": schema, "via": "response_schema"}
    Cassette(path, mode=Mode.AUTO).record(
        fingerprint(request),
        request,
        {"fields": {"verdict": "PASS"}, "via": "response_schema"},
        model=model_stamp("bedrock/haiku"),
    )

    same = CassetteJudgeModel(Cassette(path, mode=Mode.REPLAY), model_id="bedrock/haiku")
    reply = same.generate_structured(system="sys", user="usr", schema=schema)
    assert reply.fields == {"verdict": "PASS"}

    other = CassetteJudgeModel(Cassette(path, mode=Mode.REPLAY), model_id="bedrock/sonnet")
    with pytest.raises(CassetteModelMismatch):
        other.generate_structured(system="sys", user="usr", schema=schema)


def test_the_strands_cassette_refuses_a_stream_recorded_by_another_model(tmp_path: Path) -> None:
    pytest.importorskip("strands")
    import asyncio

    from calibrated_agent_evaluation.execute.strands_cassette_model import (
        CassetteModel,
        DeferredModel,
    )

    def never() -> Any:
        raise AssertionError("a replay must not build the live model")

    path = tmp_path / "strands.json"
    request = {"messages": [], "tool_specs": None, "system_prompt": "be brief"}
    Cassette(path, mode=Mode.AUTO).record(
        fingerprint(request),
        request,
        {"events": [{"messageStop": {"stopReason": "end_turn"}}]},
        model=model_stamp("model-a", {"temperature": 0.0}),
    )

    async def drain(model_id: str) -> list[Any]:
        inner = DeferredModel(never, {"model_id": model_id, "temperature": 0.0})
        model = CassetteModel(inner, Cassette(path, mode=Mode.REPLAY))
        return [event async for event in model.stream([], None, "be brief")]

    assert asyncio.run(drain("model-a")) == [{"messageStop": {"stopReason": "end_turn"}}]
    with pytest.raises(CassetteModelMismatch, match="model-b"):
        asyncio.run(drain("model-b"))


def test_the_strands_cassette_records_a_second_model_beside_the_first(tmp_path: Path) -> None:
    pytest.importorskip("strands")
    import asyncio

    from _detector_fakes import ScriptedModel
    from calibrated_agent_evaluation.execute.strands_cassette_model import CassetteModel

    path = tmp_path / "strands.json"
    prompt = [{"role": "user", "content": [{"text": "name the failure"}]}]

    async def drain(model: ScriptedModel, mode: Mode) -> list[Any]:
        stream = CassetteModel(model, Cassette(path, mode=mode)).stream(prompt, None, None)
        return [event async for event in stream]

    first = asyncio.run(drain(ScriptedModel(["from a"], config={"model_id": "a"}), Mode.RECORD))
    second = asyncio.run(drain(ScriptedModel(["from b"], config={"model_id": "b"}), Mode.RECORD))

    assert [entry["model"]["id"] for entry in _entries(path)] == ["a", "b"]
    # Unscripted, so a replay that reached either model would fail.
    assert asyncio.run(drain(ScriptedModel([], config={"model_id": "a"}), Mode.REPLAY)) == first
    assert asyncio.run(drain(ScriptedModel([], config={"model_id": "b"}), Mode.REPLAY)) == second
    assert first != second
