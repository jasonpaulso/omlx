# SPDX-License-Identifier: Apache-2.0
import asyncio
import json

import pytest
from omlx_genui import agent as agent_module
from omlx_genui.agent import Agent, AgentError, resolve_model


def make_agent(store, bus, fake):
    return Agent(store, bus, fake.client)


@pytest.fixture
def conversation(store):
    conversation = store.create_conversation("t")
    store.add_message(conversation["id"], "user", "what is loaded?")
    return conversation["id"]


async def test_plain_answer_finishes_in_one_step(store, bus, fake, conversation):
    fake.reply("Nothing yet.")
    await make_agent(store, bus, fake).run(conversation, "qwen-8b")

    messages = store.list_messages(conversation)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] == "Nothing yet."


async def test_tool_call_result_is_fed_back_to_the_model(
    store, bus, fake, conversation
):
    fake.reply(tool_calls=[fake.call("models_list", '{"loaded_only": true}')])
    fake.reply("Qwen 8B is loaded.")
    await make_agent(store, bus, fake).run(conversation, "qwen-8b")

    roles = [m["role"] for m in store.list_messages(conversation)]
    assert roles == ["user", "assistant", "tool", "assistant"]
    second_request = fake.requests[1]["messages"]
    assert second_request[0]["role"] == "system"
    tool_message = second_request[-1]
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "call_1"
    assert json.loads(tool_message["content"])[0]["id"] == "qwen-8b"
    assert second_request[-2]["tool_calls"][0]["function"]["name"] == "models_list"
    assert fake.requests[0]["tools"]
    assert fake.requests[0]["model"] == "qwen-8b"


async def test_tool_calls_are_audited(store, bus, fake, conversation):
    fake.reply(tool_calls=[fake.call("device_info")])
    fake.reply("done")
    await make_agent(store, bus, fake).run(conversation, "qwen-8b")

    row = store._db.execute("SELECT tool, risk FROM audit").fetchone()
    assert tuple(row) == ("device_info", "read")


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ({"name": "no_such_tool", "arguments": "{}"}, "Unknown tool"),
        ({"name": "models_list", "arguments": "{not json"}, "not valid JSON"),
        ({"name": "models_list", "arguments": "[1]"}, "JSON object"),
        ({"name": "catalog_search", "arguments": "{}"}, "missing argument"),
        ({"name": "downloads_list", "arguments": "{}"}, "503"),
    ],
)
async def test_tool_failures_go_back_to_the_model(
    store, bus, fake, conversation, call, expected
):
    fake.reply(tool_calls=[{"id": "c9", "type": "function", "function": call}])
    fake.reply("sorry")
    await make_agent(store, bus, fake).run(conversation, "qwen-8b")

    tool_message = store.list_messages(conversation)[2]
    assert tool_message["role"] == "tool"
    assert tool_message["content"].startswith("Error:")
    assert expected in tool_message["content"]


async def test_step_limit_ends_a_looping_run(
    store, bus, fake, conversation, published, monkeypatch
):
    monkeypatch.setattr(agent_module, "MAX_STEPS", 3)
    for _ in range(3):
        fake.reply(tool_calls=[fake.call("device_info")])
    await make_agent(store, bus, fake).run(conversation, "qwen-8b")

    finished = [e for e in published if e.type == "run.finished"][0]
    assert finished.data["status"] == "failed"
    assert "3 steps" in finished.data["error"]


async def test_model_http_error_fails_the_run(store, bus, fake, conversation, published):
    await make_agent(store, bus, fake).run(conversation, "qwen-8b")

    finished = [e for e in published if e.type == "run.finished"][0]
    assert finished.data["status"] == "failed"
    assert "500" in finished.data["error"]


async def test_events_cover_the_whole_run(store, bus, fake, conversation, published):
    fake.reply(tool_calls=[fake.call("device_info")])
    fake.reply("done")
    await make_agent(store, bus, fake).run(conversation, "qwen-8b")

    assert [e.type for e in published] == [
        "run.started",
        "message",
        "message",
        "message",
        "run.finished",
    ]
    assert published[-1].data["status"] == "finished"


async def test_cancelling_marks_the_run_cancelled(
    store, bus, fake, conversation, published
):
    fake.hold = asyncio.Event()
    task = asyncio.create_task(make_agent(store, bus, fake).run(conversation, "m"))
    while not fake.auth_headers:
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert [e for e in published if e.type == "run.finished"][0].data[
        "status"
    ] == "cancelled"


class TestResolveModel:
    async def test_explicit_request_wins(self, store, fake):
        async with fake.client() as client:
            assert await resolve_model(client, store, "other") == "other"

    async def test_saved_profile_model_comes_next(self, store, fake):
        store.set_profile("agent_model", "saved")
        async with fake.client() as client:
            assert await resolve_model(client, store, None) == "saved"

    async def test_falls_back_to_a_loaded_language_model(self, store, fake):
        async with fake.client() as client:
            assert await resolve_model(client, store, None) == "qwen-8b"

    async def test_no_loaded_model_is_an_error(self, store, fake):
        fake.models[0]["loaded"] = False
        async with fake.client() as client:
            with pytest.raises(AgentError, match="No language model"):
                await resolve_model(client, store, None)


async def test_profile_is_part_of_the_system_prompt(store, bus, fake, conversation):
    store.set_profile("workloads", ["coding agents"])
    fake.reply("ok")
    await make_agent(store, bus, fake).run(conversation, "qwen-8b")

    assert "coding agents" in fake.requests[0]["messages"][0]["content"]
