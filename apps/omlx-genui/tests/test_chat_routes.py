# SPDX-License-Identifier: Apache-2.0
"""The conversation routes, mounted on a minimal app with a scripted oMLX."""

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from omlx_genui import routes
from omlx_genui.routes import GenUIHost


async def allow(request) -> bool:
    return True


@pytest.fixture
def chat(monkeypatch, tmp_path, fake):
    host = GenUIHost(
        require_admin=allow,
        is_admin=lambda request: True,
        base_path=lambda: tmp_path,
        asgi_app=lambda: fake.app,
        api_key=lambda: "main-key",
    )
    monkeypatch.setattr(routes, "_host", host)
    monkeypatch.setattr(routes, "_store", None)
    monkeypatch.setattr(routes, "_runs", {})
    app = FastAPI()
    app.include_router(routes.router)
    with TestClient(app) as client:
        yield client
    if routes._store is not None:
        routes._store.close()


def wait_until_idle(client, conversation_id):
    for _ in range(200):
        data = client.get(f"/ui/api/conversations/{conversation_id}/messages").json()
        if not data["running"]:
            return data["messages"]
        asyncio.run(asyncio.sleep(0.02))
    raise AssertionError("run did not finish")


def test_message_runs_the_agent_and_stores_the_answer(chat, fake):
    fake.reply(tool_calls=[fake.call("device_info")])
    fake.reply("You have an M4 Max.")
    conversation = chat.post("/ui/api/conversations").json()["id"]

    resp = chat.post(
        f"/ui/api/conversations/{conversation}/messages", json={"content": "hi"}
    )
    assert resp.status_code == 202

    messages = wait_until_idle(chat, conversation)
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[-1]["content"] == "You have an M4 Max."


def test_agent_calls_omlx_with_the_main_api_key(chat, fake):
    fake.reply("ok")
    conversation = chat.post("/ui/api/conversations").json()["id"]
    chat.post(f"/ui/api/conversations/{conversation}/messages", json={"content": "x"})
    wait_until_idle(chat, conversation)
    assert fake.auth_headers == ["Bearer main-key"]


def test_unknown_conversation_is_404(chat):
    assert chat.get("/ui/api/conversations/nope/messages").status_code == 404
    resp = chat.post("/ui/api/conversations/nope/messages", json={"content": "x"})
    assert resp.status_code == 404


def test_empty_message_is_rejected(chat):
    conversation = chat.post("/ui/api/conversations").json()["id"]
    resp = chat.post(
        f"/ui/api/conversations/{conversation}/messages", json={"content": ""}
    )
    assert resp.status_code == 422


def test_cancel_without_a_run_is_404(chat):
    conversation = chat.post("/ui/api/conversations").json()["id"]
    assert chat.post(f"/ui/api/conversations/{conversation}/cancel").status_code == 404


def test_tool_list_is_exposed(chat):
    names = {t["name"] for t in chat.get("/ui/api/tools").json()["tools"]}
    assert {"models_list", "server_status", "logs_tail"} <= names
