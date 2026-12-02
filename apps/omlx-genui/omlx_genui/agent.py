# SPDX-License-Identifier: Apache-2.0
"""The agent loop: a local model calls tools until it has an answer."""

import asyncio
import json
import logging
from collections.abc import Callable

import httpx

from .events import Event, EventBus
from .store import Store
from .tools import TOOLS, TOOLS_BY_NAME, ToolError, get_json, render

logger = logging.getLogger(__name__)

MAX_STEPS = 8
REQUEST_TIMEOUT = 600.0

SYSTEM_PROMPT = """\
You are the built-in assistant of oMLX, a local LLM inference server for Apple \
silicon. You help the user understand and operate their oMLX instance: which \
models are available and loaded, how the server is performing, and which models \
to download next.

Use the tools to look things up instead of guessing. Tools are read-only for now: \
if the user asks you to change something, explain what you would change and tell \
them this assistant cannot do it yet. Keep answers short and concrete.

What you know about the user:
{profile}
"""


class AgentError(Exception):
    """The run cannot continue; the message is shown to the user."""


def _model_messages(store: Store, conversation_id: str, profile: dict) -> list[dict]:
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT.format(
                profile=json.dumps(profile) if profile else "Nothing yet."
            ),
        }
    ]
    for row in store.list_messages(conversation_id):
        message = {"role": row["role"], "content": row["content"] or ""}
        if row["tool_calls"]:
            message["tool_calls"] = row["tool_calls"]
        if row["tool_call_id"]:
            message["tool_call_id"] = row["tool_call_id"]
        messages.append(message)
    return messages


async def resolve_model(
    client: httpx.AsyncClient, store: Store, requested: str | None
) -> str:
    """Pick the model that runs the agent: requested, then saved, then loaded."""
    if requested:
        return requested
    saved = store.get_profile().get("agent_model")
    if saved:
        return saved
    data = await get_json(client, "/admin/api/models")
    models = data["models"] if isinstance(data, dict) else data
    for model in models:
        if model.get("loaded") and model.get("model_type") == "llm":
            return model["id"]
    raise AgentError("No language model is loaded. Load a model, then try again.")


class Agent:
    """Runs one conversation turn at a time against the local oMLX server."""

    def __init__(
        self,
        store: Store,
        bus: EventBus,
        client_factory: Callable[[], httpx.AsyncClient],
    ) -> None:
        self._store = store
        self._bus = bus
        self._client_factory = client_factory

    async def run(self, conversation_id: str, requested_model: str | None) -> None:
        run_id = self._store.start_run(conversation_id)
        self._bus.publish(
            Event("run.started", {"run_id": run_id, "conversation_id": conversation_id})
        )
        status, error = "finished", None
        try:
            async with self._client_factory() as client:
                model = await resolve_model(client, self._store, requested_model)
                await self._loop(client, conversation_id, model)
        except AgentError as exc:
            status, error = "failed", str(exc)
        except httpx.HTTPError as exc:
            status, error = "failed", f"Request to the model failed: {exc}"
        except asyncio.CancelledError:
            self._finish(run_id, conversation_id, "cancelled", None)
            raise
        except Exception:
            logger.exception("genui run failed")
            status, error = "failed", "Unexpected error. See the server log."
        self._finish(run_id, conversation_id, status, error)

    def _finish(
        self, run_id: str, conversation_id: str, status: str, error: str | None
    ) -> None:
        self._store.finish_run(run_id, status)
        self._bus.publish(
            Event(
                "run.finished",
                {
                    "run_id": run_id,
                    "conversation_id": conversation_id,
                    "status": status,
                    "error": error,
                },
            )
        )

    async def _loop(
        self, client: httpx.AsyncClient, conversation_id: str, model: str
    ) -> None:
        profile = self._store.get_profile()
        specs = [tool.spec() for tool in TOOLS]
        for _ in range(MAX_STEPS):
            response = await client.post(
                "/v1/chat/completions",
                json={
                    "model": model,
                    "messages": _model_messages(self._store, conversation_id, profile),
                    "tools": specs,
                    "stream": False,
                },
                timeout=REQUEST_TIMEOUT,
            )
            if response.is_error:
                raise AgentError(
                    f"The model request failed ({response.status_code}): "
                    f"{response.text[:300]}"
                )
            message = response.json()["choices"][0]["message"]
            calls = message.get("tool_calls") or None
            self._add_message(
                conversation_id, "assistant", message.get("content"), calls
            )
            if not calls:
                return
            for call in calls:
                await self._run_tool(client, conversation_id, call)
        raise AgentError(f"Stopped after {MAX_STEPS} steps without a final answer.")

    async def _run_tool(
        self, client: httpx.AsyncClient, conversation_id: str, call: dict
    ) -> None:
        name = call["function"]["name"]
        tool = TOOLS_BY_NAME.get(name)
        args: dict = {}
        try:
            if tool is None:
                raise ToolError(f"Unknown tool {name!r}.")
            args = json.loads(call["function"].get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ToolError("Tool arguments must be a JSON object.")
            result = render(await tool.handler(client, args))
        except json.JSONDecodeError:
            result = "Error: the tool arguments were not valid JSON."
        except ToolError as exc:
            result = f"Error: {exc}"
        except KeyError as exc:
            result = f"Error: missing argument {exc}."
        self._store.record_audit(
            name, args, result[:200], tool.risk if tool else "unknown"
        )
        self._add_message(
            conversation_id, "tool", result, tool_call_id=call["id"]
        )

    def _add_message(
        self,
        conversation_id: str,
        role: str,
        content: str | None,
        tool_calls: list[dict] | None = None,
        tool_call_id: str | None = None,
    ) -> None:
        message_id = self._store.add_message(
            conversation_id, role, content, tool_calls, tool_call_id
        )
        self._bus.publish(
            Event(
                "message",
                {
                    "conversation_id": conversation_id,
                    "id": message_id,
                    "role": role,
                    "content": content,
                    "tool_calls": tool_calls,
                    "tool_call_id": tool_call_id,
                },
            )
        )
