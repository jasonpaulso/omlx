# SPDX-License-Identifier: Apache-2.0
import asyncio

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request
from omlx_genui.events import Event, EventBus
from omlx_genui.store import Store, db_path


@pytest.fixture
def store(tmp_path):
    store = Store(db_path(tmp_path))
    yield store
    store.close()


class FakeOMLX:
    """A scripted stand-in for the oMLX server's HTTP surface."""

    def __init__(self) -> None:
        self.completions: list[dict] = []
        self.requests: list[dict] = []
        self.auth_headers: list[str | None] = []
        self.hold: asyncio.Event | None = None
        self.models = [
            {
                "id": "qwen-8b",
                "display_name": "Qwen 8B",
                "loaded": True,
                "model_type": "llm",
                "pinned": True,
                "estimated_size_formatted": "5.0 GB",
                "settings_blob": {"huge": "x" * 5000},
            },
            {"id": "embed", "loaded": False, "model_type": "embedding"},
        ]
        self.app = self._build()

    def reply(self, content=None, tool_calls=None) -> None:
        message = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        self.completions.append({"choices": [{"message": message}]})

    def call(self, name: str, arguments: str = "{}", call_id: str = "call_1") -> dict:
        return {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://omlx.test"
        )

    def _build(self) -> FastAPI:
        app = FastAPI()

        @app.post("/v1/chat/completions")
        async def chat(request: Request):
            self.requests.append(await request.json())
            self.auth_headers.append(request.headers.get("authorization"))
            if self.hold is not None:
                await self.hold.wait()
            if not self.completions:
                raise HTTPException(status_code=500, detail="script exhausted")
            return self.completions.pop(0)

        @app.get("/admin/api/models")
        async def models():
            return {"models": self.models}

        @app.get("/admin/api/device-info")
        async def device():
            return {"chip": "M4 Max", "memory_gb": 64, "owner_hash": "secret"}

        @app.get("/admin/api/logs")
        async def logs(lines: int = 100, file: str | None = None):
            return {
                "logs": "\n".join(f"line {n}" for n in range(lines)),
                "total_lines": lines,
                "log_file": "server.log",
                "available_files": ["server.log"],
            }

        @app.get("/admin/api/hf/search")
        async def search(q: str = "", limit: int = 100, sort: str = "trending"):
            return {"models": [{"id": f"mlx/{q}-{n}"} for n in range(limit)]}

        @app.get("/admin/api/hf/tasks")
        async def tasks():
            raise HTTPException(status_code=503, detail="Downloader not initialized")

        return app


@pytest.fixture
def fake():
    return FakeOMLX()


@pytest.fixture
def bus():
    return EventBus()


@pytest.fixture
def published(bus):
    events: list[Event] = []
    original = bus.publish

    def record(event: Event) -> None:
        events.append(event)
        original(event)

    bus.publish = record
    return events
