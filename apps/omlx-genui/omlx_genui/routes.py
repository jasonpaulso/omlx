# SPDX-License-Identifier: Apache-2.0
"""Browser routes for the GenUI dashboard.

The package reaches oMLX only through the WebUIHost callbacks and the HTTP
API, so it does not import omlx.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

from .agent import REQUEST_TIMEOUT, Agent
from .events import Event, EventBus
from .store import Store, db_path
from .tools import TOOLS


@dataclass(frozen=True)
class GenUIHost:
    """Server callbacks used by the GenUI routes."""

    require_admin: Callable[[Request], Awaitable[bool]]
    is_admin: Callable[[Request], bool]
    base_path: Callable[[], Path]
    asgi_app: Callable[[], object]
    api_key: Callable[[], str | None]


router = APIRouter(prefix="/ui", tags=["genui"])
static_dir = Path(__file__).parent / "static"
bus = EventBus()
_host: GenUIHost | None = None
_store: Store | None = None
_runs: dict[str, asyncio.Task] = {}


class MessageRequest(BaseModel):
    content: str = Field(min_length=1)
    model: str | None = None


def set_host(host: GenUIHost) -> None:
    """Connect the routes to the running server."""
    global _host, _store
    _host = host
    _store = None
    _runs.clear()


async def require_admin(request: Request) -> bool:
    """Apply the host admin dependency to a route."""
    return await _host.require_admin(request)


def get_store() -> Store:
    global _store
    if _store is None:
        _store = Store(db_path(_host.base_path()))
    return _store


@router.get("", include_in_schema=False)
async def ui_redirect():
    return RedirectResponse(url="/ui/", status_code=307)


@router.get("/", include_in_schema=False)
async def index(request: Request):
    if not _host.is_admin(request):
        return RedirectResponse(url="/admin", status_code=302)
    return FileResponse(static_dir / "index.html")


@router.get("/static/{path:path}")
async def static_file(path: str):
    """Serve the built frontend assets."""
    file_path = (static_dir / path).resolve()
    if not file_path.is_relative_to(static_dir.resolve()) or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(file_path)


@router.get("/api/events")
async def events(is_admin: bool = Depends(require_admin)):
    """Server-sent event stream for agent runs, tasks and view updates."""
    return StreamingResponse(
        bus.stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/api/conversations")
async def list_conversations(is_admin: bool = Depends(require_admin)):
    return {"conversations": get_store().list_conversations()}


@router.post("/api/conversations")
async def create_conversation(is_admin: bool = Depends(require_admin)):
    return get_store().create_conversation("New chat")


def _client() -> httpx.AsyncClient:
    key = _host.api_key()
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=_host.asgi_app()),
        base_url="http://omlx.internal",
        headers={"Authorization": f"Bearer {key}"} if key else {},
        timeout=REQUEST_TIMEOUT,
    )


@router.get("/api/tools")
async def list_tools(is_admin: bool = Depends(require_admin)):
    return {
        "tools": [
            {"name": tool.name, "description": tool.description, "risk": tool.risk}
            for tool in TOOLS
        ]
    }


@router.get("/api/conversations/{conversation_id}/messages")
async def list_messages(
    conversation_id: str, is_admin: bool = Depends(require_admin)
):
    store = get_store()
    if store.get_conversation(conversation_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {
        "messages": store.list_messages(conversation_id),
        "running": conversation_id in _runs,
    }


@router.post("/api/conversations/{conversation_id}/messages", status_code=202)
async def send_message(
    conversation_id: str,
    body: MessageRequest,
    is_admin: bool = Depends(require_admin),
):
    """Add a user message and start the agent on it in the background."""
    store = get_store()
    if store.get_conversation(conversation_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if conversation_id in _runs:
        raise HTTPException(status_code=409, detail="The assistant is still working")
    message_id = store.add_message(conversation_id, "user", body.content)
    bus.publish(
        Event(
            "message",
            {
                "conversation_id": conversation_id,
                "id": message_id,
                "role": "user",
                "content": body.content,
                "tool_calls": None,
                "tool_call_id": None,
            },
        )
    )
    task = asyncio.create_task(
        Agent(store, bus, _client).run(conversation_id, body.model)
    )
    _runs[conversation_id] = task
    task.add_done_callback(lambda _: _runs.pop(conversation_id, None))
    return {"conversation_id": conversation_id}


@router.post("/api/conversations/{conversation_id}/cancel")
async def cancel_run(conversation_id: str, is_admin: bool = Depends(require_admin)):
    task = _runs.get(conversation_id)
    if task is None:
        raise HTTPException(status_code=404, detail="No run in progress")
    task.cancel()
    return {"cancelled": True}
