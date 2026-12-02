# SPDX-License-Identifier: Apache-2.0
"""Browser routes for the GenUI dashboard.

The package reaches oMLX only through the WebUIHost callbacks and the HTTP
API, so it does not import omlx.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse

from .events import EventBus
from .store import Store, db_path


@dataclass(frozen=True)
class GenUIHost:
    """Server callbacks used by the GenUI routes."""

    require_admin: Callable[[Request], Awaitable[bool]]
    is_admin: Callable[[Request], bool]
    base_path: Callable[[], Path]


router = APIRouter(prefix="/ui", tags=["genui"])
static_dir = Path(__file__).parent / "static"
bus = EventBus()
_host: GenUIHost | None = None
_store: Store | None = None


def set_host(host: GenUIHost) -> None:
    """Connect the routes to the running server."""
    global _host, _store
    _host = host
    _store = None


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
