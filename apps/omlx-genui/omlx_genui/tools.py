# SPDX-License-Identifier: Apache-2.0
"""Read-only tools the agent can call. Each one wraps an oMLX HTTP route."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx

MAX_ITEMS = 12
MAX_STRING = 400
MAX_DEPTH = 4
MAX_RESULT_CHARS = 6000
MAX_LOG_LINES = 200

MODEL_FIELDS = (
    "id",
    "display_name",
    "loaded",
    "is_loading",
    "pinned",
    "is_default",
    "estimated_size_formatted",
    "model_type",
    "engine_type",
    "model_context_length",
    "source_repo_id",
)


class ToolError(Exception):
    """A tool failed in a way the model should read and react to."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    handler: Callable[[httpx.AsyncClient, dict], Awaitable[object]]
    parameters: dict = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    risk: str = "read"

    def spec(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def compact(value: object, depth: int = MAX_DEPTH) -> object:
    """Shrink a JSON value so a large API response fits in the model's context."""
    if isinstance(value, str):
        return value if len(value) <= MAX_STRING else value[:MAX_STRING] + "..."
    if depth == 0 and isinstance(value, dict | list):
        return "..."
    if isinstance(value, list):
        items = [compact(item, depth - 1) for item in value[:MAX_ITEMS]]
        if len(value) > MAX_ITEMS:
            items.append(f"... {len(value) - MAX_ITEMS} more")
        return items
    if isinstance(value, dict):
        return {key: compact(item, depth - 1) for key, item in value.items()}
    return value


def render(data: object) -> str:
    """Serialize tool output for the model, within the result size cap."""
    text = json.dumps(compact(data), default=str)
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[:MAX_RESULT_CHARS] + "... (truncated)"


async def get_json(client: httpx.AsyncClient, path: str, **params: object) -> object:
    response = await client.get(
        path, params={k: v for k, v in params.items() if v not in (None, "")}
    )
    if response.is_error:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise ToolError(f"{path} returned {response.status_code}: {detail}")
    return response.json()


def _pick(item: dict, keys: tuple[str, ...]) -> dict:
    return {key: item[key] for key in keys if key in item}


async def models_list(client: httpx.AsyncClient, args: dict) -> object:
    data = await get_json(client, "/admin/api/models")
    models = data["models"] if isinstance(data, dict) else data
    if args.get("loaded_only"):
        models = [m for m in models if m.get("loaded")]
    return [_pick(m, MODEL_FIELDS) for m in models]


async def server_status(client: httpx.AsyncClient, args: dict) -> object:
    return await get_json(client, "/api/status")


async def device_info(client: httpx.AsyncClient, args: dict) -> object:
    data = await get_json(client, "/admin/api/device-info")
    data.pop("owner_hash", None)
    return data


async def system_metrics(client: httpx.AsyncClient, args: dict) -> object:
    return await get_json(client, "/api/system-metrics")


async def serving_stats(client: httpx.AsyncClient, args: dict) -> object:
    return await get_json(
        client,
        "/admin/api/stats",
        scope=args.get("scope", "session"),
        model=args.get("model"),
    )


async def logs_tail(client: httpx.AsyncClient, args: dict) -> object:
    lines = min(int(args.get("lines", 50)), MAX_LOG_LINES)
    data = await get_json(client, "/admin/api/logs", lines=lines, file=args.get("file"))
    return {
        "log_file": data["log_file"],
        "available_files": data["available_files"],
        "logs": data["logs"][-MAX_RESULT_CHARS:],
    }


async def catalog_search(client: httpx.AsyncClient, args: dict) -> object:
    return await get_json(
        client,
        "/admin/api/hf/search",
        q=args["query"],
        sort=args.get("sort", "trending"),
        limit=min(int(args.get("limit", 8)), MAX_ITEMS),
    )


async def catalog_recommend(client: httpx.AsyncClient, args: dict) -> object:
    return await get_json(client, "/admin/api/hf/recommendations")


async def downloads_list(client: httpx.AsyncClient, args: dict) -> object:
    return await get_json(client, "/admin/api/hf/tasks")


TOOLS: tuple[Tool, ...] = (
    Tool(
        "models_list",
        "List the models oMLX can serve, with loaded, pinned and size information.",
        models_list,
        {
            "type": "object",
            "properties": {
                "loaded_only": {
                    "type": "boolean",
                    "description": "Only return models that are loaded in memory.",
                }
            },
        },
    ),
    Tool(
        "server_status",
        "Summarize server health: loaded models, memory use, request counts.",
        server_status,
    ),
    Tool(
        "device_info",
        "Describe this Mac: chip, GPU cores and total memory.",
        device_info,
    ),
    Tool(
        "system_metrics",
        "Live CPU, memory and GPU utilization of this Mac.",
        system_metrics,
    ),
    Tool(
        "serving_stats",
        "Token throughput and request statistics for the whole server or one model.",
        serving_stats,
        {
            "type": "object",
            "properties": {
                "scope": {"type": "string", "enum": ["session", "alltime"]},
                "model": {"type": "string", "description": "Model id to filter by."},
            },
        },
    ),
    Tool(
        "logs_tail",
        "Read the most recent server log lines.",
        logs_tail,
        {
            "type": "object",
            "properties": {
                "lines": {"type": "integer", "description": "Up to 200."},
                "file": {"type": "string", "description": "Log file name."},
            },
        },
    ),
    Tool(
        "catalog_search",
        "Search HuggingFace for MLX models to download.",
        catalog_search,
        {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "sort": {"type": "string", "enum": ["trending", "downloads", "likes"]},
                "limit": {"type": "integer", "description": "Up to 12."},
            },
            "required": ["query"],
        },
    ),
    Tool(
        "catalog_recommend",
        "Models that fit this Mac's memory, grouped by size.",
        catalog_recommend,
    ),
    Tool(
        "downloads_list",
        "List model downloads in progress, finished or failed.",
        downloads_list,
    ),
)

TOOLS_BY_NAME = {tool.name: tool for tool in TOOLS}
