# SPDX-License-Identifier: Apache-2.0
import json

import pytest
from omlx_genui import tools
from omlx_genui.tools import TOOLS, TOOLS_BY_NAME, ToolError, compact, render


def test_every_tool_is_read_only_with_a_valid_schema():
    assert len({tool.name for tool in TOOLS}) == len(TOOLS)
    for tool in TOOLS:
        assert tool.risk == "read"
        assert tool.spec()["function"]["parameters"]["type"] == "object"


def test_compact_limits_lists_strings_and_depth():
    assert compact(list(range(20)))[-1] == "... 8 more"
    assert compact("x" * 1000).endswith("...")
    assert len(compact("x" * 1000)) == tools.MAX_STRING + 3
    deep = {"a": {"b": {"c": {"d": {"e": 1}}}}}
    assert compact(deep) == {"a": {"b": {"c": {"d": "..."}}}}


def test_render_caps_total_size():
    text = render({"rows": ["y" * 300] * 11, "more": ["z" * 300] * 11})
    assert len(text) <= tools.MAX_RESULT_CHARS + len("... (truncated)")


async def test_models_list_projects_fields_and_filters(fake):
    async with fake.client() as client:
        everything = await TOOLS_BY_NAME["models_list"].handler(client, {})
        loaded = await TOOLS_BY_NAME["models_list"].handler(
            client, {"loaded_only": True}
        )
    assert [m["id"] for m in everything] == ["qwen-8b", "embed"]
    assert [m["id"] for m in loaded] == ["qwen-8b"]
    assert "settings_blob" not in everything[0]
    assert everything[0]["pinned"] is True


async def test_device_info_drops_owner_hash(fake):
    async with fake.client() as client:
        info = await TOOLS_BY_NAME["device_info"].handler(client, {})
    assert info == {"chip": "M4 Max", "memory_gb": 64}


async def test_logs_tail_caps_requested_lines(fake):
    async with fake.client() as client:
        result = await TOOLS_BY_NAME["logs_tail"].handler(client, {"lines": 5000})
    assert result["logs"].count("\n") + 1 == tools.MAX_LOG_LINES


async def test_catalog_search_caps_limit(fake):
    async with fake.client() as client:
        result = await TOOLS_BY_NAME["catalog_search"].handler(
            client, {"query": "qwen", "limit": 500}
        )
    assert len(result["models"]) == tools.MAX_ITEMS


async def test_http_errors_become_tool_errors(fake):
    async with fake.client() as client:
        with pytest.raises(ToolError, match="503.*Downloader not initialized"):
            await TOOLS_BY_NAME["downloads_list"].handler(client, {})


def test_render_is_json():
    assert json.loads(render({"ok": True})) == {"ok": True}
