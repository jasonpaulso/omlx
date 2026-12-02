# SPDX-License-Identifier: Apache-2.0
"""HTTP contract for the GenUI pages mounted by the server."""

import pytest
from fastapi.testclient import TestClient
from omlx_genui import routes

from omlx import server
from omlx.admin import auth
from omlx.admin import routes as admin_routes
from omlx.settings import GlobalSettings

MAIN_KEY = "main-key-1234"


@pytest.fixture
def client(monkeypatch, tmp_path):
    settings = GlobalSettings(base_path=tmp_path)
    settings.server.host = "127.0.0.1"
    settings.auth.api_key = MAIN_KEY
    monkeypatch.setattr(server._server_state, "global_settings", settings)
    monkeypatch.setattr(server._server_state, "api_key", MAIN_KEY)
    monkeypatch.setattr(server._server_state, "bind_host", "127.0.0.1")
    monkeypatch.setattr(auth, "_get_global_settings", lambda: settings)
    monkeypatch.setattr(admin_routes, "_get_global_settings", lambda: settings)
    monkeypatch.setattr(admin_routes, "_get_server_state", lambda: server._server_state)
    monkeypatch.setattr(routes, "_store", None)
    yield TestClient(server.app, follow_redirects=False)
    if routes._store is not None:
        routes._store.close()


def _login(client):
    resp = client.post("/admin/api/login", json={"api_key": MAIN_KEY})
    assert resp.status_code == 200


def test_classic_dashboard_stays_mounted_next_to_genui(client):
    _login(client)
    assert client.get("/ui/").status_code == 200
    assert client.get("/admin/dashboard").status_code == 200


def test_index_redirects_anonymous_visitors_to_login(client):
    resp = client.get("/ui/")
    assert resp.status_code == 302
    assert resp.headers["location"] == "/admin"


def test_index_serves_shell_after_login(client):
    _login(client)
    resp = client.get("/ui/")
    assert resp.status_code == 200
    assert "oMLX GenUI" in resp.text


def test_bare_ui_path_redirects_to_trailing_slash(client):
    assert client.get("/ui").headers["location"] == "/ui/"


def test_auto_login_can_land_on_genui(client):
    resp = client.get("/admin/auto-login", params={"key": MAIN_KEY, "redirect": "/ui/"})
    assert resp.status_code == 302
    assert resp.headers["location"] == "/ui/"


def test_auto_login_still_rejects_other_paths(client):
    resp = client.get(
        "/admin/auto-login", params={"key": MAIN_KEY, "redirect": "/uievil"}
    )
    assert resp.status_code == 400


def test_api_requires_admin(client):
    assert client.get("/ui/api/conversations").status_code in (401, 403)


def test_conversations_persist_under_base_path(client, tmp_path):
    _login(client)
    created = client.post("/ui/api/conversations").json()
    listed = client.get("/ui/api/conversations").json()["conversations"]
    assert [c["id"] for c in listed] == [created["id"]]
    assert (tmp_path / "genui" / "genui.db").is_file()


def test_static_rejects_path_traversal(client):
    resp = client.get("/ui/static/../routes.py")
    assert resp.status_code == 404
    assert client.get("/ui/static/%2e%2e/routes.py").status_code == 404
    assert client.get("/ui/static/index.html").status_code == 200


async def test_agent_client_is_accepted_by_the_real_admin_auth(client):
    async with routes._client() as agent_client:
        resp = await agent_client.get("/admin/api/device-info")
    assert resp.status_code not in (401, 403)
