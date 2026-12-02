# SPDX-License-Identifier: Apache-2.0
import sqlite3

import pytest
from omlx_genui.store import SCHEMA_VERSION, Store, db_path


def test_database_lives_under_base_path(tmp_path, store):
    assert db_path(tmp_path) == tmp_path / "genui" / "genui.db"
    assert db_path(tmp_path).is_file()


def test_reopen_keeps_data(tmp_path):
    first = Store(db_path(tmp_path))
    conversation = first.create_conversation("Hello")
    first.close()

    second = Store(db_path(tmp_path))
    assert [c["id"] for c in second.list_conversations()] == [conversation["id"]]
    second.close()


def test_newer_schema_is_refused(tmp_path):
    Store(db_path(tmp_path)).close()
    db = sqlite3.connect(db_path(tmp_path))
    db.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
    db.close()
    with pytest.raises(RuntimeError, match="newer"):
        Store(db_path(tmp_path))


def test_messages_round_trip_with_tool_calls(store):
    conversation = store.create_conversation("Tools")
    calls = [{"id": "c1", "function": {"name": "models.list", "arguments": "{}"}}]
    store.add_message(conversation["id"], "user", "what is loaded?")
    store.add_message(conversation["id"], "assistant", None, tool_calls=calls)
    store.add_message(conversation["id"], "tool", "[]", tool_call_id="c1")

    messages = store.list_messages(conversation["id"])
    assert [m["role"] for m in messages] == ["user", "assistant", "tool"]
    assert messages[1]["tool_calls"] == calls
    assert messages[2]["tool_call_id"] == "c1"


def test_adding_a_message_moves_conversation_to_top(store):
    old = store.create_conversation("old")
    new = store.create_conversation("new")
    store.add_message(old["id"], "user", "bump")
    assert store.list_conversations()[0]["id"] == old["id"]
    assert store.list_conversations()[1]["id"] == new["id"]


def test_profile_upsert(store):
    store.set_profile("workloads", ["coding"])
    store.set_profile("workloads", ["coding", "chat"])
    assert store.get_profile() == {"workloads": ["coding", "chat"]}


def test_views_are_versioned_and_revertable(store):
    saved = store.save_view(None, "Throughput", {"blocks": [1]})
    assert saved["version"] == 1
    updated = store.save_view(saved["id"], "Throughput", {"blocks": [1, 2]})
    assert updated["version"] == 2

    assert store.get_view(saved["id"])["spec"] == {"blocks": [1, 2]}
    assert store.get_view(saved["id"], version=1)["spec"] == {"blocks": [1]}
    assert store.get_view("missing") is None
    assert [v["current_version"] for v in store.list_views()] == [2]


def test_audit_records_calls(store):
    store.record_audit("models.unload", {"id": "m"}, "unloaded", "write", "user")
    row = store._db.execute("SELECT tool, confirmed_by FROM audit").fetchone()
    assert tuple(row) == ("models.unload", "user")


def test_runs_track_status_and_interrupted_runs_are_closed_on_reopen(tmp_path):
    first = Store(db_path(tmp_path))
    conversation = first.create_conversation("Runs")
    done = first.start_run(conversation["id"])
    first.finish_run(done, "finished")
    first.start_run(conversation["id"])
    first.close()

    second = Store(db_path(tmp_path))
    rows = second._db.execute("SELECT status FROM runs ORDER BY started_at").fetchall()
    assert [row["status"] for row in rows] == ["finished", "interrupted"]
    second.close()
