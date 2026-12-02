# SPDX-License-Identifier: Apache-2.0
"""SQLite persistence for chats, onboarding profile, views and the audit log."""

import json
import sqlite3
import time
import uuid
from pathlib import Path

SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT,
    tool_calls TEXT,
    tool_call_id TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX messages_by_conversation ON messages(conversation_id, id);
CREATE TABLE runs (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    status TEXT NOT NULL,
    started_at REAL NOT NULL,
    finished_at REAL
);
CREATE TABLE tasks (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    omlx_task_id TEXT NOT NULL,
    conversation_id TEXT REFERENCES conversations(id) ON DELETE SET NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE profile (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE memory_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note TEXT NOT NULL,
    source_message_id INTEGER REFERENCES messages(id) ON DELETE SET NULL,
    created_at REAL NOT NULL
);
CREATE TABLE views (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    current_version INTEGER NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE view_versions (
    view_id TEXT NOT NULL REFERENCES views(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    spec TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (view_id, version)
);
CREATE TABLE audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool TEXT NOT NULL,
    args TEXT NOT NULL,
    result_summary TEXT NOT NULL,
    risk TEXT NOT NULL,
    confirmed_by TEXT,
    created_at REAL NOT NULL
);
"""


def db_path(base_path: Path) -> Path:
    return base_path / "genui" / "genui.db"


class Store:
    """Thin repository over one SQLite file."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._migrate()
        self.interrupt_stale_runs()

    def close(self) -> None:
        self._db.close()

    def _migrate(self) -> None:
        version = self._db.execute("PRAGMA user_version").fetchone()[0]
        if version == SCHEMA_VERSION:
            return
        if version != 0:
            raise RuntimeError(
                f"genui database schema {version} is newer than this build "
                f"({SCHEMA_VERSION})"
            )
        with self._db:
            for statement in SCHEMA.split(";"):
                if statement.strip():
                    self._db.execute(statement)
            self._db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def get_conversation(self, conversation_id: str) -> dict | None:
        row = self._db.execute(
            "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
            (conversation_id,),
        ).fetchone()
        return dict(row) if row else None

    def start_run(self, conversation_id: str) -> str:
        run_id = uuid.uuid4().hex
        with self._db:
            self._db.execute(
                "INSERT INTO runs (id, conversation_id, status, started_at) "
                "VALUES (?, ?, 'running', ?)",
                (run_id, conversation_id, time.time()),
            )
        return run_id

    def finish_run(self, run_id: str, status: str) -> None:
        with self._db:
            self._db.execute(
                "UPDATE runs SET status = ?, finished_at = ? WHERE id = ?",
                (status, time.time(), run_id),
            )

    def interrupt_stale_runs(self) -> None:
        with self._db:
            self._db.execute(
                "UPDATE runs SET status = 'interrupted', finished_at = ? "
                "WHERE status = 'running'",
                (time.time(),),
            )

    def create_conversation(self, title: str) -> dict:
        now = time.time()
        conversation_id = uuid.uuid4().hex
        with self._db:
            self._db.execute(
                "INSERT INTO conversations VALUES (?, ?, ?, ?)",
                (conversation_id, title, now, now),
            )
        return {"id": conversation_id, "title": title, "created_at": now}

    def list_conversations(self) -> list[dict]:
        rows = self._db.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "ORDER BY updated_at DESC"
        )
        return [dict(row) for row in rows]

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str | None,
        tool_calls: list[dict] | None = None,
        tool_call_id: str | None = None,
    ) -> int:
        now = time.time()
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO messages (conversation_id, role, content, tool_calls, "
                "tool_call_id, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    conversation_id,
                    role,
                    content,
                    json.dumps(tool_calls) if tool_calls else None,
                    tool_call_id,
                    now,
                ),
            )
            self._db.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        return cursor.lastrowid

    def list_messages(self, conversation_id: str) -> list[dict]:
        rows = self._db.execute(
            "SELECT id, role, content, tool_calls, tool_call_id, created_at "
            "FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        )
        messages = []
        for row in rows:
            message = dict(row)
            if message["tool_calls"]:
                message["tool_calls"] = json.loads(message["tool_calls"])
            messages.append(message)
        return messages

    def set_profile(self, key: str, value: object) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO profile VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE "
                "SET value = excluded.value, updated_at = excluded.updated_at",
                (key, json.dumps(value), time.time()),
            )

    def get_profile(self) -> dict:
        rows = self._db.execute("SELECT key, value FROM profile")
        return {row["key"]: json.loads(row["value"]) for row in rows}

    def save_view(self, view_id: str | None, title: str, spec: dict) -> dict:
        now = time.time()
        with self._db:
            if view_id is None:
                view_id = uuid.uuid4().hex
                version = 1
                self._db.execute(
                    "INSERT INTO views VALUES (?, ?, ?, ?, ?)",
                    (view_id, title, version, now, now),
                )
            else:
                version = (
                    self._db.execute(
                        "SELECT current_version FROM views WHERE id = ?", (view_id,)
                    ).fetchone()[0]
                    + 1
                )
                self._db.execute(
                    "UPDATE views SET title = ?, current_version = ?, updated_at = ? "
                    "WHERE id = ?",
                    (title, version, now, view_id),
                )
            self._db.execute(
                "INSERT INTO view_versions VALUES (?, ?, ?, ?)",
                (view_id, version, json.dumps(spec), now),
            )
        return {"id": view_id, "title": title, "version": version}

    def get_view(self, view_id: str, version: int | None = None) -> dict | None:
        row = self._db.execute(
            "SELECT v.id, v.title, vv.version, vv.spec FROM views v "
            "JOIN view_versions vv ON vv.view_id = v.id "
            "AND vv.version = COALESCE(?, v.current_version) WHERE v.id = ?",
            (version, view_id),
        ).fetchone()
        if row is None:
            return None
        view = dict(row)
        view["spec"] = json.loads(view["spec"])
        return view

    def list_views(self) -> list[dict]:
        rows = self._db.execute(
            "SELECT id, title, current_version, updated_at FROM views "
            "ORDER BY updated_at DESC"
        )
        return [dict(row) for row in rows]

    def record_audit(
        self,
        tool: str,
        args: dict,
        result_summary: str,
        risk: str,
        confirmed_by: str | None = None,
    ) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO audit (tool, args, result_summary, risk, confirmed_by, "
                "created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (tool, json.dumps(args), result_summary, risk, confirmed_by, time.time()),
            )
