"""Conversation threads. Two things are saved in one SQLite file:
   - the list of threads (id, title) and uploaded file names: the small tables below
   - the full conversation state of every thread: LangGraph's SqliteSaver (the 'checkpointer')
"""
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


def make_checkpointer(path) -> SqliteSaver:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))


class ThreadStore:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._run("CREATE TABLE IF NOT EXISTS threads (id TEXT PRIMARY KEY, title TEXT, created REAL)")
        self._run("CREATE TABLE IF NOT EXISTS files (thread_id TEXT, name TEXT, chunks INTEGER, uploaded REAL)")

    def _run(self, sql: str, args=()) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as db, db:          # 'with db' = commit
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute(sql, args).fetchall()]

    def create(self, title: str = "New chat") -> dict:
        thread = {"id": uuid.uuid4().hex[:12], "title": title}
        self._run("INSERT INTO threads VALUES (?, ?, ?)", (thread["id"], title, time.time()))
        return thread

    def get(self, thread_id: str) -> dict | None:
        rows = self._run("SELECT id, title FROM threads WHERE id = ?", (thread_id,))
        return rows[0] if rows else None

    def ensure(self, thread_id: str):
        if not self.get(thread_id):
            self._run("INSERT INTO threads VALUES (?, ?, ?)", (thread_id, "New chat", time.time()))

    def all_threads(self) -> list[dict]:
        return self._run("SELECT id, title FROM threads ORDER BY created DESC")

    def title_from_first_message(self, thread_id: str, text: str):
        self._run("UPDATE threads SET title = ? WHERE id = ? AND title = 'New chat'", (text.strip()[:40] or "New chat", thread_id))

    def add_file(self, thread_id: str, name: str, chunks: int):
        self._run("INSERT INTO files VALUES (?, ?, ?, ?)", (thread_id, name, chunks, time.time()))

    def files(self, thread_id: str) -> list[dict]:
        return self._run("SELECT name, chunks FROM files WHERE thread_id = ? ORDER BY uploaded", (thread_id,))
