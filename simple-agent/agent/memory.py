"""Long-term memory, kept in the SQLite file and shared by every conversation. Four kinds:

  fact        something lasting about the user               ("works as a data analyst in Pune")
  preference  how the user wants answers                     ("answers as three short bullet points")
  lesson      something to do differently next time          (only used after the user has APPROVED it)
  episode     a short note about a task that was done        ("asked X, used web_search, answered Y"; added automatically)

The agent reads them at the start of every model call (see build_graph). The agent writes through the `remember` and `propose_lesson`
tools; the user can view, edit, approve and delete everything on the Memory screen (or /api/memory).
"""
import sqlite3
import time
from contextlib import closing
from pathlib import Path

KINDS = ("fact", "preference", "lesson", "episode")
MAX_TEXT = 400
KEEP_EPISODES = 50                 # older episodes are dropped
EPISODES_IN_PROMPT = 5             # only the latest few go to the model


class Memory:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._run("CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, text TEXT, "
                  "status TEXT, thread_id TEXT, created REAL, updated REAL)")

    def _run(self, sql: str, args=()) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute(sql, args).fetchall()]

    # ---- write ---------------------------------------------------------------------------------------------
    def add(self, kind: str, text: str, thread_id: str | None = None, approved: bool = False) -> dict:
        """Save one memory. A lesson starts as 'pending' unless `approved` (the user wrote it themselves)."""
        text = " ".join(str(text).split())
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        if len(text) < 3 or len(text) > MAX_TEXT:
            raise ValueError(f"the text must be 3 to {MAX_TEXT} characters")
        status = ("approved" if approved else "pending") if kind == "lesson" else "active"
        same = [m for m in self.all(kind) if m["text"].lower() == text.lower()]
        if same:
            return same[0]                                                     # already known: no duplicate
        now = time.time()
        self._run("INSERT INTO memories (kind, text, status, thread_id, created, updated) VALUES (?, ?, ?, ?, ?, ?)",
                  (kind, text, status, thread_id, now, now))
        new = self._run("SELECT * FROM memories ORDER BY id DESC LIMIT 1")[0]
        if kind == "episode":
            old = self._run("SELECT id FROM memories WHERE kind = 'episode' ORDER BY id DESC LIMIT -1 OFFSET ?", (KEEP_EPISODES,))
            for row in old:
                self.delete(row["id"])
        return new

    def update(self, memory_id: int, text: str | None = None, status: str | None = None) -> dict | None:
        found = self.get(memory_id)
        if not found:
            return None
        if text is not None:
            text = " ".join(text.split())
            if len(text) < 3 or len(text) > MAX_TEXT:
                raise ValueError(f"the text must be 3 to {MAX_TEXT} characters")
        if status is not None and (found["kind"] != "lesson" or status not in ("pending", "approved")):
            raise ValueError("only a lesson has a status: pending or approved")
        self._run("UPDATE memories SET text = ?, status = ?, updated = ? WHERE id = ?",
                  (text if text is not None else found["text"], status or found["status"], time.time(), memory_id))
        return self.get(memory_id)

    def delete(self, memory_id: int) -> bool:
        found = bool(self.get(memory_id))
        self._run("DELETE FROM memories WHERE id = ?", (memory_id,))
        return found

    # ---- read ----------------------------------------------------------------------------------------------
    def get(self, memory_id: int) -> dict | None:
        rows = self._run("SELECT * FROM memories WHERE id = ?", (memory_id,))
        return rows[0] if rows else None

    def all(self, kind: str | None = None) -> list[dict]:
        if kind:
            return self._run("SELECT * FROM memories WHERE kind = ? ORDER BY id", (kind,))
        return self._run("SELECT * FROM memories ORDER BY id")

    def counts(self) -> dict:
        items = self.all()
        return {"facts": sum(m["kind"] == "fact" for m in items), "preferences": sum(m["kind"] == "preference" for m in items),
                "lessons": sum(m["kind"] == "lesson" and m["status"] == "approved" for m in items),
                "pending_lessons": sum(m["kind"] == "lesson" and m["status"] == "pending" for m in items),
                "episodes": sum(m["kind"] == "episode" for m in items)}

    def used_in_prompt(self) -> list[dict]:
        """What the model is shown: facts, preferences, APPROVED lessons and the latest few episodes."""
        items = self.all()
        keep = [m for m in items if m["kind"] in ("fact", "preference") or (m["kind"] == "lesson" and m["status"] == "approved")]
        return keep + [m for m in items if m["kind"] == "episode"][-EPISODES_IN_PROMPT:]

    def block(self) -> str:
        """The text added to the system prompt (empty when nothing is saved)."""
        items = self.used_in_prompt()
        if not items:
            return ""
        titles = {"fact": "Facts about the user", "preference": "The user's preferences (follow them)",
                  "lesson": "Lessons the user approved (apply them)", "episode": "Recent tasks you did for the user"}
        parts = ["## Saved memory (from earlier conversations)"]
        for kind in KINDS:
            lines = [f"- {m['text']}" for m in items if m["kind"] == kind]
            if lines:
                parts.append(f"{titles[kind]}:\n" + "\n".join(lines))
        return "\n\n" + "\n\n".join(parts)


# The tools in tools/ are plain functions, so they reach the memory through this one shared instance (like documents.py).
_store: Memory | None = None


def set_store(store: Memory | None):
    global _store
    _store = store


def get_store() -> Memory:
    if _store is None:
        raise RuntimeError("memory is not set up (build the agent with build_agent first)")
    return _store
