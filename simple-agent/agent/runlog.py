"""The run log: every event of every run, saved in the SQLite file with a sequence number and a time.

A 'run' is one message and everything that followed from it (model steps, tool calls and results, plan updates, notes, the answer),
or one file upload. The page draws its timeline from these events, and can replay a finished run from them later.
"""
import json
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path


class RunLog:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._run("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, thread_id TEXT, kind TEXT, title TEXT, started REAL)")
        self._run("CREATE TABLE IF NOT EXISTS run_events (run_id TEXT, seq INTEGER, t_ms INTEGER, type TEXT, data TEXT, PRIMARY KEY (run_id, seq))")

    def _run(self, sql: str, args=()) -> list[tuple]:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, args).fetchall()

    def start(self, thread_id: str, kind: str, title: str) -> str:
        run_id = uuid.uuid4().hex[:10]
        self._run("INSERT INTO runs VALUES (?, ?, ?, ?, ?)", (run_id, thread_id, kind, title[:80], time.time()))
        return run_id

    def save(self, run_id: str, events: list[dict]) -> None:
        """Store a run's events (each already has 'seq' and 't', the milliseconds since the run started)."""
        rows = [(run_id, e["seq"], e["t"], e["type"], json.dumps({k: v for k, v in e.items() if k not in ("seq", "t", "type")}))
                for e in events]
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany("INSERT OR REPLACE INTO run_events VALUES (?, ?, ?, ?, ?)", rows)

    def runs(self, thread_id: str) -> list[dict]:
        rows = self._run("SELECT r.id, r.kind, r.title, r.started, (SELECT COUNT(*) FROM run_events e WHERE e.run_id = r.id) "
                         "FROM runs r WHERE r.thread_id = ? ORDER BY r.started", (thread_id,))
        return [{"id": i, "kind": k, "title": t, "started": s, "events": n} for i, k, t, s, n in rows]

    def events(self, run_id: str) -> list[dict]:
        rows = self._run("SELECT seq, t_ms, type, data FROM run_events WHERE run_id = ? ORDER BY seq", (run_id,))
        return [{"seq": s, "t": t, "type": ty, **json.loads(d)} for s, t, ty, d in rows]

    def exists(self, run_id: str) -> bool:
        return bool(self._run("SELECT 1 FROM runs WHERE id = ?", (run_id,)))


class Recorder:
    """Numbers and times the events of one run as they pass by, and saves them all when the run ends."""

    def __init__(self, log: RunLog, thread_id: str, kind: str, title: str):
        self.log, self.run_id, self.events, self.started = log, log.start(thread_id, kind, title), [], time.time()

    def stamp(self, event: dict) -> dict:
        event = {**event, "seq": len(self.events), "t": int((time.time() - self.started) * 1000)}
        self.events.append(event)
        return event

    def close(self):
        self.log.save(self.run_id, self.events)
