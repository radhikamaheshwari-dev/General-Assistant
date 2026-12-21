"""Uploaded spreadsheets, CSV and XLSX (R12).

A table is NOT chunked and NOT embedded: numbers cannot be searched by meaning, they have to be calculated. The file is kept as it is
(SQLite, one copy per conversation). The conversation gets a short preview (the columns and the first rows) so the model can write
correct code, and the analyze_data tool runs that code on the whole file in the sandbox (agent/sandbox.py).
"""
import io
import sqlite3
import time
from contextlib import closing
from pathlib import Path

DATA = (".csv", ".xlsx")
PREVIEW_ROWS = 5
MAX_PROFILE = 3000                # characters of preview kept in the conversation


def read_tables(name: str, data: bytes) -> dict:
    """The sheets of the file as pandas tables. Raises ValueError with a plain message if it is not a readable table."""
    import pandas as pd
    if not data.strip():
        raise ValueError("The file is empty")
    try:
        if name.lower().endswith(".xlsx"):
            if not data.startswith(b"PK\x03\x04"):
                raise ValueError("This does not look like an Excel (.xlsx) file: the file name says it is one, the file itself does not.")
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None)
        else:
            if b"\x00" in data[:2000]:
                raise ValueError("This does not look like a CSV text file (it contains binary data).")
            try:
                text = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = data.decode("latin-1")
            sheets = {"data": pd.read_csv(io.StringIO(text))}
    except ValueError:
        raise
    except Exception as e:                                            # pandas.errors.EmptyDataError, ParserError, BadZipFile, ...
        raise ValueError(f"Could not read the table: {type(e).__name__}: {e}")
    sheets = {k: v for k, v in sheets.items() if v.shape[1]}
    if not sheets or all(len(v) == 0 for v in sheets.values()):
        raise ValueError("The table has no data rows")
    return sheets


def profile(name: str, sheets: dict) -> str:
    """A short preview for the model: size, columns with their types, the first rows. Never the whole table."""
    parts = []
    for sheet, df in sheets.items():
        title = f"Sheet '{sheet}'" if name.lower().endswith(".xlsx") else "Table"
        columns = ", ".join(f"{c} ({t})" for c, t in zip(df.columns, df.dtypes.astype(str)))
        parts.append(f"{title}: {len(df):,} rows x {df.shape[1]} columns.\nColumns: {columns}\n"
                     f"First {min(PREVIEW_ROWS, len(df))} rows:\n{df.head(PREVIEW_ROWS).to_string(max_colwidth=30)}")
    return "\n\n".join(parts)[:MAX_PROFILE]


class DataStore:
    timeout = 20                   # seconds the analysis code may run (set by build_agent from config.yaml)
    memory_mb = 2048

    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._run("CREATE TABLE IF NOT EXISTS datafiles (thread_id TEXT, name TEXT, data BLOB, profile TEXT, created REAL, "
                  "PRIMARY KEY (thread_id, name))")

    def _run(self, sql: str, args=()) -> list[tuple]:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, args).fetchall()

    def add(self, thread_id: str, name: str, data: bytes, profile_text: str):
        """Save a table for one conversation. The same name again replaces the earlier file."""
        self._run("INSERT OR REPLACE INTO datafiles VALUES (?, ?, ?, ?, ?)", (thread_id, name, data, profile_text, time.time()))

    def get(self, thread_id: str, name: str) -> dict | None:
        rows = self._run("SELECT data, profile FROM datafiles WHERE thread_id = ? AND name = ?", (thread_id, name))
        return {"data": bytes(rows[0][0]), "profile": rows[0][1]} if rows else None

    def names(self, thread_id: str) -> list[str]:
        return [r[0] for r in self._run("SELECT name FROM datafiles WHERE thread_id = ? ORDER BY created", (thread_id,))]


_store: DataStore | None = None


def set_store(store: DataStore | None):
    global _store
    _store = store


def get_store() -> DataStore:
    if _store is None:
        raise RuntimeError("The data store is not set up (it is created by build_agent).")
    return _store