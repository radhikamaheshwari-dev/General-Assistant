"""Uploaded images (R11).

An image is read by the vision model (Gemini) ONCE, when it is uploaded: the model writes a detailed description, and that
description (text) is what goes into the conversation. The picture itself is kept here, in the SQLite file, for two things:
the thumbnail on the page, and the look_at_image tool, which lets the chat model ask the vision model a specific question about the
original picture when the description is not enough. So the picture is NOT sent again with every question.
"""
import base64
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from langchain_core.messages import HumanMessage

MAX_DESCRIPTION = 8000            # characters of description kept per image (a safety cut-off; the prompt below asks for far less)
# The description is in the conversation for EVERY later question, so it is kept to a length that fits a free tier (see the last line).
DESCRIBE = """Create a complete, factual inventory of this image so another text-only model can answer arbitrary follow-up questions without seeing the image. Do not guess or invent missing details.

Include these sections (write "None" if a section does not apply):
1. Scene & Type: Image type (photo, screenshot, document, diagram, chart, art, etc.), setting, lighting/quality, and overall subject in 1-2 sentences.
2. Entities & Layout: Every notable foreground and background object, person, or element with exact counts, relative positions (top-left, center, behind, next to), colors, materials, brands/logos, and physical condition or state.
3. Actions & Relationships: What entities are doing, how they interact, gaze/facing direction, or flow/arrows connecting elements.
4. Verbatim Text (OCR): Every readable word, number, symbol, timestamp, URL, label, or caption copied word-for-word in reading order. Mark blurry or cut-off text as [unreadable].
5. Structured Data / UI / Charts: If present, transcribe tables as plain rows, charts with axes/units/legend/values, diagrams with node-to-node connections, or app UI with active tabs, buttons, toggles, and error states.
6. Uncertainties: Anything cropped, occluded, ambiguous, or too small to confirm.

Use plain text, no markdown tables. Keep the whole inventory under 600 words: be exact, not wordy."""


def look(model, data: bytes, mime: str, question: str):
    """Send the picture itself, as an IMAGE BLOCK, with one question to a model that can read images. Returns the reply's content."""
    picture = f"data:{mime};base64,{base64.b64encode(data).decode()}"
    reply = model.invoke([HumanMessage([{"type": "text", "text": question},
                                        {"type": "image_url", "image_url": {"url": picture}}])])
    return reply.content


class ImageStore:
    vision = None                  # set by build_agent: a function that returns the model that can read images (Gemini)

    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._run("CREATE TABLE IF NOT EXISTS images (thread_id TEXT, name TEXT, mime TEXT, data BLOB, description TEXT, created REAL, "
                  "PRIMARY KEY (thread_id, name))")

    def _run(self, sql: str, args=()) -> list[tuple]:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, args).fetchall()

    def add(self, thread_id: str, name: str, mime: str, data: bytes, description: str):
        """Save an image for one conversation. The same name again replaces the earlier picture."""
        self._run("INSERT OR REPLACE INTO images VALUES (?, ?, ?, ?, ?, ?)", (thread_id, name, mime, data, description, time.time()))

    def get(self, thread_id: str, name: str) -> dict | None:
        rows = self._run("SELECT mime, data, description FROM images WHERE thread_id = ? AND name = ?", (thread_id, name))
        return {"mime": rows[0][0], "data": bytes(rows[0][1]), "description": rows[0][2]} if rows else None

    def names(self, thread_id: str) -> list[str]:
        return [r[0] for r in self._run("SELECT name FROM images WHERE thread_id = ? ORDER BY created", (thread_id,))]


_store: ImageStore | None = None


def set_store(store: ImageStore | None):
    global _store
    _store = store


def get_store() -> ImageStore:
    if _store is None:
        raise RuntimeError("The image store is not set up (it is created by build_agent).")
    return _store