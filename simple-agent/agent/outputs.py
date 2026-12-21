"""Files the agent creates for the user (R20): one folder per conversation, text formats only.

Nothing is written here unless the user approved it: the approval gate in agent/graph.py pauses the run first, and tools/write_file.py
checks the approval again before it calls save().
"""
import re
from pathlib import Path

ALLOWED = (".md", ".txt", ".pdf", ".csv", ".json", ".html", ".svg", ".py")      # .pdf: the text is Markdown and is turned into a PDF (agent/pdf.py)
MAX_CHARS = 200_000
NAME = re.compile(r"^[\w .-]{1,80}$")                 # letters, digits, space . _ - (no slashes: a name can never point outside the folder)


def check(name: str, content: str) -> str:
    """Returns the cleaned file name, or raises ValueError with a plain message (also used to refuse a bad request before asking the user)."""
    name = (name or "").strip()
    if not NAME.match(name) or name.startswith(".") or ".." in name:
        raise ValueError(f"'{name}' is not a usable file name: use letters, digits, spaces and . _ - only (no folders), for example report.md")
    if not name.lower().endswith(ALLOWED):
        raise ValueError(f"Only these file types can be created: {', '.join(ALLOWED)}")
    if not content or not content.strip():
        raise ValueError("The file content is empty")
    if len(content) > MAX_CHARS:
        raise ValueError(f"The content is {len(content):,} characters; the limit is {MAX_CHARS:,}")
    return name


class OutputStore:
    def __init__(self, folder):
        self.folder = Path(folder)

    def _path(self, thread_id: str, name: str) -> Path:
        return self.folder / re.sub(r"[^\w-]", "_", thread_id) / name

    def save(self, thread_id: str, name: str, content: str) -> tuple[int, bool]:
        """Write the file. Returns (size in bytes, whether it replaced an earlier file with that name)."""
        name = check(name, content)
        path = self._path(thread_id, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        replaced = path.exists()
        if name.lower().endswith(".pdf"):
            from . import pdf
            path.write_bytes(pdf.render(content, title=name.rsplit(".", 1)[0].replace("_", " ")))
        else:
            path.write_text(content, encoding="utf-8")
        return path.stat().st_size, replaced

    def path(self, thread_id: str, name: str) -> Path | None:
        if not NAME.match(name):
            return None
        path = self._path(thread_id, name)
        return path if path.is_file() else None

    def names(self, thread_id: str) -> list[str]:
        folder = self._path(thread_id, "x").parent
        return sorted(p.name for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []


_store: OutputStore | None = None


def set_store(store: OutputStore | None):
    global _store
    _store = store


def get_store() -> OutputStore:
    if _store is None:
        raise RuntimeError("The output store is not set up (it is created by build_agent).")
    return _store