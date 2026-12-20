"""Named knowledge bases: several documents loaded once, shared by every conversation, searched with HYBRID retrieval.

  load      file -> sections (by headings) -> chunks -> Ollama embeddings -> Qdrant  (+ the text itself in SQLite)
  search    two searches, then one merged ranking:
              1. by meaning   - the question's Ollama embedding against the chunks' embeddings (Qdrant)
              2. by words     - BM25, a classic keyword score (done here, on the text in SQLite)
              merged with reciprocal rank fusion: a chunk scores 1/(60+rank) in each list, and the scores are added.
            A chunk both searches like rises to the top; an exact word (a product code, a name) that the embedding misses is still found.
  cite      every chunk knows its file and its section, so answers can say  [policy.md > Refunds / Late requests]
"""
import logging
import math
import re
import sqlite3
import time
import uuid
from collections import Counter
from contextlib import closing
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

log = logging.getLogger("agent")

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,39}$")
RRF_K = 60                                   # the usual constant of reciprocal rank fusion
WIDE = 12                                    # how many candidates each of the two searches contributes


# ---- 1. sections ------------------------------------------------------------------------------------------
HEADING = [re.compile(r"^(#{1,6})\s+(.+?)\s*#*$"),                                    # markdown:  ## Late requests
           re.compile(r"^(\d+(?:\.\d+)*)[.)]?\s+([A-Z][^\n]{2,70})$"),                # numbered:  2.1 Refund window
           re.compile(r"^([A-Z][A-Z0-9 ,&/'-]{3,60})$")]                              # ALL CAPS:  REFUNDS


def heading_of(line: str):
    """(level, title) if this line is a heading, otherwise None."""
    line = line.strip()
    if not line or len(line) > 80:
        return None
    m = HEADING[0].match(line)
    if m:
        return len(m.group(1)), m.group(2).strip()
    m = HEADING[1].match(line)
    if m and not line.endswith((".", ",", ";", ":")):
        return m.group(1).count(".") + 1, line
    m = HEADING[2].match(line)
    if m and (" " in line or len(line) > 5) and not line.startswith("[PAGE"):
        return 1, line.title()
    return None


def split_sections(pages: list[tuple[int | None, str]]) -> list[dict]:
    """[(page, text)] -> [{section, page, text}]. A section runs from one heading to the next. A markdown subsection is named
    'Parent / Child'. Text before the first heading is named 'page N' (a PDF) or 'Start'. Slashes are used because '>' separates
    the file from the section in a citation."""
    sections, stack, current = [], [], None

    def open_section(title, page):
        nonlocal current
        current = {"section": title, "page": page, "lines": []}
        sections.append(current)

    for page, text in pages:
        for line in text.splitlines():
            found = heading_of(line)
            if found:
                level, title = found
                title = title.replace(">", "-")
                stack[:] = [(l, t) for l, t in stack if l < level] + [(level, title)]
                open_section(" / ".join(t for _, t in stack), page)
            else:
                if current is None:
                    open_section(f"page {page}" if page else "Start", page)
                current["lines"].append(line)
        if current is not None and page and not stack:                    # a PDF with no headings: a new section per page
            current = None
    return [{"section": s["section"], "page": s["page"], "text": "\n".join(s["lines"]).strip()} for s in sections if "".join(s["lines"]).strip()]


# ---- 2. keyword search (BM25) ----------------------------------------------------------------------------------
def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bm25(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """A BM25 score of the query for each text. A word that is rare in the collection counts for more."""
    tokens = [words(d) for d in docs]
    if not tokens:
        return []
    average = sum(map(len, tokens)) / len(tokens) or 1.0
    frequency = Counter(w for t in tokens for w in set(t))
    scores = []
    for t in tokens:
        counts, score = Counter(t), 0.0
        for w in set(words(query)):
            if counts[w]:
                idf = math.log(1 + (len(tokens) - frequency[w] + 0.5) / (frequency[w] + 0.5))
                score += idf * counts[w] * (k1 + 1) / (counts[w] + k1 * (1 - b + b * len(t) / average))
        scores.append(score)
    return scores


def fuse(*rankings: list[str]) -> list[str]:
    """Reciprocal rank fusion: ids from several ranked lists -> one list, best first."""
    score: dict[str, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            score[key] = score.get(key, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(score, key=lambda key: -score[key])


# ---- 3. the store ----------------------------------------------------------------------------------------------
class KnowledgeBase:
    def __init__(self, settings, embeddings, client: QdrantClient | None = None, chunk_size: int = 1000):
        import os
        self.collection = settings.qdrant.collection + "_kb"
        self.path = str(settings.db_path)
        self.embeddings = embeddings
        self.client = client or QdrantClient(url=settings.qdrant.url, api_key=os.environ.get("QDRANT_API_KEY"))
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_size // 6)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._sql("CREATE TABLE IF NOT EXISTS kbs (name TEXT PRIMARY KEY, created REAL)")
        self._sql("CREATE TABLE IF NOT EXISTS kb_chunks (id TEXT PRIMARY KEY, kb TEXT, doc TEXT, section TEXT, page INTEGER, text TEXT)")

    def _sql(self, sql: str, args=()) -> list[tuple]:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, args).fetchall()

    # -- managing --
    def create(self, name: str) -> str:
        name = " ".join(name.split())
        if not NAME.match(name):
            raise ValueError("A knowledge base name is 1 to 40 letters, digits, spaces, '-' or '_', starting with a letter or digit")
        if self.exists(name):
            raise ValueError(f"A knowledge base called '{name}' already exists")
        self._sql("INSERT INTO kbs VALUES (?, ?)", (name, time.time()))
        return name

    def exists(self, name: str) -> bool:
        return bool(self._sql("SELECT 1 FROM kbs WHERE name = ?", (name,)))

    def names(self) -> list[str]:
        return [r[0] for r in self._sql("SELECT name FROM kbs ORDER BY created")]

    def listing(self) -> list[dict]:
        out = []
        for name in self.names():
            docs = self._sql("SELECT doc, COUNT(*), COUNT(DISTINCT section) FROM kb_chunks WHERE kb = ? GROUP BY doc ORDER BY MIN(rowid)", (name,))
            out.append({"name": name, "documents": [{"name": d, "chunks": c, "sections": s} for d, c, s in docs],
                        "chunks": sum(c for _, c, _ in docs)})
        return out

    def delete(self, name: str) -> bool:
        if not self.exists(name):
            return False
        if self.client.collection_exists(self.collection):
            self.client.delete(self.collection, models.FilterSelector(filter=self._only(name)))
        self._sql("DELETE FROM kb_chunks WHERE kb = ?", (name,))
        self._sql("DELETE FROM kbs WHERE name = ?", (name,))
        return True

    @staticmethod
    def _only(name: str, doc: str | None = None) -> models.Filter:
        must = [models.FieldCondition(key="kb", match=models.MatchValue(value=name))]
        if doc:
            must.append(models.FieldCondition(key="doc", match=models.MatchValue(value=doc)))
        return models.Filter(must=must)

    def _ensure_collection(self, size: int):
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection, vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE))
            self.client.create_payload_index(self.collection, "kb", models.PayloadSchemaType.KEYWORD)
            self.client.create_payload_index(self.collection, "doc", models.PayloadSchemaType.KEYWORD)
            return
        existing = self.client.get_collection(self.collection).config.params.vectors.size
        if existing != size:
            raise ValueError(f"Qdrant collection '{self.collection}' holds {existing}-number vectors but the embedding model produces {size}.")

    # -- loading a document --
    def add_document(self, name: str, doc: str, pages: list[tuple[int | None, str]]) -> dict:
        """Chunk by section, embed, store. Loading a file with the same name again replaces the old copy."""
        if not self.exists(name):
            raise KeyError(name)
        chunks = []
        for sec in split_sections(pages):
            for piece in self.splitter.split_text(sec["text"]):
                chunks.append({"id": str(uuid.uuid4()), "section": sec["section"], "page": sec["page"], "text": piece})
        if not chunks:
            raise ValueError("No text found in this file")
        vectors = []
        for i in range(0, len(chunks), 32):                       # the file name and section go into the embedded text too
            vectors += self.embeddings.embed_documents([f"{doc} / {c['section']}\n{c['text']}" for c in chunks[i:i + 32]])
        self._ensure_collection(len(vectors[0]))
        self.remove_document(name, doc)
        self.client.upsert(self.collection, [models.PointStruct(id=c["id"], vector=v, payload={"kb": name, "doc": doc, "section": c["section"]})
                                             for c, v in zip(chunks, vectors)])
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany("INSERT INTO kb_chunks VALUES (?, ?, ?, ?, ?, ?)", [(c["id"], name, doc, c["section"], c["page"], c["text"]) for c in chunks])
        return {"document": doc, "chunks": len(chunks), "sections": len({c["section"] for c in chunks})}

    def remove_document(self, name: str, doc: str) -> bool:
        had = bool(self._sql("SELECT 1 FROM kb_chunks WHERE kb = ? AND doc = ?", (name, doc)))
        if had:
            if self.client.collection_exists(self.collection):
                self.client.delete(self.collection, models.FilterSelector(filter=self._only(name, doc)))
            self._sql("DELETE FROM kb_chunks WHERE kb = ? AND doc = ?", (name, doc))
        return had

    # -- searching --
    def search(self, query: str, name: str | None = None, k: int = 4) -> list[dict]:
        """The k best chunks for the query, from one knowledge base or from all of them. Each hit says which search found it."""
        names = [name] if name else self.names()
        if not names:
            return []
        rows = {r[0]: {"id": r[0], "kb": r[1], "doc": r[2], "section": r[3], "page": r[4], "text": r[5]}
                for n in names for r in self._sql("SELECT id, kb, doc, section, page, text FROM kb_chunks WHERE kb = ?", (n,))}
        if not rows:
            return []
        # 1. by meaning (Ollama embedding of the query, nearest chunks in Qdrant)
        dense = []
        if self.client.collection_exists(self.collection):
            flt = models.Filter(must=[models.FieldCondition(key="kb", match=models.MatchAny(any=names))])
            hits = self.client.query_points(self.collection, query=self.embeddings.embed_query(query), limit=WIDE, query_filter=flt).points
            dense = [str(h.id) for h in hits if str(h.id) in rows and h.score > 0]      # no similarity at all is not a hit
        # 2. by words (BM25 over the chunk text, plus its file name and section title)
        ids = list(rows)
        scores = bm25(query, [f"{rows[i]['doc']} {rows[i]['section']} {rows[i]['text']}" for i in ids])
        keyword = [i for _, i in sorted(((s, i) for s, i in zip(scores, ids) if s > 0), reverse=True)[:WIDE]]
        # 3. one ranking
        best = []
        for rank, cid in enumerate(fuse(dense, keyword)[:k], 1):
            found = "both" if cid in dense and cid in keyword else "meaning" if cid in dense else "words"
            best.append({**rows[cid], "rank": rank, "found_by": found})
        return best

    def count(self, name: str | None = None) -> int:
        if name:
            return self._sql("SELECT COUNT(*) FROM kb_chunks WHERE kb = ?", (name,))[0][0]
        return self._sql("SELECT COUNT(*) FROM kb_chunks")[0][0]


# The tools in tools/ are plain functions, so they reach the knowledge bases through this one shared instance.
_store: KnowledgeBase | None = None


def set_store(store: KnowledgeBase | None):
    global _store
    _store = store


def get_store() -> KnowledgeBase:
    if _store is None:
        raise RuntimeError("the knowledge base is not set up (create the app with create_app first)")
    return _store
