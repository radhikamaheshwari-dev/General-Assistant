"""Uploaded PDF/text file -> text -> chunks -> Ollama embeddings -> Qdrant server. And searching them again."""
import io
import logging
import os
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from qdrant_client import QdrantClient, models

from .config import Settings, load_settings
from .models import make_embeddings

ALLOWED = (".pdf", ".txt", ".md")
IMAGES = (".png", ".jpg", ".jpeg", ".webp")
log = logging.getLogger("agent")


def sniff_image(data: bytes) -> str | None:
    """The image type (mime) from the first bytes of the file, or None if it is not a PNG, JPEG or WebP.
    The file name can lie; the first bytes cannot."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def extract_pages(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    """Returns [(page_number, text)]. Text files are one 'page' with number None."""
    if filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, 1)]
    return [(None, data.decode("utf-8", errors="replace"))]


def join_pages(pages: list[tuple[int | None, str]]) -> str:
    """All the text of a file as one string. PDF pages get a [page N] marker so answers can cite the page."""
    return "\n\n".join(f"[page {n}]\n{text}" if n else text for n, text in pages if text.strip())


def read_file(filename: str, data: bytes) -> tuple[list[tuple[int | None, str]], str]:
    """Open an uploaded file. Returns (pages, all its text); raises ValueError with a plain message if it cannot be used."""
    try:
        pages = extract_pages(filename, data)
    except Exception as e:                                       # a damaged or encrypted PDF, etc.
        raise ValueError(f"Could not read this file: {e}")
    text = join_pages(pages)
    if not text.strip():
        raise ValueError("No text found in this file (a scanned PDF has no text layer and would need OCR).")
    return pages, text


class DocumentStore:
    def __init__(self, settings: Settings, embeddings, client: QdrantClient | None = None, chunk_size: int = 1000):
        self.collection = settings.qdrant.collection
        self.embeddings = embeddings
        # The Qdrant SERVER (Docker). The client only connects when it is first used.
        self.client = client or QdrantClient(url=settings.qdrant.url, api_key=os.environ.get("QDRANT_API_KEY"))
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_size // 6)

    def _ensure_collection(self, size: int):
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection,
                                          vectors_config=models.VectorParams(size=size, distance=models.Distance.COSINE))
            self.client.create_payload_index(self.collection, "thread_id", models.PayloadSchemaType.KEYWORD)
            return
        existing = self.client.get_collection(self.collection).config.params.vectors.size
        if existing != size:
            raise ValueError(f"Qdrant collection '{self.collection}' holds {existing}-number vectors but the embedding "
                             f"model produces {size}. Use another collection name in config.yaml.")

    def add_file(self, thread_id: str, filename: str, data: bytes) -> int:
        """Index a file for one conversation. Returns the number of chunks stored."""
        return self.add_pages(thread_id, filename, extract_pages(filename, data))

    def add_pages(self, thread_id: str, filename: str, pages: list[tuple[int | None, str]]) -> int:
        """Same, for a file whose text was already extracted: chunk -> embed -> store."""
        chunks = [(page, piece) for page, text in pages for piece in self.splitter.split_text(text)]
        if not chunks:
            raise ValueError("No text found in this file (a scanned PDF has no text layer and would need OCR).")
        vectors = []
        for i in range(0, len(chunks), 32):                       # embed in small batches
            vectors += self.embeddings.embed_documents([piece for _, piece in chunks[i:i + 32]])
            if len(chunks) > 320 and (i // 32) % 10 == 9:         # a big file takes minutes: show that it is alive
                log.info(f"{filename}: embedded {len(vectors)} of {len(chunks)} chunks ...")
        self._ensure_collection(len(vectors[0]))
        points = [models.PointStruct(id=str(uuid.uuid4()), vector=vec,
                                     payload={"thread_id": thread_id, "file": filename, "page": page, "text": piece})
                  for (page, piece), vec in zip(chunks, vectors)]
        for i in range(0, len(points), 64):
            self.client.upsert(self.collection, points[i:i + 64])
        return len(points)

    @staticmethod
    def _only(thread_id: str) -> models.Filter:
        return models.Filter(must=[models.FieldCondition(key="thread_id", match=models.MatchValue(value=thread_id))])

    def search(self, thread_id: str, query: str, k: int = 4) -> list[dict]:
        """The k chunks of THIS conversation's files that are closest in meaning to the query."""
        if not self.client.collection_exists(self.collection):
            return []
        hits = self.client.query_points(self.collection, query=self.embeddings.embed_query(query), limit=k,
                                        with_payload=True, query_filter=self._only(thread_id))
        return [h.payload for h in hits.points]

    def count(self, thread_id: str) -> int:
        """How many chunks this conversation has in Qdrant."""
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, count_filter=self._only(thread_id), exact=True).count


# The tools in tools/ are plain functions, so they reach the store through this one shared instance.
_store: DocumentStore | None = None


def set_store(store: DocumentStore | None):
    global _store
    _store = store


def get_store() -> DocumentStore:
    global _store
    if _store is None:
        settings = load_settings()
        _store = DocumentStore(settings, make_embeddings(settings))
    return _store