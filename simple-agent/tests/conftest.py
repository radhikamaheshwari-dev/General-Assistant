import os
import uuid
import warnings

import pytest
from qdrant_client import QdrantClient

from agent import datafiles, documents, images, knowledge, memory, outputs
from agent.config import load_settings
from agent.documents import DocumentStore
from agent.graph import build_agent

from .fakes import HashEmbeddings, ScriptedModel


@pytest.fixture
def settings(tmp_path):
    """The real config.yaml, but with a throw-away database file and Qdrant collection."""
    s = load_settings()
    s.database = str(tmp_path / "agent.db")
    s.qdrant.collection = f"test_{uuid.uuid4().hex[:8]}"
    return s


@pytest.fixture(scope="session")
def qdrant():
    """The Qdrant server if one is running (docker compose up -d); otherwise an in-memory Qdrant with the same API."""
    url = os.environ.get("QDRANT_URL", "http://localhost:6333")
    try:
        client = QdrantClient(url=url, timeout=3)
        client.get_collections()
    except Exception:
        warnings.warn(f"No Qdrant server at {url}: tests use in-memory Qdrant instead. Run `docker compose up -d` to test the real server.")
        client = QdrantClient(":memory:")
    return client


@pytest.fixture(autouse=True)
def _forget_store():
    yield
    documents.set_store(None)
    memory.set_store(None)
    knowledge.set_store(None)
    images.set_store(None)
    datafiles.set_store(None)
    outputs.set_store(None)


@pytest.fixture
def store(settings, qdrant):
    """A document store using fake embeddings; small chunks so a short test file becomes several chunks."""
    s = DocumentStore(settings, HashEmbeddings(), qdrant, chunk_size=150)
    documents.set_store(s)
    yield s
    if qdrant.collection_exists(settings.qdrant.collection):
        qdrant.delete_collection(settings.qdrant.collection)


@pytest.fixture
def make_agent(settings):
    """make_agent(script) -> an Agent built exactly like production, with a scripted model."""
    def make(script, **kwargs):
        return build_agent(settings, llm=ScriptedModel(script=script), **kwargs)
    return make


def run(agent, thread_id: str, text: str) -> list[dict]:
    return list(agent.stream(thread_id, text))


def answer(events: list[dict]) -> str:
    return "".join(e["text"] for e in events if e["type"] == "token")