"""The same kinds of requests against the REAL services. Skipped unless you ask for it:

    RUN_LIVE=1 python -m pytest tests/test_live.py -s

Needs: your key(s) in .env, `ollama serve` with nomic-embed-text pulled, and Qdrant running (docker compose up -d).
A provider whose key is missing is skipped. Answers from a real model vary, so the checks are loose on purpose."""
import os
import uuid

import pytest

from agent import documents
from agent.config import load_settings
from agent.documents import DocumentStore
from agent.graph import build_agent
from agent.models import make_embeddings

pytestmark = pytest.mark.skipif(os.environ.get("RUN_LIVE") != "1", reason="live test: set RUN_LIVE=1 (needs keys, Ollama and Qdrant)")
KEY = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}


@pytest.fixture(params=["groq", "gemini"])
def live(request, tmp_path):
    settings = load_settings()                                  # also loads .env
    if not os.environ.get(KEY[request.param]):
        pytest.skip(f"{KEY[request.param]} not set")
    settings.llm.provider = request.param
    settings.database = str(tmp_path / "live.db")
    settings.qdrant.collection = f"live_{uuid.uuid4().hex[:8]}"
    store = DocumentStore(settings, make_embeddings(settings))
    documents.set_store(store)
    yield build_agent(settings), store
    if store.client.collection_exists(settings.qdrant.collection):
        store.client.delete_collection(settings.qdrant.collection)
    documents.set_store(None)


def ask(agent, thread, text):
    events = list(agent.stream(thread, text))
    reply = "".join(e["text"] for e in events if e["type"] == "token")
    used = [e["name"] for e in events if e["type"] == "tool_call"]
    print(f"\n> {text}\n  tools: {used}\n  {reply[:300]}")
    assert not [e for e in events if e["type"] == "error"], [e for e in events if e["type"] == "error"]
    return reply, used


def test_one_agent_many_kinds_of_requests(live):
    agent, store = live
    reply, used = ask(agent, "live", "What is 1234 * 5678? Use the calculator.")
    assert "calculator" in used and "7006652" in reply.replace(",", "").replace(" ", "")

    reply, used = ask(agent, "live", "Search the internet and tell me in two sentences what LangGraph is.")
    assert "web_search" in used and len(reply) > 40

    store.add_file("live", "zorblax.txt", b"Internal memo. The Zorblax leave policy grants every employee 37 days of leave per year. "
                                          b"The canteen opens at 8 am. Parking is free for visitors.")
    reply, used = ask(agent, "live", "According to the file I uploaded, how many days of leave does the Zorblax policy grant?")
    assert "search_documents" in used and "37" in reply

    agent.add_document("live", "quasar.txt", "Quasar memo. The Quasar bonus is 12 percent of the yearly salary.")     # a small file
    reply, _ = ask(agent, "live", "In the Quasar memo I uploaded, what percent is the bonus?")
    assert "12" in reply

    from agent.http_tools import make_http_tool                 # R3: a tool registered while running, used by the real model
    agent.use_tools([make_http_tool({
        "name": "github_repo", "description": "Public facts about a GitHub repository: description, stars (stargazers_count), language.",
        "method": "GET", "url": "https://api.github.com/repos/{owner}/{repo}",
        "parameters": {"type": "object", "required": ["owner", "repo"], "properties": {
            "owner": {"type": "string", "description": "account name"}, "repo": {"type": "string", "description": "repository name"}}}})])
    reply, used = ask(agent, "live", "Use your tools to find the language and star count of the GitHub repository langchain-ai/langgraph.")
    assert "github_repo" in used and "Python" in reply

    ask(agent, "live", "My name is Ravi.")
    reply, _ = ask(agent, "live", "What is my name?")
    assert "Ravi" in reply
