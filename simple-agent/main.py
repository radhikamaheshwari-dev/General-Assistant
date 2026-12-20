"""The web server (FastAPI).   Run:  python -m uvicorn main:create_app --factory --port 8000

  POST /api/threads                  new conversation
  GET  /api/threads                  list conversations
  GET  /api/threads/{id}/messages    saved history of one conversation
  POST /api/threads/{id}/chat        send a message; the answer streams back as server-sent events
  POST /api/threads/{id}/upload      upload a PDF/text file: small ones go straight to the model, large ones into Qdrant
  GET  /api/threads/{id}/files       files uploaded in that conversation
  GET  /api/config                   which model, tools and skills are switched on
  GET  /api/tools                    every tool the model is offered (from config.yaml and registered ones)
  POST /api/tools                    register an HTTP API as a tool, described by a JSON schema (usable from the next message)
  DELETE /api/tools/{name}           remove a registered tool
  POST /api/tools/{name}/test        call a registered tool once yourself, to check it works
  GET  /api/kb                       the knowledge bases, their documents and chunk counts
  POST /api/kb                       create a knowledge base  {"name": "..."}
  POST /api/kb/{name}/documents      load a PDF / text / markdown file into it (sectioned, embedded with Ollama, stored in Qdrant)
  DELETE /api/kb/{name}/documents/{doc}   remove one document
  DELETE /api/kb/{name}              delete the whole knowledge base
  POST /api/kb/{name}/search         try a search: {"query": "..."} -> the hits and which search (meaning / words / both) found each
  GET  /api/memory                   everything the agent remembers (facts, preferences, lessons, episodes)
  POST /api/memory                   add a fact / preference / lesson yourself
  PATCH /api/memory/{id}             edit the text, or approve a lesson
  DELETE /api/memory/{id}            forget it
  GET  /api/threads/{id}/runs        the saved runs (messages and uploads) of a conversation
  GET  /api/runs/{run_id}/events     every event of one run, in order, with its time: the run log the timeline is drawn from
"""
import json
import logging
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent import documents, knowledge
from agent.config import ROOT, load_settings
from agent.documents import ALLOWED, DocumentStore
from agent.graph import build_agent
from agent.http_tools import CustomTools, public
from agent.knowledge import KnowledgeBase
from agent.models import make_embeddings
from agent.registry import SKILLS_DIR, TOOLS_DIR
from agent.runlog import Recorder, RunLog
from agent.threads import ThreadStore

log = logging.getLogger("agent")


def show_logs_in_the_terminal():
    """The 'agent' log lines (what was embedded, what was sent to the model, timings) appear where uvicorn runs."""
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)


class ChatIn(BaseModel):
    message: str


class ToolIn(BaseModel):
    name: str
    description: str
    method: str = "GET"
    url: str
    parameters: dict = {}                 # a JSON schema: {"type": "object", "properties": {...}, "required": [...]}
    headers: dict[str, str] = {}


class KbIn(BaseModel):
    name: str


class SearchIn(BaseModel):
    query: str


class MemoryIn(BaseModel):
    kind: str
    text: str


class MemoryEdit(BaseModel):
    text: str | None = None
    status: str | None = None             # 'approved' or 'pending' (lessons only)


class TestIn(BaseModel):
    args: dict = {}


def sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"                      # one server-sent event per line


def load_configured_knowledge(settings, kb: KnowledgeBase):
    """For each entry under 'knowledge:' in the config file that does not exist yet: create it and load its files.
    If that fails (Ollama or Qdrant not running) the half-made knowledge base is removed, so the next start tries again."""
    for entry in settings.knowledge:
        if kb.exists(entry.name):
            continue
        try:
            kb.create(entry.name)
            for file in entry.files:
                path = Path(file) if Path(file).is_absolute() else ROOT / file
                pages, _ = documents.read_file(path.name, path.read_bytes())
                done = kb.add_document(entry.name, path.name, pages)
                log.info(f"knowledge base '{entry.name}' (from the config file): {path.name} -> {done['chunks']} chunks in {done['sections']} sections")
        except Exception as e:
            kb.delete(entry.name)
            log.warning(f"could not load the knowledge base '{entry.name}' from the config file ({type(e).__name__}: {e}). "
                        f"Is Ollama running with the embedding model, and Qdrant? It will be tried again at the next start.")


def create_app(settings=None, llm=None, embeddings=None, client=None, tools_dir=TOOLS_DIR, skills_dir=SKILLS_DIR) -> FastAPI:
    """llm / embeddings / client can be passed in (the tests do this); normally everything is built from config.yaml."""
    show_logs_in_the_terminal()
    settings = settings or load_settings()
    threads = ThreadStore(settings.db_path)
    embeddings = embeddings or make_embeddings(settings)
    documents.set_store(DocumentStore(settings, embeddings, client))
    kb = KnowledgeBase(settings, embeddings, client)
    knowledge.set_store(kb)                                       # the search_knowledge tool finds it here
    load_configured_knowledge(settings, kb)                       # knowledge bases that config.yaml asks for ("knowledge:")
    agent = build_agent(settings, llm=llm, tools_dir=tools_dir, skills_dir=skills_dir)
    custom = CustomTools(settings.db_path)
    runlog = RunLog(settings.db_path)

    app = FastAPI(title="Simple LangGraph agent")
    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

    def need_thread(thread_id: str):
        if not threads.get(thread_id):
            raise HTTPException(404, "No such conversation")

    @app.get("/")
    def index():
        return FileResponse(ROOT / "static" / "index.html")

    @app.get("/api/config")
    def config():
        model = settings.llm.groq_model if settings.llm.provider == "groq" else settings.llm.gemini_model
        return {"provider": settings.llm.provider, "model": model, "skills": settings.agent.skills,
                "tools": [{"name": t.name, "description": t.description.split("\n")[0]} for t in agent.tools]}

    # ---- tools: see them, register an HTTP API as a new one, test it, remove it --------------------------
    @app.get("/api/tools")
    def list_tools():
        registered = {s["name"]: s for s in custom.specs()}
        out = []
        for t in agent.tools:
            if t.name in registered:
                out.append(public(registered[t.name]))
            else:
                out.append({"name": t.name, "description": t.description, "source": "file",
                            "parameters": {"type": "object", "properties": t.args}})
        return out

    @app.post("/api/tools", status_code=201)
    def register_tool(body: ToolIn):
        try:
            spec = custom.add(body.model_dump(), taken={t.name for t in agent.tools})
        except ValueError as e:
            raise HTTPException(400, str(e))
        agent.use_tools(custom.tools())                          # the next message can already use it
        return public(spec)

    @app.delete("/api/tools/{name}")
    def delete_tool(name: str):
        if not custom.remove(name):
            raise HTTPException(404, "No registered tool with that name (tools from config.yaml are removed there)")
        agent.use_tools(custom.tools())
        return {"deleted": name}

    @app.post("/api/tools/{name}/test")
    def test_tool(name: str, body: TestIn):
        found = [t for t in agent.extra_tools if t.name == name]
        if not found:
            raise HTTPException(404, "No registered tool with that name")
        try:
            return {"ok": True, "result": found[0].invoke(body.args)}
        except Exception as e:                                   # shown to you the way the model would see it
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    @app.post("/api/threads")
    def new_thread():
        return threads.create()

    @app.get("/api/threads")
    def list_threads():
        return threads.all_threads()

    @app.get("/api/threads/{thread_id}/messages")
    def messages(thread_id: str):
        need_thread(thread_id)
        return agent.history(thread_id)

    @app.post("/api/threads/{thread_id}/chat")
    def chat(thread_id: str, body: ChatIn):
        threads.ensure(thread_id)
        threads.title_from_first_message(thread_id, body.message)

        rec = Recorder(runlog, thread_id, "message", body.message)

        def events():
            try:
                yield sse(rec.stamp({"type": "run_start", "run_id": rec.run_id, "message": body.message}))
                for event in agent.stream(thread_id, body.message):
                    yield sse(rec.stamp(event))                   # numbered, timed, and kept for the timeline / replay
            finally:
                rec.close()                                       # saved even if the browser went away mid-answer

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def record_upload(thread_id: str, name: str, mode: str, chunks: int, line: str) -> str:
        rec = Recorder(runlog, thread_id, "upload", name)
        rec.stamp({"type": "file", "name": name, "mode": mode, "chunks": chunks, "text": line})
        rec.close()
        return rec.run_id

    @app.post("/api/threads/{thread_id}/upload")
    def upload(thread_id: str, file: UploadFile = File(...)):
        need_thread(thread_id)
        name = file.filename or "upload"
        if not name.lower().endswith(ALLOWED):
            raise HTTPException(400, f"Only {', '.join(ALLOWED)} files are supported")
        data = file.file.read()
        limit = settings.documents.max_upload_mb
        if not data:
            raise HTTPException(400, "The file is empty")
        if len(data) > limit * 1024 * 1024:
            raise HTTPException(400, f"The file is {len(data) / 1024 / 1024:.0f} MB; the limit is {limit} MB (documents.max_upload_mb in config.yaml)")
        size, started = f"{len(data) / 1024 / 1024:.1f} MB", time.time()
        try:
            pages, text = documents.read_file(name, data)
        except ValueError as e:                                  # damaged PDF, or no text in it
            raise HTTPException(400, str(e))

        if len(text) <= settings.documents.direct_max_chars:     # small file: the model reads all of it, no embeddings
            agent.add_document(thread_id, name, text)
            threads.add_file(thread_id, name, 0)                 # 0 chunks = sent directly
            line = (f"{name} ({size}): only {len(text):,} characters of text, so it is a small file: sent to the model as it is "
                    f"(no embeddings, no Qdrant). The limit is {settings.documents.direct_max_chars:,} characters.")
            log.info(line)
            return {"file": name, "mode": "direct", "chunks": 0, "log": line, "run_id": record_upload(thread_id, name, "direct", 0, line)}
        try:                                                     # large file: chunk -> embed -> Qdrant
            chunks = documents.get_store().add_pages(thread_id, name, pages)
        except Exception as e:                                   # Ollama or Qdrant not running, etc.
            raise HTTPException(502, f"Could not index the file (are Ollama and Qdrant running?): {e}")
        threads.add_file(thread_id, name, chunks)
        agent.add_indexed_note(thread_id, name, chunks)          # tells the model the file exists, so it picks search_documents
        line = (f"{name} ({size}): {len(text):,} characters -> {chunks} chunks, embedded with Ollama and stored in Qdrant "
                f"in {time.time() - started:.0f} s. The file itself is NOT sent to the model; only the chunks that match a question are.")
        log.info(line)
        return {"file": name, "mode": "indexed", "chunks": chunks, "log": line, "run_id": record_upload(thread_id, name, "indexed", chunks, line)}

    # ---- knowledge bases: shared documents with hybrid search -------------------------------------------------
    @app.get("/api/kb")
    def kb_list():
        return kb.listing()

    @app.post("/api/kb", status_code=201)
    def kb_create(body: KbIn):
        try:
            return {"name": kb.create(body.name)}
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.delete("/api/kb/{name}")
    def kb_delete(name: str):
        if not kb.delete(name):
            raise HTTPException(404, "No such knowledge base")
        return {"deleted": name}

    @app.post("/api/kb/{name}/documents", status_code=201)
    def kb_add(name: str, file: UploadFile = File(...)):
        if not kb.exists(name):
            raise HTTPException(404, "No such knowledge base")
        doc = file.filename or "upload"
        if not doc.lower().endswith(ALLOWED):
            raise HTTPException(400, f"Only {', '.join(ALLOWED)} files are supported")
        data = file.file.read()
        if not data or len(data) > settings.documents.max_upload_mb * 1024 * 1024:
            raise HTTPException(400, f"The file is empty or larger than {settings.documents.max_upload_mb} MB (documents.max_upload_mb)")
        try:
            pages, _ = documents.read_file(doc, data)
            result = kb.add_document(name, doc, pages)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:                                    # Ollama or Qdrant not running, etc.
            raise HTTPException(502, f"Could not index the file (are Ollama and Qdrant running?): {e}")
        log.info(f"knowledge base '{name}': {doc} -> {result['chunks']} chunks in {result['sections']} sections, embedded with Ollama, stored in Qdrant")
        return result

    @app.delete("/api/kb/{name}/documents/{doc}")
    def kb_remove(name: str, doc: str):
        if not kb.exists(name) or not kb.remove_document(name, doc):
            raise HTTPException(404, "No such document")
        return {"deleted": doc}

    @app.post("/api/kb/{name}/search")
    def kb_search(name: str, body: SearchIn):
        if not kb.exists(name):
            raise HTTPException(404, "No such knowledge base")
        try:
            hits = kb.search(body.query, name)
        except Exception as e:
            raise HTTPException(502, f"Search failed (are Ollama and Qdrant running?): {e}")
        return [{k: h[k] for k in ("rank", "doc", "section", "page", "found_by", "text")} for h in hits]

    # ---- memory: view, add, edit, approve, delete ----------------------------------------------------------
    @app.get("/api/memory")
    def memory_list():
        return {"items": agent.memory.all(), "counts": agent.memory.counts()}

    @app.post("/api/memory", status_code=201)
    def memory_add(body: MemoryIn):
        try:
            return agent.memory.add(body.kind, body.text, approved=True)        # written by the user: a lesson needs no approval
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.patch("/api/memory/{memory_id}")
    def memory_edit(memory_id: int, body: MemoryEdit):
        try:
            found = agent.memory.update(memory_id, body.text, body.status)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not found:
            raise HTTPException(404, "No such memory")
        return found

    @app.delete("/api/memory/{memory_id}")
    def memory_delete(memory_id: int):
        if not agent.memory.delete(memory_id):
            raise HTTPException(404, "No such memory")
        return {"deleted": memory_id}

    @app.get("/api/threads/{thread_id}/runs")
    def runs(thread_id: str):
        need_thread(thread_id)
        return runlog.runs(thread_id)

    @app.get("/api/runs/{run_id}/events")
    def run_events(run_id: str):
        if not runlog.exists(run_id):
            raise HTTPException(404, "No such run")
        return runlog.events(run_id)

    @app.get("/api/threads/{thread_id}/files")
    def files(thread_id: str):
        need_thread(thread_id)
        return threads.files(thread_id)

    return app