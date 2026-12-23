"""The web server (FastAPI).   Run:  python -m uvicorn main:create_app --factory --port 8000

  POST /api/threads                  new conversation
  GET  /api/threads                  list conversations
  GET  /api/threads/{id}/messages    saved history of one conversation
  POST /api/threads/{id}/chat        send a message; the answer streams back as server-sent events
  POST /api/threads/{id}/upload      upload a PDF/text file (small ones go straight to the model, large ones into Qdrant), a CSV/XLSX table (analysed with code in a sandbox) or an image (described once by the vision model)
  GET  /api/threads/{id}/images/{name}   an image uploaded in that conversation (the page shows it as a thumbnail)
  GET  /api/threads/{id}/files       files uploaded in that conversation
  POST /api/threads/{id}/approve     approve, edit or reject an action that is waiting for a person (R20); continues the paused run (event stream)
  GET  /api/threads/{id}/outputs     files the agent created in that conversation (after approval)
  GET  /api/threads/{id}/outputs/{name}   download one of them
  GET  /api/threads/{id}/visuals     the charts, diagrams and dashboards the agent showed in that conversation (R17)
  GET  /api/threads/{id}/visuals/{vid}   one of them as a locked page (open it in a tab of its own; ?download=1 saves it as .html)
  GET  /api/config                   which model, tools and skills are switched on
  GET  /api/tools                    every tool the model is offered (from config.yaml and registered ones)
  POST /api/tools                    register an HTTP API as a tool, described by a JSON schema (usable from the next message)
  DELETE /api/tools/{name}           remove a registered tool
  GET  /api/mcp                      the MCP servers (R4): status, tools, estimated tokens
  POST /api/mcp                      add an MCP server (stdio command, or streamable-HTTP url + headers); usable from the next message
  DELETE /api/mcp/{name}             remove an MCP server (its tools disappear from the next message)
  POST /api/mcp/{name}/refresh       reconnect and copy the server's tool list again
  POST /api/tools/{name}/test        call a registered tool once yourself, to check it works
  POST /api/threads/{id}/plan        R14: the model writes a plan of 8-12 steps for a request (a draft: nothing runs yet). It may first answer 200 with up to 3 questions;
                                     send the request again with "answers" (a list, [] = skip) to get the plan
  GET  /api/threads/{id}/plans       the plans of a conversation
  PUT  /api/threads/{id}/plans/{pid} edit a draft plan (titles, instructions, which steps depend on which, tools, add / delete steps)
  POST /api/threads/{id}/plans/{pid}/run   R15 + R16: run the plan (or resume an interrupted one); the events stream back
  DELETE /api/threads/{id}/plans/{pid}     discard a plan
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
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent import documents, knowledge
from agent import visuals as visuals_module
from agent.config import ROOT, load_settings
from agent.datafiles import DATA, profile, read_tables
from agent.documents import ALLOWED, IMAGES, DocumentStore, sniff_image
from agent.graph import build_agent
from agent.http_tools import CustomTools, public
from agent.mcp_servers import McpServers
from agent.planner import PlanStore, Planning, clean_answers, with_answers
from agent.planner import public as public_plan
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


class ApproveIn(BaseModel):
    decisions: list[dict]            # [{"id": <call id>, "decision": "approve" | "reject", "args": {...edited...}, "reason": "..."}]


class ToolIn(BaseModel):
    name: str
    description: str
    method: str = "GET"
    url: str
    parameters: dict = {}                 # a JSON schema: {"type": "object", "properties": {...}, "required": [...]}
    headers: dict[str, str] = {}


class McpIn(BaseModel):
    name: str
    transport: str = ""                   # "stdio" or "http" (guessed from url / command when empty)
    command: str = ""                     # stdio: the program to start, for example python or npx
    args: list[str] = []                  # stdio: its arguments
    env: dict[str, str] = {}              # stdio: environment variables for the program, values may be ${NAME} from .env
    url: str = ""                         # http: the server's address, usually ending in /mcp
    headers: dict[str, str] = {}          # http: for example {"Authorization": "Bearer ${MY_KEY}"}
    approval: str = "auto"                # auto: ask before every tool that is not read-only | always | never
    tools: list[str] = []                 # switch on only these tools of the server (empty = all)


class PlanIn(BaseModel):
    message: str
    answers: list[dict] | None = None      # None: the first call, the planner may ask questions first. A list ([] = "skip, you choose"): the answers, write the plan now


class PlanEdit(BaseModel):
    steps: list[dict]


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


def create_app(settings=None, llm=None, embeddings=None, client=None, tools_dir=TOOLS_DIR, skills_dir=SKILLS_DIR, vision_llm=None) -> FastAPI:
    """llm / vision_llm / embeddings / client can be passed in (the tests do this); normally everything is built from config.yaml."""
    show_logs_in_the_terminal()
    settings = settings or load_settings()
    threads = ThreadStore(settings.db_path)
    embeddings = embeddings or make_embeddings(settings)
    documents.set_store(DocumentStore(settings, embeddings, client))
    kb = KnowledgeBase(settings, embeddings, client)
    knowledge.set_store(kb)                                       # the search_knowledge tool finds it here
    load_configured_knowledge(settings, kb)                       # knowledge bases that config.yaml asks for ("knowledge:")
    agent = build_agent(settings, llm=llm, tools_dir=tools_dir, skills_dir=skills_dir, vision_llm=vision_llm)
    custom = CustomTools(settings.db_path)
    mcp = McpServers(settings.db_path, settings.agent.mcp_commands, settings.agent.mcp_token_budget,
                     settings.agent.mcp_connect_timeout_s, settings.agent.mcp_call_timeout_s)
    runlog = RunLog(settings.db_path)
    planning = Planning(agent, PlanStore(settings.db_path), settings.agent)       # R14-R16 (plans that were running when the app stopped become 'interrupted')

    def registered_tools():
        """Every tool added while running: HTTP APIs (R3) and MCP servers (R4)."""
        return custom.tools() + mcp.tools()
    agent.use_tools(registered_tools())

    @asynccontextmanager
    async def lifespan(app):
        yield
        mcp.close_all()                                          # stop the programs this app started

    app = FastAPI(title="Simple LangGraph agent", lifespan=lifespan)
    app.state.mcp = mcp
    app.state.planning = planning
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
        return {"provider": settings.llm.provider, "model": model, "vision_model": agent.vision_name if agent.vision_ready() else None,
                "skills": settings.agent.skills,
                "tools": [{"name": t.name, "description": t.description.split("\n")[0]} for t in agent.tools]}

    # ---- tools: see them, register an HTTP API as a new one, test it, remove it --------------------------
    @app.get("/api/tools")
    def list_tools():
        registered = {s["name"]: s for s in custom.specs()}
        out = []
        for t in agent.tools:
            if t.name in registered:
                out.append(public(registered[t.name]))
            elif (t.metadata or {}).get("mcp_server"):
                out.append({"name": t.name, "description": t.description, "source": "mcp", "server": t.metadata["mcp_server"],
                            "needs_approval": bool(t.metadata.get("needs_approval")), "parameters": {"type": "object", "properties": t.args}})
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
        agent.use_tools(registered_tools())                      # the next message can already use it
        return public(spec)

    @app.delete("/api/tools/{name}")
    def delete_tool(name: str):
        if not custom.remove(name):
            raise HTTPException(404, "No registered tool with that name (tools from config.yaml are removed there; a tool of an MCP server goes with its server: DELETE /api/mcp/<server>)")
        agent.use_tools(registered_tools())
        return {"deleted": name}

    # ---- MCP servers (R4): add, list, refresh and remove while the app runs ---------------------------------
    @app.get("/api/mcp")
    def list_mcp():
        return mcp.listing()

    @app.post("/api/mcp", status_code=201)
    def add_mcp(body: McpIn):
        try:
            done = mcp.add(body.model_dump(), taken={t.name for t in agent.tools})
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:                                   # anything unexpected is still shown, not a blank 500
            raise HTTPException(400, f"{type(e).__name__}: {e}")
        agent.use_tools(registered_tools())                      # the next message can already use its tools
        log.info(f"MCP server '{done['name']}' added: {len(done['tools'])} tools, about {done['tokens']} tokens per request")
        return done

    @app.post("/api/mcp/{name}/refresh")
    def refresh_mcp(name: str):
        try:
            done = mcp.refresh(name, taken={t.name for t in agent.tools})
        except KeyError:
            raise HTTPException(404, "No MCP server with that name")
        except Exception as e:
            raise HTTPException(400, str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}")
        agent.use_tools(registered_tools())
        return done

    @app.delete("/api/mcp/{name}")
    def delete_mcp(name: str):
        if not mcp.remove(name):
            raise HTTPException(404, "No MCP server with that name")
        agent.use_tools(registered_tools())                      # its tools are gone from the next message
        log.info(f"MCP server '{name}' removed")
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
        if agent.pending(thread_id):
            raise HTTPException(409, "An action is waiting for your approval in this conversation. Approve, edit or reject it first.")
        if planning.busy(thread_id):
            raise HTTPException(409, "A plan is running in this conversation. Wait for it to finish.")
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

    # ---- plans (R14 write and edit, R15 run and resume, R16 check) ----------------------------------------------
    def plan_of(thread_id: str, plan_id: str) -> dict:
        plan = planning.store.get(plan_id)
        if not plan or plan["thread_id"] != thread_id:
            raise HTTPException(404, "No such plan in this conversation")
        return plan

    def record(thread_id: str, title: str, *events) -> str:
        """Something that is not streamed (a plan was written or edited) is still a run in the run log, so the timeline shows it."""
        rec = Recorder(runlog, thread_id, "plan", title)
        for event in ({"type": "run_start", "run_id": rec.run_id, "message": title}, *events, {"type": "done"}):
            rec.stamp(event)
        rec.close()
        return rec.run_id

    @app.post("/api/threads/{thread_id}/plan", status_code=201)
    def write_plan(thread_id: str, body: PlanIn):
        threads.ensure(thread_id)
        if agent.pending(thread_id):
            raise HTTPException(409, "An action is waiting for your approval in this conversation. Approve, edit or reject it first.")
        message, asked = body.message.strip(), []
        try:
            if body.answers is None:                                 # the first call: does the planner need something from the user before it plans?
                questions = planning.clarify(thread_id, message)
                if questions:
                    run_id = record(thread_id, "Questions before the plan: " + message[:50], {"type": "plan_questions", "request": message, "questions": questions})
                    return JSONResponse({"questions": questions, "run_id": run_id}, status_code=200)
            else:
                asked = clean_answers(body.answers, max(1, planning.cfg.plan_max_questions))
            plan = planning.make(thread_id, with_answers(message, asked))
        except ValueError as e:
            raise HTTPException(409 if "is running" in str(e) else 400, str(e))
        except Exception as e:                                   # the model could not be reached (rate limit, network ...)
            raise HTTPException(502, f"{type(e).__name__}: {str(e)[:300]}")
        threads.title_from_first_message(thread_id, message)
        extra = [{"type": "plan_answers", "answers": [{"question": q, "answer": a} for q, a in asked]}] if asked else []
        run_id = record(thread_id, "Plan: " + message[:60], *extra, {"type": "plan_created", "plan_id": plan["id"], "request": plan["request"], "steps": [{"id": s["id"], "title": s["title"], "depends_on": s["depends_on"], "tools": s["tools"]} for s in plan["steps"]]})
        return {**public_plan(plan), "run_id": run_id}

    @app.get("/api/threads/{thread_id}/plans")
    def list_plans(thread_id: str):
        need_thread(thread_id)
        return [public_plan(p) for p in planning.store.for_thread(thread_id)]

    @app.get("/api/threads/{thread_id}/plans/{plan_id}")
    def get_plan(thread_id: str, plan_id: str):
        return public_plan(plan_of(thread_id, plan_id))

    @app.put("/api/threads/{thread_id}/plans/{plan_id}")
    def edit_plan(thread_id: str, plan_id: str, body: PlanEdit):
        plan = plan_of(thread_id, plan_id)
        if plan["status"] != "draft" or plan_id in planning.active:
            raise HTTPException(409, "Only a plan that has not started can be edited")
        try:
            plan = planning.edit(plan_id, body.steps)
        except ValueError as e:
            raise HTTPException(400, str(e))
        record(thread_id, "Plan edited by you", {"type": "plan_edited", "plan_id": plan_id, "steps": [{"id": s["id"], "title": s["title"], "depends_on": s["depends_on"], "tools": s["tools"]} for s in plan["steps"]]})
        return public_plan(plan)

    @app.delete("/api/threads/{thread_id}/plans/{plan_id}")
    def discard_plan(thread_id: str, plan_id: str):
        plan_of(thread_id, plan_id)
        if plan_id in planning.active:
            raise HTTPException(409, "This plan is running")
        planning.store.delete(plan_id)
        return {"deleted": plan_id}

    @app.post("/api/threads/{thread_id}/plans/{plan_id}/run")
    def run_plan(thread_id: str, plan_id: str):
        plan_of(thread_id, plan_id)
        if agent.pending(thread_id):
            raise HTTPException(409, "An action is waiting for your approval in this conversation. Approve, edit or reject it first.")
        try:
            plan = planning.start(plan_id)
        except ValueError as e:
            raise HTTPException(409, str(e))
        title = ("Resume: " if plan["status"] == "interrupted" else "Plan: ") + plan["request"][:60]
        rec = Recorder(runlog, thread_id, "plan", title)

        def events():
            try:
                yield sse(rec.stamp({"type": "run_start", "run_id": rec.run_id, "message": title}))
                for event in planning.run(plan):
                    yield sse(rec.stamp(event))                   # numbered, timed and kept for the timeline / replay, like every run
            finally:
                planning.active.discard(plan_id)                  # (also when the page went away before the first event)
                rec.close()

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/threads/{thread_id}/approve")
    def approve(thread_id: str, body: ApproveIn):
        """R20: the person's decision on an action that paused the run. The decisions are the first events of the run's log; then it continues."""
        need_thread(thread_id)
        try:
            waiting, answers = agent.approval_answers(thread_id, body.decisions)
        except ValueError as e:
            raise HTTPException(409 if "Nothing is waiting" in str(e) else 400, str(e))
        title = "Approval: " + ", ".join(f"{answers[c['id']]['decision']} {c['name']}" for c in waiting)
        rec = Recorder(runlog, thread_id, "approval", title)

        def events():
            try:
                yield sse(rec.stamp({"type": "run_start", "run_id": rec.run_id, "message": title}))
                for event in agent.resume(thread_id, waiting, answers):
                    yield sse(rec.stamp(event))
            finally:
                rec.close()

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/threads/{thread_id}/outputs")
    def outputs_list(thread_id: str):
        need_thread(thread_id)
        return [{"name": n, "url": f"/api/threads/{thread_id}/outputs/{quote(n)}"} for n in agent.outputs.names(thread_id)]

    @app.get("/api/threads/{thread_id}/visuals")
    def visuals_list(thread_id: str):
        need_thread(thread_id)
        return [{**v, "url": f"/api/threads/{thread_id}/visuals/{v['id']}"} for v in agent.visuals.list(thread_id)]

    @app.get("/api/threads/{thread_id}/visuals/{vid}")
    def visual_page(thread_id: str, vid: str, download: int = 0):
        """A chart / diagram / dashboard, as a page. It is made by a model, so it is NEVER trusted: the headers lock it. `sandbox` (without allow-same-origin)
        gives it its own empty identity, even when it is opened in a tab of its own, and `default-src 'none'` forbids every request to any server."""
        need_thread(thread_id)
        v = agent.visuals.get(thread_id, vid)
        if not v:
            raise HTTPException(404, "No such picture in this conversation")
        headers = {"X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                   "Content-Security-Policy": ("sandbox allow-scripts; default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                                               "font-src data:; base-uri 'none'; form-action 'none'")}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="{re.sub(r"[^A-Za-z0-9_.-]+", "_", v["title"])[:60] or vid}.html"'
        return HTMLResponse(visuals_module.as_document(v["title"], v["content"]), headers=headers)

    @app.get("/api/threads/{thread_id}/outputs/{name}")
    def output_file(thread_id: str, name: str):
        need_thread(thread_id)
        path = agent.outputs.path(thread_id, name)
        if not path:
            raise HTTPException(404, "No such file in this conversation")
        # always a download, never shown by the browser itself: an HTML file the agent wrote must not run inside this page's origin
        return FileResponse(path, filename=name, headers={"X-Content-Type-Options": "nosniff", "Content-Security-Policy": "sandbox"})

    def record_upload(thread_id: str, name: str, mode: str, chunks: int, line: str) -> str:
        rec = Recorder(runlog, thread_id, "upload", name)
        rec.stamp({"type": "file", "name": name, "mode": mode, "chunks": chunks, "text": line})
        rec.close()
        return rec.run_id

    def upload_image(thread_id: str, name: str, data: bytes):
        """R11: an image is not embedded. The vision model looks at the picture once (as an image block) and writes a description;
        the conversation keeps the description, the picture is kept for the thumbnail and for the look_at_image tool."""
        if not agent.vision_ready():
            raise HTTPException(400, "Images are read by Gemini, and GEMINI_API_KEY is not set. Add it to .env and restart (see README).")
        if not data:
            raise HTTPException(400, "The file is empty")
        limit = settings.documents.max_image_mb
        if len(data) > limit * 1024 * 1024:
            raise HTTPException(400, f"The image is {len(data) / 1024 / 1024:.1f} MB; the limit is {limit} MB (documents.max_image_mb in config.yaml)")
        mime = sniff_image(data)
        if not mime:
            raise HTTPException(400, "This does not look like a PNG, JPEG or WebP image (the file name says it is one, the file itself does not).")
        started = time.time()
        try:
            description = agent.add_image(thread_id, name, data, mime)
        except Exception as e:                                   # Gemini unreachable, rate-limited, key rejected, ...
            raise HTTPException(502, f"The vision model ({agent.vision_name}) could not read the image: {type(e).__name__}: {e}")
        threads.add_file(thread_id, name, 0)
        line = (f"{name} ({len(data) / 1024:.0f} KB): an image. It was sent once, as an image block, to the vision model ({agent.vision_name}), "
                f"which wrote a {len(description):,}-character description in {time.time() - started:.0f} s. The conversation keeps that description "
                f"(no embeddings, no Qdrant, the picture is not sent again); the model calls look_at_image for a detail the description misses.")
        log.info(line)
        return {"file": name, "mode": "image", "chunks": 0, "description": description,
                "url": f"/api/threads/{thread_id}/images/{quote(name)}", "log": line,
                "run_id": record_upload(thread_id, name, "image", 0, line)}

    @app.get("/api/threads/{thread_id}/images/{name}")
    def image(thread_id: str, name: str):
        need_thread(thread_id)
        found = agent.image(thread_id, name)
        if not found:
            raise HTTPException(404, "No such image in this conversation")
        return Response(found[0], media_type=found[1], headers={"Cache-Control": "private, max-age=3600"})

    def upload_data(thread_id: str, name: str, data: bytes):
        """R12: a CSV / XLSX table is not embedded. It is kept as it is, the conversation gets a short preview, and the analyze_data
        tool runs the model's code on the whole file in a sandbox."""
        limit = settings.documents.max_data_mb
        if not data:
            raise HTTPException(400, "The file is empty")
        if len(data) > limit * 1024 * 1024:
            raise HTTPException(400, f"The file is {len(data) / 1024 / 1024:.1f} MB; the limit for tables is {limit} MB (documents.max_data_mb in config.yaml)")
        try:
            sheets = read_tables(name, data)
        except ValueError as e:
            raise HTTPException(400, str(e))
        preview = profile(name, sheets)
        agent.add_data(thread_id, name, data, preview)
        threads.add_file(thread_id, name, 0)
        rows = sum(len(d) for d in sheets.values())
        shape = ", ".join(f"{len(d):,} rows x {d.shape[1]} columns" + (f" ('{s}')" if len(sheets) > 1 else "") for s, d in sheets.items())
        line = (f"{name} ({len(data) / 1024:.0f} KB): a table, {shape}. Not chunked, no embeddings, no Qdrant. The file is kept as it is; the model sees "
                f"only the column names and the first rows, and calls analyze_data to calculate on the whole file with Python in the sandbox.")
        log.info(line)
        return {"file": name, "mode": "data", "chunks": 0, "rows": rows, "profile": preview, "log": line,
                "run_id": record_upload(thread_id, name, "data", 0, line)}

    @app.post("/api/threads/{thread_id}/upload")
    def upload(thread_id: str, file: UploadFile = File(...)):
        need_thread(thread_id)
        if agent.pending(thread_id):
            raise HTTPException(409, "An action is waiting for your approval in this conversation. Approve, edit or reject it first.")
        name = file.filename or "upload"
        if not name.lower().endswith(ALLOWED + IMAGES + DATA):
            raise HTTPException(400, f"Only {', '.join(ALLOWED + IMAGES + DATA)} files are supported")
        data = file.file.read()
        if name.lower().endswith(IMAGES):
            return upload_image(thread_id, name, data)
        if name.lower().endswith(DATA):
            return upload_data(thread_id, name, data)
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