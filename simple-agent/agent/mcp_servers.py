"""MCP servers that are added and removed while the app is running"""

import asyncio
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import closing
from pathlib import Path
from urllib.parse import urlparse

from langchain_core.tools import StructuredTool

from .http_tools import HEADER, _expand_env

NAME = re.compile(r"^[a-z][a-z0-9_-]{0,19}$")
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,59}$")
APPROVAL = ("auto", "always", "never")
MAX_REPLY_CHARS = 4000
DESCRIPTION_CHARS = 200           
PARAM_DESCRIPTION_CHARS = 100
MAX_TOOLS_PER_SERVER = 40
LOCAL = ("localhost", "127.0.0.1", "::1")
# A started program gets almost none of this app's environment (so the Groq key stays private). These are passed on, because without
# them npx / uvx cannot reach the internet through a company proxy and wait for minutes before giving up.
PASS_ON = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "NODE_EXTRA_CA_CERTS")
SCHEMA_NOISE = ("title", "$schema", "additionalProperties", "examples")


# ---------------------------------------------------------------------------------------------------------------- the description

def check_spec(spec: dict, commands=("python", "python3", "npx", "uvx", "node", "uv")) -> dict:
    """Validate a server description and return it in one standard shape. Raises ValueError with a plain message."""
    name = str(spec.get("name", "")).strip()
    if not NAME.match(name):
        raise ValueError("name must be 1-20 characters: lower-case letters, digits, - or _, starting with a letter (for example time)")
    transport = str(spec.get("transport") or ("http" if spec.get("url") else "stdio")).lower()
    if transport not in ("stdio", "http"):
        raise ValueError("transport must be 'stdio' (the agent starts the program) or 'http' (a streamable-HTTP server that is already running)")
    approval = str(spec.get("approval") or "auto").lower()
    if approval not in APPROVAL:
        raise ValueError("approval must be auto (ask for every tool that is not read-only), always or never")
    only = spec.get("tools") or []
    if not isinstance(only, list) or not all(isinstance(t, str) and t.strip() for t in only):
        raise ValueError("tools must be a list of the server's tool names to switch on, for example [\"get_current_time\"] (leave empty for all)")

    headers = spec.get("headers") or {}
    env = spec.get("env") or {}
    if not isinstance(headers, dict) or not all(HEADER.match(str(k)) and isinstance(v, str) for k, v in headers.items()):
        raise ValueError('headers must be a name -> text map, for example {"Authorization": "Bearer ${MY_KEY}"}')
    if not isinstance(env, dict) or not all(ENV_NAME.match(str(k)) and isinstance(v, str) for k, v in env.items()):
        raise ValueError('env must be a name -> text map, for example {"API_KEY": "${MY_KEY}"}')

    clean = {"name": name, "transport": transport, "approval": approval, "tools": [t.strip() for t in only],
             "command": "", "args": [], "env": {}, "url": "", "headers": {}}
    if transport == "stdio":
        command = str(spec.get("command", "")).strip()
        if not command:
            raise ValueError("a stdio server needs 'command', the program to start (for example python or npx)")
        if re.search(r"\s", command):
            raise ValueError("'command' is only the program name; put its arguments in 'args', for example command python and args [\"-m\", \"mcp_server_time\"]")
        if not commands:
            raise ValueError("starting programs is switched off (agent.mcp_commands is empty in config.yaml); register an http server instead")
        if re.sub(r"\.exe$", "", re.split(r"[\\/]", command)[-1].lower()) not in commands:
            raise ValueError(f"'{command}' is not allowed to start. Allowed programs: {', '.join(commands)} (change agent.mcp_commands in config.yaml)")
        args = spec.get("args") or []
        if not isinstance(args, list) or len(args) > 30 or not all(isinstance(a, str) and len(a) <= 500 for a in args):
            raise ValueError("args must be a list of up to 30 texts")
        if headers:
            raise ValueError("headers are for http servers; a stdio server gets 'env' instead")
        clean.update(command=command, args=args, env=env)
    else:
        url = str(spec.get("url", "")).strip()
        host = urlparse(url).hostname or ""
        if not re.match(r"^https?://[^\s/]+", url):
            raise ValueError("url must start with http:// or https:// (an MCP server's address usually ends in /mcp)")
        if headers and url.startswith("http://") and host not in LOCAL:
            raise ValueError("headers (your sign-in) would travel unencrypted over http://. Use an https:// address (http:// is only allowed for localhost)")
        if env:
            raise ValueError("env is for stdio servers; an http server gets 'headers' instead")
        clean.update(url=url, headers=headers)
    return clean


def public(spec: dict) -> dict:
    """The description as shown on the page / returned by the API: values are hidden unless they are ${ENV} references."""
    hide = lambda d: {k: (v if "${" in v else "(hidden)") for k, v in d.items()}
    return {**spec, "headers": hide(spec["headers"]), "env": hide(spec["env"])}


# ---------------------------------------------------------------------------------------------------------------- tool definitions

def slim(schema):
    """A tool's input schema without the parts that only cost tokens (titles, long texts), so more tools fit in Groq's limit."""
    if isinstance(schema, dict):
        out = {}
        for key, value in schema.items():
            if key in SCHEMA_NOISE and not isinstance(value, dict):
                continue
            if key == "description" and isinstance(value, str):
                value = value.strip().split("\n")[0][:PARAM_DESCRIPTION_CHARS]
            out[key] = value if key == "properties" and isinstance(value, dict) and not value else slim(value)
        return out
    if isinstance(schema, list):
        return [slim(x) for x in schema]
    return schema


def tool_entry(server: str, tool) -> dict:
    """One tool of a server, as it is kept in SQLite and shown to the model."""
    schema = slim(dict(getattr(tool, "input_schema", None) or {}))
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    ann = getattr(tool, "annotations", None)
    first = (tool.description or tool.name).strip()
    return {"name": f"{server}_{re.sub(r'[^A-Za-z0-9_-]', '_', tool.name)}"[:64], "tool": tool.name,
            "description": (first.split("\n\n")[0].replace("\n", " ") or tool.name)[:DESCRIPTION_CHARS],
            "schema": schema, "read_only": bool(getattr(ann, "read_only_hint", None))}


def estimate_tokens(entries: list[dict]) -> int:
    """About how many tokens these tool definitions add to EVERY request (a rough count: 3.5 characters per token)."""
    return sum(math.ceil(len(json.dumps({"name": e["name"], "description": e["description"], "parameters": e["schema"]})) / 3.5) for e in entries)


def needs_approval(approval: str, entry: dict) -> bool:
    return approval == "always" or (approval == "auto" and not entry["read_only"])


def to_text(result) -> str:
    """What the model reads: the text parts of the reply. Pictures and files are named, not sent (a text model could not read them)."""
    parts = []
    for part in getattr(result, "content", None) or []:
        kind = getattr(part, "type", "")
        if kind == "text":
            parts.append(part.text)
        elif kind == "resource" and getattr(getattr(part, "resource", None), "text", None):
            parts.append(part.resource.text)
        elif kind == "resource_link":
            parts.append(f"[link: {part.uri}]")
        else:
            parts.append(f"[{kind or 'data'} content not shown]")
    text = "\n".join(parts).strip()
    if not text and getattr(result, "structured_content", None):
        text = json.dumps(result.structured_content)
    return text if len(text) <= MAX_REPLY_CHARS else text[:MAX_REPLY_CHARS] + f"\n[reply cut at {MAX_REPLY_CHARS:,} characters]"


# ---------------------------------------------------------------------------------------------------------------- the connection

def leaves(error):
    """The real errors inside the nested groups that async code raises."""
    inner = getattr(error, "exceptions", None)
    return [x for e in inner for x in leaves(e)] if inner else [error]


def explain(error, statuses, spec) -> str:
    """A failure to connect, in words a person can act on."""
    leaf = leaves(error)[0]
    text, kind = str(leaf), type(leaf).__name__
    bad = [s for s in statuses if s in (401, 403)]
    if bad:
        return f"the server refused the sign-in (HTTP {bad[0]}). Check the headers, for example Authorization: Bearer ${{YOUR_KEY}}, and that the key is in .env"
    if 404 in statuses:
        return f"HTTP 404 from {spec['url']}: the address is probably wrong (MCP servers usually end in /mcp)"
    if isinstance(leaf, FileNotFoundError):
        return f"the program '{spec['command']}' was not found on this computer (is it installed and on the PATH?)"
    if spec["transport"] == "http" and ("Connect" in kind or isinstance(leaf, OSError)):
        return f"could not connect to {spec['url']}: is the server running?"
    if spec["transport"] == "stdio" and ("Closed" in kind or "closed" in text.lower() or "EOF" in text):
        return f"the program stopped before it answered. Run it in a terminal to see why: {spec['command']} {' '.join(spec['args'])}"
    return f"{kind}: {text}" if text else kind


class Connection:
    """One open link to one MCP server.

    The link lives in its own thread with its own event loop, because it has to stay open between calls and the rest of the app is not
    async. It is opened on the first use (start) and ends when the program stops, when close() is called, or when it breaks;
    the next call then opens a new one."""

    def __init__(self, spec: dict, connect_timeout: float = 60, call_timeout: float = 60):
        self.spec, self.connect_timeout, self.call_timeout = spec, connect_timeout, call_timeout
        self.lock = threading.Lock()
        self.thread = self.loop = self.task = self.session = None
        self.error = ""                                      # why the last connection ended badly (shown on the page)
        self.pid_note = ""

    def alive(self) -> bool:
        return bool(self.thread and self.thread.is_alive() and self.session is not None)

    def start(self) -> None:
        with self.lock:
            if self.alive():
                return
            self._stop()
            ready = Future()
            self.error = ""
            self.thread = threading.Thread(target=lambda: asyncio.run(self._main(ready)), daemon=True, name=f"mcp-{self.spec['name']}")
            self.thread.start()
            try:
                ready.result(self.connect_timeout)
            except FutureTimeout:
                self._stop()
                raise TimeoutError(f"the server did not answer within {self.connect_timeout:g} s (a program started with npx or uvx downloads itself the first time: try again)")
            except Exception:
                self._stop()
                raise

    async def _main(self, ready: Future) -> None:
        self.loop, self.task = asyncio.get_running_loop(), asyncio.current_task()
        statuses: list[int] = []
        try:
            async with self._open(statuses) as streams:
                from mcp import ClientSession
                async with ClientSession(streams[0], streams[1]) as session:
                    await session.initialize()
                    self.session = session
                    ready.set_result(True)
                    await asyncio.Event().wait()             # stay connected until close() cancels this task
        except asyncio.CancelledError:
            pass
        except BaseException as e:                           # could not start, or the server went away later
            self.error = explain(e, statuses, self.spec)
            if not ready.done():
                ready.set_exception(ValueError(self.error))
        finally:
            self.session = None

    def _open(self, statuses):
        """The transport: start the program (stdio), or open a streamable-HTTP session with the headers."""
        s = self.spec
        if s["transport"] == "stdio":
            from mcp import StdioServerParameters, stdio_client
            command = sys.executable if s["command"] in ("python", "python3") else s["command"]       # the same Python that runs this app
            env = {k: os.environ[k] for name in PASS_ON for k in (name, name.lower()) if k in os.environ}
            env.update({k: _expand_env(v) for k, v in s["env"].items()})
            return stdio_client(StdioServerParameters(command=command, args=s["args"], env=env or None))
        import httpx2
        from mcp.client.streamable_http import streamable_http_client

        async def note(response):
            statuses.append(response.status_code)

        client = httpx2.AsyncClient(headers={k: _expand_env(v) for k, v in s["headers"].items()}, timeout=httpx2.Timeout(30, read=300), event_hooks={"response": [note]})
        return _http(streamable_http_client, s["url"], client)

    def call(self, tool: str, args: dict):
        self.start()
        session, loop = self.session, self.loop
        if session is None or loop is None:
            raise RuntimeError(f"the server '{self.spec['name']}' is not connected" + (f": {self.error}" if self.error else ""))
        future = asyncio.run_coroutine_threadsafe(session.call_tool(tool, args), loop)
        try:
            return future.result(self.call_timeout)
        except FutureTimeout:
            future.cancel()
            raise TimeoutError(f"{tool} took longer than {self.call_timeout:g} s")
        except Exception as e:                               # the link broke: forget it, the next call connects again
            self.close()
            raise RuntimeError(f"the server '{self.spec['name']}' failed: {explain(e, [], self.spec)} (it will be reconnected on the next call)")

    def list_tools(self) -> list:
        self.start()
        found, cursor = [], None
        for _ in range(10):                                   # a server may list its tools in pages
            future = asyncio.run_coroutine_threadsafe(self.session.list_tools(cursor=cursor) if cursor else self.session.list_tools(), self.loop)
            page = future.result(self.call_timeout)
            found += list(page.tools)
            cursor = getattr(page, "next_cursor", None)
            if not cursor:
                break
        return found

    def _stop(self) -> None:
        if self.loop and self.task and self.thread and self.thread.is_alive():
            try:
                self.loop.call_soon_threadsafe(self.task.cancel)
            except RuntimeError:
                pass
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=8)
        self.thread = self.loop = self.task = self.session = None

    def close(self) -> None:
        with self.lock:
            self._stop()


class _http:
    """Makes the HTTP client close together with the MCP session (one 'async with')."""

    def __init__(self, factory, url, client):
        self.factory, self.url, self.client = factory, url, client

    async def __aenter__(self):
        await self.client.__aenter__()
        self.cm = self.factory(self.url, http_client=self.client)
        try:
            return await self.cm.__aenter__()
        except BaseException:
            await self.client.__aexit__(None, None, None)
            raise

    async def __aexit__(self, *exc):
        try:
            return await self.cm.__aexit__(*exc)
        finally:
            await self.client.__aexit__(None, None, None)


# ---------------------------------------------------------------------------------------------------------------- the servers

class Server:
    """A registered server: its description, its copied tool list, and its (lazily opened) connection."""

    def __init__(self, spec: dict, entries: list[dict], connect_timeout=60, call_timeout=60):
        self.spec, self.entries = spec, entries
        self.connection = Connection(spec, connect_timeout, call_timeout)

    def call(self, tool: str, args: dict) -> str:
        result = self.connection.call(tool, args)
        text = to_text(result)
        if getattr(result, "is_error", False):
            raise RuntimeError(text or f"the tool {tool} reported an error")
        return text or "(the tool returned nothing)"

    def tools(self) -> list[StructuredTool]:
        made = []
        for entry in self.entries:
            def run(_tool=entry["tool"], **args):
                return self.call(_tool, {k: v for k, v in args.items() if v is not None})
            made.append(StructuredTool.from_function(
                func=run, name=entry["name"], description=entry["description"], args_schema=entry["schema"],
                metadata={"needs_approval": needs_approval(self.spec["approval"], entry), "mcp_server": self.spec["name"], "mcp_tool": entry["tool"]}))
        return made

    def status(self) -> str:
        if self.connection.alive():
            return "connected"
        return f"stopped: {self.connection.error}" if self.connection.error else "not started yet (it connects when a tool is first used)"


class McpServers:
    """The registered MCP servers, kept in SQLite (same file as the conversations)."""

    def __init__(self, path, commands=("python", "python3", "npx", "uvx", "node", "uv"), token_budget=1500, connect_timeout=60, call_timeout=60):
        self.path, self.commands, self.token_budget = str(path), tuple(commands), token_budget
        self.connect_timeout, self.call_timeout = connect_timeout, call_timeout
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._run("CREATE TABLE IF NOT EXISTS mcp_servers (name TEXT PRIMARY KEY, spec TEXT, tools TEXT, created REAL)")
        self.live: dict[str, Server] = {}
        for name, spec, tools in self._run("SELECT name, spec, tools FROM mcp_servers ORDER BY created"):
            self.live[name] = Server(json.loads(spec), json.loads(tools), connect_timeout, call_timeout)

    def _run(self, sql: str, args=()) -> list[tuple]:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, args).fetchall()

    def _entries(self, connection: Connection, spec: dict, own: str, taken) -> list[dict]:
        """Ask the server for its tools; keep the ones that are switched on; check the names and the token budget."""
        found = connection.list_tools()
        if not found:
            raise ValueError("the server connected but offers no tools")
        if spec["tools"]:
            missing = [t for t in spec["tools"] if t not in {x.name for x in found}]
            if missing:
                raise ValueError(f"the server has no tool called {missing}. Its tools: {', '.join(x.name for x in found)}")
            found = [x for x in found if x.name in spec["tools"]]
        entries = [tool_entry(spec["name"], t) for t in found]
        if len(entries) > MAX_TOOLS_PER_SERVER:
            raise ValueError(f"the server has {len(entries)} tools; at most {MAX_TOOLS_PER_SERVER} per server. Switch on some with \"tools\": [...]")
        names = [e["name"] for e in entries]
        clash = sorted({n for n in names if n in set(taken)} | {n for n in names if names.count(n) > 1})
        if clash:
            raise ValueError(f"tool name(s) {clash} are already used by another tool")
        if self.token_budget:
            others = sum(estimate_tokens(s.entries) for n, s in self.live.items() if n != own)
            mine = estimate_tokens(entries)
            if others + mine > self.token_budget:
                raise ValueError(
                    f"these {len(entries)} tools would add about {mine:,} tokens to every request (all servers together {others + mine:,}; the budget is {self.token_budget:,}, "
                    f"because Groq's free tier refuses a request over about 8,000 tokens). Switch on fewer tools with \"tools\": "
                    f"{json.dumps([x.name for x in found[:3]])} ... or raise agent.mcp_token_budget in config.yaml (0 = no limit) if you use Gemini or a paid plan")
        return entries

    def add(self, spec: dict, taken=()) -> dict:
        spec = check_spec(spec, self.commands)
        if spec["name"] in self.live:
            raise ValueError(f"a server called '{spec['name']}' already exists")
        server = Server(spec, [], self.connect_timeout, self.call_timeout)
        try:
            server.entries = self._entries(server.connection, spec, spec["name"], taken)
        except Exception:
            server.connection.close()
            raise
        self._run("INSERT INTO mcp_servers VALUES (?, ?, ?, ?)", (spec["name"], json.dumps(spec), json.dumps(server.entries), time.time()))
        self.live[spec["name"]] = server
        return self.describe(server)

    def remove(self, name: str) -> bool:
        server = self.live.pop(name, None)
        if server:
            server.connection.close()
        self._run("DELETE FROM mcp_servers WHERE name = ?", (name,))
        return server is not None

    def refresh(self, name: str, taken=()) -> dict:
        """Disconnect, connect again and copy the server's tool list afresh (after the server got new tools, or a fix)."""
        server = self.live.get(name)
        if not server:
            raise KeyError(name)
        server.connection.close()
        mine = {e["name"] for e in server.entries}
        server.entries = self._entries(server.connection, server.spec, name, [t for t in taken if t not in mine])
        self._run("UPDATE mcp_servers SET tools = ? WHERE name = ?", (json.dumps(server.entries), name))
        return self.describe(server)

    def tools(self) -> list[StructuredTool]:
        return [t for s in self.live.values() for t in s.tools()]

    def describe(self, server: Server) -> dict:
        s = server.spec
        return {**public(s), "status": server.status(), "tokens": estimate_tokens(server.entries),
                "tools": [{"name": e["name"], "tool": e["tool"], "description": e["description"], "read_only": e["read_only"],
                           "needs_approval": needs_approval(s["approval"], e)} for e in server.entries]}

    def listing(self) -> list[dict]:
        return [self.describe(s) for s in self.live.values()]

    def close_all(self) -> None:
        for server in self.live.values():
            server.connection.close()