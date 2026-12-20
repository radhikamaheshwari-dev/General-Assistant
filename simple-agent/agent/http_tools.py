"""Tools that are registered while the app is running (from the page, or POST /api/tools), with no change to the agent.

A registered tool is an HTTP API described by a JSON schema:

    {"name": "github_repo", "description": "Public facts about a GitHub repository",
     "method": "GET", "url": "https://api.github.com/repos/{owner}/{repo}",
     "parameters": {"type": "object", "required": ["owner", "repo"],
                    "properties": {"owner": {"type": "string", "description": "account name"},
                                   "repo":  {"type": "string", "description": "repository name"}}},
     "headers": {"Authorization": "Bearer ${GITHUB_TOKEN}"}}          # optional; ${NAME} is read from the environment / .env

When the model calls it:  {name} placeholders in the URL are filled in; the other arguments go into the query string (GET)
or a JSON body (POST). An error reply (HTTP 4xx/5xx, timeout, missing argument) goes back to the model like any tool error.
The specs are kept in the same SQLite file as the conversations, so they survive a restart.
"""
import json
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

import httpx
from langchain_core.tools import StructuredTool

NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,39}$")
HEADER = re.compile(r"^[A-Za-z0-9-]{1,60}$")
TYPES = ("string", "number", "integer", "boolean")
MAX_REPLY_CHARS = 4000


def check_spec(spec: dict) -> dict:
    """Validate a tool description and return it in one standard shape. Raises ValueError with a plain message."""
    name = str(spec.get("name", "")).strip()
    if not NAME.match(name):
        raise ValueError("name must be 1-40 letters, digits or _ and must not start with a digit (for example get_weather)")
    description = str(spec.get("description", "")).strip()
    if not description:
        raise ValueError("description is required: it is what the model reads to decide when to use the tool")
    method = str(spec.get("method") or "GET").upper()
    if method not in ("GET", "POST"):
        raise ValueError("method must be GET or POST")
    url = str(spec.get("url", "")).strip()
    if not re.match(r"^https?://[^\s/]+", url):
        raise ValueError("url must start with http:// or https://")

    schema = spec.get("parameters") or {}
    if not isinstance(schema, dict) or schema.get("type", "object") != "object" or not isinstance(schema.get("properties", {}), dict):
        raise ValueError('parameters must be a JSON schema object: {"type": "object", "properties": {...}, "required": [...]}')
    properties = {}
    for key, prop in schema.get("properties", {}).items():
        if not NAME.match(key):
            raise ValueError(f"parameter name '{key}' must be letters, digits or _")
        if not isinstance(prop, dict) or prop.get("type") not in TYPES:
            raise ValueError(f"parameter '{key}' needs a type: one of {', '.join(TYPES)}")
        clean = {"type": prop["type"], "description": str(prop.get("description", ""))}
        if prop.get("enum"):
            clean["enum"] = list(prop["enum"])
        properties[key] = clean
    required = list(schema.get("required", []))
    for key in re.findall(r"{(\w+)}", url):                                   # a {placeholder} in the URL must be a parameter
        if key not in properties:
            raise ValueError(f"the url has {{{key}}} but there is no parameter called '{key}'")
        if key not in required:
            required.append(key)
    unknown = [k for k in required if k not in properties]
    if unknown:
        raise ValueError(f"required lists {unknown}, which are not in properties")

    headers = spec.get("headers") or {}
    if not isinstance(headers, dict) or not all(HEADER.match(str(k)) and isinstance(v, str) for k, v in headers.items()):
        raise ValueError("headers must be a name -> text map, for example {\"Authorization\": \"Bearer ${MY_KEY}\"}")
    return {"name": name, "description": description, "method": method, "url": url,
            "parameters": {"type": "object", "properties": properties, "required": required}, "headers": headers}


def _expand_env(text: str) -> str:
    """'Bearer ${MY_KEY}' -> the value of MY_KEY from the environment (.env), so secrets need not be stored in the database."""
    def value(match):
        found = os.environ.get(match.group(1))
        if not found:
            raise ValueError(f"environment variable {match.group(1)} is not set (put it in .env and restart)")
        return found
    return re.sub(r"\$\{(\w+)\}", value, text)


def make_http_tool(spec: dict) -> StructuredTool:
    """Turn a tool description into a LangChain tool the agent can call."""
    spec = check_spec(spec)
    schema = spec["parameters"]

    def call(**args) -> str:
        args = {k: v for k, v in args.items() if k in schema["properties"] and v is not None and v != ""}
        missing = [k for k in schema["required"] if k not in args]
        if missing:
            raise ValueError(f"missing required parameter(s): {', '.join(missing)}")
        url = spec["url"]
        for key in re.findall(r"{(\w+)}", url):
            url = url.replace("{" + key + "}", quote(str(args.pop(key)), safe=""))
        headers = {k: _expand_env(v) for k, v in spec["headers"].items()}
        if spec["method"] == "GET":
            reply = httpx.get(url, params=args, headers=headers, timeout=15, follow_redirects=True)
        else:
            reply = httpx.post(url, json=args, headers=headers, timeout=15, follow_redirects=True)
        if reply.status_code >= 400:
            raise RuntimeError(f"HTTP {reply.status_code} from {spec['method']} {url}: {reply.text[:300]}")
        text = reply.text
        return text if len(text) <= MAX_REPLY_CHARS else text[:MAX_REPLY_CHARS] + f"\n[reply cut at {MAX_REPLY_CHARS:,} characters]"

    return StructuredTool.from_function(func=call, name=spec["name"], description=spec["description"], args_schema=schema)


def public(spec: dict) -> dict:
    """The spec as shown on the page / returned by the API: header values are hidden unless they are ${ENV} references."""
    shown = {k: (v if "${" in v else "(hidden)") for k, v in spec["headers"].items()}
    return {**spec, "source": "http", "headers": shown}


class CustomTools:
    """The registered tools, kept in SQLite (same file as the conversations)."""

    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._run("CREATE TABLE IF NOT EXISTS custom_tools (name TEXT PRIMARY KEY, spec TEXT, created REAL)")

    def _run(self, sql: str, args=()) -> list[tuple]:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, args).fetchall()

    def add(self, spec: dict, taken=()) -> dict:
        spec = check_spec(spec)
        if spec["name"] in taken or self._run("SELECT 1 FROM custom_tools WHERE name = ?", (spec["name"],)):
            raise ValueError(f"a tool called '{spec['name']}' already exists")
        self._run("INSERT INTO custom_tools VALUES (?, ?, ?)", (spec["name"], json.dumps(spec), time.time()))
        return spec

    def remove(self, name: str) -> bool:
        found = bool(self._run("SELECT 1 FROM custom_tools WHERE name = ?", (name,)))
        self._run("DELETE FROM custom_tools WHERE name = ?", (name,))
        return found

    def specs(self) -> list[dict]:
        return [json.loads(row[0]) for row in self._run("SELECT spec FROM custom_tools ORDER BY created")]

    def tools(self) -> list[StructuredTool]:
        return [make_http_tool(s) for s in self.specs()]
