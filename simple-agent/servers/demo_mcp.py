"""A small MCP server built for this project (R4: "one the student builds"). It has four tools:

    convert_units(value, from_unit, to_unit)   read-only   km/m/mi/ft, kg/g/lb, c/f
    text_stats(text)                           read-only   words, characters, sentences, longest word
    list_notes()                               read-only   the notes saved so far
    save_note(title, text)                     WRITES a line to data/mcp_notes.json (so the agent asks a person first)

Run it two ways (the agent starts the first one itself when you register it with "command"):

    python servers/demo_mcp.py                  # stdio: the agent starts it and talks to it over stdin/stdout
    python servers/demo_mcp.py --http 8801      # streamable HTTP at http://127.0.0.1:8801/mcp
                                                # needs DEMO_MCP_TOKEN=<a password> in .env (or the environment): every request must
                                                # carry the header   Authorization: Bearer <that password>
"""
import json
import os
import re
import sys
import time
from pathlib import Path

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError      # a failure the model should read: its message is passed on
from mcp.types import ToolAnnotations

NOTES = Path(os.environ.get("DEMO_MCP_NOTES") or Path(__file__).resolve().parent.parent / "data" / "mcp_notes.json")
READ_ONLY = ToolAnnotations(readOnlyHint=True)
server = MCPServer("demo-notes-and-units")

# every unit is stored as "how many base units is one of it"
LENGTH = {"m": 1.0, "km": 1000.0, "mi": 1609.344, "ft": 0.3048}
MASS = {"kg": 1.0, "g": 0.001, "lb": 0.45359237}


@server.tool(annotations=READ_ONLY)
def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert a number between units: km, m, mi, ft (length), kg, g, lb (mass), c, f (temperature)."""
    a, b = from_unit.strip().lower(), to_unit.strip().lower()
    for table in (LENGTH, MASS):
        if a in table and b in table:
            return f"{value:g} {a} = {value * table[a] / table[b]:.6g} {b}"
    if (a, b) == ("c", "f"):
        return f"{value:g} c = {value * 9 / 5 + 32:.6g} f"
    if (a, b) == ("f", "c"):
        return f"{value:g} f = {(value - 32) * 5 / 9:.6g} c"
    raise ToolError(f"cannot convert '{from_unit}' to '{to_unit}'. Known: km m mi ft, kg g lb, c f (both units from the same group)")


@server.tool(annotations=READ_ONLY)
def text_stats(text: str) -> str:
    """Count the words, characters and sentences of a text and find its longest word."""
    words = re.findall(r"[\w'-]+", text)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    longest = max(words, key=len) if words else ""
    return json.dumps({"words": len(words), "characters": len(text), "sentences": len(sentences), "longest_word": longest})


def read_notes() -> list[dict]:
    return json.loads(NOTES.read_text()) if NOTES.exists() else []


@server.tool(annotations=READ_ONLY)
def list_notes() -> str:
    """List the notes saved so far (newest last)."""
    notes = read_notes()
    return "\n".join(f"{i + 1}. {n['title']}: {n['text']}" for i, n in enumerate(notes)) or "(no notes yet)"


@server.tool()
def save_note(title: str, text: str) -> str:
    """Save a note (it is written to a file on the computer that runs this server)."""
    if not title.strip():
        raise ToolError("title must not be empty")
    NOTES.parent.mkdir(parents=True, exist_ok=True)
    notes = read_notes() + [{"title": title.strip(), "text": text, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}]
    NOTES.write_text(json.dumps(notes, indent=2))
    return f"saved note {len(notes)}: {title.strip()}"


def bearer_only(app, token: str):
    """Wrap the web app so a request without 'Authorization: Bearer <token>' gets 401 before it reaches any tool."""
    async def guard(scope, receive, send):
        if scope["type"] == "http":
            sent = dict(scope["headers"]).get(b"authorization", b"").decode()
            if sent != f"Bearer {token}":
                body = b'{"error": "missing or wrong Authorization header"}'
                await send({"type": "http.response.start", "status": 401, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
        await app(scope, receive, send)
    return guard


if __name__ == "__main__":
    if "--http" in sys.argv:
        import uvicorn
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent.parent / ".env")      # so DEMO_MCP_TOKEN can live in the same .env the agent reads
        port = int(sys.argv[sys.argv.index("--http") + 1])
        token = os.environ.get("DEMO_MCP_TOKEN", "")
        if not token:
            sys.exit("set DEMO_MCP_TOKEN first: the HTTP version refuses to run without a password")
        uvicorn.run(bearer_only(server.streamable_http_app(), token), host="127.0.0.1", port=port, log_level="warning")
    else:
        server.run()                                     # stdio