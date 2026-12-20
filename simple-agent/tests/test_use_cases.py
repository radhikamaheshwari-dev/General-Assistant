"""R1: one agent, many use cases. A use case is a config file + (optionally) a skill, a tool file and some documents.
No Python in agent/ or main.py changes between the use cases below: the same create_app runs all of them."""
import json
import re
import shutil
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, ToolMessage
from qdrant_client import QdrantClient

from agent.config import load_settings
from agent.graph import text_of
from main import create_app

from .fakes import HashEmbeddings, ScriptedModel, calls, says

ROOT = Path(__file__).resolve().parent.parent


def build(settings, script, **kwargs):
    model = ScriptedModel(script=script)
    return TestClient(create_app(settings, llm=model, embeddings=HashEmbeddings(), client=QdrantClient(":memory:"), **kwargs)), model


def chat(c, message, thread_id=None):
    thread_id = thread_id or c.post("/api/threads").json()["id"]
    body = c.post(f"/api/threads/{thread_id}/chat", json={"message": message}).text
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


def said(events):
    return "".join(e["text"] for e in events if e["type"] == "token")


def labels(text):
    return re.findall(r"\[([^\[\]]+? > [^\[\]]+?)\]", text)


def support_desk(tmp_path):
    s = load_settings(str(ROOT / "configs" / "support-desk.yaml"))
    s.database = str(tmp_path / "desk.db")
    s.qdrant.collection = f"desk_{uuid.uuid4().hex[:6]}"
    return s


def test_R1_an_it_helpdesk_is_defined_only_by_a_config_file(tmp_path):
    prompts = []

    def script(messages):
        prompts.append(text_of(messages[0].content))
        if isinstance(messages[-1], ToolMessage):
            top = labels(messages[-1].content)[0]
            return says(f"Restart the client and check UDP port 4500 [{top}].")
        return calls("search_knowledge", query=text_of(messages[-1].content))

    s = support_desk(tmp_path)
    c, model = build(s, script)

    # 1. the tools are exactly the ones the file lists (no internet search, no document upload search)
    offered = [t["name"] for t in c.get("/api/config").json()["tools"]]
    assert offered == ["search_knowledge", "calculator", "current_time", "update_plan", "remember", "propose_lesson"]

    # 2. the knowledge base was created and loaded from the file's 'knowledge:' section
    kb = c.get("/api/kb").json()
    assert [k["name"] for k in kb] == ["it-helpdesk"] and [d["name"] for d in kb[0]["documents"]] == ["vpn.md", "passwords.md", "hardware.md"]

    # 3. a question is answered from the documents, with a checked citation of the right file and section
    events = chat(c, "My VPN shows error 809, what do I do?")
    check = [e for e in events if e["type"] == "citation_check"]
    assert len(check) == 1 and check[0]["ok"] is True and check[0]["cited"] == ["vpn.md > VPN access / Connection problems"]
    assert "error 809" in c.post("/api/kb/it-helpdesk/search", json={"query": "error 809"}).json()[0]["text"]

    # 4. the system prompt and the skills come from the file
    assert "IT helpdesk assistant of a company" in prompts[-1] and "## Skill: helpdesk-tone" in prompts[-1] and "## Skill: cite-sources" in prompts[-1]
    assert model.bound == offered

    # 5. another question goes to another document
    top = c.post("/api/kb/it-helpdesk/search", json={"query": "stolen laptop report phone extension"}).json()[0]
    assert (top["doc"], top["section"]) == ("hardware.md", "Laptops and equipment / Lost or stolen devices")


def test_R1_the_general_assistant_and_the_helpdesk_are_the_same_code_with_different_files(tmp_path, settings):
    desk = support_desk(tmp_path)
    general = settings
    a, _ = build(desk, lambda m: says("desk"))
    b, _ = build(general, lambda m: says("general"))
    assert [t["name"] for t in a.get("/api/config").json()["tools"]] != [t["name"] for t in b.get("/api/config").json()["tools"]]
    assert "web_search" in [t["name"] for t in b.get("/api/config").json()["tools"]] and "web_search" not in [t["name"] for t in a.get("/api/config").json()["tools"]]
    assert b.get("/api/kb").json() == [], "the general assistant has no knowledge base unless one is created"


def test_R1_the_same_build_handles_three_unrelated_requests(settings):
    """Summarise a file, write a script, do a calculation: three kinds of work, one agent, no code changed in between."""
    seen = {}

    def script(messages):
        last = messages[-1]
        ask = next(text_of(m.content) for m in reversed(messages) if isinstance(m, HumanMessage) and not m.additional_kwargs.get("file_name"))
        seen[ask] = messages
        if isinstance(last, ToolMessage):
            return says(f"The result is {last.content}.")
        if "summarise" in ask:
            file = next(text_of(m.content) for m in messages if isinstance(m, HumanMessage) and m.additional_kwargs.get("file_name"))
            return says("Summary: " + ("the meeting moved to Friday" if "moved to Friday" in file else "NO FILE SEEN"))
        if "script" in ask:
            return says("```python\nimport sys\nprint(sum(int(x) for x in sys.argv[1:]))\n```")
        return calls("calculator", expression="12 * 12")

    c, _ = build(settings, script)
    t1, t2, t3 = (c.post("/api/threads").json()["id"] for _ in range(3))

    c.post(f"/api/threads/{t1}/upload", files={"file": ("notes.txt", b"Team notes: the meeting moved to Friday at 10.", "text/plain")})
    one = chat(c, "please summarise the file", t1)
    two = chat(c, "write a script that adds numbers from the command line", t2)
    three = chat(c, "what is 12 squared?", t3)

    assert said(one) == "Summary: the meeting moved to Friday" and not [e for e in one if e["type"] == "tool_call"]
    assert said(two).startswith("```python") and not [e for e in two if e["type"] == "tool_call"]
    assert [e["name"] for e in three if e["type"] == "tool_call"] == ["calculator"] and said(three) == "The result is 144."
    assert all(e["type"] != "error" for run in (one, two, three) for e in run)


def test_R1_a_brand_new_use_case_is_only_new_files(tmp_path):
    """A recipe assistant, made in a temporary folder from: a config file, a skill, a document and ONE new tool file."""
    (tmp_path / "tools").mkdir()
    (tmp_path / "skills" / "kitchen-voice").mkdir(parents=True)
    (tmp_path / "docs").mkdir()
    shutil.copy(ROOT / "tools" / "search_knowledge.py", tmp_path / "tools" / "search_knowledge.py")
    (tmp_path / "tools" / "convert_units.py").write_text('''from langchain_core.tools import tool


@tool
def convert_units(grams: float) -> str:
    """Convert grams to ounces. Use it when a recipe gives grams and the user wants ounces."""
    return f"{grams} g = {grams / 28.35:.1f} oz"
''')
    (tmp_path / "skills" / "kitchen-voice" / "SKILL.md").write_text("---\nname: kitchen-voice\ndescription: tone\n---\nTalk like a friendly chef.")
    (tmp_path / "docs" / "pancakes.md").write_text("# Pancakes\n\n## Batter\nMix 200 g flour, 2 eggs and 300 ml milk. Rest the batter for 20 minutes.\n")
    (tmp_path / "config.yaml").write_text(f"""
database: {tmp_path / 'recipes.db'}
qdrant: {{collection: recipes_{uuid.uuid4().hex[:6]}}}
knowledge:
  - name: cookbook
    files: [{tmp_path / 'docs' / 'pancakes.md'}]
agent:
  tools: [search_knowledge, convert_units]
  skills: [kitchen-voice]
  system_prompt: You are a recipe assistant. Search the cookbook before answering.
""")
    settings = load_settings(str(tmp_path / "config.yaml"))
    prompts = []

    def script(messages):
        prompts.append(text_of(messages[0].content))
        done = [m for m in messages if isinstance(m, ToolMessage)]
        if not done:
            return calls("search_knowledge", query="pancake batter")
        if len(done) == 1:
            return calls("convert_units", grams=200)
        return says(f"Use 200 g flour, about 7.1 oz [{labels(done[0].content)[0]}].")

    c, model = build(settings, script, tools_dir=tmp_path / "tools", skills_dir=tmp_path / "skills")
    assert [t["name"] for t in c.get("/api/config").json()["tools"]] == ["search_knowledge", "convert_units"]
    events = chat(c, "How much flour for pancakes, in ounces?")
    assert [e["name"] for e in events if e["type"] == "tool_call"] == ["search_knowledge", "convert_units"]
    assert [e for e in events if e["type"] == "tool_result"][1]["content"] == "200.0 g = 7.1 oz"
    assert [e["cited"] for e in events if e["type"] == "citation_check"] == [["pancakes.md > Pancakes / Batter"]]
    assert "recipe assistant" in prompts[-1] and "friendly chef" in prompts[-1]


def test_a_knowledge_base_in_the_config_that_cannot_be_loaded_does_not_stop_the_app_and_is_retried(tmp_path):
    class Down(HashEmbeddings):
        def embed_documents(self, texts):
            raise ConnectionError("Ollama is not running")

    s = support_desk(tmp_path)
    qdrant = QdrantClient(":memory:")
    app = create_app(s, llm=ScriptedModel(script=lambda m: says("ok")), embeddings=Down(), client=qdrant)
    c = TestClient(app)
    assert c.get("/api/kb").json() == [], "nothing half-loaded is left behind"
    assert c.get("/api/config").status_code == 200
    again = TestClient(create_app(s, llm=ScriptedModel(script=lambda m: says("ok")), embeddings=HashEmbeddings(), client=qdrant))
    assert [k["name"] for k in again.get("/api/kb").json()] == ["it-helpdesk"], "the next start loads it"
    assert [d["name"] for d in again.get("/api/kb").json()[0]["documents"]] == ["vpn.md", "passwords.md", "hardware.md"]
