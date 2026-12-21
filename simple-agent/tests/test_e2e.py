"""End-to-end scenarios: ONE agent build, many kinds of requests.
Only the language model is scripted; the graph, the tools, the SQLite state, Qdrant and the web API are all real."""
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agent.graph import build_agent, text_of
from main import create_app

from .conftest import answer, run
from .fakes import HashEmbeddings, ScriptedModel, calls, make_pdf, says


INFO_EVENTS = ("log", "run_start", "memory_read", "memory_write", "plan")


def types(events):
    """The kinds of event, without the informational ones that only feed the page's timeline (tested separately)."""
    return [e["type"] for e in events if e["type"] not in INFO_EVENTS]


# 1 ---------------------------------------------------------------- plain conversation, streamed
def test_plain_chat_streams_the_answer_piece_by_piece(make_agent):
    reply = "Hello! I am a general assistant, ask me anything."
    events = run(make_agent(lambda m: says(reply)), "t1", "hi")
    tokens = [e for e in events if e["type"] == "token"]
    assert len(tokens) >= 5, "the answer must arrive in several pieces, not one block"
    assert answer(events) == reply
    assert types(events)[-1] == "done" and "error" not in types(events) and "tool_call" not in types(events)


# 2 ---------------------------------------------------------------- the loop: tool call -> tool response -> answer
def test_tool_call_result_goes_back_to_the_model(make_agent):
    def script(messages):
        if isinstance(messages[-1], ToolMessage):
            return says(f"17 times 23 is {messages[-1].content}.")
        return calls("calculator", expression="17 * 23")

    events = run(make_agent(script), "t2", "What is 17 * 23?")
    assert types(events).index("tool_call") < types(events).index("tool_result") < types(events).index("token")
    assert [e for e in events if e["type"] == "tool_result"][0]["content"] == "391"
    assert answer(events) == "17 times 23 is 391."


# 3 ---------------------------------------------------------------- internet search
def test_internet_search(make_agent, monkeypatch):
    class FakeDDGS:                                  # the real one needs the internet
        def __init__(self, timeout=None): pass
        def text(self, query, max_results=5):
            return [{"title": "LangGraph 1.0 released", "href": "https://example.com/langgraph-1", "body": "LangGraph is stable."}]
    monkeypatch.setattr("ddgs.DDGS", FakeDDGS)

    def script(messages):
        if isinstance(messages[-1], ToolMessage):
            return says("LangGraph is stable. Sources: https://example.com/langgraph-1")
        return calls("web_search", query="langgraph latest version")

    events = run(make_agent(script), "t3", "What is new in LangGraph?")
    result = [e for e in events if e["type"] == "tool_result"][0]
    assert result["name"] == "web_search" and "https://example.com/langgraph-1" in result["content"]
    assert "https://example.com/langgraph-1" in answer(events)


# 4 ---------------------------------------------------------------- a failing tool does not break the run
def test_tool_error_is_given_to_the_model_which_recovers(make_agent):
    def script(messages):
        last = messages[-1]
        if isinstance(last, ToolMessage) and last.status == "error":
            return calls("calculator", expression="10 / 2")           # fix the call after reading the error
        if isinstance(last, ToolMessage):
            return says(f"The answer is {last.content}.")
        return calls("calculator", expression="10 / 0")

    events = run(make_agent(script), "t4", "ten divided by zero?")
    results = [e for e in events if e["type"] == "tool_result"]
    assert results[0]["error"] is True and "division by zero" in results[0]["content"]
    assert results[1]["error"] is False and results[1]["content"] == "5.0"
    assert answer(events) == "The answer is 5.0." and "error" not in types(events)


def test_a_tool_the_model_invents_is_also_just_an_error_message(make_agent):
    def script(messages):
        if isinstance(messages[-1], ToolMessage):
            return says("I could not use that tool.")
        return calls("hack_the_planet")

    events = run(make_agent(script), "t4b", "do it")
    assert [e for e in events if e["type"] == "tool_result"][0]["error"] is True
    assert answer(events) == "I could not use that tool."


# 5 ---------------------------------------------------------------- questions about uploaded files (txt + pdf)
POLICY = "\n\n".join([
    "Vacation policy. Every employee receives 24 days of paid leave per calendar year. Unused leave carries over once.",
    "Remote work policy. Staff may work from home on Wednesdays and Fridays. A laptop is provided.",
    "Expense policy. Travel expenses must be submitted within 30 days with receipts attached.",
    "Security policy. Passwords must be changed every 90 days. Lost devices go to the helpdesk.",
    "Parking policy. Visitors park in lot B. Employee badges open the north gate only.",
    "Training policy. Each person gets a learning budget of 20000 rupees for courses and books.",
    "Holiday calendar. The office is closed on 26 January, 15 August and 2 October.",
    "Onboarding. New joiners meet the manager on day one and receive their laptop and badge.",
])                                                    # 8 short paragraphs = 8 chunks in the tests (chunk size 150)


def ask_documents_script(messages):
    if isinstance(messages[-1], ToolMessage):
        return says("From the files: " + messages[-1].content)
    return calls("search_documents", query=text_of(messages[-1].content))


def test_question_answering_over_an_uploaded_text_file(make_agent, store):
    assert store.add_file("docs-1", "policy.txt", POLICY.encode()) == 8
    events = run(make_agent(ask_documents_script), "docs-1", "How many days of paid leave do employees get per year?")
    found = [e for e in events if e["type"] == "tool_result"][0]["content"]
    assert found.startswith("[policy.txt]\nVacation policy") and "24 days of paid leave" in found     # best match first
    assert found.count("[policy.txt]") == 4 < 8, "only the best 4 of the 8 chunks are sent to the model, not the whole file"


def test_question_answering_over_an_uploaded_pdf_reports_the_page(make_agent, store):
    pdf = make_pdf(["Chapter one covers the history of the company founded in 1999",
                    "Chapter two explains the refund process: refunds are paid within 14 days of the return"])
    store.add_file("docs-2", "handbook.pdf", pdf)
    events = run(make_agent(ask_documents_script), "docs-2", "Within how many days are refunds paid after the return?")
    found = [e for e in events if e["type"] == "tool_result"][0]["content"]
    assert "[handbook.pdf, page 2]" in found and "14 days" in found


def test_uploaded_files_stay_inside_their_own_conversation(make_agent, store):
    store.add_file("docs-3", "policy.txt", POLICY.encode())
    events = run(make_agent(ask_documents_script), "someone-else", "How many days of paid leave?")
    assert "No matching passages" in [e for e in events if e["type"] == "tool_result"][0]["content"]


def test_a_pdf_without_text_is_refused_clearly(store):
    with pytest.raises(ValueError, match="No text found"):
        store.add_file("docs-4", "scan.pdf", make_pdf([""]))


# 6 ---------------------------------------------------------------- threads + persistence across restarts
def test_conversations_are_saved_and_survive_a_restart(make_agent):
    def script(messages):
        humans = [text_of(m.content) for m in messages if isinstance(m, HumanMessage)]
        if "my name is" in humans[-1].lower():
            return says("Nice to meet you, Ravi.")
        return says("Your name is Ravi." if any("Ravi" in h for h in humans[:-1]) else "I do not know your name.")

    run(make_agent(script), "thread-a", "My name is Ravi")
    restarted = make_agent(script)                    # a brand-new Agent on the same database file = a server restart
    assert answer(run(restarted, "thread-a", "What is my name?")) == "Your name is Ravi."
    assert answer(run(restarted, "thread-b", "What is my name?")) == "I do not know your name."      # separate thread
    assert [m["role"] for m in restarted.history("thread-a")] == ["user", "assistant", "user", "assistant"]


# 7 ---------------------------------------------------------------- plugging in a capability without touching the agent
def test_a_new_tool_file_plugs_in_through_config_only(settings, tmp_path):
    (tmp_path / "shout.py").write_text(
        "from langchain_core.tools import tool\n\n@tool\ndef shout(text: str) -> str:\n"
        "    \"\"\"Return the text in capital letters.\"\"\"\n    return text.upper() + '!'\n")
    settings.agent.tools = ["shout"]                  # this is the only 'registration' step

    def script(messages):
        if isinstance(messages[-1], ToolMessage):
            return says(messages[-1].content)
        return calls("shout", text="hi")

    model = ScriptedModel(script=script)
    agent = build_agent(settings, llm=model, tools_dir=tmp_path)
    assert model.bound == ["shout"]                   # tools that are not switched on are not offered to the model
    assert answer(run(agent, "t7", "shout hi")) == "HI!"


def test_unknown_tool_name_in_config_fails_with_a_helpful_message(settings):
    settings.agent.tools = ["calculator", "teleport"]
    with pytest.raises(ValueError, match=r"unknown tool.*teleport.*calculator"):
        build_agent(settings, llm=ScriptedModel(script=lambda m: says("x")))


def test_skills_from_config_are_added_to_the_system_prompt(make_agent):
    seen = {}

    def script(messages):
        seen["system"] = [m for m in messages if isinstance(m, SystemMessage)][0].content
        return says("ok")

    run(make_agent(script), "t7b", "hi")
    assert "general-purpose assistant" in seen["system"] and "Sources:" in seen["system"]      # prompt + cite-sources skill
    assert "name: cite-sources" not in seen["system"]                                           # the file header is not sent


# 8 ---------------------------------------------------------------- runaway loop is stopped and the thread stays usable
def test_a_runaway_tool_loop_is_stopped_by_max_steps(settings, make_agent):
    settings.agent.max_steps = 3

    def script(messages):
        if isinstance(messages[-1], HumanMessage) and "hello" in messages[-1].content:
            return says("Hello, I am back to normal.")
        return calls("current_time")                  # otherwise never gives a final answer

    agent = make_agent(script)
    events = run(agent, "t8", "loop forever")
    assert types(events).count("tool_call") == 3
    assert [e for e in events if e["type"] == "error"][0]["message"].startswith("Stopped after 3 tool rounds")
    assert types(events)[-1] == "done"
    assert answer(run(agent, "t8", "hello again")) == "Hello, I am back to normal."          # the saved state is still valid


# 9 ---------------------------------------------------------------- the web API: threads, upload, streaming chat, history
def test_web_api_end_to_end(settings, qdrant):
    def script(messages):
        if isinstance(messages[-1], ToolMessage):
            return says("Paid leave is 24 days.")
        return calls("search_documents", query="paid leave days")

    settings.documents.direct_max_chars = 100            # the policy file (about 750 characters) counts as a large file here
    app = create_app(settings, llm=ScriptedModel(script=script), embeddings=HashEmbeddings(), client=qdrant)
    c = TestClient(app)
    try:
        assert {t["name"] for t in c.get("/api/config").json()["tools"]} == {"web_search", "search_documents", "search_knowledge", "calculator", "current_time", "update_plan", "remember", "propose_lesson", "look_at_image", "analyze_data", "write_file"}
        assert c.get("/").status_code == 200

        tid = c.post("/api/threads").json()["id"]
        up = c.post(f"/api/threads/{tid}/upload", files={"file": ("policy.txt", POLICY.encode(), "text/plain")})
        assert up.status_code == 200 and up.json()["mode"] == "indexed" and up.json()["chunks"] >= 1
        assert c.post(f"/api/threads/{tid}/upload", files={"file": ("virus.exe", b"x", "application/octet-stream")}).status_code == 400
        assert c.get(f"/api/threads/{tid}/files").json()[0]["name"] == "policy.txt"

        with c.stream("POST", f"/api/threads/{tid}/chat", json={"message": "How many days of paid leave?"}) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
        assert types(events)[0] == "tool_call" and types(events)[-1] == "done"
        assert answer(events) == "Paid leave is 24 days."

        assert [m["role"] for m in c.get(f"/api/threads/{tid}/messages").json() if m["role"] != "file"] == ["user", "assistant", "tool", "assistant"]
        assert c.get("/api/threads").json()[0]["title"] == "How many days of paid leave?"
        assert c.get("/api/threads/nope/messages").status_code == 404
    finally:
        if qdrant.collection_exists(settings.qdrant.collection):
            qdrant.delete_collection(settings.qdrant.collection)


# 10 --------------------------------------------------------------- small files go straight to the model (no embeddings)
class NoEmbeddings(HashEmbeddings):
    """Fails the test if anything tries to embed: a small file must never reach the embedding model."""
    def embed_documents(self, texts):
        raise AssertionError("a small file must not be embedded")

    embed_query = embed_documents


def upload(c, tid, name, data):
    return c.post(f"/api/threads/{tid}/upload", files={"file": (name, data, "application/octet-stream")})


def test_a_small_file_goes_straight_to_the_model_without_embeddings(settings):
    from qdrant_client import QdrantClient
    seen = []

    def script(messages):                                  # what the model receives is recorded
        seen.append([text_of(m.content) for m in messages])
        return says("Employees get 24 days.") if "24 days" in " ".join(seen[-1]) else says("I do not know.")

    qdrant = QdrantClient(":memory:")
    app = create_app(settings, llm=ScriptedModel(script=script), embeddings=NoEmbeddings(), client=qdrant)
    c = TestClient(app)
    tid = c.post("/api/threads").json()["id"]

    up = upload(c, tid, "policy.txt", POLICY.encode())
    assert up.status_code == 200 and {k: v for k, v in up.json().items() if k not in ("log", "run_id")} == {"file": "policy.txt", "mode": "direct", "chunks": 0}
    assert "it is a small file: sent to the model as it is" in up.json()["log"]
    assert not qdrant.collection_exists(settings.qdrant.collection), "nothing was stored in Qdrant"
    assert c.get(f"/api/threads/{tid}/files").json() == [{"name": "policy.txt", "chunks": 0}]

    with c.stream("POST", f"/api/threads/{tid}/chat", json={"message": "How many days of paid leave?"}) as r:
        events = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    assert types(events) == ["token"] * (len(types(events)) - 1) + ["done"], "answered from the file, no tool needed"
    assert answer(events) == "Employees get 24 days."
    sent = " ".join(seen[-1])
    assert "uploaded the file 'policy.txt'" in sent and "Parking policy" in sent, "the WHOLE file reached the model"

    history = c.get(f"/api/threads/{tid}/messages").json()
    assert [m["role"] for m in history] == ["file", "user", "assistant"]
    assert "policy.txt" in history[0]["text"] and "Vacation policy" not in history[0]["text"]     # the page shows a note, not the text

    # The file is part of the saved conversation: after a restart (a new app on the same database) it is still there.
    c2 = TestClient(create_app(settings, llm=ScriptedModel(script=script), embeddings=NoEmbeddings(), client=qdrant))
    with c2.stream("POST", f"/api/threads/{tid}/chat", json={"message": "And the parking lot for visitors?"}) as r:
        list(r.iter_lines())
    assert "Parking policy" in " ".join(seen[-1])


def test_a_pdf_that_is_small_is_sent_whole_with_page_markers(settings):
    from qdrant_client import QdrantClient
    seen = []

    def script(messages):
        seen.append(" ".join(text_of(m.content) for m in messages))
        return says("ok")

    c = TestClient(create_app(settings, llm=ScriptedModel(script=script), embeddings=NoEmbeddings(), client=QdrantClient(":memory:")))
    tid = c.post("/api/threads").json()["id"]
    pdf = make_pdf(["Chapter one covers history", "Chapter two explains refunds within 14 days"])
    assert upload(c, tid, "handbook.pdf", pdf).json()["mode"] == "direct"
    c.post(f"/api/threads/{tid}/chat", json={"message": "hi"})          # (the whole stream is read here)
    assert "[page 1]\nChapter one" in seen[-1] and "[page 2]\nChapter two" in seen[-1]


def test_a_large_file_still_goes_through_qdrant(settings):
    from qdrant_client import QdrantClient
    qdrant = QdrantClient(":memory:")
    settings.documents.direct_max_chars = 200            # lower the limit instead of building a huge file
    c = TestClient(create_app(settings, llm=ScriptedModel(script=lambda m: says("ok")), embeddings=HashEmbeddings(), client=qdrant))
    tid = c.post("/api/threads").json()["id"]
    r = upload(c, tid, "policy.txt", POLICY.encode())
    assert r.json()["mode"] == "indexed" and r.json()["chunks"] >= 1
    assert qdrant.collection_exists(settings.qdrant.collection)
    note = [m for m in c.get(f"/api/threads/{tid}/messages").json() if m["role"] == "file"]
    assert len(note) == 1 and "large file" in note[0]["text"] and "policy.txt" in note[0]["text"], "only a short note is added to the conversation"
    assert POLICY.split(".")[0] not in note[0]["text"], "the file's text itself is not in the conversation"
    assert c.get(f"/api/threads/{tid}/files").json()[0]["chunks"] >= 1


def test_bad_uploads_are_refused_with_a_clear_message(settings):
    from qdrant_client import QdrantClient
    c = TestClient(create_app(settings, llm=ScriptedModel(script=lambda m: says("ok")), embeddings=NoEmbeddings(), client=QdrantClient(":memory:")))
    tid = c.post("/api/threads").json()["id"]
    assert "No text found" in upload(c, tid, "scan.pdf", make_pdf([""])).json()["detail"]
    assert upload(c, tid, "empty.txt", b"   \n ").status_code == 400
    broken = upload(c, tid, "broken.pdf", b"this is not a pdf")
    assert broken.status_code == 400 and "Could not read" in broken.json()["detail"]
    assert upload(c, tid, "x.exe", b"x").status_code == 400


def test_a_file_uploaded_in_the_middle_of_a_conversation_is_seen_by_the_next_question(settings):
    from qdrant_client import QdrantClient
    seen = []

    def script(messages):
        seen.append(" ".join(text_of(m.content) for m in messages))
        return says("ok")

    c = TestClient(create_app(settings, llm=ScriptedModel(script=script), embeddings=NoEmbeddings(), client=QdrantClient(":memory:")))
    tid = c.post("/api/threads").json()["id"]
    c.post(f"/api/threads/{tid}/chat", json={"message": "first question"})
    assert upload(c, tid, "policy.txt", POLICY.encode()).status_code == 200
    upload(c, tid, "second.txt", b"Second small file about parking.")
    c.post(f"/api/threads/{tid}/chat", json={"message": "second question"})
    assert len(seen) == 2, "uploading a file does not make the model answer by itself"
    assert "Parking policy" in seen[-1] and "Second small file" in seen[-1] and "first question" in seen[-1]
    assert [m["role"] for m in c.get(f"/api/threads/{tid}/messages").json()] == ["user", "assistant", "file", "file", "user", "assistant"]


# 11 --------------------------------------------------------------- the activity log: proof of what was (not) sent to the model
def test_the_log_shows_that_only_matching_chunks_were_sent(make_agent, store):
    store.add_file("log-1", "policy.txt", POLICY.encode())                    # 8 chunks in Qdrant
    model_saw = []

    def script(messages):
        model_saw.append(messages)
        return ask_documents_script(messages)

    events = run(make_agent(script), "log-1", "How many days of paid leave do employees get per year?")
    logs = [e["text"] for e in events if e["type"] == "log"]
    retrieval = [line for line in logs if line.startswith("search_documents")]
    assert len(retrieval) == 1 and "4 of 8 chunks retrieved from Qdrant" in retrieval[0] and "The whole file was not sent" in retrieval[0]
    assert any(line.startswith("Tool search_documents finished after") for line in logs)         # timing
    assert any(line.startswith("Model asked for the tool search_documents after") for line in logs)

    # What the model actually received is exactly the 4 passages. The log note itself stays out of the prompt.
    sent = model_saw[-1][-1]
    assert isinstance(sent, ToolMessage) and sent.content.count("[policy.txt]") == 4
    assert "chunks retrieved" not in sent.content and len(sent.content) < len(POLICY)
    assert [e["type"] for e in events].index("log") < [e["type"] for e in events].index("tool_call")     # logs arrive live, in order


def test_log_lines_are_saved_with_the_conversation_and_written_to_the_terminal(settings, caplog):
    import logging
    from qdrant_client import QdrantClient
    caplog.set_level(logging.INFO, logger="agent")
    qdrant = QdrantClient(":memory:")
    settings.documents.direct_max_chars = 200                                   # the policy file counts as large
    script = lambda m: says("From the files: " + m[-1].content) if isinstance(m[-1], ToolMessage) else calls("search_documents", query="paid leave")
    app = create_app(settings, llm=ScriptedModel(script=script), embeddings=HashEmbeddings(), client=qdrant)
    c = TestClient(app)
    tid = c.post("/api/threads").json()["id"]

    up = upload(c, tid, "policy.txt", POLICY.encode()).json()
    assert up["mode"] == "indexed" and "chunks, embedded with Ollama and stored in Qdrant" in up["log"] and "NOT sent to the model" in up["log"]
    c.post(f"/api/threads/{tid}/chat", json={"message": "How many days of paid leave?"})

    history = c.get(f"/api/threads/{tid}/messages").json()                      # reopening the conversation later
    tool = [m for m in history if m["role"] == "tool"][0]
    assert "chunks retrieved from Qdrant" in tool["log"] and "sent to the model" in tool["log"]
    assert "stored in Qdrant" in caplog.text and "chunks retrieved from Qdrant" in caplog.text      # and in the terminal log


def test_the_log_does_not_claim_the_file_was_held_back_when_every_chunk_was_sent(make_agent, store):
    store.add_file("log-2", "tiny.txt", b"Only one short paragraph about parking in lot B.")     # a single chunk
    events = run(make_agent(ask_documents_script), "log-2", "where is parking?")
    line = [e["text"] for e in events if e["type"] == "log" and e["text"].startswith("search_documents")][0]
    assert "1 of 1 chunks" in line and "The whole file was not sent" not in line and "every chunk" in line


# 12 --------------------------------------------------------------- upload size limit, and "MB" is not "length of text"
def test_the_upload_size_limit_comes_from_config_and_the_message_says_so(settings):
    from qdrant_client import QdrantClient
    settings.documents.max_upload_mb = 1
    c = TestClient(create_app(settings, llm=ScriptedModel(script=lambda m: says("ok")), embeddings=NoEmbeddings(), client=QdrantClient(":memory:")))
    tid = c.post("/api/threads").json()["id"]
    too_big = upload(c, tid, "big.txt", b"word " * 400_000)                     # about 2 MB
    assert too_big.status_code == 400 and "2 MB; the limit is 1 MB (documents.max_upload_mb" in too_big.json()["detail"]
    assert upload(c, tid, "empty.txt", b"").json()["detail"] == "The file is empty"
    settings.documents.max_upload_mb = 100
    c2 = TestClient(create_app(settings, llm=ScriptedModel(script=lambda m: says("ok")), embeddings=HashEmbeddings(), client=QdrantClient(":memory:")))
    tid = c2.post("/api/threads").json()["id"]
    assert upload(c2, tid, "big.txt", b"word " * 400_000).status_code == 200      # fine under a 100 MB limit (this one is indexed)


def test_a_big_pdf_with_little_text_is_still_a_small_file(settings):
    """The route depends on the length of the TEXT, not on the size in MB: a 20 MB PDF made of pictures has little text."""
    from qdrant_client import QdrantClient
    c = TestClient(create_app(settings, llm=ScriptedModel(script=lambda m: says("ok")), embeddings=NoEmbeddings(), client=QdrantClient(":memory:")))
    tid = c.post("/api/threads").json()["id"]
    pdf = make_pdf(["A page with one short sentence."]) + b"\n%" + b"x" * 3_000_000          # about 3 MB (2.9 MiB) of picture-like padding
    r = upload(c, tid, "scan-with-pictures.pdf", pdf).json()
    assert r["mode"] == "direct" and "2.9 MB" in r["log"] and "characters of text" in r["log"]