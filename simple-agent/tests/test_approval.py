"""R20: a write action pauses for a person's approval. The user can approve, edit or reject it. Nothing is written without an approval event in the log."""
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from qdrant_client import QdrantClient

from agent.graph import build_agent, text_of
from main import create_app

from .conftest import answer
from .fakes import HashEmbeddings, ScriptedModel, calls, says

REPORT = "# Quarterly report\n\nRevenue grew 12%.\n"


def writer(*writes, final="Done."):
    """A scripted chat model: asks for the given write_file calls (all in one message), then answers with what the tool said."""
    def script(messages):
        last = messages[-1]
        if isinstance(last, HumanMessage):
            return AIMessage(content="", tool_calls=[{"name": "write_file", "args": {"file_name": n, "content": c}, "id": f"call_{i}", "type": "tool_call"}
                                                      for i, (n, c) in enumerate(writes)])
        return says(final + " | " + " | ".join(text_of(m.content) for m in messages if isinstance(m, ToolMessage))[-400:])
    return script


def client(settings, script):
    return TestClient(create_app(settings, llm=ScriptedModel(script=script), embeddings=HashEmbeddings(), client=QdrantClient(":memory:")))


def stream(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def chat(c, tid, text="write the report"):
    return stream(c.post(f"/api/threads/{tid}/chat", json={"message": text}))


def decide(c, tid, *decisions):
    return c.post(f"/api/threads/{tid}/approve", json={"decisions": list(decisions)})


def outputs(settings, tid):
    folder = settings.db_path.parent / "outputs" / tid
    return {p.name: p.read_text() for p in folder.iterdir()} if folder.is_dir() else {}


def test_the_run_pauses_and_nothing_is_written_until_the_user_approves(settings):
    c = client(settings, writer(("report.md", REPORT)))
    tid = c.post("/api/threads").json()["id"]
    events = chat(c, tid)
    request = [e for e in events if e["type"] == "approval_request"]
    assert len(request) == 1 and request[0]["calls"][0]["name"] == "write_file" and request[0]["calls"][0]["args"]["content"] == REPORT
    assert events[-1] == {"type": "done", "paused": True, **{k: events[-1][k] for k in ("seq", "t")}}
    assert not any(e["type"] in ("tool_result", "file_saved") for e in events), "no tool ran yet"
    assert outputs(settings, tid) == {}, "no file exists while the run is paused"
    assert [m["role"] for m in c.get(f"/api/threads/{tid}/messages").json()][-1] == "approval", "the card comes back when the page is opened again"

    call_id = request[0]["calls"][0]["id"]
    events = stream(decide(c, tid, {"id": call_id, "decision": "approve"}))
    types = [e["type"] for e in events]
    assert types[1] == "approval" and events[1]["decision"] == "approve" and events[1]["edited"] is False, "the approval is the first event after run_start"
    assert types.index("approval") < types.index("tool_result") < types.index("file_saved") < types.index("done")
    assert outputs(settings, tid) == {"report.md": REPORT}
    saved = [e for e in events if e["type"] == "file_saved"][0]
    assert saved["name"] == "report.md" and saved["size"] == len(REPORT.encode()) and saved["url"] == f"/api/threads/{tid}/outputs/report.md"
    assert "was written" in answer(events) and "done" not in [e["type"] for e in events if e.get("paused")]
    download = c.get(saved["url"])
    assert download.status_code == 200 and download.text == REPORT and "attachment" in download.headers["content-disposition"]
    assert download.headers["content-security-policy"] == "sandbox" and c.get(f"/api/threads/{tid}/outputs").json()[0]["name"] == "report.md"


def test_the_user_can_edit_what_is_written(settings):
    c = client(settings, writer(("report.md", REPORT)))
    tid = c.post("/api/threads").json()["id"]
    call = [e for e in chat(c, tid) if e["type"] == "approval_request"][0]["calls"][0]
    edited = {"file_name": "final.md", "content": "# Edited by the user\n"}
    events = stream(decide(c, tid, {"id": call["id"], "decision": "approve", "args": edited}))
    assert [e for e in events if e["type"] == "approval"][0]["edited"] is True
    assert outputs(settings, tid) == {"final.md": "# Edited by the user\n"}, "the user's version was written, not the model's"
    shown = [m for m in c.get(f"/api/threads/{tid}/messages").json() if m["role"] == "assistant"][0]["tool_calls"][0]
    assert shown["args"] == edited and shown["approval"] == "approved"


def test_a_rejected_write_never_happens_and_the_model_is_told_why(settings):
    seen = []

    def script(messages):
        seen.append(list(messages))
        return writer(("report.md", REPORT), final="Understood")(messages)
    c = client(settings, script)
    tid = c.post("/api/threads").json()["id"]
    call = [e for e in chat(c, tid) if e["type"] == "approval_request"][0]["calls"][0]
    events = stream(decide(c, tid, {"id": call["id"], "decision": "reject", "reason": "too long"}))
    assert outputs(settings, tid) == {} and not any(e["type"] == "file_saved" for e in events)
    result = [e for e in events if e["type"] == "tool_result"][0]
    assert "REJECTED" in result["content"] and "too long" in result["content"] and result["error"] is False
    assert [e for e in events if e["type"] == "approval"][0]["decision"] == "reject" and "Understood" in answer(events)
    assert [m for m in c.get(f"/api/threads/{tid}/messages").json() if m["role"] == "assistant"][0]["tool_calls"][0]["approval"] == "rejected"


def test_a_pause_survives_a_restart(settings):
    kwargs = dict(embeddings=HashEmbeddings(), client=QdrantClient(":memory:"))
    c = TestClient(create_app(settings, llm=ScriptedModel(script=writer(("report.md", REPORT))), **kwargs))
    tid = c.post("/api/threads").json()["id"]
    call = [e for e in chat(c, tid) if e["type"] == "approval_request"][0]["calls"][0]
    c2 = TestClient(create_app(settings, llm=ScriptedModel(script=writer(("report.md", REPORT))), **kwargs))      # the server was restarted
    waiting = [m for m in c2.get(f"/api/threads/{tid}/messages").json() if m["role"] == "approval"]
    assert waiting and waiting[0]["calls"][0]["args"]["content"] == REPORT
    stream(decide(c2, tid, {"id": call["id"], "decision": "approve"}))
    assert outputs(settings, tid) == {"report.md": REPORT}


def test_nothing_else_can_happen_in_the_conversation_while_an_action_is_waiting(settings):
    c = client(settings, writer(("report.md", REPORT)))
    tid = c.post("/api/threads").json()["id"]
    call = [e for e in chat(c, tid) if e["type"] == "approval_request"][0]["calls"][0]
    r = c.post(f"/api/threads/{tid}/chat", json={"message": "hello?"})
    assert r.status_code == 409 and "waiting for your approval" in r.json()["detail"]
    assert c.post(f"/api/threads/{tid}/upload", files={"file": ("a.txt", b"hi", "text/plain")}).status_code == 409
    assert decide(c, tid, {"id": "wrong", "decision": "approve"}).status_code == 400
    assert decide(c, tid, {"id": call["id"], "decision": "maybe"}).status_code == 400
    assert decide(c, tid, {"id": call["id"], "decision": "approve", "args": "not an object"}).status_code == 400
    stream(decide(c, tid, {"id": call["id"], "decision": "reject"}))
    assert decide(c, tid, {"id": call["id"], "decision": "approve"}).status_code == 409, "an answered request cannot be answered twice"
    assert c.post(f"/api/threads/{tid}/chat", json={"message": "hello?"}).status_code == 200, "after the decision the conversation is free again"


def test_a_request_that_could_never_be_written_goes_back_to_the_model_without_bothering_the_user(settings):
    c = client(settings, writer(("../../etc/passwd", "x")))
    tid = c.post("/api/threads").json()["id"]
    events = chat(c, tid)
    assert not any(e["type"] == "approval_request" for e in events) and events[-1]["type"] == "done" and not events[-1].get("paused")
    result = [e for e in events if e["type"] == "tool_result"][0]
    assert result["error"] and "not a usable file name" in result["content"]
    assert outputs(settings, tid) == {}


@pytest.mark.parametrize("name, content, message", [
    ("notes.exe", "x", "Only these file types"), ("report.md", "   ", "empty"), ("a/b.md", "x", "not a usable file name"),
    (".hidden.md", "x", "not a usable file name"), ("report.md", "x" * 200_001, "limit"), ("", "x", "not a usable file name")])
def test_bad_names_types_and_sizes_are_refused_before_asking(settings, name, content, message):
    c = client(settings, writer((name, content)))
    tid = c.post("/api/threads").json()["id"]
    events = chat(c, tid)
    assert not any(e["type"] == "approval_request" for e in events)
    assert message in [e for e in events if e["type"] == "tool_result"][0]["content"]


def test_two_writes_in_one_message_are_decided_one_by_one_in_one_card(settings):
    c = client(settings, writer(("a.md", "AAA"), ("b.md", "BBB")))
    tid = c.post("/api/threads").json()["id"]
    request = [e for e in chat(c, tid) if e["type"] == "approval_request"][0]
    assert [x["args"]["file_name"] for x in request["calls"]] == ["a.md", "b.md"]
    ids = [x["id"] for x in request["calls"]]
    assert decide(c, tid, {"id": ids[0], "decision": "approve"}).status_code == 400, "every waiting action needs a decision"
    stream(decide(c, tid, {"id": ids[0], "decision": "approve"}, {"id": ids[1], "decision": "reject"}))
    assert outputs(settings, tid) == {"a.md": "AAA"}


def test_the_tool_itself_refuses_to_write_without_an_approval(settings):
    """Even if the gate were bypassed, write_file checks for the approval mark itself."""
    from agent import outputs as out
    from tools.write_file import write_file
    out.set_store(out.OutputStore(settings.db_path.parent / "outputs"))
    unapproved = AIMessage(content="", tool_calls=[{"name": "write_file", "args": {}, "id": "c1", "type": "tool_call"}])
    approved = AIMessage(content="", tool_calls=[{"name": "write_file", "args": {}, "id": "c1", "type": "tool_call"}], additional_kwargs={"approved": ["c1"]})
    args = dict(file_name="x.md", content="x", config={"configurable": {"thread_id": "t"}}, tool_call_id="c1")
    with pytest.raises(ValueError, match="not approved"):
        write_file.func(state={"messages": [unapproved]}, **args)
    assert out.get_store().names("t") == []
    write_file.func(state={"messages": [approved]}, **args)
    assert out.get_store().names("t") == ["x.md"]


def test_R20_every_file_that_was_written_has_an_approval_event_before_it_in_the_run_log(settings):
    """The proof: replay every run of every conversation; a file_saved event is only allowed after an 'approve' event for that call."""
    c = client(settings, writer(("report.md", REPORT)))
    for decision in ("approve", "reject", "approve"):
        tid = c.post("/api/threads").json()["id"]
        call = [e for e in chat(c, tid) if e["type"] == "approval_request"][0]["calls"][0]
        stream(decide(c, tid, {"id": call["id"], "decision": decision}))
        saved, approvals = 0, 0
        for run in sorted(c.get(f"/api/threads/{tid}/runs").json(), key=lambda r: r["started"] if "started" in r else 0):
            for e in c.get(f"/api/runs/{run['id']}/events").json():
                if e["type"] == "approval" and e["decision"] == "approve":
                    approvals += 1
                if e["type"] == "file_saved":
                    saved += 1
                    assert approvals >= saved, "a file was written before an approval event"
        assert saved == (1 if decision == "approve" else 0) and len(outputs(settings, tid)) == saved
        assert [e["type"] for e in c.get(f"/api/runs/{run['id']}/events").json()].count("approval") >= 1


def reviser(first, final="Done."):
    """A scripted model that behaves like a good one: asks to write `first`; if the user rejects it WITH a reason it reads the reason
    from the tool message and asks again with a revised version; with no reason it asks the user instead of retrying."""
    def script(messages):
        last = messages[-1]
        wrote = sum(len(m.tool_calls) for m in messages if isinstance(m, AIMessage) and m.tool_calls)
        if isinstance(last, HumanMessage):
            return AIMessage(content="", tool_calls=[{"name": "write_file", "args": {"file_name": "report.md", "content": first}, "id": "call_first", "type": "tool_call"}])
        said = text_of(last.content)
        if isinstance(last, ToolMessage) and "REJECTED" in said and "Their reason: " in said and wrote == 1:
            reason = said.split("Their reason: ")[1].split(". Make a NEW")[0]
            return AIMessage(content="", tool_calls=[{"name": "write_file", "args": {"file_name": "report.md", "content": first + f"Revised because: {reason}\n"},
                                                      "id": "call_revised", "type": "tool_call"}])
        if isinstance(last, ToolMessage) and "REJECTED" in said:
            return says("What would you like me to change?")
        return says(final)
    return script


def test_a_rejection_with_a_reason_makes_the_model_revise_and_ask_again(settings):
    c = client(settings, reviser(REPORT))
    tid = c.post("/api/threads").json()["id"]
    first = [e for e in chat(c, tid) if e["type"] == "approval_request"][0]["calls"][0]
    events = stream(decide(c, tid, {"id": first["id"], "decision": "reject", "reason": "add the South region"}))
    told = [e for e in events if e["type"] == "tool_result"][0]["content"]
    assert "add the South region" in told and "call write_file again" in told, "the model is told the reason and to try again"
    again = [e for e in events if e["type"] == "approval_request"]
    assert len(again) == 1 and again[0]["calls"][0]["id"] == "call_revised", "the revised version is a NEW question for the person"
    assert again[0]["calls"][0]["args"]["content"] == REPORT + "Revised because: add the South region\n", "the revision uses the reason"
    assert events[-1]["type"] == "done" and events[-1]["paused"] is True
    assert outputs(settings, tid) == {}, "still nothing written: the revision needs its own approval"
    assert c.post(f"/api/threads/{tid}/chat", json={"message": "hi"}).status_code == 409, "the new card blocks the conversation too"

    events = stream(decide(c, tid, {"id": "call_revised", "decision": "approve"}))
    assert outputs(settings, tid) == {"report.md": REPORT + "Revised because: add the South region\n"}, "only the approved revision exists"
    shown = [m for m in c.get(f"/api/threads/{tid}/messages").json() if m["role"] == "assistant" and m["tool_calls"]]
    assert [m["tool_calls"][0]["approval"] for m in shown] == ["rejected", "approved"]


def test_a_rejection_with_no_reason_is_not_retried_the_model_asks(settings):
    c = client(settings, reviser(REPORT))
    tid = c.post("/api/threads").json()["id"]
    first = [e for e in chat(c, tid) if e["type"] == "approval_request"][0]["calls"][0]
    events = stream(decide(c, tid, {"id": first["id"], "decision": "reject"}))
    told = [e for e in events if e["type"] == "tool_result"][0]["content"]
    assert "no reason" in told and "ask them" in told and "call write_file again" not in told
    assert not any(e["type"] == "approval_request" for e in events) and "What would you like me to change?" in answer(events)
    assert outputs(settings, tid) == {}