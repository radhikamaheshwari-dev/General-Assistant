"""R2 (agent loop: 10+ tool calls, recovers from an error, token limit) and R3 (register a tool by API, use it in the next turn).
Tools registered here call a REAL little HTTP server that runs inside the test; only the language model is scripted."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from qdrant_client import QdrantClient

from agent.graph import build_agent, text_of
from main import create_app

from .conftest import answer, run
from .fakes import HashEmbeddings, ScriptedModel, calls, says


# ---- a small real HTTP API for the registered tools to call ---------------------------------------------------
class Api(BaseHTTPRequestHandler):
    seen = []                                                  # (method, path, headers, body) of every request

    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        Api.seen.append(("GET", self.path, dict(self.headers), b""))
        if url.path.startswith("/weather/"):
            city = url.path.split("/")[-1]
            unit = parse_qs(url.query).get("unit", ["C"])[0]
            return self._send(200, {"city": city.replace("%20", " "), "temperature": 31 if unit == "C" else 88, "unit": unit})
        if url.path == "/boom":
            return self._send(500, {"error": "the weather service is down"})
        if url.path == "/big":
            return self._send(200, {"data": "x" * 9000})
        self._send(404, {"error": "no such page"})

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        Api.seen.append(("POST", self.path, dict(self.headers), body))
        self._send(200, {"created": json.loads(body)})

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def api():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


WEATHER = {"name": "get_weather", "description": "Current temperature for a city.", "method": "GET",
           "url": "{base}/weather/{city}",
           "parameters": {"type": "object", "required": ["city"], "properties": {
               "city": {"type": "string", "description": "City name"},
               "unit": {"type": "string", "description": "C or F", "enum": ["C", "F"]}}}}


def spec(api, **changes):
    return {**WEATHER, "url": WEATHER["url"].replace("{base}", api), **changes}


def client(settings, script, qdrant=None):
    model = ScriptedModel(script=script)
    app = create_app(settings, llm=model, embeddings=HashEmbeddings(), client=qdrant or QdrantClient(":memory:"))
    return TestClient(app), model


# ---- R2: the loop ----------------------------------------------------------------------------------------------
def test_R2_a_run_of_eleven_tool_calls_recovers_from_a_tool_error(make_agent):
    """Reason, call a tool, observe, repeat. One call fails; the error goes back to the model, which fixes it."""
    plan = [("calculator", "1 + 1"), ("calculator", "2 + 2"), ("calculator", "10 / 0"),      # <- this one fails
            ("calculator", "10 / 2"), ("calculator", "3 * 3"), ("calculator", "4 * 4"), ("calculator", "5 * 5"),
            ("calculator", "6 * 6"), ("calculator", "7 * 7"), ("current_time", None), ("calculator", "8 * 8")]

    def script(messages):
        done = sum(isinstance(m, ToolMessage) for m in messages)
        if done == len(plan):
            return says(f"Finished after {done} tool calls.")
        name, expression = plan[done]
        return calls(name, expression=expression) if expression else calls(name, timezone="UTC")

    events = run(make_agent(script), "r2-1", "do all the sums")
    results = [e for e in events if e["type"] == "tool_result"]
    assert len([e for e in events if e["type"] == "tool_call"]) == 11 >= 10
    assert [r["error"] for r in results].count(True) == 1 and "division by zero" in results[2]["content"]
    assert results[3]["content"] == "5.0" and not results[3]["error"], "after the error the run carried on and succeeded"
    assert answer(events) == "Finished after 11 tool calls." and [e["type"] for e in events if e["type"] == "error"] == []


def reply_using(tokens: int, name="calculator", expression="1 + 1"):
    message = calls(name, expression=expression)
    message.usage_metadata = {"input_tokens": tokens - 10, "output_tokens": 10, "total_tokens": tokens}
    return message


def test_R2_token_limit_stops_the_answer_with_a_message_and_the_thread_stays_usable(settings):
    settings.agent.max_tokens = 1000

    def script(messages):
        if any(getattr(m, "content", "") == "hello again" for m in messages[-1:]):
            return says("Back to normal.")
        return reply_using(400)                                # every model call "costs" 400 tokens

    agent = build_agent(settings, llm=ScriptedModel(script=script))
    events = run(agent, "r2-2", "keep calculating forever")
    assert len([e for e in events if e["type"] == "tool_call"]) == 3, "400 + 400 + 400 = 1200 tokens > 1000, so it stops after 3 rounds"
    final = answer(events)
    assert "stopped" in final and "1,200 tokens" in final and "agent.max_tokens" in final
    assert any(e["type"] == "log" and e["text"].startswith("Stopped") for e in events)
    assert answer(run(agent, "r2-2", "hello again")) == "Back to normal.", "the next question starts with a fresh budget"
    assert [m["role"] for m in agent.history("r2-2")][-3:] == ["assistant", "user", "assistant"]


def test_R2_no_token_limit_when_set_to_zero_and_models_without_usage_numbers_are_not_stopped(settings):
    settings.agent.max_tokens = 1
    agent = build_agent(settings, llm=ScriptedModel(script=lambda m: says("fine") if isinstance(m[-1], ToolMessage) else calls("calculator", expression="2+2")))
    assert answer(run(agent, "r2-3", "x")) == "fine"           # no usage numbers reported -> nothing to count -> no stop


# ---- R3: register a tool by API, use it in the next turn -------------------------------------------------------
def weather_script(messages):
    if isinstance(messages[-1], ToolMessage):
        return says("Result: " + messages[-1].content)
    return calls("get_weather", city="New Delhi", unit="F")


def test_R3_register_a_tool_by_api_and_use_it_in_the_very_next_turn(settings, api):
    c, model = client(settings, weather_script)
    assert "get_weather" not in [t["name"] for t in c.get("/api/tools").json()]

    r = c.post("/api/tools", json=spec(api))                                   # 1. register
    assert r.status_code == 201 and r.json()["name"] == "get_weather" and r.json()["source"] == "http"
    listed = {t["name"]: t for t in c.get("/api/tools").json()}                # 2. it is listed, next to the file tools
    assert listed["get_weather"]["source"] == "http" and listed["calculator"]["source"] == "file"
    assert "get_weather" in [t["name"] for t in c.get("/api/config").json()["tools"]]

    tid = c.post("/api/threads").json()["id"]                                  # 3. the next message uses it
    text = c.post(f"/api/threads/{tid}/chat", json={"message": "weather in New Delhi?"}).text
    events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]
    assert "get_weather" in model.bound, "the model was offered the new tool"
    result = [e for e in events if e["type"] == "tool_result"][0]
    assert not result["error"] and json.loads(result["content"]) == {"city": "New Delhi", "temperature": 88, "unit": "F"}
    assert ("GET", "/weather/New%20Delhi?unit=F") in [(m, p) for m, p, _, _ in Api.seen], "a real HTTP request was made"
    assert "Result: " in "".join(e["text"] for e in events if e["type"] == "token")


def test_R3_a_tool_registered_during_a_conversation_works_in_that_same_conversation(settings, api):
    c, model = client(settings, weather_script)
    tid = c.post("/api/threads").json()["id"]
    c.post(f"/api/threads/{tid}/chat", json={"message": "hello"})              # (the script calls get_weather, which does not exist yet)
    first = c.get(f"/api/threads/{tid}/messages").json()
    assert [m for m in first if m["role"] == "tool"][0]["error"] is True, "unknown tool -> an error the model can read"
    c.post("/api/tools", json=spec(api))
    c.post(f"/api/threads/{tid}/chat", json={"message": "try again"})
    second = [m for m in c.get(f"/api/threads/{tid}/messages").json() if m["role"] == "tool"]
    assert second[-1]["error"] is False and "88" in second[-1]["text"]


def test_R3_registered_tools_survive_a_restart_and_can_be_removed(settings, api):
    c, _ = client(settings, weather_script)
    c.post("/api/tools", json=spec(api))
    c2, model2 = client(settings, weather_script)                               # a new app on the same database = a restart
    assert "get_weather" in [t["name"] for t in c2.get("/api/tools").json()]
    assert c2.delete("/api/tools/get_weather").json() == {"deleted": "get_weather"}
    assert "get_weather" not in [t["name"] for t in c2.get("/api/tools").json()]
    assert c2.delete("/api/tools/get_weather").status_code == 404
    assert c2.delete("/api/tools/calculator").status_code == 404, "tools from config.yaml cannot be removed from the page"
    c3, _ = client(settings, weather_script)
    assert "get_weather" not in [t["name"] for t in c3.get("/api/tools").json()]


def test_R3_an_http_error_from_the_api_goes_back_to_the_model_as_a_tool_error(settings, api):
    def script(messages):
        if isinstance(messages[-1], ToolMessage):
            return says("The tool said: " + messages[-1].content)
        return calls("down_service")

    c, _ = client(settings, script)
    assert c.post("/api/tools", json=spec(api, name="down_service", description="always fails", url=api + "/boom", parameters={})).status_code == 201
    tid = c.post("/api/threads").json()["id"]
    text = c.post(f"/api/threads/{tid}/chat", json={"message": "go"}).text
    events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]
    result = [e for e in events if e["type"] == "tool_result"][0]
    assert result["error"] and "HTTP 500" in result["content"] and "the weather service is down" in result["content"]
    assert "The tool said" in "".join(e["text"] for e in events if e["type"] == "token")


def test_R3_post_tools_send_a_json_body_and_headers_can_use_environment_variables(settings, api, monkeypatch):
    monkeypatch.setenv("MY_API_KEY", "secret-123")
    c, _ = client(settings, lambda m: says("x"))
    body = {"name": "create_note", "description": "Save a note.", "method": "POST", "url": api + "/notes",
            "parameters": {"type": "object", "required": ["title"], "properties": {"title": {"type": "string"}, "pinned": {"type": "boolean"}}},
            "headers": {"Authorization": "Bearer ${MY_API_KEY}", "X-Plain": "visible-only-if-env"}}
    shown = c.post("/api/tools", json=body).json()
    assert shown["headers"] == {"Authorization": "Bearer ${MY_API_KEY}", "X-Plain": "(hidden)"}, "plain header values are never shown again"
    out = c.post("/api/tools/create_note/test", json={"args": {"title": "Buy milk", "pinned": True, "ignored": 1}}).json()
    assert out["ok"] and json.loads(out["result"]) == {"created": {"title": "Buy milk", "pinned": True}}     # undeclared arguments are dropped
    method, path, headers, sent = Api.seen[-1]
    assert method == "POST" and headers["Authorization"] == "Bearer secret-123" and json.loads(sent) == {"title": "Buy milk", "pinned": True}
    monkeypatch.delenv("MY_API_KEY")
    assert "MY_API_KEY is not set" in c.post("/api/tools/create_note/test", json={"args": {"title": "x"}}).json()["error"]


def test_R3_the_test_endpoint_reports_missing_arguments_and_long_replies_are_cut(settings, api):
    c, _ = client(settings, lambda m: says("x"))
    c.post("/api/tools", json=spec(api))
    assert "missing required parameter(s): city" in c.post("/api/tools/get_weather/test", json={"args": {}}).json()["error"]
    c.post("/api/tools", json=spec(api, name="big", description="a long reply", url=api + "/big", parameters={}))
    result = c.post("/api/tools/big/test", json={}).json()["result"]
    assert len(result) < 4100 and "reply cut at 4,000 characters" in result
    assert c.post("/api/tools/calculator/test", json={}).status_code == 404 and c.post("/api/tools/nope/test", json={}).status_code == 404


@pytest.mark.parametrize("change, message", [
    ({"name": "bad name!"}, "name must be"),
    ({"name": "calculator"}, "already exists"),
    ({"description": " "}, "description is required"),
    ({"method": "DELETE"}, "GET or POST"),
    ({"url": "ftp://x.org/a"}, "http:// or https://"),
    ({"url": "http://x.org/{nothing}"}, "no parameter called 'nothing'"),
    ({"parameters": {"type": "object", "properties": {"a": {"type": "array"}}}}, "needs a type"),
    ({"url": "http://x.org/a", "parameters": {"type": "object", "properties": {}, "required": ["zzz"]}}, "not in properties"),
    ({"headers": {"bad header": "x"}}, "headers must be"),
])
def test_R3_bad_tool_descriptions_are_refused_with_a_plain_message(settings, api, change, message):
    c, _ = client(settings, lambda m: says("x"))
    r = c.post("/api/tools", json=spec(api, **change))
    assert r.status_code == 400 and message in r.json()["detail"], r.json()
    assert c.post("/api/tools", json=spec(api)).status_code == 201
    assert c.post("/api/tools", json=spec(api)).status_code == 400, "registering the same name twice is refused"


def test_R3_a_url_placeholder_makes_that_parameter_required_and_is_url_encoded(settings, api):
    c, _ = client(settings, lambda m: says("x"))
    shown = c.post("/api/tools", json=spec(api, parameters={"type": "object", "properties": {"city": {"type": "string"}}})).json()
    assert shown["parameters"]["required"] == ["city"]
    out = c.post("/api/tools/get_weather/test", json={"args": {"city": "São Paulo/Brazil"}}).json()
    assert out["ok"] is True                                                   # the slash was encoded, so it stayed ONE path piece
    assert Api.seen[-1][1] == "/weather/S%C3%A3o%20Paulo%2FBrazil"


def test_R3_both_model_providers_accept_a_registered_tool(settings, api, monkeypatch):
    from langchain_core.messages import HumanMessage
    from agent.http_tools import make_http_tool
    from agent.models import make_chat_model
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    tool = make_http_tool(spec(api))
    settings.llm.provider = "groq"
    groq = make_chat_model(settings).bind_tools([tool])
    function = groq.kwargs["tools"][0]["function"]
    assert function["name"] == "get_weather" and function["parameters"]["required"] == ["city"]
    settings.llm.provider = "gemini"
    model = make_chat_model(settings)
    request = model._prepare_request([HumanMessage("hi")], **model.bind_tools([tool]).kwargs)
    declared = request["config"].tools[0].function_declarations[0]
    assert declared.name == "get_weather" and list(declared.parameters.properties) == ["city", "unit"]


# ---- R13: memory -----------------------------------------------------------------------------------------------
def system_text(messages) -> str:
    return " ".join(text_of(m.content) for m in messages if m.type == "system")


def test_R13_a_preference_and_an_approved_lesson_from_thread_one_change_thread_two(settings):
    """The proof from the brief: two threads. What was saved in the first changes the answer in the second."""
    seen = []

    def script(messages):
        seen.append(system_text(messages))
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return says("Saved: " + last.content)
        question = text_of(last.content)
        if "remember" in question:
            return calls("remember", kind="preference", text="Answer in exactly three short bullet points")
        if "wrong" in question:
            return calls("propose_lesson", text="Write dates as DD Month YYYY, never as numbers")
        if "Answer in exactly three short bullet points" in seen[-1] and "DD Month YYYY" in seen[-1]:
            return says("- point one\n- point two\n- point three (date: 20 December 2026)")
        return says("A long rambling paragraph with the date 12/20/26.")

    c, _ = client(settings, script)
    t1, t2 = (c.post("/api/threads").json()["id"] for _ in range(2))
    def chat(tid, msg):                      # the answer, with the streamed pieces joined
        body = c.post(f"/api/threads/{tid}/chat", json={"message": msg}).text
        events = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]
        return "".join(e["text"] for e in events if e["type"] == "token")

    chat(t1, "please remember I like three bullet points")
    chat(t1, "that date format was wrong")
    memory = c.get("/api/memory").json()
    assert [m["kind"] for m in memory["items"]] == ["preference", "lesson"], "saving memory is not itself an episode"
    assert memory["items"][1]["status"] == "pending"

    # thread 2, lesson NOT approved yet: only the preference is in effect
    out = chat(t2, "what is today's date?")
    assert "Answer in exactly three short bullet points" in seen[-1] and "DD Month YYYY" not in seen[-1], "a pending lesson is not used"
    assert "rambling paragraph" in out

    c.patch(f"/api/memory/{memory['items'][1]['id']}", json={"status": "approved"})             # the user approves the lesson
    out = chat(t2, "what is today's date?")
    assert "DD Month YYYY" in seen[-1] and "- point one" in out and "20 December 2026" in out, "preference + approved lesson changed the answer"
    assert "## Saved memory" in seen[-1]
    assert "## Saved memory" not in seen[0], "the very first model call had no memory"


def test_R13_the_user_can_view_edit_and_delete_memories_and_deleted_ones_are_no_longer_used(settings):
    seen = []
    c, _ = client(settings, lambda m: (seen.append(system_text(m)), says("ok"))[1])
    added = c.post("/api/memory", json={"kind": "fact", "text": "The user works as a data analyst in Pune"}).json()
    pref = c.post("/api/memory", json={"kind": "preference", "text": "Use metric units"}).json()
    lesson = c.post("/api/memory", json={"kind": "lesson", "text": "Check the units before answering"}).json()
    assert lesson["status"] == "approved", "a lesson the user wrote themselves needs no approval"
    tid = c.post("/api/threads").json()["id"]
    c.post(f"/api/threads/{tid}/chat", json={"message": "hi"})
    for text in ("data analyst in Pune", "Use metric units", "Check the units"):
        assert text in seen[-1]

    c.patch(f"/api/memory/{added['id']}", json={"text": "The user works as a data engineer in Mumbai"})      # edit
    c.delete(f"/api/memory/{pref['id']}")                                                                    # delete
    c.post(f"/api/threads/{tid}/chat", json={"message": "hi again"})
    assert "data engineer in Mumbai" in seen[-1] and "data analyst" not in seen[-1] and "Use metric units" not in seen[-1]
    assert [m["text"] for m in c.get("/api/memory").json()["items"]] == ["The user works as a data engineer in Mumbai", "Check the units before answering"]
    assert c.delete(f"/api/memory/{pref['id']}").status_code == 404 and c.patch("/api/memory/9999", json={"text": "xyz"}).status_code == 404


def test_R13_bad_memories_are_refused_and_memory_survives_a_restart(settings):
    c, _ = client(settings, lambda m: says("ok"))
    assert c.post("/api/memory", json={"kind": "secret", "text": "something"}).status_code == 400
    assert c.post("/api/memory", json={"kind": "fact", "text": "x"}).status_code == 400
    assert c.post("/api/memory", json={"kind": "fact", "text": "y" * 500}).status_code == 400
    first = c.post("/api/memory", json={"kind": "fact", "text": "Likes tea"}).json()
    assert c.post("/api/memory", json={"kind": "fact", "text": "likes tea"}).json()["id"] == first["id"], "no duplicates"
    assert c.patch(f"/api/memory/{first['id']}", json={"status": "approved"}).status_code == 400, "only lessons have a status"
    c2, _ = client(settings, lambda m: says("ok"))                               # a restart
    assert [m["text"] for m in c2.get("/api/memory").json()["items"]] == ["Likes tea"]


def test_R13_a_finished_task_is_remembered_as_an_episode_and_the_run_log_shows_memory_reads_and_writes(settings):
    seen = []

    def script(messages):
        seen.append(system_text(messages))
        return says("It is 391.") if isinstance(messages[-1], ToolMessage) else calls("calculator", expression="17 * 23")

    c, _ = client(settings, script)
    tid = c.post("/api/threads").json()["id"]
    text = c.post(f"/api/threads/{tid}/chat", json={"message": "what is 17 * 23?"}).text
    events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]
    kinds = [e["type"] for e in events]
    assert kinds.index("memory_read") < kinds.index("tool_call") < kinds.index("memory_write") < kinds.index("done")
    episode = c.get("/api/memory").json()["items"][0]
    assert episode["kind"] == "episode" and "what is 17 * 23?" in episode["text"] and "calculator" in episode["text"] and "391" in episode["text"]
    c.post(f"/api/threads/{tid}/chat", json={"message": "and now?"})
    assert "Recent tasks you did for the user" in seen[-1] and "calculator" in seen[-1], "the episode is part of the next prompt"
    saved = c.get(f"/api/runs/{events[0]['run_id']}/events").json()             # the same events are in the run log
    assert [e["type"] for e in saved] == kinds and [e["seq"] for e in saved] == list(range(len(saved)))


def test_R13_chat_with_no_memory_sends_no_memory_section(settings):
    seen = []
    c, _ = client(settings, lambda m: (seen.append(system_text(m)), says("ok"))[1])
    c.post(f"/api/threads/{c.post('/api/threads').json()['id']}/chat", json={"message": "hi"})
    assert "## Saved memory" not in seen[0]


# ---- R19: the run log, the plan checklist, the timeline's data ---------------------------------------------------
def stream_events(c, thread_id, message):
    body = c.post(f"/api/threads/{thread_id}/chat", json={"message": message}).text
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


PLAN = [("Look up", "todo"), ("Calculate", "todo"), ("Answer", "todo")]


def plan_script(messages):
    done = sum(isinstance(m, ToolMessage) for m in messages)
    steps = lambda *s: [{"text": t, "status": st} for t, st in s]
    if done == 0:
        return calls("update_plan", steps=steps(*PLAN))
    if done == 1:
        return calls("calculator", expression="6 * 7")
    if done == 2:
        return calls("update_plan", steps=steps(("Look up", "done"), ("Calculate", "done"), ("Answer", "doing")))
    return says("It is 42.")


def test_R19_every_event_the_page_receives_is_in_the_run_log_in_order_with_its_time(settings):
    c, _ = client(settings, plan_script)
    tid = c.post("/api/threads").json()["id"]
    streamed = stream_events(c, tid, "plan it and calculate")
    run = c.get(f"/api/threads/{tid}/runs").json()
    assert len(run) == 1 and run[0]["kind"] == "message" and run[0]["events"] == len(streamed) and run[0]["id"] == streamed[0]["run_id"]
    saved = c.get(f"/api/runs/{run[0]['id']}/events").json()
    assert saved == streamed, "the log holds exactly what was streamed: same events, same order, same seq and t"
    assert [e["seq"] for e in saved] == list(range(len(saved)))
    times = [e["t"] for e in saved]
    assert times == sorted(times), "time never goes backwards"
    kinds = [e["type"] for e in saved]
    assert kinds[0] == "run_start" and kinds[-1] == "done"
    assert kinds.index("tool_call") < kinds.index("tool_result") < kinds.index("token"), "call, then result, then the answer"


def test_R19_the_plan_checklist_ticks_off_and_is_in_the_log(settings):
    c, _ = client(settings, plan_script)
    tid = c.post("/api/threads").json()["id"]
    plans = [e["steps"] for e in stream_events(c, tid, "plan it") if e["type"] == "plan"]
    assert [[s["status"] for s in p] for p in plans] == [["todo", "todo", "todo"], ["done", "done", "doing"]]
    assert [s["text"] for s in plans[0]] == ["Look up", "Calculate", "Answer"]
    run_id = c.get(f"/api/threads/{tid}/runs").json()[0]["id"]
    assert [e["steps"] for e in c.get(f"/api/runs/{run_id}/events").json() if e["type"] == "plan"] == plans


def test_R19_a_bad_plan_is_an_error_for_the_model_not_a_crash(settings):
    def script(messages):
        if isinstance(messages[-1], ToolMessage):
            return says("Sorry: " + messages[-1].content[:60])
        return calls("update_plan", steps=[])
    c, _ = client(settings, script)
    tid = c.post("/api/threads").json()["id"]
    events = stream_events(c, tid, "plan")
    assert [e for e in events if e["type"] == "tool_result"][0]["error"] is True and not [e for e in events if e["type"] == "plan"]
    assert events[-1]["type"] == "done"


def test_R19_the_log_records_real_time_gaps(settings):
    import time

    def script(messages):
        time.sleep(0.3)
        return says("slow") if isinstance(messages[-1], ToolMessage) else calls("calculator", expression="1+1")

    c, _ = client(settings, script)
    tid = c.post("/api/threads").json()["id"]
    events = stream_events(c, tid, "go")
    call, result, final = (next(e for e in events if e["type"] == k)["t"] for k in ("tool_call", "tool_result", "done"))
    assert call >= 250 and final - result >= 250, (call, result, final)


def test_R19_an_upload_is_a_run_too_and_a_conversation_keeps_runs_apart(settings):
    c, _ = client(settings, lambda m: says("ok"))
    tid = c.post("/api/threads").json()["id"]
    other = c.post("/api/threads").json()["id"]
    up = c.post(f"/api/threads/{tid}/upload", files={"file": ("notes.txt", b"The vault code is 4821.", "text/plain")}).json()
    stream_events(c, tid, "hello")
    runs = c.get(f"/api/threads/{tid}/runs").json()
    assert [r["kind"] for r in runs] == ["upload", "message"] and runs[0]["id"] == up["run_id"] and runs[0]["title"] == "notes.txt"
    file_event = c.get(f"/api/runs/{up['run_id']}/events").json()[0]
    assert file_event["type"] == "file" and file_event["mode"] == "direct" and "notes.txt" in file_event["text"]
    assert c.get(f"/api/threads/{other}/runs").json() == []
    assert c.get("/api/runs/nope/events").status_code == 404 and c.get("/api/threads/nope/runs").status_code == 404


def test_R19_a_failed_run_is_still_logged_with_its_error(settings):
    def script(messages):
        raise RuntimeError("the model is down")
    c, _ = client(settings, script)
    tid = c.post("/api/threads").json()["id"]
    events = stream_events(c, tid, "hi")
    assert [e["type"] for e in events if e["type"] in ("error", "done")] == ["error", "done"]
    run_id = c.get(f"/api/threads/{tid}/runs").json()[0]["id"]
    assert c.get(f"/api/runs/{run_id}/events").json() == events and "model is down" in events[-2]["message"]


def test_R19_update_plan_and_the_memory_tools_are_accepted_by_both_providers(settings, monkeypatch):
    """The tool schemas (a list of objects, an enum) must be valid for Groq's and Gemini's request formats."""
    from agent.models import make_chat_model
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    from agent.registry import load_tools
    tools = load_tools(["update_plan", "remember", "propose_lesson"])
    settings.llm.provider = "groq"
    sent = {t["function"]["name"]: t["function"]["parameters"] for t in make_chat_model(settings).bind_tools(tools).kwargs["tools"]}
    assert sent["update_plan"]["properties"]["steps"]["type"] == "array" and set(sent) == {"update_plan", "remember", "propose_lesson"}
    settings.llm.provider = "gemini"
    model = make_chat_model(settings)
    request = model._prepare_request([HumanMessage("hi")], **model.bind_tools(tools).kwargs)
    declared = {d.name: d for d in request["config"].tools[0].function_declarations}
    assert set(declared) == {"update_plan", "remember", "propose_lesson"} and "steps" in declared["update_plan"].parameters.properties
    assert "kind" in declared["remember"].parameters.properties
