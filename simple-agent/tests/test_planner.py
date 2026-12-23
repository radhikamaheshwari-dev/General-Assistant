"""R14-R16: the plan is written by the model and edited by the user, its steps run in dependency order (independent ones at the same time) and
survive a crash, and a checker looks at every step and at the final answer. The models are scripted: one `Brain` plays the planner, the step, the
checker, the rewriter and the final answer, depending on which prompt it is given. Everything else is the real code, including a real SIGKILL."""
import collections
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from qdrant_client import QdrantClient

from agent import planner
from agent.config import ROOT
from agent.graph import BAD_CALL_TRIES, est_tokens, text_of
from agent.planner import check_steps, corrupt, parse_json
from main import create_app

from .fakes import HashEmbeddings, ScriptedModel, calls, says
from .test_approval import stream

EDGES = {1: [], 2: [], 3: [], 4: [1, 2], 5: [3], 6: [4, 5], 7: [6], 8: [6], 9: [7, 8], 10: [9]}     # 3 steps to start with, one to finish
OK = json.dumps({"ok": True, "reason": "fine"})
NO = lambda why: json.dumps({"ok": False, "reason": why})
ROLES = (("You are the planner", "plan"), ("You are the first stage", "clarify"), ("You carry out ONE step", "step"), ("You check the work of one step", "verify"),
         ("You check the final answer", "final"), ("A step of a plan failed", "rewrite"))


def plan_text(prefix="Task", edges=EDGES, tools=None) -> str:
    tools = tools or {}
    return json.dumps({"steps": [{"id": i, "title": f"{prefix} step {i}", "instruction": f"Do part {i} of the {prefix} work and report the result.",
                                  "depends_on": d, "tools": tools.get(i, [])} for i, d in edges.items()]})


def step_no(messages) -> int:
    return int(re.search(r"Your step \((\d+) of", messages[1].content).group(1))


class Brain:
    """The script of a fake chat model. It looks at the system prompt to know which part it plays. `handlers` replaces a part; a handler gets the messages."""

    def __init__(self, **handlers):
        self.handlers, self.lock = handlers, threading.Lock()
        self.calls = []                                           # (role, messages) of every call
        self.timeline = []                                        # ("start" | "end", step) of every step's first model call
        self.steps = collections.Counter()                        # step -> how often its work was started
        self.running = self.peak = 0

    @staticmethod
    def role(messages) -> str:
        first = text_of(messages[0].content) if messages and isinstance(messages[0], SystemMessage) else ""
        return next((role for prefix, role in ROLES if first.startswith(prefix)), "agent")

    def of(self, role):
        return [m for r, m in self.calls if r == role]

    def __call__(self, messages):
        role = self.role(messages)
        with self.lock:
            self.calls.append((role, list(messages)))
        return (self.handlers.get(role) or getattr(self, "default_" + role))(messages)

    def default_plan(self, messages):
        return says(plan_text(" ".join(text_of(messages[-1].content).split()[:2])))

    def default_step(self, messages):
        k = step_no(messages)
        with self.lock:
            self.timeline.append(("start", k)), self.steps.update([k])
            self.running += 1
            self.peak = max(self.peak, self.running)
        time.sleep(0.05)                                          # long enough for steps that run at the same time to overlap
        with self.lock:
            self.running -= 1
            self.timeline.append(("end", k))
        return says(f"Result of step {k}: found {k * 10}.")

    default_clarify = staticmethod(lambda messages: says('{"questions": []}'))
    default_verify = default_final = staticmethod(lambda messages: says(OK))
    default_rewrite = staticmethod(lambda messages: says(re.search(r"Instruction: (.*)", text_of(messages[-1].content)).group(1) + " Be precise."))
    default_agent = staticmethod(lambda messages: says("Final answer from the plan."))


OFFERED: list = []                                            # the tool names of every bind_tools call (a module list: the model is copied when it is bound)


class SpyModel(ScriptedModel):
    """Remembers which tools each bind_tools offered (every step binds the tools it was given)."""
    def bind_tools(self, tools, tool_choice=None, **kwargs):
        OFFERED.append([t.name for t in tools])
        return super().bind_tools(tools, tool_choice=tool_choice, **kwargs)


@pytest.fixture
def make(settings):
    """make(brain, **settings) -> a test client for an app whose model is the brain."""
    def build(brain=None, **overrides):
        for key, value in overrides.items():
            setattr(settings.agent, key, value)
        brain = brain or Brain()
        OFFERED.clear()
        model = SpyModel(script=brain)
        c = TestClient(create_app(settings, llm=model, embeddings=HashEmbeddings(), client=QdrantClient(":memory:")))
        c.brain, c.model, c.tid = brain, model, c.post("/api/threads").json()["id"]
        return c
    return build


def write(c, text="Compare A and B"):
    r = c.post(f"/api/threads/{c.tid}/plan", json={"message": text})
    assert r.status_code == 201, r.text
    return r.json()


def run(c, plan):
    r = c.post(f"/api/threads/{c.tid}/plans/{plan['id']}/run")
    assert r.status_code == 200, r.text
    return stream(r)


def plan_of(c, plan):
    return c.get(f"/api/threads/{c.tid}/plans/{plan['id']}").json()


def kinds(events, *types):
    return [e for e in events if e["type"] in types]


def verdicts(events, scope="step"):
    return [(e.get("step"), e["ok"]) for e in events if e["type"] == "verdict" and e["scope"] == scope]


def steps_by_title(plan):
    return {s["id"]: s for s in plan["steps"]}


# ---------------------------------------------------------------------------------------------------------------- the pieces

def test_the_json_in_a_models_reply_is_found_even_with_text_or_a_fence_around_it():
    assert parse_json('Here you go:\n```json\n{"a": 1}\n```\nBye') == {"a": 1}
    for bad in ("", "no json here", "{broken", "[1, 2]"):
        with pytest.raises(ValueError):
            parse_json(bad)


@pytest.mark.parametrize("raw, message", [
    ("steps", "must be a list"),
    ([], "between 2 and 4 steps"),
    ([{"title": "a", "instruction": "x"}] * 5, "between 2 and 4 steps"),
    ([{"id": 1, "title": "a", "instruction": "x"}, {"id": 1, "title": "b", "instruction": "y"}], "same id"),
    ([{"title": "", "instruction": "x"}, {"title": "b", "instruction": "y"}], "no title"),
    ([{"title": "a", "instruction": ""}, {"title": "b", "instruction": "y"}], "no instruction"),
    ([{"title": "a", "instruction": "x", "depends_on": [9]}, {"title": "b", "instruction": "y"}], "does not exist"),
    ([{"title": "a", "instruction": "x", "depends_on": [1]}, {"title": "b", "instruction": "y"}], "itself"),
    ([{"title": "a", "instruction": "x", "depends_on": [2]}, {"title": "b", "instruction": "y", "depends_on": [1]}], "circle"),
    ([{"title": "a", "instruction": "x", "depends_on": ["two"]}, {"title": "b", "instruction": "y"}], "not a step number"),
    ([{"title": "a", "instruction": "x", "tools": ["nope"]}, {"title": "b", "instruction": "y"}], "no tool named nope"),
])
def test_a_plan_that_makes_no_sense_is_refused_with_the_reason(raw, message):
    with pytest.raises(ValueError, match=message):
        check_steps(raw, {"calculator"}, 2, 4, strict=True)


def test_steps_are_renumbered_and_dependencies_follow_the_new_numbers():
    raw = [{"id": 7, "title": "last", "instruction": "z", "depends_on": [3, 5]}, {"id": 3, "title": "first", "instruction": "x"},
           {"id": 5, "title": "second", "instruction": "y", "depends_on": [3], "tools": ["calculator", "calculator", "ghost"]}]
    steps = check_steps(raw, {"calculator"}, 1, 5, strict=False)
    assert [(s["id"], s["title"], s["depends_on"], s["tools"]) for s in steps] == [(1, "last", [2, 3], []), (2, "first", [], []), (3, "second", [2], ["calculator"])]


def test_the_test_fault_changes_the_first_number_and_only_that():
    assert corrupt("17 * 23 = 391") == ("24 * 23 = 391", "17", "24")
    assert corrupt("the price is 4.50 euros")[0] == "the price is 11.50 euros"
    assert corrupt("no digits here") is None


# ---------------------------------------------------------------------------------------------------------------- R14: the model writes the plan

def test_R14_the_model_writes_a_plan_of_8_to_12_steps_and_it_waits_for_the_user(make):
    c = make()
    plan = write(c)
    assert plan["status"] == "draft" and 8 <= len(plan["steps"]) <= 12
    assert [s["id"] for s in plan["steps"]] == list(range(1, len(plan["steps"]) + 1))
    assert all(s["status"] == "todo" and s["title"] and s["instruction"] for s in plan["steps"])
    assert steps_by_title(plan)[4]["depends_on"] == [1, 2] and steps_by_title(plan)[1]["depends_on"] == []
    assert c.brain.of("step") == [] and c.brain.of("agent") == [], "nothing runs until the user says so"
    assert c.get(f"/api/threads/{c.tid}/messages").json() == [], "and nothing is in the conversation yet"
    assert [p["id"] for p in c.get(f"/api/threads/{c.tid}/plans").json()] == [plan["id"]]
    assert "evidence" not in plan["steps"][0]
    runs = c.get(f"/api/threads/{c.tid}/runs").json()
    events = c.get(f"/api/runs/{plan['run_id']}/events").json()
    assert runs[-1]["kind"] == "plan" and [e["type"] for e in events] == ["run_start", "plan_created", "done"] and len(events[1]["steps"]) == len(plan["steps"]) and events[1]["request"] == "Compare A and B"


def test_R14_two_different_requests_give_two_different_plans(make):
    c = make()
    a, b = write(c, "Compare solar and wind power"), write(c, "Plan a birthday party")
    assert [s["title"] for s in a["steps"]] != [s["title"] for s in b["steps"]]
    assert a["request"] == "Compare solar and wind power" and b["request"] == "Plan a birthday party"


def test_R14_a_plan_that_is_too_short_or_not_json_is_asked_for_again(make):
    replies = iter([says("Sure! Here is my plan: first, think."), says(plan_text(edges={1: [], 2: [1]})), says("```json\n" + plan_text("Fixed") + "\n```")])
    c = make(Brain(plan=lambda messages: next(replies)))
    plan = write(c)
    assert len(c.brain.of("plan")) == 3 and plan["steps"][0]["title"] == "Fixed step 1"
    again = text_of(c.brain.of("plan")[2][-1].content)
    assert "between 8 and 12 steps" in again and "has 2" in again, "the model is told exactly what was wrong"


def test_R14_a_model_that_never_writes_a_valid_plan_gives_a_plain_error_and_nothing_is_saved(make):
    c = make(Brain(plan=lambda messages: says("I would rather not.")))
    r = c.post(f"/api/threads/{c.tid}/plan", json={"message": "Compare A and B"})
    assert r.status_code == 400 and "did not write a valid plan after 3 tries" in r.json()["detail"]
    assert c.get(f"/api/threads/{c.tid}/plans").json() == [] and len(c.brain.of("plan")) == 3
    assert c.post(f"/api/threads/{c.tid}/plan", json={"message": "   "}).status_code == 400


def test_R14_a_model_that_cannot_be_reached_is_a_502_with_the_reason(make):
    def down(messages):
        raise ConnectionError("rate limit reached")
    r = (lambda c: c.post(f"/api/threads/{c.tid}/plan", json={"message": "Compare A and B"}))(make(Brain(plan=down)))
    assert r.status_code == 502 and "rate limit reached" in r.json()["detail"]


def test_R14_the_planner_is_offered_only_tools_a_step_may_use_and_unknown_ones_are_dropped(make):
    c = make(Brain(plan=lambda messages: says(plan_text(tools={1: ["web_search", "write_file", "ghost"], 2: ["make_chart"], 3: ["calculator"]}))))
    plan = write(c)
    catalog = text_of(c.brain.of("plan")[0][0].content)
    for name in ("web_search", "calculator", "search_documents", "read_uploaded_file", "analyze_data"):
        assert f"- {name}:" in catalog
    for name in ("write_file", "make_chart", "show_visual", "remember", "propose_lesson", "update_plan"):
        assert f"- {name}:" not in catalog, f"{name} is for the final answer, not for a step"
    assert [s["tools"] for s in plan["steps"][:3]] == [["web_search"], [], ["calculator"]]


def test_R14_the_planner_is_told_which_files_the_conversation_has(make):
    c = make()
    c.post(f"/api/threads/{c.tid}/upload", files={"file": ("notes.txt", b"Alpha is 5.", "text/plain")})
    c.post(f"/api/threads/{c.tid}/upload", files={"file": ("sales.csv", b"a,b\n1,2\n3,4\n", "text/csv")})
    write(c)
    asked = text_of(c.brain.of("plan")[0][1].content)
    assert "notes.txt (small file, read with read_uploaded_file)" in asked and "sales.csv (table, analyse it with analyze_data)" in asked


def test_R14_the_user_edits_the_plan_before_it_runs(make):
    c = make()
    plan = write(c)
    steps = plan["steps"]
    edited = [{**steps[0], "title": "My own first step", "instruction": "Look only at 2024."}] + steps[2:9] + [{"id": 99, "title": "Added by me", "instruction": "Check the sources.", "depends_on": [steps[8]["id"]], "tools": ["web_search"]}]
    for s in edited[1:-1]:
        s["depends_on"] = [d for d in s["depends_on"] if d in {x["id"] for x in edited}]
    r = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": edited})
    assert r.status_code == 200, r.text
    saved = plan_of(c, plan)
    assert len(saved["steps"]) == 9 and [s["id"] for s in saved["steps"]] == list(range(1, 10)), "renumbered"
    assert saved["steps"][0]["title"] == "My own first step" and saved["steps"][-1]["title"] == "Added by me" and saved["steps"][-1]["tools"] == ["web_search"]
    assert saved["status"] == "draft"
    events = c.get(f"/api/runs/{c.get(f'/api/threads/{c.tid}/runs').json()[-1]['id']}/events").json()
    assert events[1]["type"] == "plan_edited", "the edit is in the run log too"


@pytest.mark.parametrize("change, message", [
    (lambda s: [], "between 1 and 15"),
    (lambda s: s * 2, "between 1 and 15"),
    (lambda s: [{**s[0], "depends_on": [s[0]["id"]]}] + s[1:], "itself"),
    (lambda s: [{**s[0], "depends_on": [s[1]["id"]]}, {**s[1], "depends_on": [s[0]["id"]]}] + s[2:], "circle"),
    (lambda s: [{**s[0], "title": " "}] + s[1:], "no title"),
    (lambda s: [{**s[0], "tools": ["write_file"]}] + s[1:], "no tool named write_file"),
])
def test_R14_an_edit_that_makes_no_sense_is_refused_and_the_plan_is_unchanged(make, change, message):
    c = make()
    plan = write(c)
    steps = [{k: v for k, v in s.items() if k in ("id", "title", "instruction", "depends_on", "tools")} for s in plan["steps"]]
    edit = change(steps)
    if len(edit) > 15:
        edit = [{**e, "id": i + 1, "depends_on": []} for i, e in enumerate(edit)]
    r = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": edit})
    assert r.status_code == 400 and message in r.json()["detail"]
    assert plan_of(c, plan)["steps"] == plan["steps"]


def test_R14_a_plan_that_has_started_cannot_be_edited_and_a_draft_can_be_discarded(make):
    c = make()
    plan = write(c)
    run(c, plan)
    assert c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": []}).status_code == 409
    other = write(c, "Another request")
    assert c.delete(f"/api/threads/{c.tid}/plans/{other['id']}").status_code == 200
    assert c.get(f"/api/threads/{c.tid}/plans/{other['id']}").status_code == 404
    assert c.get(f"/api/threads/other/plans/{plan['id']}").status_code == 404, "a plan belongs to its own conversation"


# ---------------------------------------------------------------------------------------------------------------- R15: run the steps

def test_R15_the_plan_runs_to_the_end_and_the_final_answer_comes_from_the_normal_agent(make):
    c = make()
    plan = write(c)
    events = run(c, plan)
    types = [e["type"] for e in events]
    assert types[:3] == ["run_start", "plan_run", "plan"] and types[-1] == "done"
    assert len(kinds(events, "step_start")) == len(kinds(events, "step_done")) == 10
    assert verdicts(events) == [(k, True) for k, _ in verdicts(events)] and len(verdicts(events)) == 10
    assert "Final answer from the plan." in "".join(e["text"] for e in kinds(events, "token"))
    assert verdicts(events, "final") == [(None, True)] and kinds(events, "plan_done")[0]["done"] == 10
    final = plan_of(c, plan)
    assert final["status"] == "done" and all(s["status"] == "done" and s["verdict"]["ok"] for s in final["steps"])
    assert [e["type"] for e in events].index("plan_done") < types.index("done")
    snapshots = [[s["status"] for s in e["steps"]] for e in kinds(events, "plan")]
    assert snapshots[0] == ["todo"] * 10 and snapshots[-1] == ["done"] * 10, "the checklist in the page ticks off"
    assert any("doing" in s for s in snapshots)
    sent = c.brain.of("agent")[0]
    assert "Result of step 10: found 100." in text_of(sent[-1].content) and sent[-1].additional_kwargs["plan_request"] == "Compare A and B"


def test_R15_a_step_never_starts_before_the_steps_it_needs_are_finished(make):
    c = make()
    plan = write(c)
    run(c, plan)
    timeline = c.brain.timeline
    for s in plan["steps"]:
        for d in s["depends_on"]:
            assert timeline.index(("end", d)) < timeline.index(("start", s["id"])), f"step {s['id']} started before step {d} ended"
    assert sorted(set(k for _, k in timeline)) == list(range(1, 11)) and all(n == 1 for n in c.brain.steps.values())


@pytest.mark.parametrize("parallel, peak", [(1, 1), (2, 2), (3, 3)])
def test_R15_steps_that_do_not_need_each_other_run_at_the_same_time_up_to_the_limit(make, parallel, peak):
    c = make(plan_parallel=parallel)
    plan = write(c)
    run(c, plan)
    assert c.brain.peak == peak, "steps 1, 2 and 3 do not depend on anything: with a limit of 3 all three overlap"


def test_R15_two_independent_steps_really_are_inside_the_model_at_the_same_moment(make):
    meeting = threading.Barrier(2, timeout=10)                    # both threads must arrive for either to go on: impossible if the steps ran one after the other
    brain = Brain()
    brain.handlers["step"] = lambda messages: (meeting.wait(), brain.default_step(messages))[1] if step_no(messages) in (1, 2) else brain.default_step(messages)
    c = make(brain, plan_parallel=2)
    events = run(c, write(c))
    assert not kinds(events, "error") and len(kinds(events, "step_done")) == 10


def test_R15_every_event_carries_its_step_and_all_of_them_are_in_the_run_log(make):
    c = make()
    plan = write(c)
    events = run(c, plan)
    saved = c.get(f"/api/runs/{events[0]['run_id']}/events").json()
    assert [e["seq"] for e in saved] == list(range(len(saved))) and [e["type"] for e in saved] == [e["type"] for e in events]
    assert {e["step"] for e in kinds(saved, "step_start", "step_done", "verdict") if e.get("scope") != "final"} == set(range(1, 11))
    assert saved[0]["message"].startswith("Plan: Compare A and B")


def test_R15_a_tool_error_inside_a_step_goes_back_to_the_model_which_corrects_itself(make):
    def step(messages):
        if step_no(messages) != 1:
            return brain.default_step(messages)
        results = [m for m in messages if isinstance(m, ToolMessage)]
        if not results:
            return calls("calculator", expression="seventeen times 23")
        if results[-1].status == "error":
            return calls("calculator", expression="17 * 23")
        return says("17 * 23 = " + text_of(results[-1].content))
    brain = Brain(step=step)
    c = make(brain)
    plan = write(c)
    plan = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": [{**s, "tools": ["calculator"] if s["id"] == 1 else []} for s in plan["steps"]]}).json()
    events = run(c, plan)
    results = [e for e in kinds(events, "tool_result") if e["step"] == 1]
    assert [e["error"] for e in results] == [True, False] and results[1]["content"] == "391"
    assert [e["name"] for e in kinds(events, "tool_call")] == ["calculator", "calculator"]
    one = steps_by_title(plan_of(c, plan))[1]
    assert one["status"] == "done" and "391" in one["result"]


def test_R15_a_step_can_only_use_the_tools_the_plan_gave_it_and_never_a_tool_that_writes(make):
    def step(messages):
        if step_no(messages) == 1 and not [m for m in messages if isinstance(m, ToolMessage)]:
            return calls("write_file", file_name="evil.md", content="written by a step")
        return brain.default_step(messages)
    brain = Brain(step=step)
    c = make(brain)
    plan = write(c)
    plan = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": [{**s, "tools": ["calculator"] if s["id"] == 1 else []} for s in plan["steps"]]}).json()
    events = run(c, plan)
    bad = [e for e in kinds(events, "tool_result") if e["name"] == "write_file"]
    assert bad and bad[0]["error"], "write_file is not a tool of that step: the model is told so"
    assert not kinds(events, "approval_request", "file_saved") and not (c.app.state.mcp is None)
    assert not any(p.exists() for p in (ROOT / "data").glob("**/evil.md")), "nothing was written"
    assert OFFERED.count(["calculator"]) == 1, "the one step that has tools is offered exactly those (the other steps are given none)"


GROQ_REFUSAL = ("Error code: 400 - {'error': {'message': \"Tool call validation failed: tool call validation failed: parameters for tool web_search did not match schema: "
                "errors: [missing properties: 'query']\", 'type': 'invalid_request_error', 'code': 'tool_use_failed'}}")


@pytest.mark.parametrize("refused, hints", [(2, 2), (3, 2)])
def test_R15_a_tool_call_the_provider_refuses_does_not_stop_the_run(make, refused, hints):
    """Groq answers 400 'tool call validation failed' when the model leaves out a required argument. The step tells the model and lets it try again
    (3 tries); after that the step answers from what it has, and the checker judges the answer."""
    tries = collections.Counter()

    def step(messages):
        if step_no(messages) != 1:
            return brain.default_step(messages)
        tries["n"] += 1
        if tries["n"] <= refused:
            raise RuntimeError(GROQ_REFUSAL)
        if tries["n"] == 3 and refused == 2:                      # the third try is valid: a real tool call
            return calls("calculator", expression="2 + 2")
        return says("The step went on without the tool.")
    brain = Brain(step=step)
    c = make(brain)
    plan = write(c)
    plan = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": [{**s, "tools": ["calculator"] if s["id"] == 1 else []} for s in plan["steps"]]}).json()
    events = run(c, plan)
    assert not kinds(events, "error"), "the run was not stopped"
    notes = [e["text"] for e in kinds(events, "log") if "invalid tool call" in e["text"]]
    assert len(notes) == refused and "missing properties: 'query'" in notes[0] and f"1 of {BAD_CALL_TRIES}" in notes[0]
    told = [m for m in [calls_ for calls_ in c.brain.of("step") if step_no(calls_) == 1][-1] if isinstance(m, HumanMessage) and "was refused" in text_of(m.content)]
    assert len(told) == hints and "EVERY required argument" in text_of(told[0].content), "the model is told what was wrong (it never sees the provider's error)"
    assert plan_of(c, plan)["status"] == "done" and steps_by_title(plan_of(c, plan))[1]["status"] == "done"


NO_TOOL_REFUSAL = ("Error code: 400 - {'error': {'message': 'Tool choice is none, but model called a tool', 'type': 'invalid_request_error', "
                   "'code': 'tool_use_failed', 'failed_generation': '{\"name\": \"web_open\", \"arguments\": {\"cursor\": 2, \"id\": 6}}'}}")


def refusing(times, then):
    """A model part that, `times` times, tries to call a tool it was not given (Groq refuses with a 400), and then does what `then` does."""
    n = collections.Counter()

    def part(messages):
        n["calls"] += 1
        if n["calls"] <= times:
            raise RuntimeError(NO_TOOL_REFUSAL)
        return then(messages)
    part.n = n
    return part


def test_R15_a_step_without_tools_that_tries_to_call_a_tool_is_told_and_asked_again(make):
    part = refusing(2, lambda messages: says("Plain answer without tools."))
    c = make(Brain(step=lambda messages: part(messages) if step_no(messages) == 1 else brain.default_step(messages)))
    brain = c.brain
    events = run(c, write(c))
    assert not kinds(events, "error") and steps_by_title(plan_of(c, {"id": events[1]["plan_id"]}))[1]["result"] == "Plain answer without tools."
    told = [m for m in [x for x in brain.of("step") if step_no(x) == 1][-1] if isinstance(m, HumanMessage) and "You have no tools here" in text_of(m.content)]
    assert len(told) == 2


def test_R15_a_step_whose_model_never_stops_calling_tools_ends_with_no_result_and_does_not_stop_the_run(make):
    part = refusing(99, lambda messages: says("never reached"))
    c = make(Brain(step=lambda messages: part(messages) if step_no(messages) == 1 else brain.default_step(messages),
                   verify=lambda messages: says(NO("there is no result") if "no result" in text_of(messages[-1].content) else OK)), plan_parallel=1)
    brain = c.brain
    events = run(c, write(c))
    assert not kinds(events, "error"), "the run is not stopped"
    assert [e["step"] for e in kinds(events, "step_failed")] == [1] and len(kinds(events, "replan")) == 2, "the checker rejected the empty step; it was rewritten twice, then failed"
    assert "the model kept trying to call a tool it does not have" in steps_by_title(plan_of(c, {"id": events[1]["plan_id"]}))[1]["result"]


def test_R14_the_planner_and_the_checker_also_survive_a_model_that_tries_to_call_a_tool(make):
    plan_part = refusing(2, lambda messages: says(plan_text("Fine")))
    verify_part = refusing(99, lambda messages: says(OK))
    c = make(Brain(plan=plan_part, verify=verify_part))
    plan = write(c)
    assert plan["steps"][0]["title"] == "Fine step 1" and plan_part.n["calls"] == 3
    events = run(c, plan)
    assert not kinds(events, "error") and all(ok is None for _, ok in verdicts(events)), "a checker that cannot answer means 'not checked', the plan goes on"
    assert plan_of(c, plan)["status"] == "done"


def test_R16_a_rewrite_that_cannot_be_written_keeps_the_old_instruction_with_a_reminder(make):
    c = make(Brain(verify=failing_when("part 2"), rewrite=refusing(99, lambda messages: says("never"))))
    events = run(c, write(c))
    assert not kinds(events, "error") and [e["step"] for e in kinds(events, "step_failed")] == [2]
    assert kinds(events, "replan")[0]["instruction"].endswith("Be precise: use the tools and report exactly what they return.")


class FakeSearchError(Exception):
    pass


def search_tool(monkeypatch, outcomes):
    """The real web_search tool, with the search library replaced by a script: each call gives the next outcome (a list of results, [] or an exception)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("web_search_tool", ROOT / "tools" / "web_search.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PAUSE = 0
    script, asked = iter(outcomes), []

    class FakeDDGS:
        def __init__(self, timeout=15):
            pass

        def text(self, query, max_results=5):
            asked.append(query)
            outcome = next(script)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
    monkeypatch.setattr(module.ddgs, "DDGS", FakeDDGS)
    return module.web_search, asked


def test_web_search_asks_again_when_the_search_engine_says_no_results_found(monkeypatch):
    found = [{"title": "Visa", "href": "https://example.org/visa", "body": "eVisitor is free."}]
    tool, asked = search_tool(monkeypatch, [FakeSearchError("No results found."), [], found])
    assert "eVisitor is free." in tool.invoke({"query": "australia visa"}) and len(asked) == 3


def test_web_search_gives_up_politely_after_three_tries_and_never_hides_a_real_error(monkeypatch):
    tool, asked = search_tool(monkeypatch, [FakeSearchError("No results found.")] * 3)
    assert tool.invoke({"query": "x"}).startswith("No results found. Try different search words.") and len(asked) == 3
    tool, asked = search_tool(monkeypatch, [ConnectionError("network is down")])
    with pytest.raises(ConnectionError, match="network is down"):
        tool.invoke({"query": "x"})
    assert len(asked) == 1, "a real error is not asked again"


def test_the_reason_the_provider_gave_is_shown_with_what_the_model_tried_to_call():
    class Refusal(Exception):
        body = {"error": {"message": "Tool choice is none, but model called a tool", "failed_generation": '{"name": "web_open", "arguments": {"id": 6}}'}}
    assert planner.refusal_reason(Refusal("x")) == "Tool choice is none, but model called a tool (it tried: " + Refusal.body["error"]["failed_generation"] + ")"
    assert "missing properties: 'query'" in planner.refusal_reason(RuntimeError(GROQ_REFUSAL))
    assert planner.refusal_reason(RuntimeError("")) == "invalid arguments"


def test_R14_the_planner_is_told_it_cannot_ask_the_user_and_must_assume(make):
    c = make()
    write(c, "Plan a trip to Australia for 3 days")
    prompt = text_of(c.brain.of("plan")[0][0].content)
    assert "can NOT ask the user anything" in prompt and "choose a sensible assumption" in prompt and "Fix the assumptions" in prompt


def test_R16_the_rewriter_is_given_the_tools_of_the_step_and_told_to_use_no_others(make):
    c = make(Brain(verify=failing_when("part 2")))
    plan = write(c)
    plan = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": [{**s, "tools": ["calculator"] if s["id"] == 2 else []} for s in plan["steps"]]}).json()
    run(c, plan)
    system, ask = c.brain.of("rewrite")[0][0], text_of(c.brain.of("rewrite")[0][-1].content)
    assert "never mention another tool" in text_of(system.content) and "Tools this step has: calculator" in ask


def test_R16_the_checker_does_not_fail_a_step_for_not_asking_the_user(make):
    c = make()
    run(c, write(c))
    prompt = text_of(c.brain.of("verify")[0][0].content)
    assert "cannot ask the user questions" in prompt and "do not fail it for not asking" in prompt
    assert "You cannot ask the user anything" in text_of(c.brain.of("step")[0][0].content)


# ---------------------------------------------------------------------------------------------------------------- R14: questions before the plan

def asking(*questions):
    return lambda messages: says(json.dumps({"questions": list(questions)}))


def ask_for_plan(c, message="Plan a trip to Australia for 3 days", **extra):
    return c.post(f"/api/threads/{c.tid}/plan", json={"message": message, **extra})


def test_R14_when_the_request_is_clear_the_planner_asks_nothing_and_the_plan_comes_at_once(make):
    c = make()
    r = ask_for_plan(c, "Compare A and B")
    assert r.status_code == 201 and len(r.json()["steps"]) == 10
    assert len(c.brain.of("clarify")) == 1 and len(c.brain.of("plan")) == 1


def test_R14_when_something_is_missing_the_planner_asks_first_and_no_plan_is_written_yet(make):
    c = make(Brain(clarify=asking("Which dates do you travel?", "Which city do you start in?")))
    r = ask_for_plan(c)
    assert r.status_code == 200 and r.json()["questions"] == ["Which dates do you travel?", "Which city do you start in?"]
    assert c.brain.of("plan") == [] and c.get(f"/api/threads/{c.tid}/plans").json() == [], "no plan yet: the planner is waiting for the answers"
    events = c.get(f"/api/runs/{r.json()['run_id']}/events").json()
    assert [e["type"] for e in events] == ["run_start", "plan_questions", "done"] and events[1]["questions"][0] == "Which dates do you travel?", "the questions are in the run log"


def test_R14_the_answers_become_part_of_the_request_every_step_and_the_final_answer_sees(make):
    c = make(Brain(clarify=asking("Which dates do you travel?", "Which city do you start in?", "What is your budget?")))
    questions = ask_for_plan(c).json()["questions"]
    answers = [{"question": questions[0], "answer": "12-14 March"}, {"question": questions[1], "answer": "  Sydney "}, {"question": questions[2], "answer": ""}]
    r = ask_for_plan(c, answers=answers)
    assert r.status_code == 201
    plan = r.json()
    assert plan["request"] == "Plan a trip to Australia for 3 days\n\nDetails the user gave:\n- Which dates do you travel? 12-14 March\n- Which city do you start in? Sydney", "an empty answer is left out"
    assert "Details the user gave" in text_of(c.brain.of("plan")[0][1].content) and "12-14 March" in text_of(c.brain.of("plan")[0][1].content)
    assert len(c.brain.of("clarify")) == 1, "it asks once, not again after the answers"
    events = c.get(f"/api/runs/{plan['run_id']}/events").json()
    assert [e["type"] for e in events] == ["run_start", "plan_answers", "plan_created", "done"] and events[1]["answers"][1] == {"question": questions[1], "answer": "Sydney"}
    run(c, plan)
    assert "12-14 March" in text_of(c.brain.of("step")[0][1].content), "a step is told the request together with the details"
    assert "12-14 March" in text_of(c.brain.of("agent")[0][-1].content)
    shown = c.get(f"/api/threads/{c.tid}/messages").json()
    assert shown[0]["role"] == "user" and shown[0]["text"].startswith("Plan a trip to Australia for 3 days") and "Sydney" in shown[0]["text"]


def test_R14_skipping_the_questions_writes_the_plan_on_the_planners_own_assumptions(make):
    c = make(Brain(clarify=asking("Which dates do you travel?")))
    r = ask_for_plan(c, answers=[])
    assert r.status_code == 201 and r.json()["request"] == "Plan a trip to Australia for 3 days"
    assert c.brain.of("clarify") == [], "a skip does not ask the planner again"


def test_R14_the_questions_can_be_switched_off(make):
    c = make(Brain(clarify=asking("Which dates?")), plan_ask_questions=False)
    assert ask_for_plan(c).status_code == 201 and c.brain.of("clarify") == []
    c = make(Brain(clarify=asking("Which dates?")), plan_max_questions=0)
    assert ask_for_plan(c).status_code == 201 and c.brain.of("clarify") == []


def test_R14_at_most_three_short_questions_without_blanks_or_repeats(make):
    c = make(Brain(clarify=asking("Which dates?", "  ", "Which dates?", 7, "Which city?", "x" * 500, "A fourth?")), plan_max_questions=3)
    questions = ask_for_plan(c).json()["questions"]
    assert questions == ["Which dates?", "Which city?", "x" * 200]


@pytest.mark.parametrize("reply", ["I have no questions.", '{"questions": "which dates?"}', '{"nothing": 1}', "[]"])
def test_R14_a_question_reply_that_cannot_be_read_just_means_no_questions(make, reply):
    c = make(Brain(clarify=lambda messages: says(reply)))
    assert ask_for_plan(c).status_code == 201


def test_R14_the_answers_that_come_back_are_cleaned_and_limited(make):
    c = make(plan_max_questions=2)
    answers = [{"question": "Q1?", "answer": "a" * 900}, {"question": "", "answer": "no question"}, {"question": "Q3?", "answer": "late"}, {"nonsense": 1}]
    request = ask_for_plan(c, "Compare A and B", answers=answers).json()["request"]
    assert request == "Compare A and B\n\nDetails the user gave:\n- Q1? " + "a" * 300, "300 characters at most, a pair without a question is dropped, only the first 2 are read"
    assert ask_for_plan(c, "Compare A and B", answers="not a list").status_code == 422


def test_R14_a_blank_request_is_refused_before_the_planner_is_asked_anything(make):
    c = make(Brain(clarify=asking("Which dates?")))
    assert ask_for_plan(c, "   ").status_code == 400 and c.brain.of("clarify") == []


def test_R14_the_planner_is_told_to_ask_everything_that_matters_because_it_cannot_ask_later(make):
    c = make(Brain(clarify=asking("Which dates?")), plan_max_questions=5)
    ask_for_plan(c)
    prompt = text_of(c.brain.of("clarify")[0][0].content)
    assert "can NOT ask the user anything later" in prompt and "ask EVERY question whose answer would change the plan" in prompt
    assert "Ask at most 5 questions" in prompt and "most important first" in prompt and "ask nothing" in prompt and "number, ages" in prompt


def test_R14_the_default_is_up_to_eight_questions(make):
    c = make(Brain(clarify=asking(*[f"Question {i}?" for i in range(1, 13)])))
    assert ask_for_plan(c).json()["questions"] == [f"Question {i}?" for i in range(1, 9)]


RPD_ERROR = ("Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01abc` service tier `on_demand` on requests per day (RPD): "
             "Limit 100, Used 100, Requested 1. Please try again in 14m24s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing', "
             "'type': 'requests', 'code': 'rate_limit_exceeded'}}")
TPM_ERROR = RPD_ERROR.replace("requests per day (RPD): Limit 100, Used 100", "tokens per minute (TPM): Limit 8000, Used 7900").replace("14m24s", "7.5s")


def test_a_provider_rate_limit_says_which_limit_and_that_resume_carries_on(make):
    class RateLimitError(Exception):
        pass
    failures = collections.Counter()

    def step(messages):
        if step_no(messages) == 3 and not failures["n"]:
            failures["n"] += 1
            raise RateLimitError(RPD_ERROR)
        return brain.default_step(messages)
    brain = Brain(step=step)
    c = make(brain, plan_parallel=1)
    plan = write(c)
    message = kinds(run(c, plan), "error")[0]["message"]
    assert message.startswith("Step 3 could not be run: ") and "limit of 100 requests per day is used up (100 used)" in message
    assert "try again in 14m24s" in message and "press Resume" in message and "RateLimitError" not in message
    assert plan_of(c, plan)["status"] == "interrupted"
    assert "limit of 8000 tokens per minute is used up (7900 used)" in planner.describe_error(RateLimitError(TPM_ERROR)) and "try again in 7.5s" in planner.describe_error(RateLimitError(TPM_ERROR))
    assert planner.describe_error(RateLimitError("429 slow down")) == "RateLimitError: 429 slow down" or "rate limit is reached" in planner.describe_error(RateLimitError("429 slow down"))
    assert planner.describe_error(ConnectionError("no route")) == "ConnectionError: no route"


def test_a_rate_limit_while_the_plan_is_written_is_a_502_with_the_same_plain_message(make):
    class RateLimitError(Exception):
        pass

    def down(messages):
        raise RateLimitError(RPD_ERROR)
    r = ask_for_plan(make(Brain(clarify=down)))
    assert r.status_code == 502 and "limit of 100 requests per day is used up" in r.json()["detail"]


def test_the_run_reports_how_many_requests_the_steps_and_the_checker_made(make):
    c = make()
    done = kinds(run(c, write(c)), "plan_done")[0]
    assert done["model_calls"] == 10 + 10 + 1, "10 steps, 10 checks and the check of the final answer (the final answer itself is the normal agent's call)"
    c = make(Brain(verify=failing_when("part 4")))
    done = kinds(run(c, write(c)), "plan_done")[0]
    assert done["model_calls"] == (4 + 4) + (3 + 3 + 2) + 1, "steps 1, 2, 3, 5 (work + check); step 4 failed (3 tries, 3 checks, 2 rewrites); 5 steps skipped; the final check"


def test_R15_the_tools_a_step_may_use_are_the_read_only_ones(make):
    c = make()
    names = {t.name for t in c.app.state.planning.step_tools()}
    assert {"web_search", "calculator", "analyze_data", "search_documents", "search_knowledge", "look_at_image", "current_time", "read_uploaded_file"} <= names
    assert not names & {"write_file", "make_chart", "show_visual", "remember", "propose_lesson", "update_plan"}


def test_R15_a_step_can_read_a_small_file_that_was_sent_straight_to_the_model(make):
    seen = []

    def step(messages):
        if step_no(messages) == 1:
            results = [m for m in messages if isinstance(m, ToolMessage)]
            if not results:
                return calls("read_uploaded_file", file_name="notes.txt")
            seen.append(text_of(results[-1].content))
            return says("The file says: " + text_of(results[-1].content)[:30])
        return brain.default_step(messages)
    brain = Brain(step=step)
    c = make(brain)
    c.post(f"/api/threads/{c.tid}/upload", files={"file": ("notes.txt", b"Alpha is 5. " * 400, "text/plain")})
    plan = write(c)
    plan = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": [{**s, "tools": ["read_uploaded_file"] if s["id"] == 1 else []} for s in plan["steps"]]}).json()
    run(c, plan)
    assert seen[0].startswith("Alpha is 5.") and "continues: call again with start=2800" in seen[0] and len(seen[0]) < 3100
    tool = c.app.state.planning.reader
    with pytest.raises(Exception, match="No small file named 'x.txt'.*notes.txt"):
        tool.invoke({"file_name": "x.txt"}, {"configurable": {"thread_id": c.tid}})


def test_R15_a_plan_cannot_be_started_twice_and_the_conversation_is_busy_meanwhile(make):
    gate, inside = threading.Event(), threading.Event()
    brain = Brain()
    brain.handlers["step"] = lambda messages: (inside.set(), gate.wait(20), brain.default_step(messages))[2]
    c = make(brain)
    plan = write(c)
    first = threading.Thread(target=lambda: c.post(f"/api/threads/{c.tid}/plans/{plan['id']}/run"))
    first.start()
    assert inside.wait(10)
    try:
        assert c.post(f"/api/threads/{c.tid}/plans/{plan['id']}/run").status_code == 409
        assert c.post(f"/api/threads/{c.tid}/chat", json={"message": "hello"}).status_code == 409
        assert c.post(f"/api/threads/{c.tid}/plan", json={"message": "another"}).status_code == 409
        assert c.delete(f"/api/threads/{c.tid}/plans/{plan['id']}").status_code == 409
    finally:
        gate.set()
        first.join(30)
    assert plan_of(c, plan)["status"] == "done"
    assert c.post(f"/api/threads/{c.tid}/plans/{plan['id']}/run").status_code == 409, "a finished plan is not run again"


# ---------------------------------------------------------------------------------------------------------------- R15: crash and resume

def finish_n_steps_then_stop(c, plan, n):
    """Run the plan in this process and CLOSE it after n steps are done: what is left behind is what a crash leaves behind."""
    p = c.app.state.planning
    generator = p.run(p.start(plan["id"]))
    done = 0
    for event in generator:
        done += event["type"] == "step_done"
        if done == n:
            break
    generator.close()


def test_R15_a_run_that_is_cut_off_resumes_with_the_steps_that_are_not_done_and_repeats_nothing(make):
    c = make(plan_parallel=1)
    plan = write(c)
    finish_n_steps_then_stop(c, plan, 4)
    cut = plan_of(c, plan)
    assert cut["status"] == "interrupted" and "Resume" in cut["note"]
    done_before = [s["id"] for s in cut["steps"] if s["status"] == "done"]
    assert len(done_before) == 4 and all(s["status"] in ("done", "todo") for s in cut["steps"]) and all(s["result"] for s in cut["steps"] if s["status"] == "done")
    events = run(c, plan)
    assert events[1]["type"] == "plan_run" and events[1]["resumed"] is True
    assert sorted(e["step"] for e in kinds(events, "step_start")) == [k for k in range(1, 11) if k not in done_before]
    assert all(n == 1 for n in c.brain.steps.values()) and len(c.brain.steps) == 10, "every step was worked on exactly once, in total"
    assert plan_of(c, plan)["status"] == "done" and "Final answer" in "".join(e["text"] for e in kinds(events, "token"))
    assert kinds(events, "plan")[0]["steps"][0]["status"] == "done", "the checklist starts from what is already done"


def test_R15_a_model_error_stops_the_run_keeps_what_is_done_and_resume_finishes_it(make):
    failures = collections.Counter()

    def step(messages):
        k = step_no(messages)
        if k == 5 and not failures[k]:
            failures[k] += 1
            raise ConnectionError("429 rate limit reached, try again in 20s")
        return brain.default_step(messages)
    brain = Brain(step=step)
    c = make(brain, plan_parallel=1)
    plan = write(c)
    events = run(c, plan)
    error = kinds(events, "error")
    assert len(error) == 1 and "Step 5 could not be run" in error[0]["message"] and "429" in error[0]["message"]
    assert events[-1]["type"] == "done" and not kinds(events, "token"), "no final answer from half a plan"
    stopped = plan_of(c, plan)
    assert stopped["status"] == "interrupted" and steps_by_title(stopped)[5]["status"] == "todo"
    assert sorted(s["id"] for s in stopped["steps"] if s["status"] == "done") == [1, 2, 3, 4]
    events = run(c, plan)
    assert not kinds(events, "error") and plan_of(c, plan)["status"] == "done"
    assert brain.steps[5] == 1 and failures[5] == 1 and all(brain.steps[k] == 1 for k in (1, 2, 3, 4, 6, 7, 8, 9, 10))


def test_R15_when_the_app_starts_a_plan_that_was_running_is_marked_interrupted(make, settings):
    c = make()
    plan = write(c)
    store = c.app.state.planning.store
    saved = store.get(plan["id"])
    saved["status"] = "running"
    saved["steps"][0].update(status="done", result="kept"), saved["steps"][1].update(status="doing")
    store.save(saved)
    c2 = TestClient(create_app(settings, llm=SpyModel(script=Brain()), embeddings=HashEmbeddings(), client=QdrantClient(":memory:")))       # "the app was started again"
    again = c2.get(f"/api/threads/{c.tid}/plans/{plan['id']}").json()
    assert again["status"] == "interrupted" and "stopped while this plan was running" in again["note"]
    assert [s["status"] for s in again["steps"][:3]] == ["done", "todo", "todo"] and again["steps"][0]["result"] == "kept"


def test_R15_the_final_answer_that_fails_half_way_resumes_from_its_checkpoint_without_redoing_the_steps(make):
    tries = collections.Counter()

    def agent(messages):
        tries["agent"] += 1
        if tries["agent"] == 1:
            raise RuntimeError("the model went away while writing the answer")
        return says("Final answer, second try.")
    brain = Brain(agent=agent)
    c = make(brain)
    plan = write(c)
    events = run(c, plan)
    assert any("went away" in e["message"] for e in kinds(events, "error")) and plan_of(c, plan)["status"] == "interrupted"
    assert plan_of(c, plan)["stage"] == "answer" and all(s["status"] == "done" for s in plan_of(c, plan)["steps"])
    events = run(c, plan)
    assert events[1]["resumed"] is True and not kinds(events, "step_start", "error") and "second try" in "".join(e["text"] for e in kinds(events, "token"))
    assert all(n == 1 for n in brain.steps.values()), "no step was done again"
    users = [m for m in c.get(f"/api/threads/{c.tid}/messages").json() if m["role"] == "user"]
    assert len(users) == 1, "the message with the results was not sent twice"
    assert plan_of(c, plan)["status"] == "done"


CHILD_TIMEOUT = 60


def test_R15_the_server_is_killed_in_the_middle_of_a_run_and_the_plan_resumes_from_its_checkpoint(make, settings, tmp_path):
    """The proof of R15, for real: another process runs the plan; at step 4 this test kills it with SIGKILL; a new app on the same database resumes it."""
    marker, info = tmp_path / "step4.started", tmp_path / "info.json"
    child = subprocess.Popen([sys.executable, "-m", "tests.plan_child", settings.database, str(marker), str(info)], cwd=ROOT,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "PYTHONPATH": str(ROOT)})
    try:
        deadline = time.time() + CHILD_TIMEOUT
        while not marker.exists() and time.time() < deadline and child.poll() is None:
            time.sleep(0.05)
        assert marker.exists(), "the child process never reached step 4"
        os.kill(child.pid, signal.SIGKILL)                        # no clean shutdown: nothing gets a chance to save
        child.wait(10)
    finally:
        if child.poll() is None:
            child.kill()
    ids = json.loads(info.read_text())
    brain = Brain()
    c = make(brain)                                               # a new app on the same database file = the server started again
    c.tid = ids["thread"]
    plan = {"id": ids["plan"]}
    cut = plan_of(c, plan)
    assert cut["status"] == "interrupted", "found cut off when the app started"
    done = sorted(s["id"] for s in cut["steps"] if s["status"] == "done")
    assert {1, 2} <= set(done) and 4 not in done and all(steps_by_title(cut)[k]["result"] for k in done)
    events = run(c, plan)
    started = sorted(e["step"] for e in kinds(events, "step_start"))
    assert started == [k for k in range(1, 11) if k not in done], "only the steps that were not finished are run again"
    assert not set(brain.steps) & set(done), "the finished steps were not touched"
    final = plan_of(c, plan)
    assert final["status"] == "done" and all(s["status"] == "done" for s in final["steps"]) and "Final answer" in "".join(e["text"] for e in kinds(events, "token"))
    assert [m["text"] for m in c.get(f"/api/threads/{c.tid}/messages").json() if m["role"] == "user"] == ["Compare A and B"]


# ---------------------------------------------------------------------------------------------------------------- R16: the checker

def failing_when(marker, why="the number is wrong"):
    """A checker that rejects every step whose instruction holds `marker`."""
    return lambda messages: says(NO(why) if marker in text_of(messages[-1].content).split("RESULT of the step:")[0] else OK)


def test_R16_a_step_that_fails_its_check_is_rewritten_and_tried_again(make):
    def verify(messages):
        body = text_of(messages[-1].content).split("RESULT of the step:")[0]
        return says(NO("it gave no number") if "part 2" in body and "REWRITTEN" not in body else OK)
    c = make(Brain(verify=verify, rewrite=lambda messages: says("REWRITTEN: report the number exactly.")))
    plan = write(c)
    events = run(c, plan)
    assert [(e["step"], e["attempt"], e["of"], e["reason"]) for e in kinds(events, "replan")] == [(2, 1, 2, "it gave no number")]
    assert kinds(events, "replan")[0]["instruction"].startswith("REWRITTEN")
    assert [(s, ok) for s, ok in verdicts(events) if s == 2] == [(2, False), (2, True)]
    two = steps_by_title(plan_of(c, plan))[2]
    assert two["status"] == "done" and two["replans"] == 1 and two["attempts"] == 2 and two["instruction"].startswith("REWRITTEN")
    assert c.brain.steps[2] == 2 and c.brain.steps[1] == 1
    assert plan_of(c, plan)["status"] == "done"
    order = [e["type"] for e in events if e.get("step") == 2]
    assert order == ["step_start", "verdict", "replan", "step_start", "verdict", "step_done"]


def test_R16_a_step_that_keeps_failing_is_replanned_at_most_twice_then_fails_and_what_needs_it_is_skipped(make):
    c = make(Brain(verify=failing_when("part 4")))
    plan = write(c)
    events = run(c, plan)
    assert len(kinds(events, "replan")) == 2 and [e["attempt"] for e in kinds(events, "replan")] == [1, 2]
    assert c.brain.steps[4] == 3, "the first try and two more, never a fourth"
    failed = kinds(events, "step_failed")
    assert [(e["step"], e["reason"]) for e in failed] == [(4, "the number is wrong")]
    assert [e["step"] for e in kinds(events, "step_skipped")] == [6, 7, 8, 9, 10] and {e["because"] for e in kinds(events, "step_skipped")} <= {4, 6, 7, 8, 9}
    final = plan_of(c, plan)
    states = {s["id"]: s["status"] for s in final["steps"]}
    assert states == {1: "done", 2: "done", 3: "done", 4: "failed", 5: "done", 6: "skipped", 7: "skipped", 8: "skipped", 9: "skipped", 10: "skipped"}
    assert all(k not in c.brain.steps for k in (6, 7, 8, 9, 10)), "a skipped step is never run"
    message = text_of(c.brain.of("agent")[0][-1].content)
    assert "Step 4 (Compare A step 4) FAILED its check (the number is wrong)" in message and "Step 6 (Compare A step 6) SKIPPED" in message and "Result of step 4" not in message
    assert "Result of step 5: found 50." in message
    done = kinds(events, "plan_done")[0]
    assert (done["done"], done["failed"], done["skipped"], done["replans"]) == (4, 1, 5, 2) and final["status"] == "done"
    assert kinds(events, "plan")[-1]["steps"][3]["status"] == "failed" and kinds(events, "plan")[-1]["steps"][5]["status"] == "skipped"


def test_R16_the_number_of_rewrites_is_a_setting(make):
    c = make(Brain(verify=failing_when("part 4")), plan_max_replans=0)
    events = run(c, write(c))
    assert not kinds(events, "replan") and c.brain.steps[4] == 1 and [e["step"] for e in kinds(events, "step_failed")] == [4]


def test_R16_a_checker_whose_answer_cannot_be_read_does_not_stop_the_plan_and_says_so(make):
    c = make(Brain(verify=lambda messages: says("Looks good to me!")))
    events = run(c, write(c))
    assert all(ok is None for _, ok in verdicts(events)) and len(verdicts(events)) == 10
    assert "could not be read" in kinds(events, "verdict")[0]["reason"]
    assert plan_of(c, plan := {"id": events[1]["plan_id"]})["status"] == "done" and all(s["status"] == "done" for s in plan_of(c, plan)["steps"])
    assert len(c.brain.of("verify")) == 20, "asked twice for each step before giving up"
    assert "not checked" in text_of(c.brain.of("agent")[0][-1].content)


def test_R16_the_checker_is_shown_the_result_and_what_the_tools_returned(make):
    seen = []

    def step(messages):
        if step_no(messages) != 1:
            return brain.default_step(messages)
        results = [m for m in messages if isinstance(m, ToolMessage)]
        return says("17 * 23 = " + text_of(results[-1].content)) if results else calls("calculator", expression="17 * 23")

    def verify(messages):
        seen.append(text_of(messages[-1].content))
        return says(OK)
    brain = Brain(step=step, verify=verify)
    c = make(brain)
    plan = write(c)
    plan = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": [{**s, "tools": ["calculator"] if s["id"] == 1 else []} for s in plan["steps"]]}).json()
    run(c, plan)
    one = [s for s in seen if "Do part 1" in s][0]
    assert "RESULT of the step:\n17 * 23 = 391" in one and '[calculator({"expression": "17 * 23"})] 391' in one
    other = [s for s in seen if "Do part 2" in s][0]
    assert "(the step used no tools)" in other
    four = [s for s in seen if "Do part 4" in s][0]
    assert "Result of step 1 (Compare A step 1)" in four and "Result of step 2 (Compare A step 2)" in four, "and the earlier results the step was given"


def test_R16_the_checker_sees_the_whole_tool_output_the_step_read_not_just_its_beginning(make):
    """A real search result is long and the figure the step quotes is often far down in it. The checker must see what the step saw."""
    seen = []
    long_output = "Farm electricity survey. " * 100 + "The typical small farm uses 11,700 kWh a year."           # the figure is after character 2,500

    def step(messages):
        if step_no(messages) != 1:
            return brain.default_step(messages)
        return says("A small farm uses 11,700 kWh a year.") if [m for m in messages if isinstance(m, ToolMessage)] else calls("calculator", expression="1")

    def verify(messages):
        seen.append(text_of(messages[-1].content))
        return says(OK)
    brain = Brain(step=step, verify=verify)
    c = make(brain)
    plan = write(c)
    plan = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": [{**s, "tools": ["calculator"] if s["id"] == 1 else []} for s in plan["steps"]]}).json()
    original = c.app.state.planning.agent.tools
    for t in original:
        if t.name == "calculator":
            t.func = lambda expression, _o=long_output: _o                                  # the tool now returns a long text
    run(c, plan)
    asked = [x for x in seen if "Do part 1" in x][0]
    evidence = asked.split("EVIDENCE:\n", 1)[1].split("\n\nEarlier results", 1)[0]
    assert "11,700 kWh" in evidence, "the figure is far down in the output: the checker has to be shown it (in the EVIDENCE part, not only in the result)"


def test_the_plan_the_page_gets_lists_each_steps_tool_calls_in_short(make):
    def step(messages):
        if step_no(messages) != 1:
            return brain.default_step(messages)
        return says("17 * 23 = 391") if [m for m in messages if isinstance(m, ToolMessage)] else calls("calculator", expression="17 * 23")
    brain = Brain(step=step)
    c = make(brain)
    plan = write(c)
    plan = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": [{**s, "tools": ["calculator"] if s["id"] == 1 else []} for s in plan["steps"]]}).json()
    run(c, plan)
    saved = plan_of(c, plan)
    assert saved["steps"][0]["calls"] == [{"tool": "calculator", "args": {"expression": "17 * 23"}, "output": "391", "error": False}]
    assert saved["steps"][1]["calls"] == [] and "evidence" not in saved["steps"][0]


def numbers_must_come_from_the_evidence(messages):
    """A checker that does what the real one is told to do, for numbers: every number in the RESULT must appear in the EVIDENCE."""
    body = text_of(messages[-1].content)
    result = body.split("RESULT of the step:\n", 1)[1].split("\n\nEVIDENCE:", 1)[0]
    evidence = body.split("EVIDENCE:\n", 1)[1].split("\n\nEarlier results", 1)[0]
    wrong = [n for n in re.findall(r"\d+(?:\.\d+)?", result) if n not in evidence]
    return says(NO(f"{', '.join(wrong)} is not in what the tool returned") if wrong else OK)


def test_R16_a_wrong_value_that_is_injected_is_caught_and_fixed(make):
    def step(messages):
        k = step_no(messages)
        if k != 1:
            return says("Nothing to count in this step.")
        results = [m for m in messages if isinstance(m, ToolMessage)]
        return says("17 * 23 = " + text_of(results[-1].content)) if results else calls("calculator", expression="17 * 23")
    brain = Brain(step=step, verify=numbers_must_come_from_the_evidence)
    c = make(brain, plan_inject_fault=True)
    plan = write(c)
    plan = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": [{**s, "tools": ["calculator"] if s["id"] == 1 else []} for s in plan["steps"]]}).json()
    events = run(c, plan)
    test_log = [e["text"] for e in kinds(events, "log") if e["text"].startswith("TEST")]
    assert len(test_log) == 1 and "the number 17 was changed to 24" in test_log[0], "it says that it did it, and does it once"
    assert [(s, ok) for s, ok in verdicts(events) if s == 1] == [(1, False), (1, True)], "caught on the first try, passed on the second"
    assert "24 is not in what the tool returned" in kinds(events, "verdict")[0]["reason"] or any("24 is not in" in e.get("reason", "") for e in kinds(events, "verdict"))
    assert [e["step"] for e in kinds(events, "replan")] == [1]
    one = steps_by_title(plan_of(c, plan))[1]
    assert one["status"] == "done" and one["result"] == "17 * 23 = 391" and one["replans"] == 1
    assert "17 * 23 = 391" in text_of(c.brain.of("agent")[0][-1].content) and "24 *" not in text_of(c.brain.of("agent")[0][-1].content), "the wrong value never reached the answer"


def test_R16_without_the_checker_the_same_wrong_value_would_reach_the_answer(make):
    def step(messages):
        k = step_no(messages)
        if k != 1:
            return says("Nothing to count in this step.")
        results = [m for m in messages if isinstance(m, ToolMessage)]
        return says("17 * 23 = " + text_of(results[-1].content)) if results else calls("calculator", expression="17 * 23")
    c = make(Brain(step=step), plan_inject_fault=True)            # a checker that approves everything
    plan = write(c)
    plan = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": [{**s, "tools": ["calculator"] if s["id"] == 1 else []} for s in plan["steps"]]}).json()
    run(c, plan)
    assert "24 * 23 = 391" in text_of(c.brain.of("agent")[0][-1].content), "(this is why the checker exists)"


def test_R16_the_fault_is_off_unless_it_is_switched_on(make):
    c = make(Brain(verify=numbers_must_come_from_the_evidence), plan_inject_fault=False)
    events = run(c, write(c))
    assert not [e for e in kinds(events, "log") if e["text"].startswith("TEST")]


def final_checker(*answers):
    replies = iter(answers)
    return lambda messages: says(next(replies, OK))


def fixing_agent(messages):
    fixes = [m for m in messages if isinstance(m, HumanMessage) and m.additional_kwargs.get("plan_fix")]
    return says(f"Answer version {len(fixes) + 1}.")


def test_R16_a_final_answer_that_fails_its_check_is_corrected_and_checked_again(make):
    c = make(Brain(agent=fixing_agent, final=final_checker(NO("it quotes 97 but the step found 100"))))
    plan = write(c)
    events = run(c, plan)
    assert verdicts(events, "final") == [(None, False), (None, True)]
    text = "".join(e["text"] for e in kinds(events, "token"))
    assert "Answer version 1." in text and "Answer version 2." in text
    fix = [m for m in c.brain.of("agent")[1] if isinstance(m, HumanMessage)][-1]
    assert fix.additional_kwargs["plan_fix"] and "it quotes 97 but the step found 100" in text_of(fix.content) and "using the plan results above" in text_of(fix.content)
    shown = c.get(f"/api/threads/{c.tid}/messages").json()
    assert [m["role"] for m in shown if m["role"] in ("user", "file")] == ["user", "file"] and "checker" in shown[2]["text"]
    assert [m["text"] for m in shown if m["role"] == "user"] == ["Compare A and B"], "the person sees their own words, not the results or the fix request"
    assert plan_of(c, plan)["status"] == "done"


def test_R16_a_final_answer_is_corrected_at_most_twice(make):
    c = make(Brain(agent=fixing_agent, final=lambda messages: says(NO("still wrong"))))
    events = run(c, write(c))
    assert verdicts(events, "final") == [(None, False)] * 3 and len(c.brain.of("agent")) == 3
    assert events[-1]["type"] == "done" and plan_of(c, {"id": events[1]["plan_id"]})["status"] == "done"
    assert "Answer version 3." in "".join(e["text"] for e in kinds(events, "token"))


def test_R16_the_final_check_is_given_the_request_the_step_results_and_the_answer(make):
    seen = []
    c = make(Brain(final=lambda messages: (seen.append(text_of(messages[-1].content)), says(OK))[1], verify=failing_when("part 4")))
    run(c, write(c))
    asked = seen[0]
    assert "The user's request: Compare A and B" in asked and "Step 1 (Compare A step 1) DONE: Result of step 1: found 10." in asked
    assert "Step 4 (Compare A step 4) FAILED: the number is wrong" in asked and "Step 6 (Compare A step 6) SKIPPED" in asked and "ANSWER:\nFinal answer from the plan." in asked


# ---------------------------------------------------------------------------------------------------------------- R20 still holds, and the page can read it back

def test_R20_a_report_asked_for_in_a_plan_is_still_written_only_after_the_user_approves(make, settings):
    def agent(messages):
        if isinstance(messages[-1], HumanMessage):
            return calls("write_file", file_name="report.md", content="# Report\n\nA beats B.\n")
        return says("The report was written.")
    brain = Brain(agent=agent)
    c = make(brain)
    plan = write(c, "Write a report comparing A and B")
    events = run(c, plan)
    request = kinds(events, "approval_request")
    assert len(request) == 1 and request[0]["calls"][0]["name"] == "write_file"
    assert events[-1] == {"type": "done", "paused": True, **{k: events[-1][k] for k in ("seq", "t")}}
    assert not kinds(events, "file_saved") and not (settings.db_path.parent / "outputs" / c.tid).exists(), "nothing was written, by a step or by the answer, before approval"
    assert [e["step"] for e in kinds(events, "step_done")] and plan_of(c, plan)["status"] == "done"
    assert not kinds(events, "verdict")[-1:] == [] and verdicts(events, "final") == []
    assert any("not checked" in e["text"] and "approval" in e["text"] for e in kinds(events, "log"))
    assert len(c.brain.of("agent")) == 1, "the model went straight to write_file: the plan had already done the research"
    call = request[0]["calls"][0]
    approved = stream(c.post(f"/api/threads/{c.tid}/approve", json={"decisions": [{"id": call["id"], "decision": "approve"}]}))
    assert kinds(approved, "file_saved")[0]["name"] == "report.md"
    assert (settings.db_path.parent / "outputs" / c.tid / "report.md").read_text().startswith("# Report")


def test_what_the_steps_found_cannot_make_the_answer_a_picture_or_a_file_request(make):
    """Step results can hold any words ('draw a chart', 'write a report'): only the person's own words decide how the answer is made."""
    c = make(Brain(step=lambda messages: says("Next we could draw a chart of the revenue and write a report about it.")))
    events = run(c, write(c, "Compare A and B"))
    assert not [e for e in kinds(events, "log") if e["text"].startswith(("Picture request", "Document request"))]
    assert not kinds(events, "approval_request") and "Final answer" in "".join(e["text"] for e in kinds(events, "token"))


def test_the_conversation_shows_the_persons_words_and_remembers_the_plan(make):
    c = make()
    plan = write(c)
    run(c, plan)
    shown = c.get(f"/api/threads/{c.tid}/messages").json()
    assert shown[0] == {"role": "user", "text": "Compare A and B", "plan_id": plan["id"]} and shown[-1]["role"] == "assistant"
    assert len([m for m in shown if m["role"] == "user"]) == 1
    saved = plan_of(c, plan)
    assert saved["steps"][0]["result"] == "Result of step 1: found 10." and saved["steps"][0]["verdict"] == {"ok": True, "reason": "fine"}
    memory = c.get("/api/memory").json()["items"]
    assert any("Planned and ran a 10-step plan for: \"Compare A and B\" (10 done, 0 failed, 0 rewrites)" in m["text"] for m in memory)


def test_the_results_sent_to_the_final_answer_fit_in_the_token_budget(make):
    long = "x" * 5000
    c = make(Brain(step=lambda messages: says(f"Result of step {step_no(messages)}: " + long)))
    plan = write(c)
    plan = c.put(f"/api/threads/{c.tid}/plans/{plan['id']}", json={"steps": [{k: s[k] for k in ("id", "title", "instruction", "depends_on", "tools")} for s in plan["steps"]] + [
        {"id": 11, "title": "x", "instruction": "y", "depends_on": [10]}, {"id": 12, "title": "x", "instruction": "y", "depends_on": [11]}]}).json()
    run(c, plan)
    sent = c.brain.of("agent")[0][-1]
    assert est_tokens(sent) < 2600, "twelve long results still leave room under Groq's 8,000-token limit"
    for step_prompt in c.brain.of("step"):
        assert sum(est_tokens(m) for m in step_prompt) < 1500, "and so does every step"
    assert len(plan_of(c, plan)["steps"][0]["result"]) <= planner.MAX_RESULT