"""R14-R16: plan first, run the plan, check the work.

  R14  the model writes a plan of 8-12 steps (each with the steps it depends on and the tools it needs). The page shows it and you edit it before anything runs.
  R15  the steps run in dependency order, steps that do not need each other run at the same time. After every step the plan is saved in SQLite, so after a crash
       (or an error) "Resume" carries on with the steps that are not done yet. The final answer is written by the normal agent afterwards, from the step results.
  R16  a checker reads each step's result against what the tools returned (the evidence). A step that fails is rewritten and tried again, at most
       agent.plan_max_replans times, then it counts as failed and the steps that need it are skipped. The final answer is checked the same way.

Steps are read-only: they can search, read, calculate and analyse, but never write a file, draw, or change memory or anything outside the app. The final answer comes from the
normal agent graph, so a file it writes still waits for a person's approval (R20), and a citation / picture / file request is handled as always.
"""
import collections
import json
import logging
import queue
import re
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool

from agent.graph import BAD_CALL_TRIES, DRAW_TOOLS, is_bad_tool_call, text_of

log = logging.getLogger("agent")

EDIT_MIN, EDIT_MAX = 1, 15            # a person may edit the plan to this many steps (the planner itself writes plan_min_steps .. plan_max_steps)
MAX_TITLE, MAX_INSTRUCTION = 80, 600
MAX_RESULT = 4000                     # characters of a step's result that are saved
TOOL_CHARS = 3000                                             # a tool's output is cut to this before the model reads it again
NO_TOOLS = "You have no tools here. Do not call any tool (not a search or browsing tool either). Reply with plain text only, or with the JSON that was asked for."
READ_CHARS = 2800                                             # a little under TOOL_CHARS, so the 'continues' note is never cut off
EVIDENCE_CHARS = TOOL_CHARS           # per tool call, the evidence is what the model itself read (the checker must see what the step saw)
EVIDENCE_TOTAL = 6000                 # most characters of evidence the checker reads in all (about 1,500 tokens: Groq's free limit is 8,000 per request)
NOT_IN_STEPS = {"update_plan", "remember", "propose_lesson", "write_file", *DRAW_TOOLS}     # steps only read and calculate: no writing, no drawing, no memory
READER = "read_uploaded_file"         # a tool only the steps have: a small file that was sent straight to the model lives in the conversation, not in a store


# ---- the prompts ---------------------------------------------------------------------------------------------------------------

PLAN_PROMPT = """You are the planner of an AI assistant. Break the user's request into a plan of between {lo} and {hi} steps. The assistant carries the steps out, and steps that do not need each other run at the same time.
Rules:
- One step = one concrete piece of work with a clear result (find, read, calculate, compare, check, draft one section). Make the steps different from each other.
- The final answer is written afterwards from the results of the steps, so do not make a step that only says "answer the user".
- The assistant can NOT ask the user anything while it works. If something is missing (dates, a city, a budget, how many people), do NOT make a step that asks or "confirms" it: choose a sensible assumption and write it into the instructions of the steps that need it. A first step "Fix the assumptions" (no tools) that only decides and writes them down is fine. The final answer will tell the user what was assumed.
- depends_on: the ids of the steps whose RESULTS this step needs. Steps that do not need each other must NOT depend on each other.
- tools: the names of the tools this step needs, chosen ONLY from the list below. Use [] for a step that only thinks or writes from earlier results. Anything that needs a fact from outside, a calculation or a file needs a tool.
Tools you can choose from:
{tools}
Reply with JSON only, no other text, exactly in this shape:
{"steps": [{"id": 1, "title": "short title", "instruction": "what to do and what to report, in one or two sentences", "depends_on": [], "tools": ["web_search"]}]}"""

STEP_PROMPT = """You carry out ONE step of a larger plan. Do exactly this step. Use the tools you are given for facts and calculations: never guess a number, look it up or calculate it. If a tool returns an error, read it and fix the call.
When you are done, reply with the RESULT of the step in plain text: the facts, numbers and conclusions that the next steps need, in under 150 words. Your result is checked against what the tools returned, so write only what they returned or what follows from it.
You cannot ask the user anything. If something is missing, assume something sensible, say so in one short sentence, and go on. Use ONLY the tools you were given (you have no other tool: no browsing tool, no "ask the user" tool).
Do not write the final answer for the user: only this step's result."""

VERIFY_PROMPT = """You check the work of one step of an AI assistant. You get the step's instruction, its RESULT, the EVIDENCE (what the tools returned while the step worked) and the earlier results the step was given.
The step PASSES only if all of this is true:
1. The result does what the instruction asks, and it is not empty.
2. Every number, name, date and quote in the result is supported by the evidence or by the earlier results: nothing invented, nothing changed. A calculation must match the tool's output exactly.
3. It does not claim it did something that the evidence does not show.
The step cannot ask the user questions and has only the tools it was given: do not fail it for not asking or for not using some other tool. An assumption that the result states openly (for example dates it chose) is fine.
Reply with JSON only: {"ok": true or false, "reason": "one short sentence"}"""

CLARIFY_PROMPT = """You are the first stage of an AI assistant's planner. The assistant works alone once the plan is made: it can NOT ask the user anything later, and every detail you do not ask about now becomes a guess. So think like an expert who must know everything before starting, and ask EVERY question whose answer would change the plan or its result.
For a trip that means for example: dates and length, where from and where to, who travels (number, ages), budget, interests, pace, how they get around, where they sleep, food needs, must-see places, things to avoid. For a report: audience, purpose, length, format, the sources or files to use. Think the same way about any other request.
Do not ask what the user already said, what is in an uploaded file, or what can be looked up. Ask at most {n} questions: if more would matter, keep the {n} most important, most important first. If the request already says everything that matters, ask nothing.
Each question: short, concrete, about ONE thing, answerable in a few words.
Reply with JSON only: {"questions": ["...", "..."]} or {"questions": []}"""

FINAL_PROMPT = """You check the final answer that an AI assistant gave to a user. You get the user's request, the results of the plan's steps, and the ANSWER.
The answer PASSES only if all of this is true:
1. It answers what the user asked.
2. Every number and fact in it agrees with the step results (nothing invented, nothing changed).
3. It does not use the result of a step that is marked FAILED or SKIPPED, and it says plainly what could not be done.
If the answer is a request for the user's approval of a file or similar, judge only what is written. Reply with JSON only: {"ok": true or false, "reason": "one short sentence"}"""

REWRITE_PROMPT = """A step of a plan failed its check. Rewrite the step's instruction so that the problem does not happen again: be more precise, say which tool to use and exactly what to report.
Use ONLY the tools listed as "Tools this step has" and never mention another tool; the step cannot ask the user anything (if something is missing, tell it to assume something sensible and say so).
Reply with the new instruction only (one to three sentences, no quotes, no explanation)."""

FIX_TEXT = ("The checker found a problem with your last answer: {reason}\nWrite the answer again and fix exactly this, using the plan results above. "
            "Do not run the plan again and do not mention the checker.")


# ---- small helpers -------------------------------------------------------------------------------------------------------------

def parse_json(text: str) -> dict:
    """The JSON object in a model's reply (it may be wrapped in a ```json fence or have a sentence around it)."""
    text = re.sub(r"```(?:json)?", "", text or "")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("the reply holds no JSON object")
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"the JSON is not valid ({e.msg})")
    if not isinstance(data, dict):
        raise ValueError("the reply must be a JSON object")
    return data


def check_steps(raw, tools: set, lo: int, hi: int, strict: bool) -> list[dict]:
    """Make the plan's steps valid or say why not. The steps are renumbered 1..n in the order given. strict = a tool name that does not exist is an error
    (a person's edit), otherwise it is dropped (the planner's guess)."""
    if not isinstance(raw, list):
        raise ValueError("'steps' must be a list")
    if not lo <= len(raw) <= hi:
        raise ValueError(f"a plan needs between {lo} and {hi} steps (this one has {len(raw)})")
    ids = []
    for i, s in enumerate(raw):
        if not isinstance(s, dict):
            raise ValueError(f"step {i + 1} must be an object")
        try:
            ids.append(int(s.get("id", i + 1)))
        except (TypeError, ValueError):
            raise ValueError(f"step {i + 1} has an id that is not a number")
    if len(set(ids)) != len(ids):
        raise ValueError("two steps have the same id")
    number = {old: new for new, old in enumerate(ids, 1)}
    steps = []
    for new, (old, s) in enumerate(zip(ids, raw), 1):
        title, instruction = str(s.get("title") or "").strip()[:MAX_TITLE], str(s.get("instruction") or "").strip()[:MAX_INSTRUCTION]
        if not title:
            raise ValueError(f"step {new} has no title")
        if not instruction:
            raise ValueError(f"step {new} ('{title}') has no instruction")
        deps = s.get("depends_on") or []
        if not isinstance(deps, list):
            raise ValueError(f"step {new}: depends_on must be a list of step numbers")
        mapped = []
        for d in deps:
            try:
                d = int(d)
            except (TypeError, ValueError):
                raise ValueError(f"step {new}: '{d}' is not a step number")
            if d not in number:
                raise ValueError(f"step {new} depends on step {d}, which does not exist")
            if number[d] == new:
                raise ValueError(f"step {new} cannot depend on itself")
            if number[d] not in mapped:
                mapped.append(number[d])
        names = s.get("tools") or []
        if not isinstance(names, list):
            raise ValueError(f"step {new}: tools must be a list of tool names")
        names = [str(n).strip() for n in names if str(n).strip()]
        unknown = [n for n in names if n not in tools]
        if unknown and strict:
            raise ValueError(f"step {new}: no tool named {', '.join(unknown)} (steps can use: {', '.join(sorted(tools)) or 'no tools'})")
        steps.append({"id": new, "title": title, "instruction": instruction, "depends_on": sorted(mapped), "tools": [n for n in dict.fromkeys(names) if n in tools],
                      "status": "todo", "result": "", "evidence": [], "verdict": None, "attempts": 0, "replans": 0})
    waiting = {s["id"]: set(s["depends_on"]) for s in steps}          # a step can only wait for steps that can run: no circle
    while waiting:
        free = [i for i, deps in waiting.items() if not deps]
        if not free:
            raise ValueError("the steps wait for each other in a circle: " + ", ".join(f"step {i}" for i in sorted(waiting)))
        for i in free:
            del waiting[i]
        for deps in waiting.values():
            deps.difference_update(free)
    return steps


def corrupt(text: str):
    """TEST ONLY (agent.plan_inject_fault): change the first number in a text. Returns (new text, old number, new number) or None if there is no number."""
    m = re.search(r"\d+(?:\.\d+)?", text)
    if not m:
        return None
    old = m.group()
    new = f"{float(old) + 7:.{len(old.split('.')[1])}f}" if "." in old else str(int(old) + 7)
    return text[:m.start()] + new + text[m.end():], old, new


def describe_error(e: Exception) -> str:
    """An error of the model provider, in words a person can act on. A rate limit says which limit, and that Resume carries on from where the plan stopped."""
    text = str(e)
    if type(e).__name__ == "RateLimitError" or "Rate limit reached for model" in text:
        limit = re.search(r"on (requests|tokens) per (day|minute) \((\w+)\): Limit (\d+), Used (\d+)", text)
        wait = re.search(r"try again in ([0-9hms. ]+?)(?:\.\s|\.$|,|\s*Need)", text)
        what = f"your model provider's limit of {limit.group(4)} {limit.group(1)} per {limit.group(2)} is used up ({limit.group(5)} used)" if limit else "your model provider's rate limit is reached"
        return (f"{what}" + (f"; it says to try again in {wait.group(1).strip()}" if wait else "")
                + ". Nothing that is finished is lost: press Resume later, or switch to another model or provider first.")
    return f"{type(e).__name__}: {text[:300]}"


def clean_answers(answers, limit: int) -> list:
    """The answers the page sends -> [(question, answer)] of the ones that were answered (blank ones are left to the planner's own assumptions)."""
    out = []
    for item in (answers or [])[:limit]:
        question, answer = " ".join(str((item or {}).get("question", "")).split())[:200], " ".join(str((item or {}).get("answer", "")).split())[:300]
        if question and answer:
            out.append((question, answer))
    return out


def with_answers(request: str, answers: list) -> str:
    """The request, with what the user answered added to it: from here on every step, the checker and the final answer see it as part of the request."""
    return request if not answers else request + "\n\nDetails the user gave:\n" + "\n".join(f"- {q} {a}" for q, a in answers)


def refusal_reason(e: Exception) -> str:
    """Why the provider refused a model call, in one short line: its own message and, when it gives it, what the model tried to call (Groq: failed_generation)."""
    body = getattr(e, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else None
    if isinstance(err, dict) and err.get("message"):
        tried = str(err.get("failed_generation") or "")[:120]
        return str(err["message"])[:160] + (f" (it tried: {tried})" if tried else "")
    text = str(e)
    return (re.search(r"errors: \[(.*?)\]", text) or re.search(r"message': ['\"](.{0,160})", text) or [None, text[:160] or "invalid arguments"])[1]


def public(plan: dict) -> dict:
    """What the page and the API get: the plan, with each step's tool calls in short (the full evidence stays in the database)."""
    return {**plan, "steps": [{**{k: v for k, v in s.items() if k != "evidence"},
                               "calls": [{"tool": e["tool"], "args": e["args"], "output": e["output"][:300], "error": e["error"]} for e in s.get("evidence") or []]} for s in plan["steps"]]}


# ---- the saved plans -----------------------------------------------------------------------------------------------------------

class PlanStore:
    """Plans live in the SQLite file. A plan is saved again after every step, so a crash loses at most the steps that were running.
    status: draft (you may edit it) | running | interrupted (resume it) | done.   stage: steps | answer."""

    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._run("CREATE TABLE IF NOT EXISTS plans (id TEXT PRIMARY KEY, thread_id TEXT, request TEXT, status TEXT, stage TEXT, steps TEXT, note TEXT, created REAL, updated REAL)")
        self.lock = threading.Lock()

    def _run(self, sql: str, args=()) -> list[tuple]:
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            return db.execute(sql, args).fetchall()

    @staticmethod
    def _plan(row) -> dict:
        i, thread_id, request, status, stage, steps, note, created, updated = row
        return {"id": i, "thread_id": thread_id, "request": request, "status": status, "stage": stage, "steps": json.loads(steps), "note": note or "", "created": created, "updated": updated}

    COLUMNS = "id, thread_id, request, status, stage, steps, note, created, updated"

    def create(self, thread_id: str, request: str, steps: list[dict]) -> dict:
        plan_id, now = uuid.uuid4().hex[:10], time.time()
        self._run("INSERT INTO plans VALUES (?, ?, ?, 'draft', 'steps', ?, '', ?, ?)", (plan_id, thread_id, request, json.dumps(steps), now, now))
        return self.get(plan_id)

    def get(self, plan_id: str) -> dict | None:
        rows = self._run(f"SELECT {self.COLUMNS} FROM plans WHERE id = ?", (plan_id,))
        return self._plan(rows[0]) if rows else None

    def save(self, plan: dict) -> None:
        with self.lock:                                           # several steps finish at once on different threads
            self._run("UPDATE plans SET status = ?, stage = ?, steps = ?, note = ?, updated = ? WHERE id = ?",
                      (plan["status"], plan["stage"], json.dumps(plan["steps"]), plan["note"], time.time(), plan["id"]))

    def for_thread(self, thread_id: str) -> list[dict]:
        return [self._plan(r) for r in self._run(f"SELECT {self.COLUMNS} FROM plans WHERE thread_id = ? ORDER BY created", (thread_id,))]

    def delete(self, plan_id: str) -> None:
        self._run("DELETE FROM plans WHERE id = ?", (plan_id,))

    def recover(self) -> int:
        """At start-up: a plan that was 'running' when the app stopped was cut off. It becomes 'interrupted', and its half-done steps go back to 'todo'."""
        n = 0
        for (plan_id,) in self._run("SELECT id FROM plans WHERE status = 'running'"):
            plan = self.get(plan_id)
            for s in plan["steps"]:
                if s["status"] == "doing":
                    s["status"] = "todo"
            plan["status"], plan["note"] = "interrupted", "The app stopped while this plan was running. Resume carries on with the steps that are not done."
            self.save(plan)
            n += 1
        return n


# ---- planning, running and checking ---------------------------------------------------------------------------------------------

class Planning:
    def __init__(self, agent, store: PlanStore, cfg):
        self.agent, self.store, self.cfg = agent, store, cfg
        self.active, self.lock, self.faulted = set(), threading.Lock(), set()
        self.model_calls = collections.Counter()                  # plan id -> how many requests the planner's own model calls made in this run (a free tier counts them per day)
        self.reader = StructuredTool.from_function(func=self._read_file, name=READER, description=
            "Read a small file that the user uploaded and that was sent to the model as it is (not a table, not an image, not a large searched document). "
            "file_name: its name. start: the character to start at (0 = the beginning). It returns at most 2800 characters and says where to continue.")
        self.store.recover()

    # -- what the steps may use
    def gated(self, tool) -> bool:
        return bool((tool.metadata or {}).get("needs_approval")) or tool.name in set(self.cfg.approve)

    def step_tools(self) -> list:
        """Every tool a step may use: the read-only ones. Anything that writes, draws, asks for approval or changes memory is left to the final answer."""
        return [t for t in self.agent.tools if t.name not in NOT_IN_STEPS and not self.gated(t)] + [self.reader]

    def _read_file(self, file_name: str, start: int = 0, config: RunnableConfig = None) -> str:
        thread_id = config["configurable"]["thread_id"]
        for m in self.agent.graph.get_state({"configurable": {"thread_id": thread_id}}).values.get("messages", []):
            if isinstance(m, HumanMessage) and m.additional_kwargs.get("file_name") == file_name:
                text = text_of(m.content).split("\n\n", 1)[-1]
                start = max(0, int(start))
                part = text[start:start + READ_CHARS]
                return part + (f"\n[... continues: call again with start={start + READ_CHARS}]" if start + READ_CHARS < len(text) else "\n[end of the file]")
        names = [m.additional_kwargs["file_name"] for m in self.agent.graph.get_state({"configurable": {"thread_id": thread_id}}).values.get("messages", [])
                 if isinstance(m, HumanMessage) and m.additional_kwargs.get("file_name")]
        raise ValueError(f"No small file named '{file_name}' in this conversation. Small files here: {', '.join(names) or 'none'}")

    def attachments(self, thread_id: str) -> str:
        found = []
        for m in self.agent.graph.get_state({"configurable": {"thread_id": thread_id}}).values.get("messages", []):
            if isinstance(m, HumanMessage):
                for key, kind in (("file_name", "small file, read with read_uploaded_file"), ("indexed_file", "large file, search it with search_documents"),
                                  ("image_name", "image, look at it with look_at_image"), ("data_name", "table, analyse it with analyze_data")):
                    if m.additional_kwargs.get(key):
                        found.append(f"{m.additional_kwargs[key]} ({kind})")
        return ", ".join(found)

    # -- R14: the plan
    def clarify(self, thread_id: str, request: str) -> list:
        """R14: does the planner need something from the user before it can plan? Returns 0 to plan_max_questions short questions (none = just plan)."""
        request = request.strip()
        if not request:
            raise ValueError("Write what you want done first")
        if self.busy(thread_id):
            raise ValueError("A plan is running in this conversation. Wait for it to finish.")
        n = int(self.cfg.plan_max_questions)
        if not self.cfg.plan_ask_questions or n < 1:
            return []
        files = self.attachments(thread_id)
        data = self._ask_json(CLARIFY_PROMPT.replace("{n}", str(n)), request + (f"\n\n(Files in this conversation: {files})" if files else ""))
        raw = data.get("questions") if isinstance(data, dict) else None
        questions = []
        for q in raw if isinstance(raw, list) else []:
            q = " ".join(q.split())[:200] if isinstance(q, str) else ""
            if q and q not in questions:
                questions.append(q)
        return questions[:n]

    def make(self, thread_id: str, request: str) -> dict:
        request = request.strip()
        if not request:
            raise ValueError("Write what you want done first")
        if self.busy(thread_id):
            raise ValueError("A plan is running in this conversation. Wait for it to finish.")
        tools = self.step_tools()
        catalog = "\n".join(f"- {t.name}: {t.description.strip().splitlines()[0][:110]}" for t in tools)
        system = PLAN_PROMPT.replace("{lo}", str(self.cfg.plan_min_steps)).replace("{hi}", str(self.cfg.plan_max_steps)).replace("{tools}", catalog)
        files = self.attachments(thread_id)
        messages, error = [SystemMessage(system), HumanMessage(request + (f"\n\n(Files in this conversation: {files})" if files else ""))], None
        for _ in range(3):
            text = self._plain(messages)
            try:
                steps = check_steps(parse_json(text).get("steps"), {t.name for t in tools}, self.cfg.plan_min_steps, self.cfg.plan_max_steps, strict=False)
                break
            except ValueError as e:
                error = e
                messages += [AIMessage(text[:2000] or "(empty)"), HumanMessage(f"That plan is not valid: {e}. Write the whole plan again, JSON only.")]
        else:
            raise ValueError(f"The model did not write a valid plan after 3 tries ({error}). Try again, or say more exactly what you want.")
        return self.store.create(thread_id, request, steps)

    def edit(self, plan_id: str, raw_steps) -> dict:
        plan = self.store.get(plan_id)
        if plan["status"] != "draft":
            raise ValueError("Only a plan that has not started can be edited")
        plan["steps"] = check_steps(raw_steps, {t.name for t in self.step_tools()}, EDIT_MIN, EDIT_MAX, strict=True)
        self.store.save(plan)
        return plan

    # -- running
    def busy(self, thread_id: str) -> bool:
        with self.lock:
            return any((self.store.get(p) or {}).get("thread_id") == thread_id for p in self.active)

    def start(self, plan_id: str) -> dict:
        """Claim a plan for running (the page can only start a draft or an interrupted one, and only once at a time)."""
        plan = self.store.get(plan_id)
        if not plan:
            raise KeyError(plan_id)
        with self.lock:
            if plan_id in self.active:
                raise ValueError("This plan is already running")
            if plan["status"] not in ("draft", "interrupted"):
                raise ValueError(f"This plan is {plan['status']}: only a plan that has not started, or one that was interrupted, can be run")
            self.active.add(plan_id)
        return plan

    def run(self, plan: dict):
        """Yield the events of one run of the plan (see start). A run that is cut off for any reason leaves the plan 'interrupted' with its finished steps kept."""
        resumed = plan["status"] == "interrupted"
        try:
            plan["status"], plan["note"] = "running", ""
            self.store.save(plan)
            self.model_calls[plan["id"]] = 0
            yield {"type": "plan_run", "plan_id": plan["id"], "resumed": resumed, "parallel": self.cfg.plan_parallel, "stage": plan["stage"]}
            yield from self._run(plan)
        finally:
            if plan["status"] == "running":                       # the page went away, or an error stopped it: the finished steps are saved
                plan["status"] = "interrupted"
                plan["note"] = plan["note"] or "The run was stopped before it finished. Resume carries on with the steps that are not done."
                for s in plan["steps"]:
                    if s["status"] == "doing":
                        s["status"] = "todo"
                self.store.save(plan)
            with self.lock:
                self.active.discard(plan["id"])

    def _run(self, plan: dict):
        if plan["stage"] == "steps":
            yield self._snapshot(plan)
            halted = yield from self._run_steps(plan)
            if halted:
                plan["status"] = "interrupted"
                plan["note"] = "A step could not be run (see the error above). Resume carries on with the steps that are not done."
                self.store.save(plan)
                yield {"type": "done"}
                return
            plan["stage"] = "answer"
            self.store.save(plan)
        yield from self._answer(plan)

    @staticmethod
    def _snapshot(plan: dict) -> dict:
        return {"type": "plan", "plan_id": plan["id"], "steps": [{"text": f"{s['id']}. {s['title']}", "status": s["status"]} for s in plan["steps"]]}

    def _run_steps(self, plan: dict):
        """R15: run every step whose steps are done, up to plan_parallel at a time, until none is left. Returns True if the run had to stop for an error."""
        steps = plan["steps"]
        by_id = {s["id"]: s for s in steps}
        events, halt, running = queue.Queue(), threading.Event(), {}
        pool = ThreadPoolExecutor(max_workers=max(1, self.cfg.plan_parallel))
        changes = ("step_start", "step_done", "step_failed", "step_skipped")
        try:
            while True:
                for s in steps:                                   # a step that needs a failed or skipped step can never run
                    cause = next((d for d in s["depends_on"] if by_id[d]["status"] in ("failed", "skipped")), None)
                    if s["status"] == "todo" and cause:
                        s["status"] = "skipped"
                        s["verdict"] = {"ok": None, "reason": f"step {cause} did not finish"}
                        yield {"type": "step_skipped", "step": s["id"], "title": s["title"], "because": cause}
                        yield self._snapshot(plan)
                if not halt.is_set():
                    busy = set(running.values())                  # a step counts as finished only when its thread is, and a thread saves the plan before it ends:
                    for s in steps:                               # so a step never starts on a result that is not on disk yet (a crash would lose it)
                        if s["status"] == "todo" and len(running) < self.cfg.plan_parallel and all(by_id[d]["status"] == "done" and d not in busy for d in s["depends_on"]):
                            s["status"] = "doing"
                            running[pool.submit(self._work, plan, s, events, halt)] = s["id"]
                if not running:
                    break
                try:
                    batch = [events.get(timeout=0.1)]
                    while not events.empty():
                        batch.append(events.get_nowait())
                except queue.Empty:
                    batch = []
                for ev in batch:
                    yield ev
                    if ev["type"] in changes:
                        yield self._snapshot(plan)
                for f in [f for f in running if f.done()]:
                    del running[f]
            while not events.empty():                             # whatever the last steps said
                ev = events.get_nowait()
                yield ev
                if ev["type"] in changes:
                    yield self._snapshot(plan)
            return halt.is_set()
        finally:
            halt.set()                                            # a run that is closed early: no new steps; the running ones finish (and are saved)
            pool.shutdown(wait=True)
            self.store.save(plan)

    def _work(self, plan: dict, step: dict, events: queue.Queue, halt: threading.Event) -> None:
        """One step, on a worker thread: do it, check it, and if the check fails rewrite it and try again (at most plan_max_replans times)."""
        sid = step["id"]
        try:
            while not halt.is_set():
                step["attempts"] += 1
                events.put({"type": "step_start", "step": sid, "title": step["title"], "attempt": step["attempts"]})
                result, evidence = self._do_step(plan, step, events)
                result = self._maybe_fault(plan, step, result, events)
                ok, reason = self._verify_step(plan, step, result, evidence)
                step.update(result=result[:MAX_RESULT], evidence=evidence, verdict={"ok": ok, "reason": reason})
                events.put({"type": "verdict", "scope": "step", "step": sid, "title": step["title"], "ok": ok, "reason": reason, "attempt": step["attempts"]})
                if ok is not False:
                    step["status"] = "done"
                    events.put({"type": "step_done", "step": sid, "title": step["title"], "result": result[:600]})
                    return
                if step["replans"] >= self.cfg.plan_max_replans:
                    step["status"] = "failed"
                    events.put({"type": "step_failed", "step": sid, "title": step["title"], "reason": reason})
                    return
                step["replans"] += 1
                step["instruction"] = self._rewrite(plan, step, result, reason)
                events.put({"type": "replan", "step": sid, "title": step["title"], "attempt": step["replans"], "of": self.cfg.plan_max_replans,
                            "reason": reason, "instruction": step["instruction"]})
            step["status"] = "todo"                                # stopped by an error elsewhere: this step is done later, on resume
        except Exception as e:                                    # the model or the network failed (not the work): stop the run, keep what is done, Resume later
            log.exception(f"plan step {sid} stopped")
            step["status"] = "todo"
            halt.set()
            events.put({"type": "error", "message": f"Step {sid} could not be run: {describe_error(e)}"})
        finally:
            self.store.save(plan)

    def _context(self, plan: dict, step: dict) -> str:
        cap = self.cfg.plan_result_chars
        return "\n".join(f"Result of step {d} ({s['title']}):\n{s['result'][:cap]}" for d in step["depends_on"] for s in plan["steps"] if s["id"] == d)

    def _do_step(self, plan: dict, step: dict, events: queue.Queue):
        """Carry out one step: a small tool loop of its own. Tool errors go back to the model. Returns (the step's result, the evidence: what its tools returned)."""
        tools = [t for t in self.step_tools() if t.name in step["tools"]]
        llm = self.agent.llm.bind_tools(tools) if tools else self.agent.llm
        by_name = {t.name: t for t in tools}
        context = self._context(plan, step)
        messages = [SystemMessage(STEP_PROMPT), HumanMessage(
            f"The user's request: {plan['request']}\n\nYour step ({step['id']} of {len(plan['steps'])}): {step['title']}\n{step['instruction']}\n\n"
            + (context if context else "(This step needs no earlier results.)") + ("" if tools else "\n(You have no tools for this step: use only the results above.)"))]
        config, evidence, sid = {"configurable": {"thread_id": plan["thread_id"]}}, [], step["id"]
        rounds = bad = 0
        while rounds < self.cfg.plan_step_rounds:
            try:
                self._count(plan["id"])
                reply = llm.invoke(messages)
            except Exception as e:                                # noqa: BLE001
                if not is_bad_tool_call(e):
                    raise                                         # the model or the network is down: the run stops (Resume)
                bad += 1                                          # the model wrote a tool call the provider refused (Groq: a missing argument): tell it and let it try again
                why = refusal_reason(e)
                events.put({"type": "log", "text": f"Step {sid}: the model wrote an invalid tool call ({why[:260]}). It is asked to try again ({bad} of {BAD_CALL_TRIES})."})
                if bad >= BAD_CALL_TRIES:
                    break                                         # give up on tools: the step answers from what it has, and the checker judges that
                messages.append(HumanMessage(f"Your last tool call was refused because it was not valid ({why[:160]}). Call the tool again with EVERY required argument filled in, or answer without a tool." if tools else NO_TOOLS))
                continue
            rounds += 1
            if not getattr(reply, "tool_calls", None):
                return text_of(reply.content).strip() or "(the step gave no result)", evidence
            messages.append(reply)
            for c in reply.tool_calls:
                events.put({"type": "tool_call", "step": sid, "name": c["name"], "args": c["args"]})
            for c in reply.tool_calls:
                output, failed = self._call_tool(by_name, c, config)
                messages.append(ToolMessage(output[:TOOL_CHARS], tool_call_id=c["id"], name=c["name"], status="error" if failed else "success"))
                evidence.append({"tool": c["name"], "args": c["args"], "output": output[:EVIDENCE_CHARS], "error": failed})
                events.put({"type": "tool_result", "step": sid, "name": c["name"], "content": output[:2000], "error": failed})
        messages.append(HumanMessage("You have used all your tool rounds. Give the result of this step now, from what you have found. Say what you could not find."))
        return self._plain(messages, plan["id"]).strip() or "(the step gave no result: the model kept trying to call a tool it does not have)", evidence

    @staticmethod
    def _call_tool(by_name: dict, call: dict, config: dict):
        """Run one tool call of a step. Any error (unknown tool, bad arguments, the tool itself) is returned as text for the model to read: (text, failed)."""
        tool = by_name.get(call["name"])
        if tool is None:
            return f"Error: {call['name']} is not a tool of this step. Use only: {', '.join(by_name) or 'no tools'}.", True
        try:
            return text_of(tool.invoke(call["args"], config)), False
        except Exception as e:                                    # noqa: BLE001 - whatever went wrong goes back to the model
            return f"Error: {type(e).__name__}: {e}", True

    def _maybe_fault(self, plan: dict, step: dict, result: str, events: queue.Queue) -> str:
        """TEST ONLY (agent.plan_inject_fault): once per plan run, change one number in a result, to show that the checker catches it."""
        if not self.cfg.plan_inject_fault:
            return result
        with self.lock:
            if plan["id"] in self.faulted:
                return result
            changed = corrupt(result)
            if not changed:
                return result
            self.faulted.add(plan["id"])
        events.put({"type": "log", "text": f"TEST (agent.plan_inject_fault is on): in the result of step {step['id']} the number {changed[1]} was changed to {changed[2]} on purpose. The checker should notice."})
        return changed[0]

    def _count(self, plan_id):
        if plan_id:
            with self.lock:
                self.model_calls[plan_id] += 1

    def _plain(self, messages: list, plan_id=None) -> str:
        """One model call that must answer in plain text (no tools). Groq's gpt-oss sometimes tries to call a tool it was not given (web_open ...) and Groq refuses
        with 'Tool choice is none, but model called a tool': the model is told it has no tools and asked again (3 tries). Returns "" if it still will not."""
        messages = list(messages)
        for attempt in range(1, BAD_CALL_TRIES + 1):
            try:
                self._count(plan_id)
                return text_of(self.agent.llm.invoke(messages).content)
            except Exception as e:                                # noqa: BLE001
                if not is_bad_tool_call(e):
                    raise                                         # the model or the network is down: not this helper's business
                log.warning(f"the model tried to call a tool where there are none (try {attempt} of {BAD_CALL_TRIES}): {refusal_reason(e)}")
                messages.append(HumanMessage(NO_TOOLS))
        return ""

    def _ask_json(self, system: str, user: str, plan_id=None):
        messages = [SystemMessage(system), HumanMessage(user)]
        for _ in range(2):
            text = self._plain(messages, plan_id)
            try:
                return parse_json(text)
            except ValueError:
                messages += [AIMessage(text[:500] or "(empty)"), HumanMessage("Reply with the JSON object only.")]
        return None

    @staticmethod
    def _verdict(data):
        if not data or not isinstance(data.get("ok"), bool):
            return None, "the checker's reply could not be read, so this was not checked"
        return data["ok"], str(data.get("reason") or "")[:300]

    def _verify_step(self, plan: dict, step: dict, result: str, evidence: list):
        """R16: is the result what the step asked for, and is every value in it backed by what the tools returned? Returns (True / False / None = could not check, reason)."""
        each = max(1200, EVIDENCE_TOTAL // max(len(evidence), 1))                  # the total is shared by the calls, but no call gets less than 1,200 characters
        shown = "\n".join(f"[{e['tool']}({json.dumps(e['args'])[:150]})] {e['output'][:each]}" for e in evidence)[:EVIDENCE_TOTAL + 600] or "(the step used no tools)"
        data = self._ask_json(VERIFY_PROMPT, f"Step instruction: {step['instruction']}\n\nRESULT of the step:\n{result[:1500]}\n\nEVIDENCE:\n{shown}\n\n"
                                            f"Earlier results the step was given:\n{self._context(plan, step) or '(none)'}", plan["id"])
        return self._verdict(data)

    def _rewrite(self, plan: dict, step: dict, result: str, reason: str) -> str:
        reply = self._plain(plan_id=plan["id"], messages=[SystemMessage(REWRITE_PROMPT), HumanMessage(
            f"The user's request: {plan['request']}\nStep: {step['title']}\nInstruction: {step['instruction']}\nTools this step has: {', '.join(step['tools']) or 'none'}\n"
            f"Result it gave: {result[:600]}\nWhat was wrong: {reason}")])
        return reply.strip().strip('"')[:MAX_INSTRUCTION] or step["instruction"] + " Be precise: use the tools and report exactly what they return."

    # -- the final answer
    def _final_message(self, plan: dict):
        n = len(plan["steps"])
        cap = max(250, min(self.cfg.plan_result_chars, 7000 // max(n, 1)))
        lines = []
        for s in plan["steps"]:
            if s["status"] == "done":
                lines.append(f"Step {s['id']} ({s['title']}) [{'checked' if (s['verdict'] or {}).get('ok') else 'not checked'}]: {s['result'][:cap]}")
            elif s["status"] == "failed":
                lines.append(f"Step {s['id']} ({s['title']}) FAILED its check ({(s['verdict'] or {}).get('reason', '')}). Do not use or invent its result.")
            else:
                lines.append(f"Step {s['id']} ({s['title']}) SKIPPED because a step it needs failed. Do not invent its result.")
        text = (f"{plan['request']}\n\n[A plan of {n} steps was carried out for this request. Its results are below. Write the final answer from them. If a step failed or was "
                "skipped, say so plainly and do not invent what it would have found. Do not run the plan again.]\n" + "\n".join(lines))
        return text, {"plan_id": plan["id"], "plan_request": plan["request"]}

    def _thread(self, thread_id: str):
        state = self.agent.graph.get_state({"configurable": {"thread_id": thread_id}})
        return state.values.get("messages", []), state.next

    def _verify_final(self, plan: dict, answer: str):
        lines = "\n".join(f"Step {s['id']} ({s['title']}) {s['status'].upper()}: {s['result'][:self.cfg.plan_result_chars] if s['status'] == 'done' else (s['verdict'] or {}).get('reason', '')}"
                          for s in plan["steps"])
        return self._verdict(self._ask_json(FINAL_PROMPT, f"The user's request: {plan['request']}\n\nResults of the steps:\n{lines[:5000]}\n\nANSWER:\n{answer[:3000]}", plan["id"]))

    def _answer(self, plan: dict):
        """The final answer is written by the normal agent from the results of the steps, then checked (R16). A write it asks for still waits for approval (R20)."""
        tid, agent = plan["thread_id"], self.agent
        text, extra = self._final_message(plan)
        messages, upcoming = self._thread(tid)
        sent = any(isinstance(m, HumanMessage) and m.additional_kwargs.get("plan_id") == plan["id"] and not m.additional_kwargs.get("plan_fix") for m in messages)
        parts, paused, failed = [], False, False
        finished = sent and not upcoming and isinstance(messages[-1], AIMessage) and not messages[-1].tool_calls
        if finished:                                              # the answer was written before the run was cut off: only the check is left
            parts = [text_of(messages[-1].content)]
            events = iter(())
        elif sent:                                                # cut off while writing it: carry on from the saved checkpoint, do not send the message twice
            events = agent.stream(tid, "", again=True)
        else:
            events = agent.stream(tid, text, extra=extra)
        for ev in events:
            if ev["type"] == "done":
                paused = bool(ev.get("paused"))
                continue
            parts, failed = self._track(ev, parts, failed)
            yield ev
        if failed:
            plan["status"], plan["note"] = "interrupted", "The final answer could not be written (see the error above). Resume tries again; the step results are kept."
            self.store.save(plan)
            yield {"type": "done"}
            return
        tries = 0
        while not paused:
            ok, reason = self._verify_final(plan, "".join(parts))
            yield {"type": "verdict", "scope": "final", "ok": ok, "reason": reason, "attempt": tries + 1}
            if ok is not False or tries >= self.cfg.plan_max_replans:
                break
            tries += 1
            yield {"type": "log", "text": f"The checker rejected the final answer ({reason}). The model is asked to fix it (try {tries} of {self.cfg.plan_max_replans})."}
            parts = []
            for ev in agent.stream(tid, FIX_TEXT.format(reason=reason), extra={"plan_fix": reason[:200]}):
                if ev["type"] == "done":
                    paused = bool(ev.get("paused"))
                    continue
                parts, failed = self._track(ev, parts, failed)
                yield ev
            if failed:
                break
        if paused:
            yield {"type": "log", "text": "The final answer is not checked: the run is waiting for your approval (R20). Nothing was written yet."}
        plan["status"], plan["note"] = ("interrupted", "The final answer could not be completed (see the error above). Resume tries again.") if failed else ("done", "")
        self.store.save(plan)
        if not failed:
            yield from self._finish(plan)
        yield {"type": "done", **({"paused": True} if paused else {})}

    @staticmethod
    def _track(ev: dict, parts: list, failed: bool):
        if ev["type"] == "token":
            parts = parts + [ev["text"]]
        elif ev["type"] == "tool_call":
            parts = []                                            # text before a tool call is not the answer
        return parts, failed or ev["type"] == "error"

    def _finish(self, plan: dict):
        steps = plan["steps"]
        count = lambda status: sum(s["status"] == status for s in steps)
        replans = sum(s["replans"] for s in steps)
        yield {"type": "plan_done", "plan_id": plan["id"], "done": count("done"), "failed": count("failed"), "skipped": count("skipped"), "replans": replans,
               "model_calls": self.model_calls.get(plan["id"], 0)}       # requests made by the steps, the checker and the planner in this run (the final answer's own calls come on top)
        if self.agent.memory:
            saved = self.agent.memory.add("episode", f'Planned and ran a {len(steps)}-step plan for: "{plan["request"][:100]}" ({count("done")} done, {count("failed")} failed, {replans} rewrites)', plan["thread_id"])
            yield {"type": "memory_write", "action": "saved", "kind": "episode", "id": saved["id"], "text": saved["text"]}