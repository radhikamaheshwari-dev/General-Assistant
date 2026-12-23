"""The agent itself: one small LangGraph loop.

        START -> agent -- wants a tool? --yes--> tools -- token budget left? --yes--+
                   ^   \\--no--> END (the answer)         \\--no--> stop --> END         |
                   +----------------------------------------------------------------+

  (an answer that used search_knowledge goes through one more node first:  agent --> cite --> END, or back to agent once
   if its citations are missing or invented)

  agent : the model reads the conversation and either answers or asks for tool calls
  tools : runs the requested tools; a tool that crashes becomes an "Error: ..." message the model can read
  cite  : only after search_knowledge: checks that the answer cites real [file > section] passages; if not, asks the model ONCE to fix it
  stop  : only when the answer has used more than agent.max_tokens; ends the answer with a short explanation
  (agent.max_steps, the most tool rounds in one answer, is enforced by LangGraph's recursion limit in Agent.stream)
"""
import json
import logging
import re
import os
import time
from typing import Annotated, Iterator, TypedDict
from urllib.parse import quote

from langchain_core.messages import (AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage)
from langchain_core.runnables import RunnableConfig
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt

from . import datafiles as datafiles_module
from . import images as images_module
from . import outputs as outputs_module
from . import visuals as visuals_module
from .citations import check_citations, fix_request
from .config import Settings
from . import memory as memory_module
from .http_tools import CustomTools
from .memory import Memory
from .models import make_chat_model, make_vision_model
from .registry import SKILLS_DIR, TOOLS_DIR, build_system_prompt, load_tools
from .threads import make_checkpointer

log = logging.getLogger("agent")


class State(TypedDict):
    messages: Annotated[list, add_messages]       # add_messages = "append new messages to the history"


def tokens_used(messages) -> int:
    """Tokens used by the current answer: every model call since the user's last message, added up."""
    total = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage) and m.usage_metadata:
            total += m.usage_metadata.get("total_tokens", 0)
    return total


PINNED = ("file_name", "indexed_file", "image_name", "data_name")     # messages that say "this file / image / table is in the conversation"
TOOL_RESULT_CHARS = 4000                     # a tool result longer than this is cut when it is SENT to the model (the saved copy stays whole)
SUMMARY_ID = "conversation-summary"          # the one saved message that holds the summary of the older part of a conversation
SUMMARY_TO = 0.6                             # when the conversation is too long, older turns are summarised until it is down to 60% of the budget
SUMMARY_PROMPT = ("You keep the memory of a long conversation between a user and an AI assistant. You are given the current summary (it may be empty) "
                  "and the newest messages that are about to be forgotten. Write the updated summary: what the user asked for and wants, facts "
                  "they stated about themselves or their work, decisions made, results and numbers found, and anything still unfinished. "
                  "Keep names, numbers and file names exactly. Do not repeat the content of uploaded files. Plain text, no greeting, at most 250 words.")


def est_tokens(m) -> int:
    """A rough size of one message in tokens (about 4 characters each; the real count depends on the model)."""
    size = len(text_of(m.content))
    for call in getattr(m, "tool_calls", None) or []:
        size += len(str(call.get("args", ""))) + len(call.get("name", ""))
    return size // 4 + 4


def is_summary(m) -> bool:
    return isinstance(m, HumanMessage) and bool(m.additional_kwargs.get("conversation_summary"))


def split_summary(messages):
    """(summary text, id of the last message it covers, the other messages). The summary is saved in the conversation as one message."""
    found = [m for m in messages if is_summary(m)]
    rest = [m for m in messages if not is_summary(m)]
    return (text_of(found[0].content), found[0].additional_kwargs.get("covers_until"), rest) if found else ("", None, rest)


def turns(messages):
    """Cut a message list into segments: a turn starts at each question; a note about a file, image or table is a segment of its own."""
    segments = []
    for i, m in enumerate(messages):
        starts = isinstance(m, HumanMessage) and not m.additional_kwargs.get("citation_fix")
        pinned = starts and any(m.additional_kwargs.get(k) for k in PINNED)
        if starts or not segments:
            segments.append({"messages": [m], "pinned": bool(pinned), "end": i})
        else:
            segments[-1]["messages"].append(m)
            segments[-1]["end"] = i
    return segments


def seg_size(s) -> int:
    return sum(est_tokens(m) for m in s["messages"])


def render_for_summary(m) -> str:
    """One message as a line of text for the summariser."""
    body = " ".join(text_of(m.content).split())
    if isinstance(m, ToolMessage):
        return f"[tool {m.name} returned: {body[:300]}]"
    uses = "".join(f" [used tool {c['name']}]" for c in getattr(m, "tool_calls", None) or [])
    return f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {body[:600]}{uses}"


def covered_end(messages, covers_id) -> int:
    """Index (in `messages`, which has no summary message) of the last message the summary already covers; -1 if none."""
    return next((i for i, m in enumerate(messages) if covers_id and m.id == covers_id), -1)


def definition_tokens(tools) -> int:
    """About how many tokens these tools' definitions add to EVERY request (3.5 characters per token: JSON costs more than prose)."""
    return sum(-(-len(json.dumps(convert_to_openai_tool(t))) * 2 // 7) for t in tools)


def history_for(base: int, extra) -> int:
    """Tools added while running (R3 / R4) are sent with every request, so the conversation gets that many tokens less room:
    the whole request then stays the same size. Never below 1,500 (or below `base`, if that is already smaller). 0 = no limit."""
    return max(min(base, 1500), base - definition_tokens(extra)) if base else 0


def fit_history(messages, budget: int):
    """Choose the messages to SEND to the model so that they fit in `budget` tokens. The saved conversation is not changed.
    Never sent: the summary message (its text goes into the system prompt instead) and the turns that summary already covers.
    Kept always: the current question with everything after it, and the notes about uploaded files, images and tables.
    Dropped first: the oldest earlier turns (a question with its answers and tool calls, always whole, so a tool call is never
    cut from its result). Returns (messages to send, number dropped, tokens dropped); covered turns are not counted as dropped."""
    _, covers, messages = split_summary(messages)
    messages = [m.model_copy(update={"content": text_of(m.content)[:TOOL_RESULT_CHARS] + "\n... (cut: too long to send)"})
                if isinstance(m, ToolMessage) and len(text_of(m.content)) > TOOL_RESULT_CHARS else m for m in messages]
    last_covered = covered_end(messages, covers)
    segments = turns(messages)
    for s in segments[:-1]:
        if s["end"] <= last_covered and not s["pinned"]:
            s["dropped"], s["covered"] = True, True
    total = sum(seg_size(s) for s in segments if not s.get("dropped"))
    dropped = gone = 0
    for s in segments[:-1] if budget else []:         # oldest first; the last segment is the current turn
        if total <= budget:
            break
        if not s["pinned"] and not s.get("dropped"):
            total -= seg_size(s)
            dropped, gone, s["dropped"] = dropped + len(s["messages"]), gone + seg_size(s), True
    kept = [m for s in segments if not s.get("dropped") for m in s["messages"]]
    return kept, dropped, gone


BAD_CALL_TRIES = 3                           # the model gets this many tries to write a valid tool call


def is_bad_tool_call(error: Exception) -> bool:
    """True for the provider's refusal of an invalid tool call (Groq: 'Tool call validation failed ...')."""
    text = str(error).lower()
    return "tool call validation failed" in text or "failed to call a function" in text or "tool_use_failed" in text or "request.tool_choice" in text or "tool choice is required" in text or "did not call a tool" in text


def knowledge_sources(messages) -> list:
    """The (file, section) pairs that search_knowledge returned in the current answer."""
    found = []
    for m in reversed(messages):
        if isinstance(m, HumanMessage) and not m.additional_kwargs.get("citation_fix"):
            break
        if isinstance(m, ToolMessage) and m.name == "search_knowledge" and isinstance(m.artifact, dict):
            found += [tuple(s) for s in m.artifact.get("sources", [])]
    return found


def citation_retried(messages) -> bool:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return bool(m.additional_kwargs.get("citation_fix"))
    return False


# A request for a document. "generate a report", "write me an essay", "create a CSV", "save this as a file" ask for a FILE. A question about a report that
# already exists ("what does the report say", "write a summary of the document") does not: at most 3 words may stand between the verb and the thing.
_VERBS = r"(?:generate|write|create|draft|prepare|make|produce|compose|build|export|put together|give me|i need|i want|need|want)"
_THINGS = r"(?:report|document|essay|article|memo|write-?up|brief|notes|csv|pdf|txt|spreadsheet|html page|svg|markdown|readme|file)s?"
FILE_REQUEST = (rf"\b{_VERBS}\b(?:\s+[\w'-]+){{0,3}}?\s+{_THINGS}\b"
                r"|\b(?:as|into|to|in) an? (?:[\w.]+ )?(?:file|report|document|pdf|txt)\b|\bsave (?:it|this|that|the (?:answer|result|results|report))\b")
# A request for a picture: "make a bar chart of ...", "draw a diagram of ...", "build a dashboard", and "explain how X works" (R18: the answer is a visual).
_DRAW_VERBS = r"(?:generate|make|create|draw|show|plot|build|give me|visuali[sz]e|sketch|design|illustrate)"
_DRAW_THINGS = (r"(?:(?:bar|line|pie|column|area|scatter)\s*(?:chart|graph|plot)s?|charts?|graphs?|plots?|diagrams?|dashboards?|flow\s?charts?|infographics?|"
                r"mind\s?maps?|visuali[sz]ations?|visuals?|illustrations?)")
VISUAL_REQUEST = (rf"\b{_DRAW_VERBS}\b(?:\s+[\w'-]+){{0,3}}?\s+{_DRAW_THINGS}\b"
                  r"|\bexplain\b[^.?!\n]{0,60}\bhow\b[^.?!\n]{0,60}\bworks?\b|\bhow (?:does|do|is|are)\b[^.?!\n]{0,60}\bwork\b"
                  r"|\b(?:plot|visuali[sz]e|chart|graph)\s+(?:the|this|that|my|these|it)\b")
DRAW_TOOLS = ("make_chart", "show_visual")
DRAW_NOW = ("The research is finished. Call make_chart (numbers: a bar, line or pie chart) or show_visual (a diagram, dashboard or explainer) now, ONCE, "
            "with the finished picture. Use only numbers you actually found: if you found no reliable numbers, call show_visual with a simple page that says "
            "which figures are missing. Do not search again and do not answer in the chat.")
BIG_ARG = 1500                  # a file's text or a page the model wrote, longer than this, is not sent again with the older turns (see slim)
WRITE_NOW = ("The research is finished. Call write_file now, ONCE, with the file_name and the COMPLETE finished document in content, using what you found "
             "above (if the user rejected a version, fix the reason they gave). Do not search again and do not answer in the chat.")
TOOL_NOW = ("A tool call is required now. Call web_search (or another tool) to research, or the tool that makes what the user asked for "
            "(write_file, make_chart or show_visual) if you already have what you need. Do not answer in the chat.")
RESEARCH_ROUNDS = 2          # a document request may use other tools this many times (research), after that the model MUST call write_file


def real_question(messages) -> int:
    """Index of the person's latest real question (not a file/image/table note, the saved summary, the citation retry or the checker's fix request). -1 if none."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, HumanMessage) and not m.additional_kwargs.get("citation_fix") and not m.additional_kwargs.get("plan_fix") and m.id != SUMMARY_ID \
                and not any(m.additional_kwargs.get(k) for k in PINNED):
            return i
    return -1


def asked(m) -> str:
    """What the person asked in this message. A message made by a plan (R14) carries the person's own words apart from the results of the steps, which can
    contain any word: only the person's words decide whether this is a request for a file or a picture."""
    return m.additional_kwargs.get("plan_request") or text_of(m.content)


def file_mode(messages, pattern) -> str:
    """What the model is ALLOWED to do on this step, decided by code and not left to the model:
       auto       the model chooses (not a document request, or the document is already dealt with)
       any        a document was asked for: the model must call a tool (research is fine), it cannot just answer in the chat
       write_file the research is done (or the user rejected a version with a reason, or the file name was invalid): the model must call write_file"""
    i = real_question(messages)
    if pattern is None or i < 0 or not pattern.search(asked(messages[i])):
        return "auto"
    turn = messages[i + 1:]
    writes = [m for m in turn if isinstance(m, ToolMessage) and m.name == "write_file"]
    if writes:
        last = text_of(writes[-1].content)
        if sum(1 for m in writes if getattr(m, "status", "") == "error") >= 3:
            return "auto"                  # it cannot get the file right: stop forcing, the model explains in the chat
        if getattr(writes[-1], "status", "") == "error" or ("REJECTED" in last and "Their reason:" in last):
            return "write_file"            # a bad name, or "make it shorter": a corrected version must come, and the person is asked again
        return "auto"                      # written, or rejected with no reason (the model then asks what to change)
    rounds = RESEARCH_ROUNDS if messages[i].additional_kwargs.get("plan_id") else sum(1 for m in turn if isinstance(m, AIMessage) and m.tool_calls)     # a plan already did the research
    return "any" if rounds < RESEARCH_ROUNDS else "write_file"


def visual_mode(messages, pattern) -> str:
    """Like file_mode, for a request for a picture. auto = free; any = a tool must be called (research is fine); visual = make_chart or show_visual MUST be called."""
    i = real_question(messages)
    if pattern is None or i < 0 or not pattern.search(asked(messages[i])):
        return "auto"
    turn = messages[i + 1:]
    drawn = [m for m in turn if isinstance(m, ToolMessage) and m.name in DRAW_TOOLS]
    if drawn:
        failed = sum(1 for m in drawn if getattr(m, "status", "") == "error")
        return "visual" if getattr(drawn[-1], "status", "") == "error" and failed < 2 else "auto"       # two failures: stop forcing, the model explains in the chat
    rounds = RESEARCH_ROUNDS if messages[i].additional_kwargs.get("plan_id") else sum(1 for m in turn if isinstance(m, AIMessage) and m.tool_calls)
    return "any" if rounds < RESEARCH_ROUNDS else "visual"


def slim(messages):
    """What is SENT to the model (the saved conversation is not changed): a long text the model wrote in an OLDER turn (a report for write_file, a page for
    show_visual) is replaced by a short note. It was already shown to the person, and sending it again with every later message would use up the token limit.
    The current turn is kept whole, so the model can still revise the version that was just rejected."""
    cut = real_question(messages)
    out = []
    for n, m in enumerate(messages):
        if n < cut and isinstance(m, AIMessage) and m.tool_calls and any(
                isinstance(v, str) and len(v) > BIG_ARG and k in ("content", "html") for c in m.tool_calls for k, v in c["args"].items()):
            calls = [{**c, "args": {k: (f"[{len(v):,} characters, already given to the user, left out here]" if k in ("content", "html") and isinstance(v, str) and len(v) > BIG_ARG else v)
                                   for k, v in c["args"].items()}} for c in m.tool_calls]
            m = m.model_copy(update={"tool_calls": calls})
        out.append(m)
    return out


def build_graph(llm, tools, system_prompt: str, checkpointer=None, max_tokens: int = 0, memory=None, history_tokens: int = 0, approve=(), file_pattern=None, visual_pattern=None):
    write_tool = next((x for x in tools if x.name == "write_file"), None)
    draw_tools = [x for x in tools if x.name in DRAW_TOOLS]
    can_file = file_pattern is not None and write_tool is not None
    can_draw = visual_pattern is not None and bool(draw_tools)
    can_force = can_file or can_draw
    # On the forced step ONLY the tool(s) that make the result are offered: a provider (Groq) refuses a call to any other tool when a tool is required, and a
    # model that still wants to search would make the run fail. With nothing else on offer there is nothing else it can call.
    forced = {}
    if can_force:
        forced["any"] = llm.bind_tools(tools, tool_choice="any")
    if can_file:
        forced["write_file"] = llm.bind_tools([write_tool], tool_choice="write_file")
    if can_draw:
        forced["visual"] = llm.bind_tools(draw_tools, tool_choice="any")
    llm_with_tools = llm.bind_tools(tools)

    def agent(state: State):
        prompt = system_prompt + (memory() if memory else "")             # saved memory is read again at every model call
        summary, _, _ = split_summary(state["messages"])
        if summary:                                                       # the older part of a long conversation, in a few lines
            prompt += "\n\nSummary of the earlier part of this conversation (those messages are no longer sent in full):\n" + summary
        sent, _, _ = fit_history(slim(state["messages"]), history_tokens)    # older turns that do not fit are not sent (see fit_history)
        base = [SystemMessage(prompt)] + sent
        mode, final = "auto", "write_file"
        if can_file:
            mode = file_mode(state["messages"], file_pattern)
        if can_draw and not (can_file and file_pattern.search(asked(state["messages"][max(real_question(state["messages"]), 0)]))):
            mode, final = visual_mode(state["messages"], visual_pattern), "visual"      # (a request for a document is dealt with first)

        def ask(use: str):
            """Call the model the way `use` says (auto / any / write_file). Up to BAD_CALL_TRIES tries. Returns (reply, None) or (None, the last error).
            The provider (Groq) refuses a call it finds invalid: a tool call without a required argument, a tool that does not match tool_choice, or
            text where a tool call was required ('Tool choice is required, but model did not call a tool'). Nothing was saved, so asking again is safe."""
            nudge = {"write_file": WRITE_NOW, "visual": DRAW_NOW}.get(use)
            messages = base + ([HumanMessage(nudge)] if nudge else [])                          # said on this call only, not saved in the conversation
            error = None
            for attempt in range(1, BAD_CALL_TRIES + 1):
                try:
                    reply = forced.get(use, llm_with_tools).invoke(messages)
                    if use != "auto":
                        reply.additional_kwargs["file_mode"] = use          # the page's log says that the code, not the model, required this
                    return reply, None
                except Exception as e:
                    if not is_bad_tool_call(e):
                        raise                                                 # any other error is raised as before
                    error = e
                    log.warning(f"The model's reply was refused (try {attempt} of {BAD_CALL_TRIES}, mode {use}): {str(e)[:200]}. Asking it again.")
                    again = {"write_file": WRITE_NOW + " Your last attempt did not call write_file, and that is not allowed now.",
                             "visual": DRAW_NOW + " Your last attempt did not call a drawing tool, and that is not allowed now.", "any": TOOL_NOW}.get(use, "Your last tool call was rejected because it was invalid. Call the tool again with ALL its required "
                                                         "arguments filled in, or answer without the tool.")
                    messages = base + [HumanMessage(again)]
            return None, error

        reply, error = ask(mode)
        if reply is None and mode == "any":
            # The model would not call any tool while researching. The research is not essential: go straight to the file, which is what the person asked for.
            log.warning(f"The model did not call a tool while researching. Asking it to produce the result now ({final}).")
            reply, error = ask(final)
        if reply is None and mode == "auto":
            raise error
        if reply is None:
            # It would not write the file either. Do not crash the run: let it answer freely this once.
            log.warning(f"The model did not call the required tool ({str(error)[:160]}). Letting it answer without being forced.")
            reply = llm_with_tools.invoke(base)
        return {"messages": [reply]}

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    tool_node = ToolNode(tools, handle_tool_errors=True)                  # True = ANY tool error goes back to the model
    gated = {x.name for x in tools if (x.metadata or {}).get("needs_approval")} | set(approve)    # tools that write: a person must approve first (R20)
    checks = {x.name: (x.metadata or {}).get("validate") for x in tools}

    def approve_gate(state: State):
        """R20: before a write runs, the run PAUSES here (LangGraph interrupt, saved in SQLite) until a person approves, edits or rejects it.
        The decision is written on the model's message (approved / rejected, and the edited arguments); the tools node obeys it."""
        last = state["messages"][-1]
        rejected, ask, edited, approved = {}, [], {}, []
        for c in last.tool_calls:
            if c["name"] in gated:
                try:
                    if checks.get(c["name"]):
                        checks[c["name"]](c["args"])
                    ask.append(c)
                except ValueError as e:                                   # could never be done: back to the model, the person is not asked
                    rejected[c["id"]] = {"by": "check", "reason": str(e)}
        if ask:
            answers = interrupt({"calls": [{"id": c["id"], "name": c["name"], "args": c["args"]} for c in ask]}) or {}
            for c in ask:
                a = answers.get(c["id"]) or {}
                if a.get("decision") == "approve":
                    approved.append(c["id"])
                    if isinstance(a.get("args"), dict):
                        edited[c["id"]] = a["args"]
                else:
                    rejected[c["id"]] = {"by": "user", "reason": a.get("reason", "")}
        calls = [{**c, "args": edited.get(c["id"], c["args"])} for c in last.tool_calls]
        kwargs = {**last.additional_kwargs, "approved": approved, "rejected": rejected}
        return {"messages": [last.model_copy(update={"tool_calls": calls, "additional_kwargs": kwargs})]}      # same id: replaces the saved message

    def run_tools(state: State, config: RunnableConfig):
        """Runs the tool calls of the last model message, except the ones a person rejected: those get an answer that says so."""
        last = state["messages"][-1]
        rejected = last.additional_kwargs.get("rejected", {})
        out = []
        run = [c for c in last.tool_calls if c["id"] not in rejected]
        if run:
            out += tool_node.invoke({"messages": [last.model_copy(update={"tool_calls": run})]}, config)["messages"]
        for c in last.tool_calls:
            if c["id"] in rejected:
                r = rejected[c["id"]]
                if r["by"] == "user":
                    text = f"The user REJECTED this action ({c['name']}), so it was NOT done."
                    if r.get("reason"):                       # a reason is feedback: change the work and ask again (the person approves the new version)
                        text += (f" Their reason: {r['reason']}. Make a NEW version that fixes exactly this, and call {c['name']} again with it "
                                 "(the user will be asked again). Do not repeat the rejected version.")
                    else:                                     # no reason: do not guess, ask
                        text += " They gave no reason. Do not try again yet: ask them briefly what they would like changed."
                    out.append(ToolMessage(text, tool_call_id=c["id"], name=c["name"]))
                else:
                    out.append(ToolMessage("Error: " + r["reason"], tool_call_id=c["id"], name=c["name"], status="error"))
        return {"messages": out}

    graph.add_node("approve", approve_gate)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "agent")

    def after_agent(state: State):
        calls = getattr(state["messages"][-1], "tool_calls", None)          # (a saved file is a HumanMessage: no tool calls)
        if calls:
            return "approve" if any(c["name"] in gated for c in calls) else "tools"
        return "cite" if knowledge_sources(state["messages"]) else END   # only answers that used the knowledge base are checked

    def cite(state: State):
        """Do the answer's citations match what the search returned? If not, send it back to the model, once."""
        sources = knowledge_sources(state["messages"])
        check = check_citations(text_of(state["messages"][-1].content), sources)
        if check["ok"] or citation_retried(state["messages"]):
            return {}
        return {"messages": [HumanMessage(fix_request(check, sources), additional_kwargs={"citation_fix": True})]}

    def after_cite(state: State):
        last = state["messages"][-1]
        return "agent" if isinstance(last, HumanMessage) and last.additional_kwargs.get("citation_fix") else END

    graph.add_node("cite", cite)
    graph.add_conditional_edges("agent", after_agent, {"tools": "tools", "approve": "approve", "cite": "cite", END: END})
    graph.add_edge("approve", "tools")
    graph.add_conditional_edges("cite", after_cite, {"agent": "agent", END: END})

    def after_tools(state: State):                                        # over the token budget? then stop instead of asking the model again
        return "stop" if max_tokens and tokens_used(state["messages"]) > max_tokens else "agent"

    def stop(state: State):
        used = tokens_used(state["messages"])
        return {"messages": [AIMessage(f"I stopped because this answer has already used {used:,} tokens, more than the limit of "
                                       f"{max_tokens:,} (agent.max_tokens in config.yaml). Tell me to continue, or raise the limit.")]}

    graph.add_node("stop", stop)
    graph.add_conditional_edges("tools", after_tools, {"agent": "agent", "stop": "stop"})
    graph.add_edge("stop", END)
    return graph.compile(checkpointer=checkpointer)


def text_of(content) -> str:
    """Message content is a string, or (Gemini) a list of blocks. Return just the text."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


class Agent:
    """The compiled graph plus the two things the web app needs: stream an answer, and read a thread's history."""
    max_tokens = 0
    vision_name = ""                      # the model that reads images
    vision_ready = staticmethod(lambda: False)
    images = None                         # the image store (agent/images.py)
    data = None                           # the CSV / XLSX store (agent/datafiles.py)
    outputs = None                        # files the agent created (agent/outputs.py)
    visuals = None                        # charts, diagrams and dashboards the agent showed (agent/visuals.py)
    memory = None                         # the long-term Memory store (set by build_agent)
    history_tokens = 0                    # most tokens of conversation sent to the model (0 = all); set by build_agent
    summarizer = None                     # function(system, text) -> summary text, written by the chat model (None = just drop old turns)

    history_base = 0                      # history_tokens from config.yaml, before the cost of tools added while running is taken off
    llm = None                            # the chat model itself (the planner, the plan's steps and the checker call it directly; set by build_agent)

    def __init__(self, graph, max_steps: int, tools=(), rebuild=None):
        self.graph, self.max_steps, self.base_tools, self.extra_tools, self._rebuild = graph, max_steps, list(tools), [], rebuild

    @property
    def tools(self) -> list:
        """Every tool the model is offered right now: the ones from config.yaml plus the ones registered while running."""
        return self.base_tools + self.extra_tools

    def use_tools(self, extra) -> None:
        """Switch to a new set of registered tools. The saved conversations stay: only the graph is rebuilt, from the same
        checkpointer, so the very next message can already use a tool that was registered a moment ago."""
        taken = {t.name for t in self.base_tools}
        self.extra_tools = [t for t in extra if t.name not in taken]
        self.history_tokens = history_for(self.history_base, self.extra_tools)
        if self._rebuild:
            self.graph = self._rebuild(self.extra_tools)

    def stream(self, thread_id: str, text: str, resume=None, extra=None, again=False) -> Iterator[dict]:
        """Send one user message; yield events as they happen:
           token {text} | tool_call {name,args} | tool_result {name,content,error} | log {text} | plan {steps} | error {message} | done
           | approval_request {calls} (the run is PAUSED, done has paused=true) | approval {...} | file_saved {name,size,url} | visual {id,title,kind,url}
           ('log' events are for the activity log in the page: where the time went, what was sent to the model)
           resume=answers continues a paused run instead of starting a new message (see Agent.resume)
           extra={...} is saved with the new message (a plan marks the message that carries its results)
           again=True carries on from the last saved checkpoint of a run that stopped half way (an error, or a crash) instead of sending a new message"""
        # One tool round = 2 graph steps (agent, tools), so this allows max_steps tool rounds.
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 2 * self.max_steps}
        streamed = False                      # did the current model call already stream its text?
        mark = time.time()

        def took() -> float:                  # seconds since the previous event; restarts the stopwatch
            nonlocal mark
            now, seconds, mark = time.time(), time.time() - mark, time.time()
            return seconds

        def note(text: str) -> dict:
            log.info(text)                    # also printed in the terminal that runs the server
            return {"type": "log", "text": text}

        tool_names, answer, failed, kb_sources, paused = [], [], False, [], False
        carrying_on = resume is not None or again
        if carrying_on:                       # continuing a run that was paused for approval (or stopped half way): pick up the question and the tools used so far
            graph_input = Command(resume=resume) if resume is not None else None      # None = carry on from the last checkpoint
            earlier = self.graph.get_state(config).values.get("messages", [])
            for m in reversed(earlier):
                if isinstance(m, HumanMessage) and not m.additional_kwargs.get("citation_fix") and not m.additional_kwargs.get("plan_fix"):
                    text = m.additional_kwargs.get("plan_request") or text_of(m.content)
                    break
                if isinstance(m, AIMessage):
                    tool_names = [c["name"] for c in m.tool_calls if c["name"] not in ("remember", "propose_lesson")] + tool_names
        else:
            graph_input = {"messages": [HumanMessage(text, additional_kwargs=extra or {})]}
        if self.memory and not carrying_on:   # R13: what the model is told from long-term memory in this run
            used = self.memory.used_in_prompt()
            yield {"type": "memory_read", "counts": self.memory.counts(), "items": [f"[{m['kind']}] {m['text']}" for m in used][:20]}
        if self.history_tokens and self.summarizer and not carrying_on:
            yield from self.summarize_old_turns(thread_id, text, note)
        if self.history_tokens and not carrying_on:              # tell the activity log when older messages are left out of what the model is sent
            earlier = self.graph.get_state(config).values.get("messages", [])
            _, dropped, gone = fit_history(earlier + [HumanMessage(text)], self.history_tokens)
            if dropped:
                yield note(f"This conversation is long: the {dropped} oldest messages (about {gone:,} tokens) are not sent to the model, so the request "
                           f"stays under the provider's limit (agent.history_tokens = {self.history_tokens:,} in config.yaml). They are still saved and shown here. "
                           f"Notes about uploaded files, images and tables are always sent.")
        try:
            for mode, data in self.graph.stream(graph_input, config, stream_mode=["messages", "updates"]):
                if mode == "messages":        # a piece of the model's answer
                    chunk, meta = data
                    if meta.get("langgraph_node") == "agent" and isinstance(chunk, AIMessageChunk) and text_of(chunk.content):
                        if not streamed:
                            yield note(f"Model started answering after {took():.1f} s")
                        streamed = True
                        answer.append(text_of(chunk.content))
                        yield {"type": "token", "text": text_of(chunk.content)}
                    continue
                for node, update in data.items():         # a graph node finished
                    if node == "__interrupt__":           # the approval gate paused the run: a person must decide
                        for item in update:
                            calls = item.value["calls"]
                            paused = True
                            yield note("Paused: waiting for your approval of " + ", ".join(c["name"] for c in calls) + ". Nothing has been done yet.")
                            yield {"type": "approval_request", "calls": calls}
                        continue
                    if not isinstance(update, dict):
                        continue
                    for msg in update.get("messages", []):
                        if node == "agent":
                            if msg.additional_kwargs.get("file_mode"):
                                fm = msg.additional_kwargs["file_mode"]
                                yield note(("Picture request: " if fm == "visual" else "Document request: ") + (
                                    "a tool must be called (the model cannot answer in the chat instead)" if fm == "any" else
                                    "make_chart or show_visual is required now" if fm == "visual" else "write_file is required now, the person will be asked to approve it"))
                            if msg.tool_calls:
                                answer.clear()
                            for call in msg.tool_calls:
                                if call["name"] not in ("remember", "propose_lesson"):     # memory chores are not "a task"
                                    tool_names.append(call["name"])
                                yield note(f"Model asked for the tool {call['name']} after {took():.1f} s")
                                yield {"type": "tool_call", "name": call["name"], "args": call["args"]}
                            if not msg.tool_calls and not streamed and text_of(msg.content):
                                yield note(f"Model answered after {took():.1f} s (all at once, it did not stream)")
                                answer.append(text_of(msg.content))
                                yield {"type": "token", "text": text_of(msg.content)}   # a model that does not stream
                            streamed = False
                        elif node == "cite":                  # the citation check sent the answer back to the model
                            result = check_citations("".join(answer), kb_sources)
                            problem = f"invented citations: {', '.join(result['invalid'])}" if result["invalid"] else "no citation"
                            yield note(f"Citation check failed ({problem}). The model is asked once to fix its answer.")
                            yield {"type": "citation_check", "ok": False, "retry": True, **result}
                            answer.clear()
                            streamed = False
                        elif node == "stop":
                            yield note(f"Stopped: the answer used more than agent.max_tokens ({self.max_tokens:,}) tokens")
                            yield {"type": "token", "text": text_of(msg.content)}
                        elif node == "tools":
                            yield note(f"Tool {msg.name} {'failed' if msg.status == 'error' else 'finished'} after {took():.1f} s")
                            if isinstance(msg.artifact, dict) and msg.artifact.get("log"):
                                yield {"type": "log", "text": msg.artifact["log"]}       # (already written to the terminal by the tool)
                            if isinstance(msg.artifact, dict) and msg.artifact.get("sources"):
                                kb_sources += [tuple(s) for s in msg.artifact["sources"]]
                            if isinstance(msg.artifact, dict) and msg.artifact.get("memory"):
                                item = msg.artifact["memory"]
                                yield {"type": "memory_write", "action": item["action"], "kind": item["kind"], "id": item["id"], "text": item["text"]}
                            if isinstance(msg.artifact, dict) and msg.artifact.get("plan"):
                                yield {"type": "plan", "steps": msg.artifact["plan"]}    # the checklist in the page ticks off
                            yield {"type": "tool_result", "name": msg.name, "content": text_of(msg.content)[:2000],
                                   "error": msg.status == "error"}
                            if isinstance(msg.artifact, dict) and msg.artifact.get("visual"):
                                v = msg.artifact["visual"]
                                yield {"type": "visual", **v, "url": f"/api/threads/{thread_id}/visuals/{v['id']}"}      # the page opens it beside the chat
                            if isinstance(msg.artifact, dict) and msg.artifact.get("file"):
                                yield {"type": "file_saved", **msg.artifact["file"], "url": f"/api/threads/{thread_id}/outputs/{quote(msg.artifact['file']['name'])}"}
        except Exception as e:                    # includes GraphRecursionError (too many tool rounds)
            log.exception("agent run failed")
            if type(e).__name__ == "GraphRecursionError":
                message = f"Stopped after {self.max_steps} tool rounds without a final answer (agent.max_steps in config.yaml)."
            else:
                message = f"{type(e).__name__}: {e}"
            failed = True
            yield {"type": "error", "message": message}
        if paused and not failed:                             # waiting for a person: the run is not finished (no citation check, no episode yet)
            yield {"type": "done", "paused": True}
            return
        if kb_sources and not failed:                         # the final answer used the knowledge base: report the check
            result = check_citations("".join(answer), kb_sources)
            yield note("Citation check passed: " + "; ".join(result["cited"]) if result["ok"] else
                       "Citation check: the final answer " + ("cites no source" if not result["cited"] else "has invalid citations: " + "; ".join(result["invalid"])))
            yield {"type": "citation_check", "ok": result["ok"], "retry": False, "cited": result["cited"], "invalid": result["invalid"]}
        if self.memory and tool_names and not failed:        # a finished task becomes an 'episode' in long-term memory
            # Memory is shared by every conversation, but an uploaded file belongs to ONE conversation. So when a file was involved
            # (searched with search_documents, or a small file sitting in the conversation) the note keeps no question and no answer.
            messages = self.graph.get_state({"configurable": {"thread_id": thread_id}}).values.get("messages", [])
            has_file = any(isinstance(m, HumanMessage) and (m.additional_kwargs.get("file_name") or m.additional_kwargs.get("indexed_file") or m.additional_kwargs.get("image_name") or m.additional_kwargs.get("data_name")) for m in messages)
            if "search_documents" in tool_names or has_file:
                episode = f"Did a task with {', '.join(dict.fromkeys(tool_names))} on a file uploaded to a conversation (details not kept: the file is private to that conversation)"
            else:
                episode = (f'Asked: "{text.strip()[:100]}". Used {", ".join(dict.fromkeys(tool_names))}. '
                           f'Answer began: "{" ".join("".join(answer).split())[:140]}"')
            saved = self.memory.add("episode", episode, thread_id)
            yield {"type": "memory_write", "action": "saved", "kind": "episode", "id": saved["id"], "text": saved["text"]}
        yield {"type": "done"}

    def summarize_old_turns(self, thread_id: str, text: str, note) -> Iterator[dict]:
        """When the conversation has outgrown history_tokens, the oldest turns are replaced by a SUMMARY: the chat model reads them
        (with the earlier summary) and writes a short new one, which is saved in the conversation and sent in the system prompt from now on.
        It cuts the conversation down to 60% of the budget, so this runs once every several questions, not at every one."""
        config = {"configurable": {"thread_id": thread_id}}
        summary, covers, rest = split_summary(self.graph.get_state(config).values.get("messages", []))
        messages = rest + [HumanMessage(text)]
        last_covered = covered_end(rest, covers)
        segments = turns(messages)
        fresh = lambda s: s["pinned"] or s["end"] > last_covered          # not yet covered by the summary (notes about files are never summarised)
        total = sum(seg_size(s) for s in segments if fresh(s))
        if total <= self.history_tokens:
            return
        cover = []
        for s in segments[:-1]:                                            # oldest first; never the current question
            if total <= int(self.history_tokens * SUMMARY_TO):
                break
            if not s["pinned"] and fresh(s):
                cover.append(s)
                total -= seg_size(s)
        if not cover:
            return
        old = [m for s in cover for m in s["messages"]]
        yield note(f"This conversation is long: summarising its {len(old)} oldest messages (about {sum(est_tokens(m) for m in old):,} tokens) with the chat model, "
                   f"so they can be left out of the request (agent.history_tokens = {self.history_tokens:,}).")
        try:
            new = summary
            lines = [render_for_summary(m) for m in old]
            chunk = ""
            for line in lines + [None]:                                    # long transcripts are folded into the summary a chunk at a time
                if line is not None and len(chunk) + len(line) < 12000:
                    chunk += line + "\n"
                    continue
                if chunk.strip():
                    new = text_of(self.summarizer(SUMMARY_PROMPT, f"Current summary:\n{new or '(empty)'}\n\nNewest messages:\n{chunk}")).strip()
                chunk = (line or "") + "\n"
            if not new:
                raise ValueError("the model returned an empty summary")
        except Exception as e:                                             # rate limit, network ...: the old turns are simply left out (fit_history)
            log.warning(f"Could not summarise the conversation: {e}")
            yield note(f"Could not summarise ({type(e).__name__}: {str(e)[:150]}): the oldest messages are simply left out of the request instead.")
            return
        message = HumanMessage(new[:3000], id=SUMMARY_ID, additional_kwargs={"conversation_summary": True, "covers_until": old[-1].id})
        self.graph.update_state(config, {"messages": [message]}, as_node="agent")     # same id as before = the old summary is replaced
        yield note(f"Summary saved ({len(new):,} characters). It is sent in the system prompt; the {len(old)} messages it replaces are still saved and shown here.")

    def pending(self, thread_id: str) -> list[dict]:
        """The actions waiting for a person's approval in this conversation: [{id, name, args}]. Saved with the thread, so it survives a restart."""
        found = []
        for task in self.graph.get_state({"configurable": {"thread_id": thread_id}}).tasks:
            for item in task.interrupts:
                found += item.value.get("calls", [])
        return found

    def approval_answers(self, thread_id: str, decisions: list[dict]) -> tuple[list[dict], dict]:
        """Check the person's decisions against what is waiting. Returns (waiting calls, answers for the gate); raises ValueError if they do not fit."""
        waiting = self.pending(thread_id)
        if not waiting:
            raise ValueError("Nothing is waiting for approval in this conversation")
        by_id = {d.get("id"): d for d in decisions}
        answers = {}
        for call in waiting:
            d = by_id.get(call["id"])
            if not d or d.get("decision") not in ("approve", "reject"):
                raise ValueError(f"Say 'approve' or 'reject' for {call['name']} (id {call['id']})")
            answers[call["id"]] = {"decision": d["decision"], "reason": str(d.get("reason") or "")[:300]}
            if d["decision"] == "approve" and d.get("args") is not None:
                if not isinstance(d["args"], dict):
                    raise ValueError("The edited arguments must be an object")
                answers[call["id"]]["args"] = d["args"]
        return waiting, answers

    def resume(self, thread_id: str, waiting: list[dict], answers: dict) -> Iterator[dict]:
        """Continue a paused run with the person's decisions. The decisions are the FIRST events of the run (so the log shows the approval
        before anything it allowed), then the run goes on: the approved action runs, a rejected one is reported to the model."""
        for call in waiting:
            a = answers[call["id"]]
            yield {"type": "approval", "id": call["id"], "name": call["name"], "decision": a["decision"], "reason": a["reason"],
                   "edited": "args" in a and a["args"] != call["args"], "args": a.get("args", call["args"])}
        yield from self.stream(thread_id, "", resume=answers)

    def add_document(self, thread_id: str, filename: str, text: str):
        """A small file goes straight to the model: its full text is saved in the conversation as a message,
        so the model reads it on every later turn. (No chunking, no embeddings, no Qdrant.)"""
        message = HumanMessage(f"[The user uploaded the file '{filename}'. Its full content follows.]\n\n{text}",
                               additional_kwargs={"file_name": filename})
        # as_node="agent": save the message without running the model (nothing is scheduled to run next)
        self.graph.update_state({"configurable": {"thread_id": thread_id}}, {"messages": [message]}, as_node="agent")

    def add_image(self, thread_id: str, filename: str, data: bytes, mime: str) -> str:
        """The vision model (Gemini) looks at the picture ONCE, as an image block, and writes a detailed description. The picture is kept
        in the image store; the conversation gets only the description, so later questions are answered by the chat model and
        the picture is not sent again. For a detail the description misses, the model calls look_at_image. Returns the description."""
        description = text_of(images_module.look(self.images.vision(), data, mime, images_module.DESCRIBE)).strip()[:images_module.MAX_DESCRIPTION]
        if not description:
            raise ValueError("the vision model returned no description")
        self.images.add(thread_id, filename, mime, data, description)
        message = HumanMessage(f"[The user uploaded the image '{filename}'. You cannot see the picture itself. This detailed description of it was "
                               f"written when it was uploaded:]\n\n{description}\n\n[If the description is not enough to answer a question, "
                               f"call look_at_image with the file name '{filename}' and the exact question.]",
                               additional_kwargs={"image_name": filename, "image_description": description})
        self.graph.update_state({"configurable": {"thread_id": thread_id}}, {"messages": [message]}, as_node="agent")
        return description

    def image(self, thread_id: str, filename: str) -> tuple[bytes, str] | None:
        """The bytes and type of an image uploaded to this conversation (the page shows it as a thumbnail)."""
        found = self.images.get(thread_id, filename)
        return (found["data"], found["mime"]) if found else None

    def add_data(self, thread_id: str, filename: str, data: bytes, profile_text: str):
        """A CSV / XLSX table: NOT chunked, NOT embedded. The file is kept as it is; the conversation gets only a short preview
        (columns and the first rows) so the model can write correct code, and the analyze_data tool runs that code on the whole file."""
        self.data.add(thread_id, filename, data, profile_text)
        message = HumanMessage(f"[The user uploaded the data file '{filename}'. You cannot see all of it, only this preview. To answer any question "
                               f"that needs numbers from it (totals, averages, counts, groups, rankings), call analyze_data with the file name "
                               f"'{filename}' and Python code. Never calculate by hand.]\n\n{profile_text}",
                               additional_kwargs={"data_name": filename, "data_profile": profile_text})
        self.graph.update_state({"configurable": {"thread_id": thread_id}}, {"messages": [message]}, as_node="agent")

    def add_indexed_note(self, thread_id: str, filename: str, chunks: int):
        """A large file is NOT put into the conversation, but the model must know it exists: without this note it has no reason to
        pick search_documents (and may search the shared knowledge bases instead). Only this short note is saved, never the file's text."""
        message = HumanMessage(f"[The user uploaded the large file '{filename}' to this conversation ({chunks} chunks). It is too big to read in full: "
                               f"to answer questions about it, call search_documents. Do not use search_knowledge for it.]",
                               additional_kwargs={"indexed_file": filename})
        self.graph.update_state({"configurable": {"thread_id": thread_id}}, {"messages": [message]}, as_node="agent")

    def history(self, thread_id: str) -> list[dict]:
        state = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        out = []
        for m in state.values.get("messages", []):
            if isinstance(m, HumanMessage) and m.additional_kwargs.get("image_name"):
                name = m.additional_kwargs["image_name"]
                out.append({"role": "image", "text": f"🖼 {name} (the model has a description of it, and looks at the picture again only when needed)",
                            "name": name, "description": m.additional_kwargs.get("image_description", ""),
                            "url": f"/api/threads/{thread_id}/images/{quote(name)}"})
            elif is_summary(m):
                out.append({"role": "summary", "text": "🧠 Earlier messages were summarised (the model gets this summary instead of them)", "summary": text_of(m.content)})
            elif isinstance(m, HumanMessage) and m.additional_kwargs.get("data_name"):
                name = m.additional_kwargs["data_name"]
                out.append({"role": "data", "text": f"📊 {name} (a table: the model sees a preview and calculates with code)",
                            "name": name, "profile": m.additional_kwargs.get("data_profile", "")})
            elif isinstance(m, HumanMessage) and m.additional_kwargs.get("indexed_file"):
                out.append({"role": "file", "text": f"📎 {m.additional_kwargs['indexed_file']} (large file: searched when you ask, not sent in full)"})
            elif isinstance(m, HumanMessage) and m.additional_kwargs.get("file_name"):
                out.append({"role": "file", "text": f"📎 {m.additional_kwargs['file_name']} (sent to the model as it is)"})
            elif isinstance(m, HumanMessage) and m.additional_kwargs.get("plan_request"):      # the message a plan made: the page shows the person's own words and the plan
                out.append({"role": "user", "text": m.additional_kwargs["plan_request"], "plan_id": m.additional_kwargs.get("plan_id")})
            elif isinstance(m, HumanMessage) and m.additional_kwargs.get("plan_fix"):
                out.append({"role": "file", "text": "🔎 The checker found a problem with the answer and asked for a corrected one: " + m.additional_kwargs["plan_fix"]})
            elif isinstance(m, HumanMessage):
                out.append({"role": "user", "text": text_of(m.content)})
            elif isinstance(m, AIMessage):
                out.append({"role": "assistant", "text": text_of(m.content),
                            "tool_calls": [{"name": c["name"], "args": c["args"],
                                            "approval": ("approved" if c["id"] in m.additional_kwargs.get("approved", []) else
                                                         "rejected" if c["id"] in m.additional_kwargs.get("rejected", {}) else None)} for c in m.tool_calls]})
            elif isinstance(m, ToolMessage):
                note = m.artifact.get("log") if isinstance(m.artifact, dict) else None
                saved = m.artifact.get("file") if isinstance(m.artifact, dict) else None
                pic = m.artifact.get("visual") if isinstance(m.artifact, dict) else None
                out.append({"role": "tool", "name": m.name, "text": text_of(m.content)[:2000], "error": m.status == "error", "log": note,
                            "file": {**saved, "url": f"/api/threads/{thread_id}/outputs/{quote(saved['name'])}"} if saved else None,
                            "visual": {**pic, "url": f"/api/threads/{thread_id}/visuals/{pic['id']}"} if pic else None})
        waiting = [c for task in state.tasks for item in task.interrupts for c in item.value.get("calls", [])]
        if waiting:                                    # a paused run: the page shows the approval card again (also after a restart)
            out.append({"role": "approval", "calls": waiting})
        return out


def build_agent(settings: Settings, llm=None, tools_dir=TOOLS_DIR, skills_dir=SKILLS_DIR, vision_llm=None) -> Agent:
    """Assemble everything from config: model + tools + skills + saved state."""
    tools = load_tools(settings.agent.tools, tools_dir)
    llm, prompt, saver = llm or make_chat_model(settings), build_system_prompt(settings, skills_dir), make_checkpointer(settings.db_path)

    mem = Memory(settings.db_path)
    memory_module.set_store(mem)                                       # the remember / propose_lesson tools find it here

    made = []

    def vision():
        """The model that reads images: Gemini. Made only when an image is uploaded, so a Groq-only setup needs no Gemini key."""
        if vision_llm is not None:
            return vision_llm
        if settings.llm.provider == "gemini":
            return llm                                                 # the chat model is already Gemini
        if not made:
            made.append(make_vision_model(settings))
        return made[0]

    def rebuild(extra):
        return build_graph(llm, tools + extra, prompt, saver, settings.agent.max_tokens, mem.block, history_for(settings.agent.history_tokens, extra), settings.agent.approve,
                           re.compile(settings.agent.file_request or FILE_REQUEST, re.I) if settings.agent.force_file else None,
                           re.compile(settings.agent.visual_request or VISUAL_REQUEST, re.I) if settings.agent.force_visual else None)

    agent = Agent(rebuild([]), settings.agent.max_steps, tools, rebuild)
    agent.llm = llm
    agent.max_tokens, agent.memory = settings.agent.max_tokens, mem
    agent.history_base = agent.history_tokens = settings.agent.history_tokens
    if settings.agent.summarize_history:             # the chat model also writes the summary of the older part of a long conversation
        agent.summarizer = lambda system, user: text_of(llm.invoke([SystemMessage(system), HumanMessage(user)]).content)
    agent.outputs = outputs_module.OutputStore(settings.db_path.parent / "outputs")      # files the agent creates, after approval (R20)
    outputs_module.set_store(agent.outputs)
    agent.visuals = visuals_module.VisualStore(settings.db_path)                         # charts, diagrams, dashboards (R17, R18)
    visuals_module.set_store(agent.visuals)
    agent.images = images_module.ImageStore(settings.db_path)
    agent.images.vision = vision                                       # add_image and the look_at_image tool ask this model
    images_module.set_store(agent.images)
    agent.data = datafiles_module.DataStore(settings.db_path)           # CSV / XLSX files; the analyze_data tool reads them here
    agent.data.timeout, agent.data.memory_mb = settings.documents.data_timeout_s, settings.documents.data_memory_mb
    datafiles_module.set_store(agent.data)
    agent.vision_ready = lambda: vision_llm is not None or settings.llm.provider == "gemini" or bool(os.environ.get("GEMINI_API_KEY"))
    agent.vision_name = settings.llm.gemini_model if vision_llm is None else "the vision model"
    agent.use_tools(CustomTools(settings.db_path).tools())            # tools registered earlier from the page / the API
    return agent