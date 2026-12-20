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
import logging
import time
from typing import Annotated, Iterator, TypedDict

from langchain_core.messages import (AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .citations import check_citations, fix_request
from .config import Settings
from . import memory as memory_module
from .http_tools import CustomTools
from .memory import Memory
from .models import make_chat_model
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


BAD_CALL_TRIES = 3                           # the model gets this many tries to write a valid tool call


def is_bad_tool_call(error: Exception) -> bool:
    """True for the provider's refusal of an invalid tool call (Groq: 'Tool call validation failed ...')."""
    text = str(error).lower()
    return "tool call validation failed" in text or "failed to call a function" in text or "tool_use_failed" in text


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


def build_graph(llm, tools, system_prompt: str, checkpointer=None, max_tokens: int = 0, memory=None):
    llm_with_tools = llm.bind_tools(tools)

    def agent(state: State):
        prompt = system_prompt + (memory() if memory else "")             # saved memory is read again at every model call
        messages = [SystemMessage(prompt)] + state["messages"]
        for attempt in range(1, BAD_CALL_TRIES + 1):
            try:
                return {"messages": [llm_with_tools.invoke(messages)]}
            except Exception as e:
                # The provider (Groq) can refuse a tool call the model wrote wrongly, for example one without a required argument.
                # Nothing was saved, so asking again is safe: the model's next try is usually valid. Other errors are raised as before.
                if not is_bad_tool_call(e) or attempt == BAD_CALL_TRIES:
                    raise
                log.warning(f"The model wrote an invalid tool call (try {attempt} of {BAD_CALL_TRIES}): {str(e)[:200]}. Asking it again.")
                messages = [SystemMessage(prompt)] + state["messages"] + [HumanMessage(
                    "Your last tool call was rejected because it was invalid. Call the tool again with ALL its required arguments "
                    "filled in, or answer without the tool.")]
        raise RuntimeError("unreachable")

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))     
    graph.add_edge(START, "agent")

    def after_agent(state: State):
        if getattr(state["messages"][-1], "tool_calls", None):            
            return "tools"
        return "cite" if knowledge_sources(state["messages"]) else END   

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
    graph.add_conditional_edges("agent", after_agent, {"tools": "tools", "cite": "cite", END: END})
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
    """Message content is a string, or a list of blocks. Return just the text."""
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
    memory = None                         # the long-term Memory store (set by build_agent)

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
        if self._rebuild:
            self.graph = self._rebuild(self.extra_tools)

    def stream(self, thread_id: str, text: str) -> Iterator[dict]:
        """Send one user message; yield events as they happen:
           token {text} | tool_call {name,args} | tool_result {name,content,error} | log {text} | plan {steps} | error {message} | done
           ('log' events are for the activity log in the page: where the time went, what was sent to the model)"""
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

        tool_names, answer, failed, kb_sources = [], [], False, []
        if self.memory:                       # R13: what the model is told from long-term memory in this run
            used = self.memory.used_in_prompt()
            yield {"type": "memory_read", "counts": self.memory.counts(), "items": [f"[{m['kind']}] {m['text']}" for m in used][:20]}
        try:
            for mode, data in self.graph.stream({"messages": [HumanMessage(text)]}, config,
                                                stream_mode=["messages", "updates"]):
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
                    if not isinstance(update, dict):
                        continue
                    for msg in update.get("messages", []):
                        if node == "agent":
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
        except Exception as e:                    # includes GraphRecursionError (too many tool rounds)
            log.exception("agent run failed")
            if type(e).__name__ == "GraphRecursionError":
                message = f"Stopped after {self.max_steps} tool rounds without a final answer (agent.max_steps in config.yaml)."
            else:
                message = f"{type(e).__name__}: {e}"
            failed = True
            yield {"type": "error", "message": message}
        if kb_sources and not failed:                         # the final answer used the knowledge base: report the check
            result = check_citations("".join(answer), kb_sources)
            yield note("Citation check passed: " + "; ".join(result["cited"]) if result["ok"] else
                       "Citation check: the final answer " + ("cites no source" if not result["cited"] else "has invalid citations: " + "; ".join(result["invalid"])))
            yield {"type": "citation_check", "ok": result["ok"], "retry": False, "cited": result["cited"], "invalid": result["invalid"]}
        if self.memory and tool_names and not failed:        # a finished task becomes an 'episode' in long-term memory
            # Memory is shared by every conversation, but an uploaded file belongs to ONE conversation. So when a file was involved
            # (searched with search_documents, or a small file sitting in the conversation) the note keeps no question and no answer.
            messages = self.graph.get_state({"configurable": {"thread_id": thread_id}}).values.get("messages", [])
            has_file = any(isinstance(m, HumanMessage) and (m.additional_kwargs.get("file_name") or m.additional_kwargs.get("indexed_file")) for m in messages)
            if "search_documents" in tool_names or has_file:
                episode = f"Did a task with {', '.join(dict.fromkeys(tool_names))} on a file uploaded to a conversation (details not kept: the file is private to that conversation)"
            else:
                episode = (f'Asked: "{text.strip()[:100]}". Used {", ".join(dict.fromkeys(tool_names))}. '
                           f'Answer began: "{" ".join("".join(answer).split())[:140]}"')
            saved = self.memory.add("episode", episode, thread_id)
            yield {"type": "memory_write", "action": "saved", "kind": "episode", "id": saved["id"], "text": saved["text"]}
        yield {"type": "done"}

    def add_document(self, thread_id: str, filename: str, text: str):
        """A small file goes straight to the model: its full text is saved in the conversation as a message,
        so the model reads it on every later turn. (No chunking, no embeddings, no Qdrant.)"""
        message = HumanMessage(f"[The user uploaded the file '{filename}'. Its full content follows.]\n\n{text}",
                               additional_kwargs={"file_name": filename})
        # as_node="agent": save the message without running the model (nothing is scheduled to run next)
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
            if isinstance(m, HumanMessage) and m.additional_kwargs.get("indexed_file"):
                out.append({"role": "file", "text": f"📎 {m.additional_kwargs['indexed_file']} (large file: searched when you ask, not sent in full)"})
            elif isinstance(m, HumanMessage) and m.additional_kwargs.get("file_name"):
                out.append({"role": "file", "text": f"📎 {m.additional_kwargs['file_name']} (sent to the model as it is)"})
            elif isinstance(m, HumanMessage):
                out.append({"role": "user", "text": text_of(m.content)})
            elif isinstance(m, AIMessage):
                out.append({"role": "assistant", "text": text_of(m.content),
                            "tool_calls": [{"name": c["name"], "args": c["args"]} for c in m.tool_calls]})
            elif isinstance(m, ToolMessage):
                note = m.artifact.get("log") if isinstance(m.artifact, dict) else None
                out.append({"role": "tool", "name": m.name, "text": text_of(m.content)[:2000], "error": m.status == "error", "log": note})
        return out


def build_agent(settings: Settings, llm=None, tools_dir=TOOLS_DIR, skills_dir=SKILLS_DIR) -> Agent:
    """Assemble everything from config: model + tools + skills + saved state."""
    tools = load_tools(settings.agent.tools, tools_dir)
    llm, prompt, saver = llm or make_chat_model(settings), build_system_prompt(settings, skills_dir), make_checkpointer(settings.db_path)

    mem = Memory(settings.db_path)
    memory_module.set_store(mem)                                       # the remember / propose_lesson tools find it here

    def rebuild(extra):
        return build_graph(llm, tools + extra, prompt, saver, settings.agent.max_tokens, mem.block)

    agent = Agent(rebuild([]), settings.agent.max_steps, tools, rebuild)
    agent.max_tokens, agent.memory = settings.agent.max_tokens, mem
    agent.use_tools(CustomTools(settings.db_path).tools())            # tools registered earlier from the page / the API
    return agent