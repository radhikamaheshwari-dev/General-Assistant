"""Create a file for the user (R20). This is a WRITE action, so it only happens after the user approved it."""
import logging
from typing import Annotated

from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langchain_core.runnables import RunnableConfig

from agent import outputs

log = logging.getLogger("agent")


def validate(args: dict):
    """Called by the approval gate BEFORE asking the user: a request that could never be written is sent back to the model, not to the user."""
    outputs.check(args.get("file_name"), args.get("content"))


@tool(response_format="content_and_artifact")
def write_file(file_name: str, content: str, config: RunnableConfig, state: Annotated[dict, InjectedState],
               tool_call_id: Annotated[str, InjectedToolCallId]) -> tuple[str, dict]:
    """Create a document for the user. USE THIS whenever they ask you to generate, write, create, draft, prepare or save a report, document,
    article, essay, summary document, notes, CSV, HTML page, SVG drawing, JSON or script: a report is a FILE, even if they never say "file" or
    name this tool. Do the research first (web_search, search_documents ...), then call this once with the finished document. Do not answer
    with the report in the chat instead. For a short question or a quick summary in the chat, do not use it.
    The user is shown the file name and the full content and must APPROVE before anything is written; they may edit it or reject it.
    file_name: for example report.md (allowed endings: .md .txt .csv .json .html .svg .py; no folders). content: the whole text of the file.
    Write the complete content once, in this call; do not paste it again in your answer. If the user rejects it with a reason, call this tool again with a revised version that fixes the reason. If there is no reason, ask them what to change. After the user decides, say briefly what happened."""
    approved = [m for m in state["messages"] if getattr(m, "tool_calls", None)][-1].additional_kwargs.get("approved", [])
    if tool_call_id not in approved:                 # the approval gate in the graph marks every call the user approved
        raise ValueError("This write was not approved by the user, so nothing was written.")
    thread_id = config["configurable"]["thread_id"]
    size, replaced = outputs.get_store().save(thread_id, file_name, content)
    line = f"write_file: wrote {file_name.strip()} ({size:,} bytes) after the user approved it" + (" (replaced the earlier file with this name)" if replaced else "")
    log.info(line)
    return (f"The file {file_name.strip()} was written ({size:,} bytes) and the user can download it from the page." +
            (" It replaced an earlier file with the same name." if replaced else "")), {"log": line, "file": {"name": file_name.strip(), "size": size}}


write_file.metadata = {"needs_approval": True, "validate": validate}    # read by the approval gate in agent/graph.py: this tool writes, so a person must approve