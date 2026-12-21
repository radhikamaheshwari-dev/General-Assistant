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
    """Create a file for the user: a report, notes, CSV, PDF, HTML, SVG, JSON or script. Use it whenever they ask you to generate, write, create or save
    a report, document or file: a report is a FILE even if they never say "file". Do the research first, then call it once with the finished document.
    The user must APPROVE before anything is written (they may edit or reject it). file_name: for example report.md (.md .txt .pdf .csv .json .html
    .svg .py; no folders). For a PDF write the content as Markdown (# headings, - bullets, **bold**, | tables |). content: the whole text, written once:
    do not repeat it in your answer. If the user rejects it with a reason, call again with a revised version; with no reason, ask what to change."""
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