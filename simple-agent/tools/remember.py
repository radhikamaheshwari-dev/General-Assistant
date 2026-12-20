"""Long-term memory for the agent: save a lasting fact or preference, or propose a lesson for the user to approve."""
import logging
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from agent import memory

log = logging.getLogger("agent")


@tool(response_format="content_and_artifact")         # content = what the model reads; artifact = a note for the page's timeline
def remember(kind: Literal["fact", "preference"], text: str, config: RunnableConfig) -> tuple[str, dict]:
    """Save something lasting about the user so you know it in future conversations.
    kind 'fact': who the user is or what they work on. kind 'preference': how they want your answers (format, tone, language, units).
    Use it when the user says so ("remember that ...") or states a lasting preference. Write one short sentence.
    Never save passwords, card numbers, or things that only matter today."""
    saved = memory.get_store().add(kind, text, config["configurable"].get("thread_id"))
    log.info(f"memory: saved {kind} #{saved['id']}: {saved['text']}")
    return f"Saved to memory ({kind}): {saved['text']}", {"memory": {"action": "saved", **saved}}


@tool(response_format="content_and_artifact")
def propose_lesson(text: str, config: RunnableConfig) -> tuple[str, dict]:
    """After the user corrects you, or after you fixed a mistake, propose ONE short lesson for next time
    (for example: 'When asked for a date, write it as DD Month YYYY'). The lesson is only used after the user approves it
    on the Memory screen, so say that you proposed it."""
    saved = memory.get_store().add("lesson", text, config["configurable"].get("thread_id"))
    log.info(f"memory: proposed lesson #{saved['id']}: {saved['text']}")
    return (f"Lesson proposed (waiting for the user's approval, not used yet): {saved['text']}",
            {"memory": {"action": "proposed", **saved}})
