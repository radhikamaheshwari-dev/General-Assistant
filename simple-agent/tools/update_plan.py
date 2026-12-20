"""A visible to-do list for multi-step tasks. The page shows it as a checklist that ticks off while the agent works."""
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field


class Step(BaseModel):
    text: str = Field(description="what this step does, in a few words")
    status: Literal["todo", "doing", "done"] = Field(default="todo", description="todo = not started, doing = in progress, done = finished")


@tool(response_format="content_and_artifact")          # content = what the model reads; artifact = the checklist for the page
def update_plan(steps: list[Step]) -> tuple[str, dict]:
    """Show the user your plan as a checklist and keep it up to date. Use it for a task that needs 3 or more steps:
    call it first with every step (all 'todo'), then again each time a step starts ('doing') or finishes ('done').
    Always send the COMPLETE list of steps, not only the changed ones. Do not use it for simple questions."""
    if not steps or len(steps) > 20:
        raise ValueError("a plan needs between 1 and 20 steps")
    items = [{"text": s.text, "status": s.status} for s in steps]
    done = sum(i["status"] == "done" for i in items)
    return f"Plan saved: {done} of {len(items)} steps done.", {"plan": items}
