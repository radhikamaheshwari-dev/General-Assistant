"""Look at an uploaded image again and answer one specific question about it (the vision model reads the original picture)."""
import logging

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from agent import images

log = logging.getLogger("agent")


@tool(response_format="content_and_artifact")      # content = what the model reads; artifact = a note for the activity log
def look_at_image(file_name: str, question: str, config: RunnableConfig) -> tuple[str, dict]:
    """Look at an image the user uploaded to this conversation again, and answer ONE specific question about it
    (a small detail, a number, a corner of the picture). Use it only when the description that is already in the conversation
    is not enough to answer. file_name is the name of the uploaded image; question says exactly what to find out."""
    from agent.graph import text_of                 # (imported here: agent.graph loads the tools)
    thread_id = config["configurable"]["thread_id"]
    store = images.get_store()
    found = store.get(thread_id, file_name)
    if not found:
        raise ValueError(f"No image named '{file_name}' in this conversation. Images here: {', '.join(store.names(thread_id)) or 'none'}")
    answer = text_of(images.look(store.vision(), found["data"], found["mime"], question)).strip()
    line = f"look_at_image: the vision model looked at {file_name} again and was asked: {question}"
    log.info(line)
    return answer or "The vision model gave no answer.", {"log": line}