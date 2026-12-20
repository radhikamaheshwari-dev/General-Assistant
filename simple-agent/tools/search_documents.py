"""Question answering over the PDF/text files uploaded in THIS conversation (vectors live in Qdrant)."""
import logging

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from agent import documents

log = logging.getLogger("agent")


@tool(response_format="content_and_artifact")
def search_documents(query: str, config: RunnableConfig) -> tuple[str, dict]:
    """Search the PDF and text files the user uploaded in this conversation.
    Use it whenever the user asks about a file they uploaded to this conversation (the conversation shows a note about each large file),
    even when the question sounds like company information. Pass the question or key words as the query.
    Returns the best matching passages, each labelled with its file name and page."""
    thread_id = config["configurable"]["thread_id"]      # 'config' is filled in by LangGraph; the model never sees it
    store = documents.get_store()
    hits = store.search(thread_id, query)
    if not hits:
        line = f'search_documents "{query}": no matching chunks found in Qdrant, nothing was sent to the model.'
        log.info(line)
        return ("No matching passages. Either no file was uploaded in this conversation or nothing in it matches.",
                {"log": line})
    text = "\n\n".join(f"[{h['file']}{', page ' + str(h['page']) if h['page'] else ''}]\n{h['text']}" for h in hits)
    total = store.count(thread_id)
    rest = "The whole file was not sent." if len(hits) < total else "(That is every chunk this conversation has, so all of it went.)"
    line = (f'search_documents "{query}": {len(hits)} of {total} chunks retrieved from Qdrant '
            f"({len(text):,} characters) and sent to the model. {rest}")
    log.info(line)
    return text, {"log": line}