"""Search the shared knowledge bases (documents loaded once for everyone, kept in Qdrant). Hybrid search: by meaning and by words."""
import logging

from langchain_core.tools import tool

from agent import knowledge

log = logging.getLogger("agent")


@tool(response_format="content_and_artifact")
def search_knowledge(query: str, knowledge_base: str = "") -> tuple[str, dict]:
    """Search the knowledge bases: documents (policies, manuals, product or company information) that were loaded for everyone to use.
    Not for files the user uploaded to this conversation (use search_documents for those).
    Use it for questions those documents may answer. Leave knowledge_base empty to search all of them, or give one name.
    Every passage is labelled [file > section]. In your answer, cite each fact you take from a passage with exactly that label,
    for example: Refunds take 14 days [policy.md > Refunds]. Never cite a label that is not in the results."""
    store = knowledge.get_store()
    if knowledge_base and not store.exists(knowledge_base):
        names = ", ".join(store.names()) or "none yet"
        return f"No knowledge base called '{knowledge_base}'. Available: {names}.", {"log": f'search_knowledge: unknown knowledge base "{knowledge_base}".'}
    hits = store.search(query, knowledge_base or None)
    where = f"knowledge base '{knowledge_base}'" if knowledge_base else "all knowledge bases"
    if not hits:
        line = f'search_knowledge "{query}": nothing in {where} (no documents loaded, or no match). Nothing was sent to the model.'
        log.info(line)
        return "No matching passages in the knowledge bases.", {"log": line}
    text = "\n\n".join(f"[{h['doc']} > {h['section']}]" + (f" (page {h['page']})" if h["page"] else "") + f"\n{h['text']}" for h in hits)
    how = ", ".join(f"{h['doc']} > {h['section']} ({h['found_by']})" for h in hits)
    line = (f'search_knowledge "{query}": {len(hits)} of {store.count(knowledge_base or None)} chunks from {where}, '
            f"found by hybrid search (meaning + words, merged). Sent to the model: {how}.")
    log.info(line)
    return text, {"log": line, "sources": [[h["doc"], h["section"]] for h in hits]}