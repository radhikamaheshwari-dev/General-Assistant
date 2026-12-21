"""Show a picture the model wrote itself (R17, R18): an SVG diagram, a dashboard, a visual explainer. It runs in a locked box on the page."""
import logging

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from agent import visuals

log = logging.getLogger("agent")


@tool(response_format="content_and_artifact")
def show_visual(title: str, html: str, config: RunnableConfig) -> tuple[str, dict]:
    """Show a diagram, dashboard or visual explainer beside the chat. Use it for "explain how X works", flow charts and architecture diagrams.
    html: ONE self-contained SVG (<svg viewBox=...>) or HTML page under about 6,000 characters: boxes and arrows, short labels, a short caption.
    Everything inline: no external files, fonts or libraries (blocked). To change a picture, call again with a complete new version."""
    page = visuals.check_page(title, html)
    vid = visuals.get_store().add(config["configurable"]["thread_id"], title.strip(), visuals.kind_of(page), page)
    line = f"show_visual: showed '{title}' ({visuals.kind_of(page).upper()}, {len(page):,} characters, {vid})"
    log.info(line)
    return (f"'{title}' is shown to the user beside the chat ({vid}). Tell them in one or two sentences what it shows; do not repeat its contents."), \
        {"log": line, "visual": {"id": vid, "title": title.strip(), "kind": visuals.kind_of(page)}}