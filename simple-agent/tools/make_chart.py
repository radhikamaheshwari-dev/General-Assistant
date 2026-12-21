"""Draw a chart from numbers (R17). The model supplies the numbers; agent/visuals.py draws them, so the picture is exact."""
import logging

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from agent import visuals

log = logging.getLogger("agent")


@tool(response_format="content_and_artifact")
def make_chart(title: str, kind: str, labels: list[str], values: list[float], config: RunnableConfig, unit: str = "", series_name: str = "",
               more_series: dict[str, list[float]] | None = None) -> tuple[str, dict]:
    """Draw a bar, line or pie chart from NUMBERS and show it beside the chat. Use it whenever the user asks for a chart, graph or plot of data.
    kind: bar, line or pie (up to 8 slices). labels: one per value (for example the years). values: the numbers, one per label. unit: for example '%'.
    more_series: optional {"name": [numbers]} for up to 4 series (not pie). Use ONLY numbers you found or computed, never invent any: with no reliable
    numbers, say so in the chat instead of calling this."""
    series = [(series_name, [float(v) for v in values])] + [(n, [float(v) for v in vs]) for n, vs in (more_series or {}).items()]
    page = visuals.render_chart(kind, title, [str(l) for l in labels], series, unit)          # raises ValueError with a plain message the model can act on
    vid = visuals.get_store().add(config["configurable"]["thread_id"], title.strip(), "chart", page)
    line = f"make_chart: drew a {kind} chart '{title}' with {len(labels)} points ({vid})"
    log.info(line)
    return (f"The {kind} chart '{title}' was drawn and is shown to the user beside the chat ({vid}). Tell them in one sentence what it shows; "
            "do not repeat the numbers as a list."), {"log": line, "visual": {"id": vid, "title": title.strip(), "kind": "chart"}}