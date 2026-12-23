"""Internet search through DuckDuckGo (no API key needed).
To use another search service (Tavily, SerpAPI...) change only the body of this function."""
import time

import ddgs
from langchain_core.tools import tool

TRIES = 3          # DuckDuckGo often answers "No results found" when it is asked many times in a short while (a plan does): wait a little and ask again
PAUSE = 1.5        # seconds; the wait grows with each try


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the internet. Use it for current events or facts you are not sure about.
    Returns numbered results with title, URL and a short snippet."""
    for attempt in range(1, TRIES + 1):
        try:
            results = ddgs.DDGS(timeout=15).text(query, max_results=max_results)
            if results:
                return "\n\n".join(f"{i}. {r['title']}\n   {r['href']}\n   {r['body']}" for i, r in enumerate(results, 1))
        except Exception as e:                                    # noqa: BLE001
            if "No results found" not in str(e):
                raise                                             # a real error (network ...) goes back to the model as it is
        if attempt < TRIES:
            time.sleep(PAUSE * attempt)
    return "No results found. Try different search words."