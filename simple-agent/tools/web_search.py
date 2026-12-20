"""Internet search through DuckDuckGo (no API key needed).
To use another search service (Tavily, SerpAPI...) change only the body of this function."""
import ddgs
from langchain_core.tools import tool


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the internet. Use it for current events or facts you are not sure about.
    Returns numbered results with title, URL and a short snippet."""
    results = ddgs.DDGS(timeout=15).text(query, max_results=max_results)
    if not results:
        return "No results found. Try different search words."
    return "\n\n".join(f"{i}. {r['title']}\n   {r['href']}\n   {r['body']}" for i, r in enumerate(results, 1))
