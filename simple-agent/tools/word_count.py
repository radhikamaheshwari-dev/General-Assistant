from langchain_core.tools import tool

@tool
def word_count(text: str) -> str:
    """Count the words and characters in a piece of text. Use it when the user asks how long a text is."""
    return f"{len(text.split())} words, {len(text)} characters"
