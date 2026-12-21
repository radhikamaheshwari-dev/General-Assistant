"""The only place that knows which AI provider is used. Chat: Groq or Gemini. Embeddings: Ollama."""
import os

from .config import Settings


def _key(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and put your key in it.")
    return value


def make_chat_model(s: Settings):
    if s.llm.provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=s.llm.groq_model, temperature=s.llm.temperature,
                        max_retries=s.llm.max_retries, api_key=_key("GROQ_API_KEY"))
    if s.llm.provider == "gemini":
        return make_vision_model(s)
    raise ValueError(f"llm.provider must be 'groq' or 'gemini', not {s.llm.provider!r}")


def make_vision_model(s: Settings):
    """Gemini. It reads images; the Groq chat model here reads text only. When the chat provider is Gemini this is the chat model too."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    extra = {"thinking_level": s.llm.gemini_thinking} if s.llm.gemini_thinking else {}
    return ChatGoogleGenerativeAI(model=s.llm.gemini_model, max_retries=s.llm.max_retries,
                                  google_api_key=_key("GEMINI_API_KEY"), **extra)


def make_embeddings(s: Settings):
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=s.embeddings.model, base_url=s.embeddings.base_url)