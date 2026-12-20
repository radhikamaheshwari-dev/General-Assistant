"""Reads config.yaml (+ a few environment overrides) into typed settings."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent


class LLM(BaseModel):
    provider: str = "groq"
    groq_model: str = "openai/gpt-oss-120b"
    gemini_model: str = "gemini-3.8-flash"
    gemini_thinking: str = "low"      # minimal | low | medium | high ("" = the model's own default)
    temperature: float = 0.2
    max_retries: int = 6


class Embeddings(BaseModel):
    model: str = "nomic-embed-text"
    base_url: str = "http://localhost:11434"


class Documents(BaseModel):
    direct_max_chars: int = 20000     # files up to this many characters of TEXT go straight to the model, not into Qdrant
    max_upload_mb: int = 100          # largest file accepted


class Qdrant(BaseModel):
    url: str = "http://localhost:6333"
    collection: str = "documents"


class KnowledgeConfig(BaseModel):
    name: str                         # the knowledge base is created with this name ...
    files: list[str] = []             # ... and these files are loaded into it (paths from the project folder), if it does not exist yet


class AgentSettings(BaseModel):
    max_steps: int = 12
    max_tokens: int = 100000          # most tokens one answer may use, all its model calls added up (0 = no limit)
    tools: list[str] = ["web_search", "search_documents", "search_knowledge", "calculator", "current_time", "update_plan", "remember", "propose_lesson"]
    skills: list[str] = []
    system_prompt: str = "You are a helpful assistant."


class Settings(BaseModel):
    llm: LLM = LLM()
    embeddings: Embeddings = Embeddings()
    qdrant: Qdrant = Qdrant()
    documents: Documents = Documents()
    agent: AgentSettings = AgentSettings()
    knowledge: list[KnowledgeConfig] = []
    database: str = "data/agent.db"

    @property
    def db_path(self) -> Path:
        p = Path(self.database)
        return p if p.is_absolute() else ROOT / p


def load_settings(path: str | None = None) -> Settings:
    load_dotenv(ROOT / ".env")                      # API keys live in .env, never in config.yaml
    path = Path(path or os.environ.get("AGENT_CONFIG") or ROOT / "config.yaml")
    s = Settings(**(yaml.safe_load(path.read_text()) or {}))
    # Environment variables win over the file (handy for Docker and tests).
    s.llm.provider = os.environ.get("LLM_PROVIDER", s.llm.provider)
    s.qdrant.url = os.environ.get("QDRANT_URL", s.qdrant.url)
    s.qdrant.collection = os.environ.get("QDRANT_COLLECTION", s.qdrant.collection)
    s.embeddings.base_url = os.environ.get("OLLAMA_BASE_URL", s.embeddings.base_url)
    s.database = os.environ.get("AGENT_DB", s.database)
    return s
