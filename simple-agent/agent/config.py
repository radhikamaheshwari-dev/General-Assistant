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
    max_image_mb: int = 5             # largest image accepted (the vision model reads it once, at upload)
    max_data_mb: int = 10             # largest CSV / XLSX accepted
    data_timeout_s: int = 20          # seconds the analysis code may run in the sandbox
    data_memory_mb: int = 2048        # memory the analysis code may use


class Qdrant(BaseModel):
    url: str = "http://localhost:6333"
    collection: str = "documents"


class KnowledgeConfig(BaseModel):
    name: str                         # the knowledge base is created with this name ...
    files: list[str] = []             # ... and these files are loaded into it (paths from the project folder), if it does not exist yet


class AgentSettings(BaseModel):
    max_steps: int = 12
    max_tokens: int = 100000          # most tokens one answer may use, all its model calls added up (0 = no limit)
    summarize_history: bool = True    # replace the older turns with a short summary written by the chat model (False = just leave them out)
    approve: list[str] = []           # tools that need a person's approval before they run (write_file always does; add others here)
    force_file: bool = True           # a request for a report / document / file MUST end in write_file (the person approves it), the model cannot answer in chat instead
    file_request: str = ""            # your own regular expression for "this request wants a file" ("" = the built-in one in agent/graph.py)
    force_visual: bool = True         # a request for a chart / diagram / dashboard, or "explain how X works", MUST end in make_chart or show_visual
    visual_request: str = ""          # your own regular expression for "this request wants a picture" ("" = the built-in one in agent/graph.py)
    history_tokens: int = 4000        # most tokens of conversation sent to the model per call; older turns are left out (0 = send everything)
    mcp_commands: list[str] = ["python", "python3", "npx", "uvx", "node", "uv"]   # programs an MCP server may be started with (stdio). [] = switch starting programs off
    mcp_token_budget: int = 1500      # most tokens all MCP tool definitions together may add to every request (Groq free tier: 0 = no limit if you use Gemini or a paid plan)
    mcp_connect_timeout_s: int = 60   # seconds to wait for a server to start and answer (the first start of an npx / uvx program downloads it)
    mcp_call_timeout_s: int = 60      # seconds one MCP tool call may take
    plan_min_steps: int = 8           # R14: the planner writes a plan of this many steps at least ...
    plan_max_steps: int = 12          # ... and at most this many (you may edit the plan to between 1 and 15 steps)
    plan_parallel: int = 2            # R15: steps that do not depend on each other run at the same time, this many at most (Groq's free tier counts tokens per minute: keep it low)
    plan_max_replans: int = 2         # R16: a step (or the final answer) that fails its check is rewritten and tried again this many times at most
    plan_step_rounds: int = 4         # most tool rounds one step may use
    plan_result_chars: int = 900      # most characters of an earlier step's result that a later step (or the final answer) is shown
    plan_ask_questions: bool = True   # R14: before the plan is written the planner may ask the user up to plan_max_questions short questions (only when the answer would change the plan)
    plan_max_questions: int = 8       # ... and at most this many (the most important first)
    plan_inject_fault: bool = False   # TEST ONLY: change one number in the first step result that has one, to show that the checker catches it (R16 proof)
    tools: list[str] = ["web_search", "search_documents", "search_knowledge", "calculator", "current_time", "update_plan", "remember", "propose_lesson", "look_at_image", "analyze_data", "write_file", "make_chart", "show_visual"]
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