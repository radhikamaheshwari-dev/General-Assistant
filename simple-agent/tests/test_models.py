"""Model wiring, checked offline (no keys, no network): the Groq and Gemini clients are built from config.yaml and
accept this project's tools. Whether the live services answer well is what tests/test_live.py is for."""
import threading

import pytest
from langchain_core.messages import HumanMessage

from agent.models import make_chat_model, make_embeddings
from agent.registry import load_tools


def test_groq_client_comes_from_config(settings, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    settings.llm.provider = "groq"
    model = make_chat_model(settings)
    assert model.model_name == settings.llm.groq_model == "openai/gpt-oss-120b"
    assert model.max_retries == 6


def test_gemini_client_comes_from_config(settings, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    settings.llm.provider = "gemini"
    model = make_chat_model(settings)
    assert model.model == settings.llm.gemini_model and model.max_retries == 6


def test_a_missing_key_or_unknown_provider_gives_a_plain_message(settings, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is not set.*\\.env"):
        make_chat_model(settings)
    settings.llm.provider = "openai"
    with pytest.raises(ValueError, match="'groq' or 'gemini'"):
        make_chat_model(settings)


def test_embeddings_are_ollama_from_config(settings):
    emb = make_embeddings(settings)
    assert type(emb).__name__ == "OllamaEmbeddings" and emb.model == "nomic-embed-text"


def test_the_tool_schemas_show_the_model_only_the_real_arguments(settings):
    tools = {t.name: t for t in load_tools(settings.agent.tools)}
    # 'config' (the conversation id LangGraph injects) must never be something the model is asked to fill in
    assert set(tools["search_documents"].args) == {"query"}
    assert set(tools["web_search"].args) == {"query", "max_results"}


def test_both_providers_accept_the_tools_and_build_a_request(settings, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    tools = load_tools(settings.agent.tools)

    settings.llm.provider = "groq"
    groq = make_chat_model(settings).bind_tools(tools)
    sent = [t["function"]["name"] for t in groq.kwargs["tools"]]
    assert sent == settings.agent.tools

    settings.llm.provider = "gemini"
    model = make_chat_model(settings)
    bound = model.bind_tools(tools)
    request = model._prepare_request([HumanMessage("hi")], **bound.kwargs)
    declared = [d.name for t in request["config"].tools for d in t.function_declarations]
    assert declared == settings.agent.tools


# ---- streaming with the REAL Gemini client class (only the network call is faked) ------------------------------
def _fake_gemini(monkeypatch, settings, replies, pause_after_first_piece=False, tokens_per_call=None):
    """The real ChatGoogleGenerativeAI, but generate_content_stream is a fake that yields Gemini-style chunks.
    replies = one list per model call; a string is a text chunk, a (name, args) tuple is a function call."""
    from google.genai import types
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    settings.llm.provider = "gemini"
    seen = {"requests": [], "finished": [], "first_piece_reached_the_reader": threading.Event(), "reader_was_waiting": None}

    def chunk(part, last=False):
        usage = (types.GenerateContentResponseUsageMetadata(prompt_token_count=tokens_per_call - 10, candidates_token_count=10,
                                                            total_token_count=tokens_per_call) if tokens_per_call and last else None)
        return types.GenerateContentResponse(candidates=[types.Candidate(
            content=types.Content(role="model", parts=[part]), index=0)], usage_metadata=usage)

    class Models:
        def generate_content_stream(self, **request):
            seen["requests"].append(request)
            pieces = replies[len(seen["requests"]) - 1]
            for n, piece in enumerate(pieces):
                yield chunk(types.Part(function_call=types.FunctionCall(name=piece[0], args=piece[1]))
                            if isinstance(piece, tuple) else types.Part(text=piece), last=n == len(pieces) - 1)
                if n == 0 and pause_after_first_piece:
                    # After the first piece, the 'model' pauses until the reader has received it (max 5 s).
                    # If the app held pieces back until the end, the reader could never receive it in time.
                    seen["reader_was_waiting"] = seen["first_piece_reached_the_reader"].wait(5)
            seen["finished"].append(len(seen["requests"]))        # the model has sent everything

    class Client:
        models = Models()

    model = make_chat_model(settings)
    model.client = Client()
    return model, seen


def test_gemini_answers_arrive_piece_by_piece_not_all_at_once(settings, monkeypatch):
    from agent.graph import build_graph, Agent
    model, seen = _fake_gemini(monkeypatch, settings, [["Lang", "Graph is ", "a library ", "for agents."]],
                               pause_after_first_piece=True)
    agent = Agent(build_graph(model, load_tools(["calculator"]), "be brief"), 5)       # tools are bound, as in the app
    pieces = []
    for event in agent.stream("s1", "what is langgraph?"):
        if event["type"] == "token":
            pieces.append(event["text"])
            seen["first_piece_reached_the_reader"].set()
    assert pieces == ["Lang", "Graph is ", "a library ", "for agents."]
    assert seen["reader_was_waiting"] is True, "the first piece must reach the reader while the model is still sending"


def test_gemini_tool_call_then_streamed_answer(settings, monkeypatch):
    from agent.graph import build_graph, Agent
    model, seen = _fake_gemini(monkeypatch, settings,
                               [[("calculator", {"expression": "17 * 23"})], ["It is ", "391."]])
    agent = Agent(build_graph(model, load_tools(["calculator"]), "be brief"), 5)
    events = [e for e in agent.stream("s2", "what is 17 * 23?") if e["type"] not in ("log", "memory_read", "memory_write", "plan")]
    assert [e["type"] for e in events] == ["tool_call", "tool_result", "token", "token", "done"]
    assert events[1]["content"] == "391"
    assert "".join(e["text"] for e in events if e["type"] == "token") == "It is 391."


def test_the_thinking_level_from_config_is_sent_to_gemini(settings, monkeypatch):
    from agent.graph import build_graph, Agent
    model, seen = _fake_gemini(monkeypatch, settings, [["ok"]])
    list(Agent(build_graph(model, [], "x"), 5).stream("s3", "hi"))
    assert str(seen["requests"][0]["config"].thinking_config.thinking_level).lower().endswith("low")
    settings.llm.gemini_thinking = ""                                   # "" = the model's own default
    assert make_chat_model(settings).reasoning_effort is None


def test_the_token_limit_counts_the_numbers_a_real_gemini_response_reports(settings, monkeypatch):
    from agent.graph import build_graph, Agent
    loop = [("calculator", {"expression": "1 + 1"})]
    model, seen = _fake_gemini(monkeypatch, settings, [loop, loop, loop, loop, ["never reached"]], tokens_per_call=400)
    agent = Agent(build_graph(model, load_tools(["calculator"]), "be brief", max_tokens=1000), 12)
    events = list(agent.stream("tok", "keep going"))
    assert len(seen["requests"]) == 3, "three calls of 400 tokens went over the limit of 1000, so the model was not asked a 4th time"
    assert "1,200 tokens" in "".join(e["text"] for e in events if e["type"] == "token")
