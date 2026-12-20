# Simple LangGraph agent

A small general-purpose chat agent built with LangGraph. About 1,900 lines of Python (including comments, without the tests) plus one HTML file.

- **Chat models:** Gemini (default) or Groq, one line in `config.yaml`.
- **Embeddings:** Ollama (`nomic-embed-text`).
- **Vector database:** the Qdrant **server**, run from its Docker image.
- **Conversations:** saved in a SQLite file.

## What it does (the 8 requirements)

| # | Requirement | Where | Proven by |
|---|---|---|---|
| 1 | General-purpose conversational agent on LangGraph | `agent/graph.py` | all tests |
| 2 | Agent loop: tool calling and handling tool responses | `build_graph` in `agent/graph.py` | `test_tool_call_result_goes_back_to_the_model`, `test_tool_error_is_given_to_the_model_which_recovers`, `test_a_runaway_tool_loop_is_stopped_by_max_steps` |
| 3 | Internet search | `tools/web_search.py` | `test_internet_search` |
| 4 | Upload PDF/text files and ask about them (small files straight to the model, large files through Qdrant) | `agent/documents.py`, `tools/search_documents.py`, `POST /api/threads/{id}/upload` | `test_question_answering_over_an_uploaded_text_file`, `..._pdf_reports_the_page`, `..._stay_inside_their_own_conversation`, `test_a_small_file_goes_straight_to_the_model_without_embeddings`, `test_a_large_file_still_goes_through_qdrant` |
| 5 | Conversation threads and saved state | `agent/threads.py` (SQLite) | `test_conversations_are_saved_and_survive_a_restart` |
| 6 | Streaming answers | `Agent.stream` in `agent/graph.py`, server-sent events in `main.py` | `test_plain_chat_streams_the_answer_piece_by_piece`, `test_gemini_answers_arrive_piece_by_piece_not_all_at_once`, `test_web_api_end_to_end` |
| 7 | Pluggable tools and skills, no change to the agent | `agent/registry.py`, `tools/`, `skills/`, `config.yaml` | `test_a_new_tool_file_plugs_in_through_config_only`, `test_skills_from_config_...` |
| 8 | End-to-end scenarios: same agent, different requests | `tests/test_e2e.py`, `tests/test_live.py` | run them |

Also covered from the assignment email, each explained below: **R2** (agent loop with limits), **R3** (register a tool at runtime), **R13** (memory),
**R19** (run log, plan checklist and timeline), **R8** (knowledge bases, hybrid search, checked citations) and **R1** (a use case defined only by configuration).
R9 and R10 (small files straight to the model, large files through Qdrant) are the file routes in "How it works". **Not done:** R4 (MCP), R5, R6, R7, R11, R12, R14 (an editable plan),
R15, R16 (a verifier that gives verdicts), R17, R18 and R20 (approvals): do not claim them.

### R2: the agent loop, with limits
Reason, call tools, observe, repeat until done. Three guards, all in `config.yaml` under `agent:`
- `max_steps` (12): most tool rounds in one answer. Over that, the run stops with a message and the conversation stays usable.
- `max_tokens` (100,000): most tokens one answer may use, **all its model calls added up** (the token counts the model reports). Over that, a final `stop` step
  ends the answer with an explanation; the next question starts with a fresh budget. `0` switches the limit off.
- A tool that fails (bad arguments, HTTP 500, a crash) does not stop the run: the error text goes back to the model, which can fix the call and go on.

Proof: `test_R2_a_run_of_eleven_tool_calls_recovers_from_a_tool_error` (11 tool calls, one fails, the run recovers),
`test_R2_token_limit_stops_the_answer_...`, `test_the_token_limit_counts_the_numbers_a_real_gemini_response_reports`.

### R3: register a new tool while the app runs (no restart, no code change)
Click **🔧 Tools** in the sidebar. The dialog lists every tool the model has, and lets you register an **HTTP API** as a new one: name, description,
method (GET/POST), URL (with `{placeholders}`), parameters (name, type, description, required) and optional headers. The page shows the JSON schema it will send.
Press **Register tool**: the model is offered the tool from your very next message (even in a conversation that is already running).
**Test** calls the API once with arguments you type, so you can check it before relying on the model. Tools you register are saved in the SQLite file.

The same thing through the API (this is what the page does):
```bash
curl -X POST localhost:8000/api/tools -H 'Content-Type: application/json' -d '{
  "name": "github_repo",
  "description": "Public facts about a GitHub repository: description, stars, language.",
  "method": "GET",
  "url": "https://api.github.com/repos/{owner}/{repo}",
  "parameters": {"type": "object", "required": ["owner", "repo"],
                 "properties": {"owner": {"type": "string", "description": "account name"},
                                "repo":  {"type": "string", "description": "repository name"}}}
}'
curl localhost:8000/api/tools                      # list them        curl -X DELETE localhost:8000/api/tools/github_repo   # remove it
```
Then ask in the chat: "How many stars does the langchain-ai/langgraph repository have?" and the Activity log shows the tool being called.
How a call works: `{placeholders}` in the URL are filled in, the other arguments become the query string (GET) or a JSON body (POST), and the reply text (cut at 4,000 characters)
goes back to the model. An HTTP error or timeout goes back as a tool error. Put secrets in `.env`, not in the form: a header value like `Bearer ${MY_API_KEY}` is read from the
environment when the tool is called, and header values without `${...}` are never shown again.

A **Python function** is registered the other way: a file in `tools/` (next section). It is not offered in the page on purpose: pasting code into a page that has no login
would let anyone who can open the page run code on your machine.

Proof: the `test_R3_...` tests in `tests/test_tools_api.py` register tools through the API against a real local HTTP server and use them in the next turn.

### R19: run log, plan checklist and timeline
Every message and every upload is a saved **run**. While a run happens, each event gets a sequence number `seq` and a time `t` (milliseconds since the run started) and,
when the run ends, all of them are stored in SQLite (`agent/runlog.py`, tables `runs` and `run_events`). The same events go to the page as they happen, so what you saw live and what is stored are the same list
(`test_R19_every_event_the_page_receives_is_in_the_run_log_in_order_with_its_time` compares them). Event types: `run_start`, `memory_read`, `log`, `tool_call`, `tool_result`, `plan`,
`token`, `citation_check`, `memory_write`, `file`, `error`, `done`.
- **Timeline panel** (next to the Activity log): one row per event with its time; the tokens of one answer share one row. A run picker lists every run of the conversation (they come back after a restart),
  **▶ Replay** plays a stored run again with its original timing (each pause shown at most 0.8 s) or instantly, and **JSON** opens the raw events. The line `25 of 25 log events shown` compares the rows on the screen with the number of
  events in the stored log. An event type the page does not know is still shown (as its type and data).
- **Plan checklist:** the `update_plan` tool lets the model write a checklist (`todo`, `doing`, `done`) before a multi-step task and tick it off; the page shows it above the timeline.
- Checked in a real (headless) Chrome: every logged event of every run has a row, replay with real timing takes as long as the recorded run, and a reload restores everything.
**What is not there:** verifier verdicts (R16) and a plan the user can edit (R14). The checklist is something the model writes and the page shows.

### R13: memory
Four kinds, kept in the SQLite file and shared by **all** conversations (`agent/memory.py`):
`fact` (who you are), `preference` (how you want answers), `lesson` (do this differently next time) and `episode` (a short note about a finished task, added automatically).
- The agent saves with the `remember` tool (facts and preferences) and `propose_lesson`. A **lesson stays pending and is not used until you approve it** on the Memory screen (🧠 in the sidebar), where you can also view, edit, add and delete everything.
- At every model call the saved facts, preferences, approved lessons and the latest 5 episodes are added to the system prompt. A run starts with a `memory_read` event (what was loaded) and each save is a `memory_write` event, so both show in the timeline.
- Proof: `test_R13_a_preference_and_an_approved_lesson_from_thread_one_change_thread_two` (two conversations; a pending lesson has no effect, the approved one does), plus tests for edit/delete, refusal of bad input, restart, and episodes.
- Memory is plain text the model is told to follow. It is not private: do not store secrets in it (the tool description says so, but nothing enforces it).

### R8: knowledge bases, hybrid search, checked citations
Click **📚 Knowledge**: create a named knowledge base and load PDF, text or markdown files into it (3 or more is fine). They are shared by every conversation.
- **Sections:** a file is split at its headings (markdown `#`, numbered `2.1 Title`, or `CAPITAL LINES`; a PDF without headings is split by page). A chunk never crosses a section, and knows its file and section (`policy.md > Refunds / Late requests`).
- **Hybrid search** (`agent/knowledge.py`): the question is searched **by meaning** (Ollama embeddings in the Qdrant server) and **by words** (BM25, written out in about 15 lines), and the two rankings are merged with reciprocal rank fusion.
  The dialog's search box and the Activity log show which search found each passage (`meaning`, `words` or `both`).
  `test_hybrid_search_finds_by_meaning_by_words_and_by_both` and `test_without_the_keyword_half_the_part_number_would_not_be_found` show a case where each half finds what the other cannot (switching off the keyword half makes them fail).
- **Citations:** the `search_knowledge` tool labels every passage `[file > section]`; the answer must cite what it uses in exactly that form. After an answer that used the knowledge base, a `cite` step checks that it cites at least one source and that **every citation was in the search results**.
  If not, the model is asked **once** to rewrite its answer (the page shows the failed answer, a notice, and the new answer). If it still fails, the answer is kept and marked `⚠ Could not verify the sources`.
  The check proves a citation matches a passage that was retrieved; it cannot prove that the sentence is true to that passage.
- Storage: vectors in the Qdrant collection `<qdrant.collection>_kb`, the text in SQLite. Loading a file with the same name replaces it. `POST /api/kb`, `POST /api/kb/{name}/documents`, `POST /api/kb/{name}/search` etc. are listed at the top of `main.py`.

### R1: one agent, many use cases (configuration only)
`configs/support-desk.yaml` turns the same code into an **IT helpdesk assistant**: its own system prompt, no internet tool, two skills (`cite-sources`, `helpdesk-tone`), its own database and Qdrant collection,
and a `knowledge:` section naming a knowledge base and the three documents in `examples/helpdesk/` that are loaded the first time it starts.
```bash
AGENT_CONFIG=configs/support-desk.yaml python -m uvicorn main:create_app --factory --port 8000     # Ollama and Qdrant must be running for the first load
```
Nothing in `agent/` or `main.py` differs for it. Proof in `tests/test_use_cases.py`: the helpdesk answers from its documents with a checked citation; the general assistant and the helpdesk are the same `create_app` with different files;
**one build** handles three unrelated requests (summarise an uploaded file, write a script, a calculation); and a **brand-new recipe assistant is made inside the test from only a config file, a skill, a document and one new tool file**.
Not covered: MCP servers as part of a use case (R4 is not built).

## Run it

Each command and what it does:

```bash
python -m venv .venv                    # a private folder for this project's packages
source .venv/bin/activate               # switch to it (Windows: .venv\Scripts\activate)
pip install -r requirements.txt         # install the packages listed in requirements.txt

docker compose up -d                    # start the Qdrant server from the official image, in the background (port 6333)
ollama pull nomic-embed-text            # download the embedding model once; Ollama itself must be running (`ollama serve`)

cp .env.example .env                    # then open .env and paste your GEMINI_API_KEY (and GROQ_API_KEY if you use Groq)

python -m uvicorn main:create_app --factory --port 8000    # start the web app, then open http://localhost:8000
```

`--factory` tells uvicorn to call `create_app()` itself when it starts, so the app is built from `config.yaml` at that moment.

Prefer the terminal? `python chat_cli.py` (add `/upload some.pdf` inside the chat to attach a file).

### Choosing Gemini or Groq

Gemini is the default (it also reads images, which this project will need later). Edit `llm.provider` in `config.yaml`
(`gemini` or `groq`), or switch without editing: `LLM_PROVIDER=groq python -m uvicorn ...`.
Only the key of the provider you use is needed. Model names change often; if one is rejected, copy a current name from the
provider's console into `groq_model` / `gemini_model`. Free tiers have per-minute and per-day limits, so rate-limit (429)
errors are retried automatically (`llm.max_retries`). Free tiers may use your prompts for training: do not upload confidential files.

**Does the answer appear piece by piece?** The server sends every piece the moment the model produces it. Gemini 3 models
"think" before they answer, and at their default thinking level that can take many seconds, after which the text comes in a burst, which
looks like "no streaming". That is why `config.yaml` has `gemini_thinking: low` (answers start sooner; use `medium` or `high` if you
prefer deeper reasoning, or `""` for the model's own default). To see what your model really does, run `python check_stream.py`: it
prints the time at which each piece of an answer arrives.

## How it works

```
 you ──> agent node (model) ── asks for a tool? ──yes──> tools node ──┐
              ^                       │no                              │
              └───────────────────────┼───────── tool result ──────────┘
                                      └──> final answer, streamed token by token
```

1. `POST /api/threads/{id}/chat` runs the graph for that thread. The graph state (all messages) is saved by the SQLite
   checkpointer after every step, keyed by the thread id. That is what makes a conversation survive a restart.
2. The **agent node** sends the system prompt plus the conversation to the model. If the model asks for tools, the **tools node**
   runs them and adds the results as messages, and the loop repeats. If a tool raises an error, the error text becomes the
   tool's result (`handle_tool_errors=True`), so the model can read it and try again. `agent.max_steps` in `config.yaml` stops a loop that never ends.
3. `Agent.stream` turns what LangGraph reports into simple events (`token`, `tool_call`, `tool_result`, `error`, `done`).
   The web server sends them as server-sent events; the page and the terminal chat both just print them.
4. **Files, two routes** (the limit is `documents.direct_max_chars` in `config.yaml`, 20,000 characters, about 5,000 tokens):
   - **Small file:** no embeddings and no Qdrant. The whole text is saved in the conversation as a message, so the model reads all
     of it on every later turn (PDF pages are marked `[page N]`). It works even when Ollama and Qdrant are not running.
   - **Large file:** cut into ~1000-character chunks (PDFs keep their page numbers), each chunk is embedded by Ollama and stored
     in Qdrant together with the thread id. The `search_documents` tool embeds the question, asks Qdrant for the closest chunks
     **of that thread only**, and returns them labelled `[file, page N]`.
   The route depends on the length of the **text**, not on the size in MB: a 20 MB PDF made of pictures has little text, so it is a small file.
   Files up to `documents.max_upload_mb` (100 MB) are accepted; a big one takes minutes to embed, and the terminal shows progress.
   The upload answer says which route was used (`"mode": "direct"` or `"indexed"`) and the page's **Activity log** repeats it. Trade-off: a small file's tokens are sent again
   on every turn, so on Groq's small free token limits, lower `direct_max_chars`.

5. **Activity log (the panel under the chat, also printed in the terminal that runs the server).** It shows what really happened:
   which route a file took (`... 52 chunks, embedded with Ollama and stored in Qdrant. The file itself is NOT sent to the model`),
   what each search sent (`4 of 52 chunks retrieved from Qdrant (3,640 characters) and sent to the model`), and where the time went
   (`Model asked for the tool web_search after 2.1 s`, `Tool web_search finished after 1.3 s`, `Model started answering after 5.8 s`).
   The file and search lines are saved with the conversation and come back when you reopen it; the timing lines only exist while you watch.
   Each search note travels as the tool message's `artifact`, so it reaches the page but never the model.

### Files

| File | Job |
|---|---|
| `config.yaml` | model, Qdrant, which tools/skills are on, system prompt, loop limit |
| `agent/graph.py` | the loop, the citation check step, streaming, history |
| `agent/registry.py` | finds tools in `tools/`, skills in `skills/` |
| `agent/documents.py` | PDF/text to text, then (large files) chunks to Qdrant, and search |
| `agent/knowledge.py` | knowledge bases: sections, embeddings in Qdrant, BM25, rank fusion |
| `agent/citations.py` | the citation check |
| `agent/memory.py` | long-term memory (facts, preferences, lessons, episodes) |
| `agent/runlog.py` | the saved run log: every event with its number and time |
| `agent/threads.py` | thread list, uploaded-file list, SQLite state saver |
| `agent/http_tools.py` | tools registered at runtime: validate the schema, call the API, save in SQLite |
| `agent/models.py` | the one place that knows Groq, Gemini and Ollama |
| `agent/config.py` | reads `config.yaml` and `.env` |
| `main.py` | web server (routes are listed at the top of the file) |
| `check_stream.py` | prints when each piece of a real answer arrives (streaming diagnostic) |
| `tools/*.py` | `web_search`, `search_documents`, `search_knowledge`, `calculator`, `current_time`, `update_plan`, `remember` (+ `propose_lesson`) |
| `configs/support-desk.yaml`, `examples/helpdesk/`, `skills/helpdesk-tone/` | the helpdesk use case (R1) |
| `skills/cite-sources/SKILL.md` | an example skill |
| `static/index.html` | the whole web page |
| `tests/` | `test_e2e.py` (scenarios), `test_tools_api.py` (R2 loop, R3 registered tools, R13 memory, R19 run log), `test_models.py` (wiring), `test_knowledge.py` (R8), `test_use_cases.py` (R1), `test_live.py` (real services) |

## Add a capability without touching the agent

**A tool** (a thing the agent can do):

1. Create `tools/word_count.py`:
   ```python
   from langchain_core.tools import tool

   @tool
   def word_count(text: str) -> str:
       """Count the words in a text."""          # this sentence is what the model reads to decide when to use it
       return str(len(text.split()))
   ```
2. Add `word_count` under `agent.tools` in `config.yaml`.
3. Restart the app. The function's argument names and types become the schema the model fills in. If the function raises an error, the model sees it.

**A skill** (instructions the model should follow): create `skills/my-skill/SKILL.md` (a header with `name` and `description`
between `---` lines, then plain instructions) and add `my-skill` under `agent.skills`. Its text is appended to the system prompt.

## Tests

```bash
python -m pytest                        # 93 tests (+2 live ones, skipped), about 10 seconds, no keys, no internet, no Ollama
RUN_LIVE=1 python -m pytest tests/test_live.py -s     # the same scenarios against your real services
```

The offline tests build the agent exactly as production does and script only the language model, so the graph, tools, SQLite state,
Qdrant, and the web API all run for real. They use the Qdrant server if one is running at `QDRANT_URL`; if not they fall back to
an in-memory Qdrant (a warning says so), so run `docker compose up -d` first to test against the real server.
Tested with Python 3.13, langgraph 1.3, langchain-core 1.9, qdrant-client 1.20.

## Limits (by design, for now)

- Answers are only as good as the chosen model. The offline tests prove the plumbing, not the quality of Groq's or Gemini's replies.
- Search uses DuckDuckGo without a key; it can be rate-limited or blocked on some networks. Replace the body of `tools/web_search.py` to use another service.
- Only `.pdf`, `.txt`, `.md`. A scanned PDF (no text layer) is refused with a message; there is no OCR.
- The whole conversation is sent to the model each time (no trimming), so very long threads will eventually hit the model's limit.
- No login: anyone who can open the page can see every conversation and register tools, and a registered tool makes the server call any URL it is given. Keep it on `localhost` (the default); do not start it with `--host 0.0.0.0`.
- Registered tools are HTTP GET/POST only, with no approval step before a tool runs (human approval is a later requirement).
- Not included yet: MCP servers, importing/exporting Claude skills, images, CSV analysis, an editable plan, a verifier, approvals before a tool runs. Never run against the real Gemini, Groq, Ollama or a Qdrant server in this build's testing (only scripted models, fake embeddings, in-memory Qdrant and a headless Chrome): the first real run is yours. In particular not yet verified: that they report token counts while streaming (the token limit needs those numbers; without them it simply never triggers).

## Troubleshooting

| Message | Meaning |
|---|---|
| `GEMINI_API_KEY is not set` (or `GROQ_API_KEY`) | Put the key of the provider you chose in `.env` (copy it from `.env.example`). |
| `Could not index the file (are Ollama and Qdrant running?)` | The file is larger than `documents.direct_max_chars`, so it needs Ollama and Qdrant: start Ollama (`ollama serve`), run `ollama pull nomic-embed-text`, and `docker compose up -d`. Small files do not need them. |
| the page seems stuck | Open the Activity log under the chat (or look at the terminal running the server): it shows whether the model, a tool, or a retry after a rate-limit error is taking the time. |
| the answer shows up all at once | Run `python check_stream.py` and read the timings (explained inside the file). Most often it is the model thinking first: keep `gemini_thinking: low`. |
| a `thinking_level` / 400 error from Gemini | The model does not accept that thinking level. Set `gemini_thinking` to `""` in `config.yaml`. |
| `collection ... holds N-number vectors` | You changed the embedding model after indexing. Use a new `qdrant.collection` name. |
| a model name is rejected | Model names change; copy a current one from the provider's console into `config.yaml`. |
