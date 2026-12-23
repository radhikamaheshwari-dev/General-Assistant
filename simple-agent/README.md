# Simple LangGraph agent

A small general-purpose chat agent built with LangGraph. About 1,900 lines of Python (including comments, without the tests) plus one HTML file.

- **Chat models:** Gemini (default) or Groq, one line in `config.yaml`.
- **Embeddings:** Ollama (`nomic-embed-text`).
- **Vector database:** the Qdrant **server**, run from its Docker image.
- **Conversations:** saved in a SQLite file.

## What it does (the first 8 requirements; the later R-numbers are explained below)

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
R9 and R10 (small files straight to the model, large files through Qdrant) are the file routes in "How it works". **Not done:** R5, R6, R7, R14 (an editable plan),
R15, R16 (a verifier that gives verdicts): do not claim them. **R4** (MCP servers added and removed while running), **R11** (image upload), **R12** (CSV / XLSX analysis), **R17 and R18** (charts, diagrams and dashboards beside the chat, explainers with a picture) and **R20** (human approval before a file is written) are done, see below.

### R2: the agent loop, with limits
Reason, call tools, observe, repeat until done. Three guards, all in `config.yaml` under `agent:`
- `max_steps` (12): most tool rounds in one answer. Over that, the run stops with a message and the conversation stays usable.
- `max_tokens` (100,000): most tokens one answer may use, **all its model calls added up** (the token counts the model reports). Over that, a final `stop` step
  ends the answer with an explanation; the next question starts with a fresh budget. `0` switches the limit off.
- A tool that fails (bad arguments, HTTP 500, a crash) does not stop the run: the error text goes back to the model, which can fix the call and go on.
- If the provider itself refuses a tool call the model wrote wrongly (Groq: `Tool call validation failed ... missing properties`), the model is asked again, up to 3 tries; the nudge is not kept in the conversation. Other provider errors (rate limits, bad keys) are not retried.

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
`token`, `citation_check`, `memory_write`, `file`, `error`, `done` (and, for plans, the types listed below).
- **Timeline panel** (next to the Activity log): one row per event with its time; the tokens of one answer share one row. A run picker lists every run of the conversation (they come back after a restart),
  **▶ Replay** plays a stored run again with its original timing (each pause shown at most 0.8 s) or instantly, and **JSON** opens the raw events. The line `25 of 25 log events shown` compares the rows on the screen with the number of
  events in the stored log. An event type the page does not know is still shown (as its type and data).
- **Plan checklist:** the `update_plan` tool lets the model write a checklist (`todo`, `doing`, `done`) before a multi-step task and tick it off; the page shows it above the timeline.
- Checked in a real (headless) Chrome: every logged event of every run has a row, replay with real timing takes as long as the recorded run, and a reload restores everything.
- **With a plan (R14-R16):** the checklist is the plan itself: it ticks off as steps finish (✖ failed, ⤼ skipped), and the timeline shows `plan_created`, `plan_edited`, `plan_run`, `step_start`, `step_done`, `step_failed`, `step_skipped`, `verdict` (what the checker said, for a step or for the final answer), `replan`, `plan_done`. Every tool call of a step carries its step number. See "R14 / R15 / R16" below.

### R13: memory
Four kinds, kept in the SQLite file and shared by **all** conversations (`agent/memory.py`):
`fact` (who you are), `preference` (how you want answers), `lesson` (do this differently next time) and `episode` (a short note about a finished task, added automatically).
- The agent saves with the `remember` tool (facts and preferences) and `propose_lesson`. A **lesson stays pending and is not used until you approve it** on the Memory screen (🧠 in the sidebar), where you can also view, edit, add and delete everything.
- At every model call the saved facts, preferences, approved lessons and the latest 5 episodes are added to the system prompt. A run starts with a `memory_read` event (what was loaded) and each save is a `memory_write` event, so both show in the timeline.
- Proof: `test_R13_a_preference_and_an_approved_lesson_from_thread_one_change_thread_two` (two conversations; a pending lesson has no effect, the approved one does), plus tests for edit/delete, refusal of bad input, restart, and episodes.
- **Files stay private to their conversation, and so do their episodes:** when a task searched an uploaded file (or a small file is in the conversation), the episode keeps no question and no answer, only the tool used. Otherwise the answer's first words would carry the file's content into every other conversation through memory (this really happened in a first-run test). Facts and preferences you ask it to remember are shared by design.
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

### R11: image upload (the answer uses what the image contains)
Click 📎 and pick a `.png`, `.jpg`, `.jpeg` or `.webp` (up to `documents.max_image_mb`, 5 MB).
- **Describe once.** At upload, the vision model (Gemini, `llm.gemini_model`) receives the picture **as an image block** (`{"type": "image_url", ...}`) and writes a structured inventory (scene, objects and layout, actions, all text word for word, tables and charts, uncertainties). The prompt is `DESCRIBE` in `agent/images.py`: edit it there. That takes a few seconds, once.
- **The conversation keeps the description, not the picture.** The description is saved as a text message (`You cannot see the picture itself. This description was written when it was uploaded: ...`). Your chat model (Groq, or any other) answers every question from it. No picture is sent again, so there is no extra latency or tokens per question, and Groq never needs to see an image.
- **Look again when needed.** If the description lacks a detail, the model calls the tool `look_at_image(file_name, question)`: the original picture is sent to the vision model once more with that one question. The Activity log shows each call.
- The picture itself is kept in SQLite (`images` table) for the thumbnail and for `look_at_image`. The page shows the thumbnail and a fold-out "What the model was told about this image".
- Gemini is only needed when an image is uploaded. With `provider: groq` and no `GEMINI_API_KEY`, an upload is refused with a plain message; text work is unaffected. If Gemini fails (quota, key), the upload returns an error and nothing is saved.
- The first bytes of the file are checked (a text file renamed `x.png` is refused). Other conversations never see the image, its description or its thumbnail, and `look_at_image` only finds images of its own conversation.
- Memory: a task done on an image keeps no question or answer text in memory (memory is shared, the image is not).
- Trade-off: a description is a summary. A question about something it did not mention needs the `look_at_image` call (one more vision call, so a bit slower for that question).
- Proof: `tests/test_images.py` (the exact bytes reach the vision model as an image block, once; the chat model never receives a picture; later questions do not call the vision model again; `look_at_image` sends the original bytes again; privacy between conversations; restart; refusal of fake, empty, oversized and unsupported images; a failing vision model saves nothing) and `test_gemini_receives_the_image_as_picture_data_once_and_never_again` in `tests/test_models.py` (the real Gemini client sends inline picture data once). **Not yet verified:** a real description from real Gemini of a real photo: that first run is yours.

### R12: CSV / XLSX analysed with code in a sandbox, never embedded
Click 📎 and pick a `.csv` or `.xlsx` file (up to `documents.max_data_mb`, 10 MB). Install the two libraries once: `pip install pandas openpyxl`.
- **Not embedded.** Numbers cannot be searched by meaning, they have to be calculated, so the table is not chunked and Qdrant is not used. The file is kept as it is (SQLite, one copy per conversation).
- **The model sees only a preview**: the sheet names, columns with their types and the first 5 rows. It cannot see (or guess from) the other rows.
- **The model writes code, the sandbox runs it.** For any total, average, count, grouping or ranking the model calls `analyze_data(file_name, code)`. The code runs on the WHOLE file with `df` (first sheet), `sheets` (all sheets), `pd` and `np` ready; whatever it prints comes back. If the code fails, the model gets the error message and tries again. The chat shows the code and its result.
- **The sandbox** (`agent/sandbox.py` starts `agent/sandbox_runner.py` as a separate process): the code is checked before it runs (no `open`, `eval`, `getattr`, dunder names, `read_*`/`to_*` file methods, no modules except pandas, numpy, math, statistics, datetime, json, re, collections, itertools, decimal, fractions, functools, string, calendar, operator); it runs with a short list of builtins, an empty environment (no keys), no network, no file writes, a time limit (`documents.data_timeout_s`, 20 s) and a memory limit (`documents.data_memory_mb`).
  **Honest limit:** this is sensible hardening for code a model wrote, not a perfect jail against a determined attacker. For a service open to the public, also run the whole app in a container.
- The file belongs to its conversation (another conversation gets "No data file named ..."). A task on a table keeps no question or answer text in memory.
- **Proof** (`tests/test_data.py`): the numbers the tool returns are compared with the same numbers computed another way: a CSV of 240 rows (revenue per region, total, row count, mean) against plain Python and `Decimal`, and a two-sheet XLSX against values read cell by cell with openpyxl. Other tests: no embedding call is made; the conversation holds only the preview (a marker in the last row never appears); 13 kinds of forbidden code are refused; an endless loop and a memory bomb are stopped; a failing program is corrected by the model; restart; fake, empty, binary, header-only and oversized files are refused; BOM and latin-1 CSVs are read.
- **Not yet verified:** a real Groq model writing correct pandas for your file. Offline tests use a scripted model that writes the code.

### R20: the agent asks a person before it writes a file
The agent has a `write_file` tool (`.md .txt .pdf .csv .json .html .svg .py`, up to 200,000 characters). It is a WRITE action, so it never happens on the model's say-so:
- **The run pauses.** After the model asks for `write_file`, the graph goes to an `approve` step that calls LangGraph's `interrupt(...)`. Nothing has been written. The pause is saved in SQLite with the thread, so it survives a server restart.
- **The page shows a card** with the file name and the full content in editable boxes, Approve / Reject, and an optional reason. **Approve** writes exactly what is in the box (so you can fix the text first). **Reject** writes nothing. **With a reason**, the model is told the reason and asked to write a revised version and call `write_file` again: you get a new card for the revision and can reject again or approve (only an approved version is ever written). **Without a reason** it is not retried: the model asks what to change.
- **The code decides, not the model.** If the request asks for a document ("generate a report", "write me an essay", "create a CSV", "save this as a file"), the agent is not allowed to answer in the chat. It uses the provider's `tool_choice`: while it researches, the model must call *some* tool (search is fine); after two rounds of research, or when you rejected a version with a reason, it must call `write_file`. Then the card appears. Once the file is written (or you rejected with no reason) the model is free again. The Activity log shows "Document request: ..." on those steps. A question that only mentions a document ("what does the report say", "write a summary of the document") is not forced: the verb and the word must be at most 3 words apart. Settings: `agent.force_file` (true) and `agent.file_request` (your own regular expression). On the forced step ONLY `write_file` is offered to the model and a "the research is finished, write it now" note is added, because Groq refuses a call to any other tool when one is required (`attempted to call tool 'web_search' which does not match request.tool_choice`). Groq also refuses plain text when a tool is required (`Tool choice is required, but model did not call a tool`): the model is asked again, and if it still will not research, the agent goes straight to the file step. If the model fails three times on that step too, the run does not crash: the model answers in the chat once. Switch `force_file` off if a provider rejects `tool_choice` altogether.
- **A request that could never work** (a bad file name, a type that is not allowed, too large) goes straight back to the model as an error. You are not asked about something that cannot succeed.
- **The conversation waits.** While a card is open, a new message or upload gets "An action is waiting for your approval" (HTTP 409). Decide first.
- **Airtight twice:** the graph will not reach the tool without the approval step, AND `write_file` itself refuses unless the graph marked that exact call as approved. Even a wrong routing in the graph cannot write a file.
- **The log proves it.** The run log has an `approval_request` event, then an `approval` event (approve/reject, who, edited or not), and only then `tool_result` and `file_saved`. `tests/test_approval.py` replays every saved run and checks that no `file_saved` ever comes without an approval before it. After a reload the card (or the result and the Download link) is rebuilt from the saved thread.
- **Files** are kept per conversation in `data/outputs/<thread>/` and offered as downloads: `GET /api/threads/<id>/outputs` (list) and `/outputs/<name>`. Downloads are always sent as attachments (`Content-Security-Policy: sandbox`, `nosniff`), so a generated `.html` or `.svg` is never run by the page.
- **Other tools can need approval too:** list their names under `agent.approve` in `config.yaml` (for example a tool registered with R3). The card then shows their arguments as editable JSON.
- **Honest limits:** one decision card per paused step (two writes in one model message are decided together; a partial decision is refused). Text formats and PDF only. **A PDF** is made from Markdown: the model writes the text (`# headings`, `- bullets`, `**bold**`, `| tables |`), you see and can edit that text in the card, and the server turns it into a PDF when you approve (`agent/pdf.py`, library `reportlab`). It uses the DejaVu or Liberation font if the computer has one (then µ ₂ → – work); without one it uses Helvetica and swaps or replaces unknown symbols. Hindi, Chinese and similar scripts need a font that has them and are not supported. Images and charts inside the PDF are not supported. `write_file` adds about 250 tokens to every request. Showing an SVG or chart on the page is R17 (below), not this requirement.
- Proof: `tests/test_approval.py` (50 tests, including the forcing with a lazy scripted model that is checked like Groq checks it): no file before approval, the order of events, edit, reject, reject with a reason then revise and ask again, reject with no reason then ask, restart while paused, the 409 and 400 rules, bad names, two writes at once, the tool refusing without an approval mark, and the audit above.

### R4: MCP servers, added and removed while the app runs
An MCP server is a separate program that offers tools. The page has a **🔌 MCP servers** button: add a server, and its tools are offered to the model from the very next message; remove it and they are gone. No restart, no change to the agent (`agent/mcp_servers.py` turns each MCP tool into an ordinary tool, the same way R3 does for HTTP APIs).
- **Two ways to reach a server.** *stdio*: you give a program (`python -m mcp_server_time`, `npx -y @modelcontextprotocol/server-filesystem /some/folder`) and the agent starts it and talks to it over stdin/stdout. *Streamable HTTP*: you give the address (`http://127.0.0.1:8801/mcp`) and **headers** (`Authorization: Bearer ${MY_KEY}`), sent with every request. Over `http://` to another computer, headers are refused (they would travel unencrypted); `https://` and localhost are fine.
- **Two servers shown.** *Off-the-shelf*: `mcp-server-time` (from the MCP project, in `requirements.txt`) and, with Node, the official `@modelcontextprotocol/server-filesystem`. *Built here*: `servers/demo_mcp.py` (unit conversion, text statistics, notes), which runs over stdio **and** over HTTP with a bearer token (`python servers/demo_mcp.py --http 8801`, password `DEMO_MCP_TOKEN` in `.env`).
- **Secrets.** Write `${MY_KEY}` in a header or environment value and put `MY_KEY=...` in `.env` (read at start: restart once after adding a new variable). A value written out in full is stored in the local SQLite file and is never returned by the API (shown as `(hidden)`).
- **Human approval (R20 applies to MCP too).** A tool runs without asking only if its server marks it read-only (`readOnlyHint`). Every other tool (for example `write_file` of the filesystem server, `save_note` of the demo) pauses the run and shows the card, where you can edit the arguments as JSON, approve or reject. A server can be set to `always` ask or `never` ask. The page shows "asks you first" / "runs on its own" next to each tool.
- **Tool list and connection.** The tool list is copied when you add the server and kept in SQLite, so the app starts at once even if a server is down (**Refresh** copies it again). The connection opens on the first call and stays open (one program or one HTTP session per server); if it breaks, the next call opens a new one. Remove closes it and stops the program. Tools are named `<server>_<tool>`, so two servers cannot clash. You can switch on only some of a server's tools (`"tools": [...]`).
- **Groq's 8,000-token limit.** Every tool definition is sent with every question. Each tool is shortened (first paragraph, no titles, short parameter texts), the page shows "about N tokens per question", and a server that would push all MCP tools over `agent.mcp_token_budget` (1,500) is refused with a hint to switch on fewer tools (the official filesystem server has 14 tools, about 1,750 tokens: it is refused until you pick some). Tools added while running also shrink the conversation history by the same amount, so the whole request stays the same size. Set the budget to 0 for Gemini or a paid plan.
- **Safety.** A *stdio* server is a program running on the computer that runs this app, with your permissions, and the page has no login: keep the app on localhost, and add only programs you trust. Only the programs in `agent.mcp_commands` (`python python3 npx uvx node uv`) can be started; `[]` switches starting programs off (HTTP servers still work). The program gets almost none of this app's environment: your `GROQ_API_KEY` is **not** passed; proxy and certificate settings are (without them `npx` waited 71 seconds on a company network), plus whatever you list under *Environment*. What a server returns is text from another program: it is shown to the model, so a server you do not trust could try to steer it (the approval card is what stops a write you did not ask for).
- **How to try it** (about 3 minutes): start the app, click 🔌 MCP servers, then the example link "an off-the-shelf server (time)" and **Add server**, then "my demo server (starts a program)" and **Add server**. Ask "what time is it in Tokyo and London?" and "convert 26.2 miles to km" (they run on their own), then "save a note called Ideas saying MCP works" (a card appears; approve it). Remove `demo` and ask for a conversion again: the tool is gone. For HTTP: put `DEMO_MCP_TOKEN=pick-a-password` in `.env`, restart the app, run `python servers/demo_mcp.py --http 8801` in a second terminal, and use the third example link (try a wrong password first: the page says the server refused the sign-in).
- **Honest limits.** Only MCP *tools*: not resources, prompts, sampling or an OAuth sign-in (headers are the way in). A tool that returns a picture or file is shown as "[image content not shown]" (the model reads text). Idle servers are not closed until you remove them or stop the app. If a server gets new tools you must press Refresh. Only tested on Linux (Python 3.10 and 3.13, mcp 2.3 and 2.4); a Windows path such as `C:\Python\python.exe` is recognised but untested. MCP needs Python 3.10 or newer.
- Proof: `tests/test_mcp.py` (54 tests, they start real servers): add and remove while running with the next message already using (or not using) the tools; the program is stopped on remove; a restart keeps the servers and connects on first use; read-only tools run, writing tools wait for approval (approve with an edit, reject, `always`, `never`); a server's error reaches the model, which corrects itself; the bearer token (missing, wrong, right, literal, not in `.env`); a wrong address; a server that is not running; a server killed and restarted; a program that is missing, exits at once or never answers; a command that is not allowed is never started; the environment given to a program (no Groq key, proxy passed); choosing tools; clashing names; the token budget; two servers at once with the real config and a long thread under 8,000 tokens; the off-the-shelf time server.

### R14 / R15 / R16: a plan of 8-12 steps, done in order, surviving a crash, every step checked
Tick **Plan first** next to Send and ask something that needs several pieces of work ("Compare solar and wind power for a small farm: costs, output, upkeep, and give a recommendation").
- **R14, questions first.** If something that would change the plan is missing (dates and city of a trip, a budget, which file), the planner first asks every question whose answer would change the plan (up to `plan_max_questions`, default 8, the most important first) on a card in the chat. Answer what you like, or press **Skip: you choose**; whatever you leave empty it decides itself and writes into the plan. Your answers are added to the request ("Details the user gave: ..."), so the plan, every step, the checker and the final answer all see them. A clear request gets no questions (it is told to think like an expert who may not ask anything later, so it asks what matters, not everything it can think of). `agent.plan_ask_questions: false` switches asking off, `plan_max_questions` sets the most. The questions are not saved: reload the page while they are showing and you simply send your request again. Steps themselves never ask anything while they run.
- **R14, the plan.** The model (with no tools, so it can only think) writes **8-12 steps** as JSON: a title, an instruction, which earlier steps it needs and which read-only tools it may use. It is shown as a card in the chat and **nothing runs yet**. You can rename a step, rewrite its instruction, change "needs steps" and "tools", delete a step or add one (1-15 steps in all). The server checks every edit (no step that needs itself or a circle of steps, no unknown step or tool, no empty title) and says what is wrong instead of running a broken plan. If the model's plan is not valid (too few steps, not JSON) it is asked again, up to 3 times, with the mistake fed back. It sees the request and the names of the uploaded files, not the earlier conversation.
- **R15, the work.** **Run plan** starts the steps. A step starts when all the steps it needs are `done`; steps that do not need each other run at the same time (`agent.plan_parallel`, default 2). Each step is a small loop of its own: the model may call only the tools its step lists (a tool error goes back to the model, which corrects itself). Steps only **read**: they cannot write a file, draw, or change memory. After the last step the normal agent writes the **final answer** from the step results, so everything else still works as before: a report still waits for your approval (R20), citations are still checked, a picture is still drawn. The plan is saved in SQLite after **every** step. If the app is killed in the middle (or the model/network fails), the plan shows **Resume**: the steps that are `done` are not run again, only the rest and the final answer. (Proven with a real `kill -9` in `tests/test_planner.py`.)
- **R16, the checker.** After each step a second model call (no tools) is shown the instruction, the step's result, **what its tools actually returned** (the evidence) and the earlier results, and answers `{"ok": true/false, "reason": ...}`. On `false` the step's instruction is rewritten ("be more precise about ...") and the step is run again: **at most 2 rewrites** (`agent.plan_max_replans`), then the step is `failed`, the steps that need it are `skipped`, and the rest still finishes; the final answer says honestly which steps failed. The final answer is checked too (against the step results) and corrected up to 2 times. If the checker's reply cannot be read the step is marked "not checked" and goes on; the page says so.
- **The R16 proof: inject a wrong value.** Set `agent.plan_inject_fault: true` in `config.yaml` and restart. Once per plan run, one number in a step result is changed on purpose (the activity log says `TEST ... the number 17 was changed to 24`). The checker compares the result with the tool output, rejects the step, the step is rewritten and run again, and the correct value reaches the answer. Switch it off again afterwards.
- **What you see (R19).** The card ticks off as steps finish (☐ → ◐ → ☑, ✖ failed, ⤼ skipped), each row shows the checker's verdict, "rewritten 1×", the tools it called and its result. The timeline lists `plan_run`, `step_start`, `verdict`, `replan`, `step_done`, `plan_done` ... and can be replayed.
- **Request limits of a free tier.** Every model call is one request. A clean 10-step plan makes about 24 (one question check, the plan, 10 steps, 10 checks, the final answer, its check), more with tool calls, retries and rewrites; the timeline's `plan finished` line shows how many the steps, the checker and the planner used in that run (the final answer's own calls come on top). Groq's free tier allows 100 requests per day for each model (checked on its rate-limits page in December 2026), so about two plans a day; a rate-limit stop says which limit it was and when to try again, and **Resume** carries on later without repeating what is done. For more: Groq's Developer plan, another provider (`LLM_PROVIDER=gemini` in `.env`), or fewer steps.
- **Honest limits.** Steps cannot write, draw or remember (the final answer does). A step that was running when the app was killed is run again from its start (its tool calls repeat). The checker is a model: it can be wrong in both directions, and the final check is skipped when the run pauses for your approval. Groq's free tier counts tokens per minute: a 10-step plan may take several minutes or stop with "rate limit" (press Resume; lower `plan_parallel` to 1). With a plan the final answer is made from step results cut to about 7,000 characters in all, so very long step results are shortened. Only one plan runs per conversation at a time; the chat is locked while it runs.
- Proof: `tests/test_planner.py` (88 tests): the plan has 8-12 steps and waits; two requests give two plans; bad plans and bad edits are refused with the reason; steps never start before what they need; independent steps overlap (a barrier that only opens if two run at once); errors inside a step; steps are held to their own tools; kill and resume (in-process, after a model error, in the final stage and a real `SIGKILL`); rewrite then pass; 3 failures give `failed` and `skipped`; an unreadable checker; the injected wrong value caught and fixed (and shown to reach the answer without the checker); the final answer checked and corrected at most twice; R20 still holds; the 8,000-token limit.

### R17 / R18: pictures beside the chat (charts, diagrams, dashboards, visual explainers)
Two tools draw; the page shows the result as a card in the chat and as a panel beside the chat.
- **`make_chart`** (bar, line or pie; 1 to 4 series; up to 40 labels; a pie up to 8 slices). The model gives only the numbers. **The server draws the chart** (`agent/visuals.py`), so bar heights, axis ticks and percentages are computed, never written by the model. Design follows the dataviz rules: a fixed, colour-blind-checked palette, thin bars with a rounded tip on a flat baseline, hairline grid, a legend only for 2+ series, value labels, a hover tip on every mark, and a "Show the data as a table" fold-out. All text from the model is escaped. Bad input (labels and numbers of different length, NaN, a negative pie slice) goes back to the model as a plain error.
- **`show_visual`** for everything else: an SVG diagram, a dashboard or an HTML explainer. The model writes one self-contained SVG or HTML page (up to 24,000 characters, scripts allowed, no outside files). A bare SVG or fragment is wrapped in a clean page; a full HTML document is kept as it is.
- **Where it shows.** A card appears in the chat ("Show beside the chat" / "Open on its own"). The picture opens in a panel on the right (with "Open on its own" and ".html" download buttons, and a close button). After a reload the cards come back from the saved thread. Pictures are stored per conversation (`visuals` table, ids `v1`, `v2`, ...), at `GET /api/threads/<id>/visuals` and `/visuals/<vid>`.
- **R18 (explain with a picture).** The code decides, as for documents: a request to draw ("make a bar chart of ...", "draw a diagram of ...", "build a dashboard", "plot ...") or to explain ("explain how X works", "how does X work") may not be answered in the chat alone. While it researches the model must call some tool; then it must call `make_chart` or `show_visual` (only those two are offered on that step). After the picture the model is free again and writes the explanation around it. The Activity log says "Picture request: ...". Questions that only mention a chart ("what does the chart in the report say", "how do I install docker") are not forced. A document request ("write a report") still goes to `write_file`, not here. After two failed drawings the agent stops forcing and answers in the chat. Settings: `agent.force_visual` (true) and `agent.visual_request` (your own regular expression).
- **A locked box.** The page is served with `Content-Security-Policy: sandbox allow-scripts; default-src 'none'; img-src data:; ...` and shown in an `<iframe sandbox="allow-scripts">` (no `allow-same-origin`). Checked in Chrome, also when opened on its own: its scripts run, but it has no network, no storage, no cookies, no popups, its origin is opaque, and it cannot read the parent page.
- **Honest limits.** A chart only shows numbers the agent actually found: if the search found none, the model is told to say so rather than invent them (a model can still misread a snippet, so check the data table). A page with an endless loop in its script can freeze that tab. The model cannot load images, fonts or libraries from the internet (blocked on purpose). A picture is not put inside a PDF. Page text is sent back to the model only for the current turn; in older turns long page text is replaced by a short note when sent (the saved thread keeps it), to stay under Groq's 8,000-token limit. The fixed part of every request is now about 3,000 tokens, so `agent.history_tokens` is 4,000.
- Proof: `tests/test_visuals.py` (45 tests): bar heights proportional to the numbers, every value on the chart and in the table, escaping, validation errors, the routes and their locked headers, per-conversation access (404 for another thread), the forcing with a lazy scripted model, the regular-expression tables (positive and negative), and the history shrinking.

### Long conversations (a summary instead of the whole thread)
Every question re-sends the conversation to the model, and Groq's free tier refuses a request over about 8,000 tokens (error 413, "Request too large"). The prompt and tool definitions already use about 3,000, so an old thread eventually fails. Now:
- Only the newest turns that fit in `agent.history_tokens` (4,000) are sent. The saved thread and the page still show everything.
- When the thread outgrows that, the **oldest turns are replaced by a summary** written by the chat model (`agent.summarize_history`, on by default). The summary is saved in the thread (one message, replaced each time, shown as a fold-out) and sent in the system prompt. It cuts the thread down to 60% of the budget, so a summary is written once every few questions, not at every one. Each new summary starts from the previous one.
- Always sent, never summarised: the current question and the notes about uploaded files, images and tables. A tool call is never separated from its result. A single tool result is cut to 4,000 characters when sent (the saved copy stays whole).
- If the summary cannot be written (rate limit), the oldest turns are simply left out and the answer still comes. The Activity log says what happened.
- Trade-off: a summary is lossy. A detail from 30 questions ago may be missing; long-term memory and uploaded files are not affected. Set `history_tokens: 0` to send everything (fine for Gemini or a paid plan).
- Proof: `tests/test_history.py` (12 tests), including an 80-turn thread with the real config that stays under 8,000 tokens where it would otherwise be over.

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

Gemini is the default. Images are always read by Gemini (see R11), even when Groq writes the answers, so `GEMINI_API_KEY` is needed only for image upload. Edit `llm.provider` in `config.yaml`
(`gemini` or `groq`), or switch without editing: `LLM_PROVIDER=groq python -m uvicorn ...`.
Only the key of the provider you use is needed (plus `GEMINI_API_KEY` if you upload images). Model names change often; if one is rejected, copy a current name from the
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
     **of that thread only**, and returns them labelled `[file, page N]`. The conversation also gets a one-line note that the large file exists (never its text),
     so the model knows to call `search_documents` and not the shared `search_knowledge`.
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
| `agent/models.py` | the one place that knows Groq, Gemini (chat and images) and Ollama |
| `agent/datafiles.py`, `agent/sandbox.py`, `agent/sandbox_runner.py` | CSV / XLSX store and preview; the sandbox that runs the model's code on them |
| `agent/images.py` | image describe prompt, the image store (SQLite), and the call to the vision model |
| `agent/outputs.py` | the files the agent writes (R20): name and size checks, one folder per conversation |
| `agent/pdf.py` | turns the approved Markdown text into a PDF (reportlab) |
| `agent/visuals.py` | draws the charts (SVG), checks pages, stores pictures per conversation (R17/R18) |
| `agent/planner.py` | the plan (R14-R16): the planner, the editable plan store (SQLite), the step runner (dependencies, parallel, resume), the checker, the final answer |
| `agent/mcp_servers.py` | MCP servers (R4): checks a description, connects (stdio or streamable HTTP), copies the tools, makes them tools of the agent, keeps them in SQLite |
| `servers/demo_mcp.py` | the MCP server built for this project (stdio, or HTTP with a bearer token) |
| `agent/config.py` | reads `config.yaml` and `.env` |
| `main.py` | web server (routes are listed at the top of the file) |
| `check_stream.py` | prints when each piece of a real answer arrives (streaming diagnostic) |
| `tools/*.py` | `web_search`, `search_documents`, `search_knowledge`, `calculator`, `current_time`, `update_plan`, `remember` (+ `propose_lesson`), `look_at_image`, `analyze_data`, `write_file` (needs approval), `make_chart`, `show_visual` |
| `configs/support-desk.yaml`, `examples/helpdesk/`, `skills/helpdesk-tone/` | the helpdesk use case (R1) |
| `skills/cite-sources/SKILL.md` | an example skill |
| `static/index.html` | the whole web page |
| `tests/` | `test_approval.py` (R20), `test_visuals.py` (R17/R18), `test_mcp.py` (R4, real servers), `test_planner.py` (R14-R16, including a real kill),  `test_pdf.py` (the PDF converter), `test_e2e.py` (scenarios), `test_tools_api.py` (R2 loop, R3 registered tools, R13 memory, R19 run log), `test_models.py` (wiring), `test_knowledge.py` (R8), `test_use_cases.py` (R1), `test_images.py` (R11), `test_data.py` (R12), `test_history.py` (long conversations), `test_live.py` (real services) |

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
python -m pytest                        # 371 tests (+2 live ones, skipped), about 2 minutes, no keys, no internet, no Ollama (the MCP tests start small local servers)
RUN_LIVE=1 python -m pytest tests/test_live.py -s     # the same scenarios against your real services
```

The offline tests build the agent exactly as production does and script only the language model, so the graph, tools, SQLite state,
Qdrant, and the web API all run for real. They use the Qdrant server if one is running at `QDRANT_URL`; if not they fall back to
an in-memory Qdrant (a warning says so), so run `docker compose up -d` first to test against the real server.
Tested with Python 3.13 (langgraph 1.3, langchain-core 1.9, mcp 2.4) and Python 3.10 (langgraph 1.2, mcp 2.3), qdrant-client 1.20.

## Limits (by design, for now)

- Answers are only as good as the chosen model. The offline tests prove the plumbing, not the quality of Groq's or Gemini's replies.
- Search uses DuckDuckGo without a key; it can be rate-limited or blocked on some networks. Replace the body of `tools/web_search.py` to use another service.
- Only `.pdf`, `.txt`, `.md`, the images `.png`, `.jpg`, `.jpeg`, `.webp` and the tables `.csv`, `.xlsx` (not `.xls`, not Google Sheets). A scanned PDF (no text layer) is refused with a message; there is no OCR.
- Long conversations: older turns are summarised or left out of what is sent (see "Long conversations"), so the model may not remember a small detail from far back. The size estimate is about 4 characters per token, not an exact count.
- No login: anyone who can open the page can see every conversation and register tools, and a registered tool makes the server call any URL it is given. Keep it on `localhost` (the default); do not start it with `--host 0.0.0.0`.
- Registered tools are HTTP GET/POST only (R3), or MCP servers (R4). Approval before a tool runs exists for `write_file` and for any tool named in `agent.approve` (R20); the others run without asking.
- Not included yet: importing/exporting Claude skills and a skill builder (R5-R7). Never run against the real Gemini, Groq, Ollama or a Qdrant server in this build's testing (only scripted models, fake embeddings, in-memory Qdrant and a headless Chrome): the first real run is yours. In particular not yet verified: that they report token counts while streaming (the token limit needs those numbers; without them it simply never triggers).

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