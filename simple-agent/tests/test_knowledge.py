"""R8: named knowledge bases, hybrid search (meaning + words), sections, and checked citations.
Only the language model and the embeddings are fakes; Qdrant (in memory here, the server in production), SQLite and the agent are real."""
import json
import re

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, ToolMessage
from qdrant_client import QdrantClient

from agent.citations import check_citations
from agent.graph import text_of
from agent.knowledge import bm25, fuse, heading_of, split_sections
from main import create_app

from .fakes import HashEmbeddings, ScriptedModel, calls, make_pdf, says

POLICY = """# Refunds
Customers are reimbursed within 14 days of a request. The refund goes to the original payment method.

## Late requests
After 30 days from delivery the order cannot be returned, but a store credit can be offered.

# Shipping
Orders over 50 euros ship free. Delivery takes 3 to 5 working days.
"""
HR = """LEAVE POLICY
Every employee has 24 days of paid annual leave per year.

SICK LEAVE
Sick leave needs a doctor's note after 3 days.
"""
PRODUCT = """1 Overview
The Atlas ZQ4471 is a portable projector with 3000 lumens.

2 Warranty
The Atlas ZQ4471 has a warranty of 2 years from the date of purchase.
"""


class MeaningEmbeddings(HashEmbeddings):
    """Embeddings that know a few synonyms (so 'money back' is close to 'refund') and are blind to codes with digits,
    like a real embedding model that has never seen a part number."""
    SAME = {"money back": "refund", "holiday": "leave", "guarantee": "warranty"}

    def _vector(self, text):
        text = text.lower()
        for phrase, word in self.SAME.items():
            text = text.replace(phrase, word)
        known = [w for w in re.findall(r"\w+", text) if not any(c.isdigit() for c in w)]
        return super()._vector(" ".join(known) or "unknown")


def make_client(settings, script, embeddings=None, qdrant=None):
    model = ScriptedModel(script=script)
    app = create_app(settings, llm=model, embeddings=embeddings or MeaningEmbeddings(), client=qdrant or QdrantClient(":memory:"))
    return TestClient(app), model


def load(c, name="company", docs=None):
    c.post("/api/kb", json={"name": name})
    out = {}
    for filename, body in (docs or {"policy.md": POLICY, "hr.txt": HR, "product.md": PRODUCT}).items():
        r = c.post(f"/api/kb/{name}/documents", files={"file": (filename, body.encode(), "text/plain")})
        assert r.status_code == 201, r.text
        out[filename] = r.json()
    return out


def stream(c, thread_id, message):
    body = c.post(f"/api/threads/{thread_id}/chat", json={"message": message}).text
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


def tool_text(messages):
    return next((m.content for m in reversed(messages) if isinstance(m, ToolMessage)), "")


# ---- sections ---------------------------------------------------------------------------------------------------
def test_sections_follow_markdown_numbered_and_capital_headings():
    assert [s["section"] for s in split_sections([(None, POLICY)])] == ["Refunds", "Refunds / Late requests", "Shipping"]
    assert [s["section"] for s in split_sections([(None, HR)])] == ["Leave Policy", "Sick Leave"]
    assert [s["section"] for s in split_sections([(None, PRODUCT)])] == ["1 Overview", "2 Warranty"]
    assert heading_of("The refund takes 14 days.") is None and heading_of("2020 was a good year") is None


def test_text_before_the_first_heading_and_pdf_pages_without_headings_still_get_a_section():
    assert split_sections([(None, "Hello there\n# Part\nText")])[0]["section"] == "Start"
    assert [(s["section"], s["page"]) for s in split_sections([(1, "First page words"), (2, "Second page words")])] == [("page 1", 1), ("page 2", 2)]
    assert ">" not in split_sections([(None, "# A > B\ntext")])[0]["section"], "'>' separates file and section in a citation"


# ---- keyword search and fusion ------------------------------------------------------------------------------------
def test_bm25_prefers_the_rarer_word_and_the_better_match():
    docs = ["the cat sat", "the dog sat on the mat", "unique zebra"]
    assert bm25("zebra", docs).index(max(bm25("zebra", docs))) == 2
    assert bm25("cat", docs)[0] > bm25("cat", docs)[1] == 0
    assert bm25("anything", []) == []


def test_reciprocal_rank_fusion_rewards_agreement_between_the_two_searches():
    assert fuse(["a", "b", "c"], ["c", "a", "d"]) == ["a", "c", "b", "d"]
    assert fuse(["x"], []) == ["x"] and fuse([], []) == []


# ---- the API ----------------------------------------------------------------------------------------------------
def test_three_documents_load_into_a_named_knowledge_base_and_are_listed(settings):
    c, _ = make_client(settings, lambda m: says("ok"))
    loaded = load(c)
    assert loaded["policy.md"]["sections"] == 3 and loaded["hr.txt"]["sections"] == 2 and loaded["product.md"]["sections"] == 2
    kb = c.get("/api/kb").json()
    assert [k["name"] for k in kb] == ["company"] and [d["name"] for d in kb[0]["documents"]] == ["policy.md", "hr.txt", "product.md"]
    assert kb[0]["chunks"] == sum(d["chunks"] for d in kb[0]["documents"]) == sum(v["chunks"] for v in loaded.values())


def test_loading_the_same_file_again_replaces_it_and_documents_and_knowledge_bases_can_be_deleted(settings):
    qdrant = QdrantClient(":memory:")
    c, _ = make_client(settings, lambda m: says("ok"), qdrant=qdrant)
    load(c)
    before = c.get("/api/kb").json()[0]["chunks"]
    c.post("/api/kb/company/documents", files={"file": ("policy.md", b"# Refunds\nNow only 7 days.", "text/plain")})
    kb = c.get("/api/kb").json()[0]
    assert [d for d in kb["documents"] if d["name"] == "policy.md"] == [{"name": "policy.md", "chunks": 1, "sections": 1}]
    assert qdrant.count("%s_kb" % settings.qdrant.collection).count == kb["chunks"], "Qdrant and SQLite hold the same chunks"
    assert c.delete("/api/kb/company/documents/hr.txt").status_code == 200 and c.delete("/api/kb/company/documents/hr.txt").status_code == 404
    assert sorted(d["name"] for d in c.get("/api/kb").json()[0]["documents"]) == ["policy.md", "product.md"]
    assert c.delete("/api/kb/company").status_code == 200 and c.get("/api/kb").json() == []
    assert qdrant.count("%s_kb" % settings.qdrant.collection).count == 0, "deleting a knowledge base removes its vectors"
    assert c.delete("/api/kb/company").status_code == 404 and before > 3


def test_bad_names_missing_things_and_unsupported_files_are_refused_clearly(settings):
    c, _ = make_client(settings, lambda m: says("ok"))
    assert c.post("/api/kb", json={"name": "   "}).status_code == 400 and c.post("/api/kb", json={"name": "a/b"}).status_code == 400
    c.post("/api/kb", json={"name": "docs"})
    assert c.post("/api/kb", json={"name": "docs"}).status_code == 400, "no duplicates"
    assert c.post("/api/kb/nope/documents", files={"file": ("a.txt", b"hello", "text/plain")}).status_code == 404
    assert c.post("/api/kb/docs/documents", files={"file": ("a.exe", b"hello", "text/plain")}).status_code == 400
    assert c.post("/api/kb/docs/documents", files={"file": ("a.txt", b"", "text/plain")}).status_code == 400
    assert c.post("/api/kb/docs/documents", files={"file": ("a.txt", b"   \n  ", "text/plain")}).status_code == 400
    assert c.post("/api/kb/nope/search", json={"query": "x"}).status_code == 404


def test_a_pdf_can_be_loaded_and_keeps_its_page(settings):
    c, _ = make_client(settings, lambda m: says("ok"))
    c.post("/api/kb", json={"name": "manuals"})
    pdf = make_pdf(["Introduction page about nothing", "The reset button is under the lid"])
    assert c.post("/api/kb/manuals/documents", files={"file": ("manual.pdf", pdf, "application/pdf")}).status_code == 201
    hit = c.post("/api/kb/manuals/search", json={"query": "reset button"}).json()[0]
    assert hit["doc"] == "manual.pdf" and hit["page"] == 2 and "reset button" in hit["text"]


def test_the_knowledge_bases_survive_a_restart(settings):
    qdrant = QdrantClient(":memory:")
    c, _ = make_client(settings, lambda m: says("ok"), qdrant=qdrant)
    load(c)
    c2, _ = make_client(settings, lambda m: says("ok"), qdrant=qdrant)                    # a new app on the same database and Qdrant
    assert c2.post("/api/kb/company/search", json={"query": "refund"}).json()[0]["doc"] == "policy.md"


# ---- hybrid search: each of the two searches finds something the other misses -----------------------------------------
def test_hybrid_search_finds_by_meaning_by_words_and_by_both(settings):
    c, _ = make_client(settings, lambda m: says("ok"))
    load(c)
    search = lambda q: c.post("/api/kb/company/search", json={"query": q}).json()

    meaning = search("money back")                       # no document contains these words; the embedding knows they mean 'refund'
    assert meaning[0]["section"] == "Refunds" and meaning[0]["found_by"] == "meaning"

    words = search("ZQ4471")                            # a part number: the embedding is blind to it, the keyword search is not
    assert words[0]["doc"] == "product.md" and words[0]["found_by"] == "words"

    both = search("paid annual leave days")
    assert both[0]["doc"] == "hr.txt" and both[0]["section"] == "Leave Policy" and both[0]["found_by"] == "both"
    assert [h["rank"] for h in both] == list(range(1, len(both) + 1))


def test_without_the_keyword_half_the_part_number_would_not_be_found(settings):
    """The proof that the keyword search matters: for a part number the embedding gives every chunk the same score,
    so by meaning alone nothing is ranked first; the hybrid search still puts the right chunk first."""
    c, _ = make_client(settings, lambda m: says("ok"))
    load(c)
    from agent import knowledge
    store = knowledge.get_store()
    dense = store.client.query_points(store.collection, query=store.embeddings.embed_query("ZQ4471"), limit=10).points
    assert len(dense) == 7 and len({round(p.score, 6) for p in dense}) == 1, "the meaning search cannot tell the chunks apart"
    assert c.post("/api/kb/company/search", json={"query": "ZQ4471"}).json()[0]["doc"] == "product.md"


# ---- the agent: tool, citations, citation check -----------------------------------------------------------------------
def labels(text):
    return re.findall(r"\[([^\[\]]+? > [^\[\]]+?)\]", text)


def citing_script(seen, first_answer=None, second_answer=None):
    """A model that searches, then answers. By default it cites exactly the label of the first passage it was given."""
    def script(messages):
        seen.append(messages)
        if isinstance(messages[-1], ToolMessage):
            found = labels(messages[-1].content)
            return says(first_answer or f"Refunds are paid within 14 days [{found[0]}].")
        if isinstance(messages[-1], HumanMessage) and messages[-1].additional_kwargs.get("citation_fix"):
            return says(second_answer or "Fixed: refunds are paid within 14 days [policy.md > Refunds].")
        return calls("search_knowledge", query="how long does a refund take")
    return script


def test_R8_the_answer_cites_a_real_file_and_section_and_the_check_passes(settings):
    seen = []
    c, _ = make_client(settings, citing_script(seen))
    load(c)
    events = stream(c, c.post("/api/threads").json()["id"], "How long do refunds take?")
    check = [e for e in events if e["type"] == "citation_check"]
    assert len(check) == 1 and check[0]["ok"] is True and check[0]["retry"] is False
    assert check[0]["cited"] == ["policy.md > Refunds"]
    assert "14 days" in tool_text(seen[-1]).split("[policy.md > Refunds]")[1].split("[")[0], "the cited section really contains the fact"
    assert len(seen) == 2, "one search, one answer: no retry was needed"
    assert any(e["type"] == "log" and "hybrid search" in e["text"] and "policy.md > Refunds" in e["text"] for e in events)
    assert any(e["type"] == "log" and e["text"].startswith("Citation check passed") for e in events)


def test_R8_an_invented_citation_sends_the_answer_back_once_and_the_fixed_answer_passes(settings):
    seen = []
    c, _ = make_client(settings, citing_script(seen, first_answer="Refunds take 14 days [policy.md > Imaginary section]."))
    load(c)
    events = stream(c, c.post("/api/threads").json()["id"], "How long do refunds take?")
    checks = [e for e in events if e["type"] == "citation_check"]
    assert [(e["ok"], e["retry"]) for e in checks] == [(False, True), (True, False)]
    assert checks[0]["invalid"] == ["policy.md > Imaginary section"]
    fix = [m for m in seen[-1] if isinstance(m, HumanMessage) and m.additional_kwargs.get("citation_fix")]
    assert len(fix) == 1 and "policy.md > Imaginary section" in text_of(fix[0].content) and "[policy.md > Refunds]" in text_of(fix[0].content)
    assert len(seen) == 3 and events[-1]["type"] == "done"


def test_R8_an_answer_with_no_citation_is_also_sent_back(settings):
    seen = []
    c, _ = make_client(settings, citing_script(seen, first_answer="Refunds take 14 days."))
    load(c)
    checks = [e for e in stream(c, c.post("/api/threads").json()["id"], "refunds?") if e["type"] == "citation_check"]
    assert [(e["ok"], e["retry"]) for e in checks] == [(False, True), (True, False)] and checks[0]["cited"] == []


def test_R8_a_model_that_keeps_citing_wrongly_is_asked_only_once_and_the_failure_is_reported(settings):
    seen = []
    c, _ = make_client(settings, citing_script(seen, first_answer="Wrong [a.md > b].", second_answer="Still wrong [c.md > d]."))
    load(c)
    events = stream(c, c.post("/api/threads").json()["id"], "refunds?")
    checks = [e for e in events if e["type"] == "citation_check"]
    assert [(e["ok"], e["retry"]) for e in checks] == [(False, True), (False, False)] and checks[1]["invalid"] == ["c.md > d"]
    assert len(seen) == 3 and events[-1]["type"] == "done", "one retry, then it stops (no endless loop)"
    assert any(e["type"] == "log" and "has invalid citations" in e["text"] for e in events)


def test_R8_answers_that_do_not_use_the_knowledge_base_are_not_checked(settings):
    c, _ = make_client(settings, lambda m: says("Paris [not a citation]."))
    load(c)
    events = stream(c, c.post("/api/threads").json()["id"], "capital of France?")
    assert not [e for e in events if e["type"] == "citation_check"]


def test_R8_when_nothing_is_found_there_is_nothing_to_cite_and_no_check(settings):
    def script(messages):
        return says("I found nothing about that.") if isinstance(messages[-1], ToolMessage) else calls("search_knowledge", query="anything")
    c, _ = make_client(settings, script)
    events = stream(c, c.post("/api/threads").json()["id"], "anything?")           # no knowledge base exists at all
    assert not [e for e in events if e["type"] == "citation_check"]
    assert any("nothing in all knowledge bases" in e.get("text", "") for e in events)


def test_R8_an_unknown_knowledge_base_name_is_an_error_message_for_the_model_not_a_crash(settings):
    seen = []

    def script(messages):
        seen.append(messages)
        return says("Sorry.") if isinstance(messages[-1], ToolMessage) else calls("search_knowledge", query="x", knowledge_base="nope")
    c, _ = make_client(settings, script)
    load(c)
    events = stream(c, c.post("/api/threads").json()["id"], "x")
    assert "No knowledge base called 'nope'. Available: company" in tool_text(seen[-1]) and events[-1]["type"] == "done"


def test_R8_a_search_can_be_limited_to_one_knowledge_base(settings):
    seen = []

    def script(messages):
        seen.append(messages)
        if isinstance(messages[-1], ToolMessage):
            return says("ok " + " ".join(f"[{x}]" for x in labels(messages[-1].content)[:1]))
        return calls("search_knowledge", query="warranty", knowledge_base="products")
    c, _ = make_client(settings, script)
    load(c, "company", {"policy.md": POLICY})
    load(c, "products", {"product.md": PRODUCT})
    events = stream(c, c.post("/api/threads").json()["id"], "warranty?")
    assert "product.md > 2 Warranty" in tool_text(seen[-1]) and "policy.md" not in tool_text(seen[-1])
    assert [e for e in events if e["type"] == "citation_check"][-1]["ok"] is True


def test_check_citations_is_case_and_space_tolerant_and_requires_a_citation():
    sources = [("policy.md", "Refunds / Late requests")]
    assert check_citations("x [Policy.md  >  refunds / late requests]", sources)["ok"] is True
    assert check_citations("no citation here", sources) == {"cited": [], "invalid": [], "ok": False}
    assert check_citations("[policy.md > Refunds]", sources)["invalid"] == ["policy.md > Refunds"]
    assert check_citations("see [1] and [link](http://x)", sources)["cited"] == []


def test_R8_citations_and_events_are_in_the_run_log(settings):
    seen = []
    c, _ = make_client(settings, citing_script(seen, first_answer="Bad [x.md > y]."))
    load(c)
    tid = c.post("/api/threads").json()["id"]
    streamed = stream(c, tid, "refunds?")
    run = c.get(f"/api/threads/{tid}/runs").json()[0]
    assert c.get(f"/api/runs/{run['id']}/events").json() == streamed and any(e["type"] == "citation_check" for e in streamed)
