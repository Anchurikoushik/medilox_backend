"""SOP search (RAG). Needs scripts/index_sop.py run first; embeddings are faked, so Ollama isn't needed."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import agent, db, rag
from app.main import app
from evals.scorers import cites_page, score_answer
from scripts.index_sop import chunk

RAG_CASES = json.loads((Path(__file__).parent.parent / "evals" / "rag_cases.json").read_text(encoding="utf-8"))["rag_cases"]


# ---- chunking (no database needed)

def test_chunks_keep_their_section_and_drop_the_footer():
    pages = [(3, ["2. Support channels and business hours", "Support is open Monday to Saturday, 9:00 to 19:00 IST. " * 2]),
             (4, ["More text about channels that continues on the next page, long enough to keep.",
                  "2.1 Messages outside business hours", "Messages received outside business hours get a reply."])]
    cs = chunk(pages)
    assert cs[0]["section"].startswith("2. Support channels") and cs[0]["page"] == 3
    assert cs[1]["section"].startswith("2. Support channels") and cs[1]["page"] == 4   # section carries over pages
    assert cs[2]["section"].startswith("2.1")


def test_policy_scoring():
    case = {"type": "policy", "expected": {"must_include": [["2"], ["8"]], "page": 6}}
    assert score_answer(case, "Keep them between 2 and 8 °C (SOP p. 6).")[0]
    assert not score_answer(case, "Keep them cold.")[0]
    assert cites_page("as stated (SOP p. 6)", 6) and cites_page("see page 6", 6) and not cites_page("p. 16", 6)


# ---- search against the indexed manual

@pytest.fixture
def indexed(monkeypatch):
    db.open_pool()
    try:
        if not db.fetch_one("SELECT to_regclass('sop_chunks') AS t")["t"]:
            pytest.skip("SOP not indexed: run scripts/index_sop.py")
        rag.reload()
        yield
    finally:
        rag.reload()
        db.close_pool()


def test_every_expected_page_really_holds_the_answer(indexed):
    """Test the tester: each case's source phrase must be on the page we expect."""
    for c in RAG_CASES:
        pages = {ch["page"] for ch in rag.chunks() if c["expected"]["source_phrase"].lower() in ch["content"].lower()}
        assert pages == {c["expected"]["page"]}, c["id"]


def test_keyword_search_finds_exact_terms(indexed):
    top = rag.search("cash on delivery maximum order value", k=1, mode="keyword")[0]
    assert top["page"] == 15 and "25,000" in top["text"]


def test_vector_search_uses_embeddings(indexed, monkeypatch):
    target = next(c for c in rag.chunks() if "48 hours of delivery" in c["content"])
    monkeypatch.setattr(rag, "embed_query", lambda q: target["embedding"])
    assert rag.search("anything", k=1, mode="vector")[0]["page"] == target["page"]


def test_agent_tool_and_endpoint(indexed, monkeypatch):
    target = next(c for c in rag.chunks() if "restocking fee of 5%" in c["content"])
    monkeypatch.setattr(rag, "embed_query", lambda q: target["embedding"])
    out = json.loads(agent.run_tool("search_sop", {"query": "fee for cancelling after dispatch"}))
    assert out["results"][0]["page"] == 15
    with TestClient(app) as c:
        r = c.get("/sop/search", params={"q": "cancelled after dispatch fee", "mode": "hybrid", "k": 2})
        assert r.status_code == 200 and r.json()[0]["page"] == 15
        assert c.get("/sop/search", params={"q": "x", "mode": "magic"}).status_code == 422
