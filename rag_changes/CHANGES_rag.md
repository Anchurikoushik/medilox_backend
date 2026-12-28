# Changes: RAG over the SOP manual

These steps add SOP search (RAG) to the backend you already have (the version with evals).

| What | Change |
| --- | --- |
| `requirements.txt` | Add `pypdf` |
| `.env` | Add the embedding model setting |
| `app/agent.py` | Prompt rule, one new tool and its function (4 small edits) |
| `app/main.py` | One new endpoint |
| `evals/scorers.py`, `evals/run_evals.py` | **Replace both** with the versions in `rag_addon.zip` (shared today with evals, now extended for policy questions) |
| `app/rag.py`, `scripts/index_sop.py`, `evals/rag_cases.json`, `evals/run_retrieval.py`, `tests/test_rag.py` | **New files** from `rag_addon.zip` |
| `sop_manual.pdf` | **New:** the procedures manual. It's also in the updated learner data kit. |

---

## 1. Install pypdf

Add this line to `requirements.txt`:

```
pypdf>=4.0
```

Then run `python -m pip install pypdf`. It's pure Python, so Windows won't block it.

## 2. `.env`

Add:

```
OLLAMA_EMBED_MODEL=all-minilm
```

Then download the embedding model (about 46 MB): `ollama pull all-minilm`

## 3. `app/agent.py`

**3a. Prompt rule.** In `SYSTEM_PROMPT`, insert these lines **directly above** the line that starts `To draft a reply to a customer`:

```
For questions about MediLogix rules and procedures (refunds, cold chain, damaged goods, wrong items, delivery times,
escalation, invoices, privacy, controlled medicines, cancellations, payment), use search_sop and answer only from what
it returns. Cite the page like this: (SOP p. 12). If passages disagree, the Appendix C amendments and newer versions
apply; archived bulletins no longer apply.
```

**3b. Tool definition.** In the `TOOLS` list, insert this entry **directly above** the `run_sql` entry:

```python
    {"type": "function", "function": {
        "name": "search_sop",
        "description": "Search MediLogix's customer support procedures manual (SOP). Returns the most relevant "
                       "passages with their page numbers.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look up, e.g. 'refund window' or 'cold chain excursion'"}},
            "required": ["query"]}}},
```

**3c. Tool function.** Insert this **directly above** the comment `# Tables the model must never read directly`:

```python
def _search_sop(query: str):
    from app.rag import search
    return {"results": search(query, k=4)}
```

**3d.** In the `TOOL_FUNCTIONS` dictionary, add this line before `"run_sql"`:

```python
    "search_sop": _search_sop,
```

## 4. `app/main.py`

Insert this block **directly above** the line `# ---------------------------------------------------------------- LLM agent`:

```python
# ---------------------------------------------------------------- SOP search (RAG)

@app.get("/sop/search")
def sop_search(q: str, k: int = Query(4, ge=1, le=10),
               mode: str = Query("hybrid", description="vector, keyword or hybrid")):
    """Search the support procedures manual. Try the three modes on the same question and compare."""
    from app.rag import search
    try:
        return search(q, k=k, mode=mode)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
```

## 5. Add and replace files

Unzip `rag_addon.zip` and copy everything into the backend folder, replacing `evals/scorers.py` and `evals/run_evals.py`:

```
medilogix-backend/
  app/rag.py                (new)
  scripts/index_sop.py      (new)
  evals/rag_cases.json      (new)
  evals/run_retrieval.py    (new)
  evals/scorers.py          (replaced)
  evals/run_evals.py        (replaced)
  tests/test_rag.py         (new)
```

## 6. Index the manual and check

1. `python scripts/index_sop.py --pdf "C:\path\to\sop_manual.pdf"` should print about 55 chunks.
2. `pytest`: 63 tests should pass. The RAG tests fake the embeddings, so they don't need Ollama, but they do need the manual indexed.
3. Restart the API and try `GET /sop/search?q=refund window` on `/docs`.
4. `python -m evals.run_retrieval`, then `python -m evals.run_evals --only rag`
