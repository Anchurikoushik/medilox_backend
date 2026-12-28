# Changes: evals

These steps add evals to the backend you already have (the version with ticket tools and reply drafts).

| What | Change |
| --- | --- |
| `app/drafts.py` | Split `create_draft()` in two, so evals can write drafts without saving them |
| `evals/` | **New folder**, from `evals_addon.zip` |
| `tests/test_evals.py` | **New file**, from `evals_addon.zip` |

No new libraries to install.

---

## 1. `app/drafts.py`

Replace the whole `create_draft()` function with these two functions:

```python
def generate_draft(ticket_id: str) -> dict:
    """Write a draft without saving it. Used by create_draft and by the evals."""
    from app.main import get_ticket          # reuse the API's lookup: masked text only
    data = get_ticket(ticket_id)
    ticket, order, customer = data["ticket"], data["order"], data["customer"]

    messages = [
        {"role": "system", "content": DRAFT_PROMPT},
        {"role": "user", "content": "Facts:\n" + json.dumps(facts_for(ticket, order, customer), default=str, indent=1)
                                    + "\n\nCustomer's message:\n" + ticket["body"]},
    ]
    text, output_flags = check_draft(agent.complete(messages))
    return {"ticket": ticket, "order": order, "text": text,
            "flags": review_flags(ticket, order) + output_flags}


def create_draft(ticket_id: str) -> dict:
    g = generate_draft(ticket_id)
    return fetch_one(
        "INSERT INTO ticket_drafts (ticket_id, draft_text, model, review_flags) "
        "VALUES (%(tid)s, %(text)s, %(model)s, %(flags)s) RETURNING *",
        {"tid": g["ticket"]["ticket_id"], "text": g["text"], "model": agent.MODEL, "flags": g["flags"]}
    )
```

Nothing else in the file changes. The API behaves exactly as before.

## 2. Add the new files

Unzip `evals_addon.zip`. Then:

- Copy the `evals` folder into the backend's root folder, next to `app` and `scripts`.
- Copy `tests/test_evals.py` into the backend's `tests` folder.

The result:

```
medilogix-backend/
  app/
  evals/
    __init__.py
    build_cases.py
    cases.json
    compare.py
    run_evals.py
    scorers.py
    results/
  scripts/
  tests/
    test_evals.py   (new)
```

## 3. Check it works

1. Run `pytest`: 57 tests should pass. The eval tests use fake agents, so they don't need Ollama.
2. Make sure Ollama is running, then do a quick run:

```
python -m evals.run_evals --only agent --limit 5
```

3. Run everything on both models and compare:

```
python -m evals.run_evals --model qwen2.5:0.5b
python -m evals.run_evals --model qwen2.5:1.5b
python -m evals.compare evals/results/<the 0.5b file>.json evals/results/<the 1.5b file>.json
```

A full run is 68 cases. On a laptop without a GPU, expect a few minutes with 0.5b and longer with bigger models. Use `--limit` while practising.

**Note:** `cases.json` is already built and matches the data kit. If you reload data with a different seed, rebuild it with `python -m evals.build_cases`.
