"""
Retrieval eval: does search find the right page? No chat model needed, only embeddings.

    python -m evals.run_retrieval

For each SOP question, checks whether the page that holds the answer is the top result (hit@1)
or among the top 4 (hit@4), for each search mode. If retrieval misses, the agent can't answer well,
however good the model is: so check retrieval first.
"""

import json
from pathlib import Path

from app import db
from app.rag import search

CASES = Path(__file__).parent / "rag_cases.json"
OUTDATED_PAGES = {"policy-01": 7, "policy-02": 7, "policy-04": 17}   # Section 5 (2021) and the archived 2019 bulletin


def main(k=4):
    cases = json.loads(CASES.read_text(encoding="utf-8"))["rag_cases"]
    print(f"\n  {'Mode':<10}{'hit@1':>10}{'hit@' + str(k):>10}")
    detail = {}
    for mode in ("keyword", "vector", "hybrid"):
        h1 = hk = 0
        for c in cases:
            pages = [r["page"] for r in search(c["question"], k=k, mode=mode)]
            h1 += pages[0] == c["expected"]["page"]
            hk += c["expected"]["page"] in pages
            detail.setdefault(c["id"], {})[mode] = pages
        print(f"  {mode:<10}{f'{h1}/{len(cases)}':>10}{f'{hk}/{len(cases)}':>10}")

    print("\n  Questions with an outdated passage in the manual (which page comes first?)")
    for cid, old in OUTDATED_PAGES.items():
        c = next(x for x in cases if x["id"] == cid)
        pages = detail[cid]["hybrid"]
        first = next((p for p in pages if p in (old, c["expected"]["page"])), None)
        verdict = "current rule first" if first == c["expected"]["page"] else (
            "OUTDATED rule first" if first == old else "neither found")
        print(f"    {cid}: current p.{c['expected']['page']}, outdated p.{old}; hybrid returned {pages} -> {verdict}")


if __name__ == "__main__":
    db.open_pool()
    try:
        main()
    except RuntimeError as e:
        print(f"Stopped: {e}")
    finally:
        db.close_pool()
