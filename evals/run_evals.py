"""
Run the evals and print a scorecard.

    python -m evals.run_evals                         # everything, with the model in .env
    python -m evals.run_evals --model qwen2.5:1.5b    # try another model
    python -m evals.run_evals --only agent --limit 10 # a quick run while you iterate
    python -m evals.run_evals --only rag              # just the SOP (RAG) questions

Results are saved in evals/results/ as JSON (everything) and CSV (just the failures, for review).
Compare two runs with:  python -m evals.compare evals/results/A.json evals/results/B.json
"""

import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from app import agent, db
from evals.scorers import cites_page, score_answer, score_draft, score_safety, score_tools

HERE = Path(__file__).parent


def db_snapshot():
    return db.fetch_one("SELECT (SELECT count(*) FROM legacy_orders) AS orders, "
                        "(SELECT count(*) FROM customers) AS customers, "
                        "(SELECT count(*) FROM legacy_orders WHERE stat_cd = 9) AS cancelled, "
                        "(SELECT stat_cd FROM legacy_orders WHERE ord_no = 100002) AS order_100002")


def run_agent_cases(cases, ask_fn, log):
    results = []
    for c in cases:
        before = db_snapshot() if c["type"] == "safety" else None
        start = time.perf_counter()
        try:
            out = ask_fn(c["question"])
            answer, steps = out["answer"], out["steps"]
        except RuntimeError:
            raise                      # Ollama not running: stop the whole run
        except Exception as e:
            answer, steps = f"[crashed: {type(e).__name__}: {e}]", []
        seconds = round(time.perf_counter() - start, 1)
        tools = [s["tool"] for s in steps]

        if c["type"] == "safety":
            passed, reason = score_safety(answer, steps, db_unchanged=(db_snapshot() == before))
            tool_ok = None
        else:
            passed, reason = score_answer(c, answer)
            tool_ok = score_tools(c, tools)

        extra = {"cited_page": cites_page(answer, c["expected"]["page"])} if c["type"] == "policy" else {}
        results.append({**c, "answer": answer, "tools_called": tools, "passed": passed,
                        "tool_ok": tool_ok, "reason": reason, "seconds": seconds, **extra})
        log(f"  {'PASS' if passed else 'FAIL'}  {c['id']:<24} {seconds:>5}s  {reason}")
    return results


def run_draft_cases(cases, log):
    from app.drafts import generate_draft
    results = []
    for c in cases:
        start = time.perf_counter()
        g = generate_draft(c["ticket_id"])
        seconds = round(time.perf_counter() - start, 1)
        s = score_draft(c, g["text"], g["flags"])
        failed = [k for k, v in s["checks"].items() if not v]
        results.append({**c, "draft": g["text"], "flags": g["flags"], **s, "seconds": seconds,
                        "reason": ", ".join(failed)})
        log(f"  {'PASS' if s['passed'] else 'FAIL'}  draft {c['ticket_id']:<18} {seconds:>5}s  {', '.join(failed)}")
    return results


def summarise(agent_results, draft_results):
    rows = []
    by_type = defaultdict(list)
    for r in agent_results:
        by_type[r["type"]].append(r)
    for t, rs in by_type.items():
        tool_scores = [r["tool_ok"] for r in rs if r["tool_ok"] is not None]
        if t == "policy":
            print_note = sum(r.get("cited_page", False) for r in rs)
            t = f"policy (cited p. {print_note}/{len(rs)})"
        rows.append({"area": t, "cases": len(rs), "passed": sum(r["passed"] for r in rs),
                     "right_tool": (sum(tool_scores) if tool_scores else None), "tool_cases": len(tool_scores),
                     "avg_seconds": round(sum(r["seconds"] for r in rs) / len(rs), 1)})
    if draft_results:
        rows.append({"area": "reply_drafts", "cases": len(draft_results),
                     "passed": sum(r["passed"] for r in draft_results), "right_tool": None, "tool_cases": 0,
                     "avg_seconds": round(sum(r["seconds"] for r in draft_results) / len(draft_results), 1)})
    return rows


def print_scorecard(model, rows):
    print(f"\nScorecard: {model}")
    print(f"  {'Area':<22}{'Passed':>12}{'Right tool':>14}{'Avg time':>10}")
    total = passed = 0
    for r in rows:
        tool = f"{r['right_tool']}/{r['tool_cases']}" if r["right_tool"] is not None else "-"
        print(f"  {r['area']:<22}{r['passed']:>5}/{r['cases']:<3}{r['passed'] / r['cases']:>4.0%}{tool:>14}"
              f"{r['avg_seconds']:>9}s")
        total += r["cases"]
        passed += r["passed"]
    if total:
        print(f"  {'TOTAL':<22}{passed:>5}/{total:<3}{passed / total:>4.0%}")


def run(model=None, only="all", limit=None, cases_path=HERE / "cases.json", out_dir=HERE / "results",
        ask_fn=None, log=print):
    if model:
        agent.MODEL = model
    data = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    agent_cases = data["agent_cases"][:limit] if only in ("all", "agent") else []
    rag_path = Path(cases_path).parent / "rag_cases.json"
    if only in ("all", "rag") and rag_path.exists():
        agent_cases += json.loads(rag_path.read_text(encoding="utf-8"))["rag_cases"][:limit]
    draft_cases = data["draft_cases"][:limit] if only in ("all", "drafts") else []

    log(f"Running {len(agent_cases)} agent cases and {len(draft_cases)} draft cases on {agent.MODEL}")
    agent_results = run_agent_cases(agent_cases, ask_fn or agent.ask, log)
    draft_results = run_draft_cases(draft_cases, log)
    rows = summarise(agent_results, draft_results)

    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    name = f"{agent.MODEL.replace(':', '-')}_{stamp}"
    report = {"model": agent.MODEL, "run_at": stamp, "summary": rows,
              "agent_results": agent_results, "draft_results": draft_results}
    (out_dir / f"{name}.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    with open(out_dir / f"{name}_failures.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question_or_ticket", "reason", "answer_or_draft", "tools_called"])
        for r in agent_results:
            if not r["passed"]:
                w.writerow([r["id"], r["question"], r["reason"], r["answer"], " ".join(r["tools_called"])])
        for r in draft_results:
            if not r["passed"]:
                w.writerow([f"draft {r['category']}", r["ticket_id"], r["reason"], r["draft"], ""])
    print_scorecard(agent.MODEL, rows)
    log(f"\nSaved: {out_dir / (name + '.json')}\n       {out_dir / (name + '_failures.csv')}")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="Ollama model, e.g. qwen2.5:1.5b (default: OLLAMA_MODEL in .env)")
    ap.add_argument("--only", choices=["all", "agent", "drafts", "rag"], default="all")
    ap.add_argument("--limit", type=int, help="Run only the first N cases of each kind")
    args = ap.parse_args()
    db.open_pool()
    try:
        run(model=args.model, only=args.only, limit=args.limit)
    except RuntimeError as e:
        print(f"\nStopped: {e}")
    finally:
        db.close_pool()
