"""
Run the same evals on several versions of the MediLogix agent and compare them side by side.

    python -m frameworks.compare_agents --per-area 2                       # hand-written vs LangGraph, quick
    python -m frameworks.compare_agents --per-area 2 --agents hand multi   # single agent vs the multi-agent team
    python -m frameworks.compare_agents --per-area 2 --agents hand langgraph multi
    python -m frameworks.compare_agents --only all                         # every agent and RAG case (slow)

Agents:
  hand       app/agent.py, the loop written by hand
  langgraph  frameworks/langgraph_agent.py, the same agent as a LangGraph graph
  multi      frameworks/multi_agent.py, a supervisor with data, policy and drafting agents

All of them use the same model and the same tools, so differences come from how the work is organised.
Besides the score, look at model calls per question: that's what each answer costs in time (and in money,
with a paid model).
"""

import argparse
import json
import tempfile
import uuid
from collections import defaultdict
from pathlib import Path

from app import agent, db
from evals.run_evals import run

RESULTS = Path(__file__).resolve().parent.parent / "evals" / "results"
EVALS = RESULTS.parent
NAMES = {"hand": "hand-written", "langgraph": "LangGraph", "multi": "multi-agent"}


def sample_cases(per_area: int) -> Path:
    """Write a smaller copy of the eval cases with the first N cases of every area, for a quick comparison."""
    data = json.loads((EVALS / "cases.json").read_text(encoding="utf-8"))
    rag = json.loads((EVALS / "rag_cases.json").read_text(encoding="utf-8"))
    seen = defaultdict(int)
    picked = []
    for c in data["agent_cases"]:
        if seen[c["type"]] < per_area:
            picked.append(c)
            seen[c["type"]] += 1
    folder = Path(tempfile.mkdtemp(prefix="medilogix_evals_"))
    (folder / "cases.json").write_text(json.dumps({"agent_cases": picked, "draft_cases": []}), encoding="utf-8")
    (folder / "rag_cases.json").write_text(json.dumps({"rag_cases": rag["rag_cases"][:per_area]}), encoding="utf-8")
    return folder / "cases.json"


def make_ask(name: str, model_calls: list):
    """An ask function for each agent that also records how many times it called the model."""
    if name == "hand":
        def ask(q):
            real_chat, count = agent.chat, [0]

            def counted(messages):
                count[0] += 1
                return real_chat(messages)
            agent.chat = counted
            try:
                return agent.ask(q)
            finally:
                agent.chat = real_chat
                model_calls.append(count[0])
        return ask
    if name == "langgraph":
        from frameworks import langgraph_agent
        graph = langgraph_agent.build_graph()

        def ask(q):
            thread = str(uuid.uuid4())
            try:
                return langgraph_agent.ask(q, graph=graph, thread_id=thread)
            finally:
                msgs = (graph.get_state({"configurable": {"thread_id": thread}}).values or {}).get("messages", [])
                model_calls.append(sum(1 for m in msgs if m.type == "ai"))
        return ask
    if name == "multi":
        from frameworks import multi_agent
        graph = multi_agent.build_graph()

        def ask(q):
            out = multi_agent.ask(q, graph=graph)
            model_calls.append(out["model_calls"])
            return out
        return ask
    raise ValueError(f"Unknown agent '{name}'")


def compare(agents=("hand", "langgraph"), limit=None, only="agent", per_area=None, log=print):
    cases = sample_cases(per_area) if per_area else EVALS / "cases.json"
    runs, calls = {}, {}
    for name in agents:
        calls[name] = []
        runs[name] = run(only=only, limit=limit, cases_path=cases, out_dir=RESULTS / name, log=log,
                         ask_fn=make_ask(name, calls[name]))
    areas = []
    for rep in runs.values():
        areas += [r["area"].split(" (")[0] for r in rep["summary"] if r["area"].split(" (")[0] not in areas]

    def cell(rep, area):
        r = next((x for x in rep["summary"] if x["area"].split(" (")[0] == area), None)
        return f"{r['passed']}/{r['cases']} ({r['avg_seconds']}s)" if r else "-"

    print(f"\n{'Area':<20}" + "".join(f"{NAMES[n]:>20}" for n in runs))
    for area in areas:
        print(f"{area:<20}" + "".join(f"{cell(rep, area):>20}" for rep in runs.values()))
    print()
    for name, rep in runs.items():
        res = rep["agent_results"]
        avg_calls = sum(calls[name]) / len(calls[name]) if calls[name] else 0
        print(f"{NAMES[name]:<14} {sum(r['passed'] for r in res)}/{len(res)} passed, "
              f"{sum(len(r['tools_called']) for r in res)} tool calls, {avg_calls:.1f} model calls per question")
    return runs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", choices=list(NAMES), default=["hand", "langgraph"])
    ap.add_argument("--per-area", type=int, help="only the first N cases of every area (quick)")
    ap.add_argument("--limit", type=int, help="only the first N cases overall")
    ap.add_argument("--only", choices=["agent", "rag", "all"], default="agent")
    args = ap.parse_args()
    db.open_pool()
    try:
        compare(agents=args.agents, limit=args.limit, only=args.only, per_area=args.per_area)
    except RuntimeError as e:
        print(f"\nStopped: {e}")
    finally:
        db.close_pool()
