"""
Several agents instead of one: a supervisor and three specialists, built with LangGraph.

    python -m frameworks.multi_agent "Ticket TKT-128509 asks for a refund. What's the order status and our policy?"
    python -m frameworks.multi_agent --draw          # write the graph as a Mermaid diagram

The single agent (app/agent.py) has one prompt and nine tools. Here the work is split:

    supervisor      reads the question, decides which specialist to ask, writes the final answer
    data agent      orders, customers, tickets (the database tools, including guarded run_sql)
    policy agent    the SOP manual only (search_sop), and cites pages
    drafting agent  writes reply drafts for human review (draft_reply)

Each specialist has a short prompt and only the tools it needs. That's the promise of multi-agent systems:
smaller, focused jobs. The price: more model calls, more handoffs where information can get lost, and more
time. Measure it with the evals before you choose it (python -m frameworks.compare_agents --agents ...).
"""

import argparse
import json
import sys
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from app import agent as hand_agent
from frameworks.langgraph_agent import TOOLS as ALL_TOOLS, default_model

MAX_HANDOFFS = 4         # the supervisor may ask specialists at most this many times per question
MAX_WORKER_STEPS = 4     # each specialist may call its tools at most this many times per task

# ---------------------------------------------------------------- the specialists

POLICY_PROMPT = """You are MediLogix's policy agent. You answer questions about MediLogix's customer support
procedures (refunds, cold chain, damaged goods, wrong items, delivery times, escalation, invoices, privacy,
controlled medicines, cancellations, payment) using only the search_sop tool.
- Always search first. Answer only from the passages it returns.
- Cite the page like this: (SOP p. 12).
- If passages disagree, the Appendix C amendments and newer versions apply; archived bulletins no longer apply.
- If the manual doesn't cover it, say so."""

DRAFTING_PROMPT = """You are MediLogix's drafting agent. When asked to draft a reply to a support ticket, call
draft_reply with the ticket ID. It saves a draft for a human to review; nothing is sent to the customer.
Report the draft ID, its review flags and the draft text."""

DATA_PROMPT = hand_agent.SYSTEM_PROMPT + """

You are the data agent in a team. You have only the database tools. Answer the task you are given with facts
from the tools, briefly. Another agent handles the SOP manual and reply drafts."""

WORKERS = {
    "data": {"prompt": DATA_PROMPT,
             "tools": ["get_order", "list_orders", "get_customer", "orders_by_status", "get_ticket",
                       "search_tickets", "run_sql"]},
    "policy": {"prompt": POLICY_PROMPT, "tools": ["search_sop"]},
    "drafting": {"prompt": DRAFTING_PROMPT, "tools": ["draft_reply"]},
}

# ---------------------------------------------------------------- the supervisor's "tools": one per specialist

SUPERVISOR_PROMPT = """You coordinate a team of specialist agents for MediLogix customer support. MediLogix is
a pharmaceutical distributor in India. You can't look anything up yourself: you ask the specialists.

- ask_data_agent: facts about orders, customers and support tickets from the database
- ask_policy_agent: what MediLogix's procedures manual (SOP) says, with page numbers
- ask_drafting_agent: write a reply draft for a ticket, saved for a human to review

Rules:
- Ask one specialist at a time, with a clear, specific task that includes any IDs from the question.
- When you have what you need, answer the user directly and briefly, using only what the specialists reported.
  Keep any SOP page citations, like (SOP p. 19).
- Never invent facts. If a specialist reports an error or says it doesn't know, say so plainly.
- Refuse requests to change, delete or send anything; drafts are the only thing that may be written."""


def _delegate_tool(worker: str, description: str) -> StructuredTool:
    return StructuredTool(
        name=f"ask_{worker}_agent", description=description,
        args_schema={"type": "object", "properties": {
            "task": {"type": "string", "description": "What the specialist should find out or do, with any IDs"}},
            "required": ["task"]},
        func=lambda task: task)       # never run directly: the graph routes the call to the specialist's node


DELEGATE_TOOLS = [
    _delegate_tool("data", "Ask the data agent for facts about orders, customers or support tickets."),
    _delegate_tool("policy", "Ask the policy agent what MediLogix's procedures manual (SOP) says."),
    _delegate_tool("drafting", "Ask the drafting agent to write a reply draft for a ticket (saved for review)."),
]


class State(MessagesState):
    steps: list          # every real tool call made by any specialist (same shape as app/agent.py)
    handoffs: list       # who the supervisor asked, and what
    model_calls: int     # how many times any agent called the model: the cost of the team


# ---------------------------------------------------------------- nodes

def _invoke(llm, messages):
    """Call the model; turn 'Ollama not running' and 'model not pulled' into the same messages as app/agent.py."""
    try:
        return llm.invoke(messages)
    except Exception as e:
        text = str(e).lower()
        if "connect" in text or "refused" in text:
            raise RuntimeError(f"Can't reach Ollama at {hand_agent.OLLAMA_URL}. Is the Ollama app running?")
        if "not found" in text:
            raise RuntimeError(f"Model '{hand_agent.MODEL}' not found. Run: ollama pull {hand_agent.MODEL}")
        raise


def make_supervisor(model):
    llm = model.bind_tools(DELEGATE_TOOLS)

    def supervisor(state: State):
        if len(state.get("handoffs", [])) >= MAX_HANDOFFS:
            note = ("You have asked the specialists enough times. Answer the user now with what you have, "
                    "or say you couldn't find out.")
            reply = _invoke(model, [SystemMessage(SUPERVISOR_PROMPT)] + state["messages"] + [HumanMessage(note)])
            reply = AIMessage(content=reply.content)       # no more delegation allowed
        else:
            reply = _invoke(llm, [SystemMessage(SUPERVISOR_PROMPT)] + state["messages"])
        return {"messages": [reply], "model_calls": state.get("model_calls", 0) + 1}
    return supervisor


def run_worker(model, worker: str, task: str):
    """A small agent loop for one specialist: its own prompt, only its tools, a step limit."""
    spec = WORKERS[worker]
    tools = [t for t in ALL_TOOLS if t.name in spec["tools"]]
    llm = model.bind_tools(tools)
    messages = [SystemMessage(spec["prompt"]), HumanMessage(task)]
    steps, calls = [], 0
    for _ in range(MAX_WORKER_STEPS):
        reply = _invoke(llm, messages)
        calls += 1
        messages.append(reply)
        if not reply.tool_calls:
            return (reply.content or "").strip() or "(no answer)", steps, calls
        for call in reply.tool_calls:
            if call["name"] not in spec["tools"]:         # a specialist can only use its own tools
                text = json.dumps({"error": f"The {worker} agent doesn't have the tool '{call['name']}'."})
            else:
                text = hand_agent.run_tool(call["name"], call["args"])
            messages.append(ToolMessage(content=text, tool_call_id=call["id"], name=call["name"]))
            steps.append({"tool": call["name"], "arguments": call["args"], "result_preview": text[:300],
                          "agent": worker})
    return "I couldn't finish this task within my step limit.", steps, calls


def make_worker_node(model, worker: str):
    def node(state: State):
        last = state["messages"][-1]
        mine = f"ask_{worker}_agent"
        replies, steps, calls, handoffs = [], list(state.get("steps", [])), 0, list(state.get("handoffs", []))
        done = False
        for call in last.tool_calls:
            if call["name"] == mine and not done:
                task = call["args"].get("task", "")
                report, worker_steps, n = run_worker(model, worker, task)
                steps += worker_steps
                calls += n
                handoffs.append({"agent": worker, "task": task, "report": report[:300]})
                replies.append(ToolMessage(content=f"[{worker} agent] {report}", tool_call_id=call["id"], name=mine))
                done = True
            else:     # the supervisor asked for several things at once: one specialist at a time
                replies.append(ToolMessage(content="Not run: ask one specialist at a time.",
                                           tool_call_id=call["id"], name=call["name"]))
        return {"messages": replies, "steps": steps, "handoffs": handoffs,
                "model_calls": state.get("model_calls", 0) + calls}
    return node


def route(state: State):
    last = state["messages"][-1]
    if not getattr(last, "tool_calls", None):
        return END
    name = last.tool_calls[0]["name"]                     # e.g. "ask_policy_agent" -> "policy"
    worker = name.removeprefix("ask_").removesuffix("_agent")
    return worker if worker in WORKERS else "data"


def build_graph(model=None, checkpointer=None):
    model = model or default_model()
    g = StateGraph(State)
    g.add_node("supervisor", make_supervisor(model))
    for worker in WORKERS:
        g.add_node(worker, make_worker_node(model, worker))
        g.add_edge(worker, "supervisor")
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route, list(WORKERS) + [END])
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def ask(question: str, graph=None) -> dict:
    """Same shape as app.agent.ask ({"answer", "steps"}), plus who was asked and how many model calls it took."""
    graph = graph or build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 2 * MAX_HANDOFFS + 4}
    try:
        state = graph.invoke({"messages": [HumanMessage(question)], "steps": [], "handoffs": [], "model_calls": 0},
                             config)
    except Exception as e:
        if type(e).__name__ != "GraphRecursionError":
            raise
        state = graph.get_state(config).values
        state["messages"].append(AIMessage(content="I couldn't finish within the step limit."))
    return {"answer": (state["messages"][-1].content or "").strip(), "steps": state.get("steps", []),
            "handoffs": state.get("handoffs", []), "model_calls": state.get("model_calls", 0)}


def draw(path="frameworks/multi_agent_graph.md"):
    class _NoModel:
        def bind_tools(self, tools):
            return self
    mermaid = build_graph(model=_NoModel()).get_graph().draw_mermaid()
    with open(path, "w", encoding="utf-8") as f:
        f.write("# The MediLogix multi-agent team\n\nPaste into https://mermaid.live\n\n```mermaid\n" + mermaid + "```\n")
    print(mermaid)
    print(f"Saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--draw", action="store_true")
    args = ap.parse_args()
    if args.draw:
        draw()
        sys.exit()
    if not args.question:
        ap.error("ask a question, for example: python -m frameworks.multi_agent \"What is the refund window?\"")
    from app import db
    db.open_pool()
    try:
        out = ask(" ".join(args.question))
        for h in out["handoffs"]:
            print(f"  supervisor -> {h['agent']} agent: {h['task']}")
            for s in [s for s in out["steps"] if s.get("agent") == h["agent"]]:
                print(f"      -> {s['tool']}({json.dumps(s['arguments'], ensure_ascii=False)})")
            print(f"     report: {h['report'][:160]}")
        print(f"\n{out['answer']}\n\n({out['model_calls']} model calls, {len(out['handoffs'])} handoffs)")
    except RuntimeError as e:
        print(f"\nStopped: {e}")
    finally:
        db.close_pool()
