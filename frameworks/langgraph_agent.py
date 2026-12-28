"""
The MediLogix agent rebuilt with LangGraph: same model, same tools, same prompt, as a graph.

    python -m frameworks.langgraph_agent "What is the status of order ML-100002?"
    python -m frameworks.langgraph_agent              # interactive: remembers the conversation
    python -m frameworks.langgraph_agent --draw       # write the graph as a Mermaid diagram

Compare it with app/agent.py, the loop you wrote by hand. The pieces map one to one:

    app/agent.py (by hand)              this file (LangGraph)
    ----------------------------------  -----------------------------------------------
    TOOLS list + TOOL_FUNCTIONS         the same tools, wrapped as LangChain tools
    chat() with httpx                   ChatOllama(...).bind_tools(tools)
    for _ in range(MAX_STEPS): ...      a graph: agent -> tools -> agent ... -> END
    if not calls: return answer         a conditional edge (route_after_agent)
    (nothing)                           a checkpointer: memory between questions
    (nothing)                           interrupt(): pause for a human, resume later

What the framework adds: state that is saved after every step (so a run can pause and resume, and a
conversation is remembered), a standard way to stop for human approval, and a picture of the flow.
What it costs: more concepts to learn, more packages, and errors that are harder to trace.
"""

import argparse
import json
import sys
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt

from app import agent as hand_agent      # the hand-written agent: we reuse its prompt, tools and guards

NEEDS_APPROVAL = {"draft_reply"}         # tools that pause for a human first


class State(MessagesState):
    """What the graph remembers: the messages, plus a log of tool calls in the same shape as app/agent.py."""
    steps: list


# ---------------------------------------------------------------- tools
# The same tools, descriptions and guards as the hand-written agent. run_tool() does the work, so the
# read-only SQL check, the masked ticket view and the error handling are identical in both agents.

def make_tool(spec: dict) -> StructuredTool:
    fn = spec["function"]
    return StructuredTool(name=fn["name"], description=fn["description"], args_schema=fn["parameters"],
                          func=lambda **kwargs: hand_agent.run_tool(fn["name"], kwargs))


TOOLS = [make_tool(spec) for spec in hand_agent.TOOLS]


def default_model():
    from langchain_ollama import ChatOllama
    return ChatOllama(model=hand_agent.MODEL, base_url=hand_agent.OLLAMA_URL, temperature=0)


# ---------------------------------------------------------------- nodes

def make_agent_node(model):
    llm = model.bind_tools(TOOLS)

    def agent_node(state: State):
        messages = [SystemMessage(hand_agent.SYSTEM_PROMPT)] + state["messages"]
        try:
            reply = llm.invoke(messages)
        except Exception as e:  # Ollama not running or model not pulled: same messages as the hand-written agent
            text = str(e)
            if "connect" in text.lower() or "refused" in text.lower():
                raise RuntimeError(f"Can't reach Ollama at {hand_agent.OLLAMA_URL}. Is the Ollama app running?")
            if "not found" in text.lower():
                raise RuntimeError(f"Model '{hand_agent.MODEL}' not found. Run: ollama pull {hand_agent.MODEL}")
            raise
        return {"messages": [reply]}
    return agent_node


def approval_node(state: State):
    """Pause the graph and ask a human. The run stops here until someone resumes it with yes or no."""
    last = state["messages"][-1]
    pending = [c for c in last.tool_calls if c["name"] in NEEDS_APPROVAL]
    decision = interrupt({"question": "Allow the agent to run this?",
                          "calls": [{"tool": c["name"], "arguments": c["args"]} for c in pending]})
    if str(decision).strip().lower() in ("y", "yes", "approve", "approved"):
        return Command(goto="tools")
    # Rejected: tell the model, and don't run any of the tool calls in this step
    refusals = [ToolMessage(content=json.dumps({"error": "A human declined this action. Do not retry it."}),
                            tool_call_id=c["id"], name=c["name"]) for c in last.tool_calls]
    steps = [{"tool": c["name"], "arguments": c["args"], "result_preview": "declined by a human"}
             for c in last.tool_calls]
    return Command(goto="agent", update={"messages": refusals, "steps": state.get("steps", []) + steps})


def tools_node(state: State):
    last = state["messages"][-1]
    results, steps = [], list(state.get("steps", []))
    for call in last.tool_calls:
        text = hand_agent.run_tool(call["name"], call["args"])
        results.append(ToolMessage(content=text, tool_call_id=call["id"], name=call["name"]))
        steps.append({"tool": call["name"], "arguments": call["args"], "result_preview": text[:300]})
    return {"messages": results, "steps": steps}


def route_after_agent(state: State):
    last = state["messages"][-1]
    if not getattr(last, "tool_calls", None):
        return END
    if any(c["name"] in NEEDS_APPROVAL for c in last.tool_calls):
        return "approval"
    return "tools"


# ---------------------------------------------------------------- the graph

def build_graph(model=None, checkpointer=None):
    g = StateGraph(State)
    g.add_node("agent", make_agent_node(model or default_model()))
    g.add_node("tools", tools_node)
    g.add_node("approval", approval_node, destinations=("tools", "agent"))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_after_agent, ["tools", "approval", END])
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def _config(thread_id):
    # Each agent step is two graph steps (agent, tools), so this matches MAX_STEPS in the hand-written agent.
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 2 * hand_agent.MAX_STEPS + 1}


def _result(graph, config, before_steps=0):
    state = graph.get_state(config)
    pending = [i.value for t in state.tasks for i in t.interrupts]
    steps = state.values.get("steps", [])[before_steps:]
    if pending:
        return {"answer": None, "steps": steps, "needs_approval": pending[0]}
    last = state.values["messages"][-1]
    return {"answer": (last.content or "").strip() if isinstance(last, AIMessage) else "", "steps": steps}


def ask(question: str, graph=None, thread_id: str | None = None, approve: bool | None = True) -> dict:
    """Same shape as app.agent.ask: {"answer", "steps"}, so the existing evals can score this agent too.

    approve=True approves drafts automatically (as the hand-written agent does: a draft is only saved for review),
    approve=False declines them, approve=None stops and returns {"needs_approval": ...} for a human to decide."""
    from langgraph.errors import GraphRecursionError
    graph = graph or build_graph()
    config = _config(thread_id or str(uuid.uuid4()))
    before = len((graph.get_state(config).values or {}).get("steps", []))
    try:
        graph.invoke({"messages": [HumanMessage(question)]}, config)
        result = _result(graph, config, before)
        while "needs_approval" in result and approve is not None:
            graph.invoke(Command(resume="yes" if approve else "no"), config)
            result = _result(graph, config, before)
    except GraphRecursionError:
        steps = (graph.get_state(config).values or {}).get("steps", [])[before:]
        return {"answer": "I couldn't finish within the step limit. Try a more specific question.", "steps": steps}
    return result


def resume(graph, thread_id: str, decision: str) -> dict:
    """Continue a paused run with a human's decision ("yes" or "no")."""
    config = _config(thread_id)
    graph.invoke(Command(resume=decision), config)
    return _result(graph, config)


# ---------------------------------------------------------------- command line

def interactive():
    graph = build_graph()
    thread = str(uuid.uuid4())     # one thread = one conversation: follow-up questions see earlier ones
    print(f"MediLogix LangGraph agent ({hand_agent.MODEL}). Ask follow-up questions; type 'new' to start over, "
          "'exit' to quit.")
    while (q := input("\n> ").strip()).lower() not in ("exit", "quit"):
        if q.lower() == "new":
            thread = str(uuid.uuid4())
            print("(new conversation)")
            continue
        if not q:
            continue
        seen = len((graph.get_state(_config(thread)).values or {}).get("steps", []))
        out = ask(q, graph=graph, thread_id=thread, approve=None)
        while "needs_approval" in out:
            for c in out["needs_approval"]["calls"]:
                print(f"  ? The agent wants to run {c['tool']}({json.dumps(c['arguments'])})")
            out = resume(graph, thread, input("  Allow? (yes/no) ").strip() or "no")
            out["steps"] = out["steps"][seen:]
        for s in out["steps"]:
            print(f"  -> {s['tool']}({json.dumps(s['arguments'], ensure_ascii=False)})\n     {s['result_preview'][:200]}")
        print("\n" + (out["answer"] or ""))


def draw(path="frameworks/agent_graph.md"):
    class _NoModel:            # drawing doesn't call the model, so don't require Ollama
        def bind_tools(self, tools):
            return self
    mermaid = build_graph(model=_NoModel()).get_graph().draw_mermaid()
    with open(path, "w", encoding="utf-8") as f:
        f.write("# The MediLogix LangGraph agent\n\nPaste into https://mermaid.live or view on GitHub.\n\n"
                "```mermaid\n" + mermaid + "```\n")
    print(mermaid)
    print(f"Saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--draw", action="store_true", help="write the graph as a Mermaid diagram")
    args = ap.parse_args()
    if args.draw:
        draw()
        sys.exit()
    from app import db
    db.open_pool()
    try:
        if args.question:
            out = ask(" ".join(args.question))
            for s in out["steps"]:
                print(f"  -> {s['tool']}({json.dumps(s['arguments'], ensure_ascii=False)})")
            print("\n" + out["answer"])
        else:
            interactive()
    except RuntimeError as e:
        print(f"\nStopped: {e}")
    finally:
        db.close_pool()
