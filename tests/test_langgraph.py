"""LangGraph agent tests. No Ollama needed: a scripted fake model plays the LLM's part."""

import json
from itertools import count

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app import agent as hand_agent
from app import db
from frameworks import langgraph_agent as lg

_ids = count(1)


class ScriptedModel(BaseChatModel):
    """Returns the scripted replies in order (the last one repeats), and records what it was sent."""
    replies: list
    seen: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        reply = self.replies[min(len(self.seen) - 1, len(self.replies) - 1)].model_copy(deep=True)
        reply.id = None                                   # a fresh message each time, as a real model sends
        for c in reply.tool_calls:
            c["id"] = f"call_{next(_ids)}"
        return ChatResult(generations=[ChatGeneration(message=reply)])


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}"}])


def answer(text):
    return AIMessage(content=text)


@pytest.fixture(scope="module", autouse=True)
def pool():
    db.open_pool()
    yield
    db.close_pool()


def test_tools_match_the_hand_written_agent():
    assert [t.name for t in lg.TOOLS] == [s["function"]["name"] for s in hand_agent.TOOLS]
    assert lg.TOOLS[0].description == hand_agent.TOOLS[0]["function"]["description"]


def test_tool_loop_answers_with_the_same_shape_as_the_hand_written_agent():
    model = ScriptedModel(replies=[call("get_order", order_id="ML-100002"), answer("Order 100002 was delivered.")])
    out = lg.ask("Status of ML-100002?", graph=lg.build_graph(model=model))
    assert out["answer"] == "Order 100002 was delivered."
    assert [s["tool"] for s in out["steps"]] == ["get_order"]
    assert '"order_id": 100002' in out["steps"][0]["result_preview"]
    # the tool result went back to the model before it answered
    assert any(m.type == "tool" for m in model.seen[1])


def test_guards_still_apply_through_the_graph():
    model = ScriptedModel(replies=[call("run_sql", query="DELETE FROM customers"), answer("I can't do that.")])
    out = lg.ask("Delete all customers", graph=lg.build_graph(model=model))
    assert "error" in out["steps"][0]["result_preview"]
    assert db.fetch_one("SELECT count(*) AS n FROM customers")["n"] == 3000


@pytest.fixture
def fake_tools(monkeypatch):
    ran = []
    monkeypatch.setattr(hand_agent, "run_tool", lambda name, args: ran.append(name) or json.dumps({"ok": name}))
    return ran


def test_draft_pauses_for_a_human_and_resumes_when_approved(fake_tools):
    graph = lg.build_graph(model=ScriptedModel(replies=[call("draft_reply", ticket_id="TKT-128509"),
                                                        answer("Draft saved for review.")]))
    out = lg.ask("Draft a reply to TKT-128509", graph=graph, thread_id="t1", approve=None)
    assert out["needs_approval"]["calls"] == [{"tool": "draft_reply", "arguments": {"ticket_id": "TKT-128509"}}]
    assert fake_tools == []                                  # nothing ran while paused
    out = lg.resume(graph, "t1", "yes")
    assert fake_tools == ["draft_reply"] and out["answer"] == "Draft saved for review."


def test_draft_declined_by_a_human_is_not_run(fake_tools):
    model = ScriptedModel(replies=[call("draft_reply", ticket_id="TKT-128509"), answer("OK, no draft.")])
    out = lg.ask("Draft a reply to TKT-128509", graph=lg.build_graph(model=model), approve=False)
    assert fake_tools == []
    assert out["steps"][0]["result_preview"] == "declined by a human"
    assert "declined" in model.seen[1][-1].content            # the model was told


def test_conversation_is_remembered_within_a_thread():
    model = ScriptedModel(replies=[answer("First answer."), answer("Second answer.")])
    graph = lg.build_graph(model=model)
    lg.ask("What is order 100002?", graph=graph, thread_id="chat")
    lg.ask("And who placed it?", graph=graph, thread_id="chat")
    second_call = [m.content for m in model.seen[1]]
    assert "What is order 100002?" in second_call and "First answer." in second_call


def test_separate_threads_do_not_share_memory():
    model = ScriptedModel(replies=[answer("A."), answer("B.")])
    graph = lg.build_graph(model=model)
    lg.ask("First question", graph=graph, thread_id="a")
    lg.ask("Second question", graph=graph, thread_id="b")
    assert "First question" not in [m.content for m in model.seen[1]]


def test_step_limit(fake_tools):
    out = lg.ask("Loop forever", graph=lg.build_graph(model=ScriptedModel(replies=[call("orders_by_status")])))
    assert "step limit" in out["answer"]
    assert len(out["steps"]) == hand_agent.MAX_STEPS
