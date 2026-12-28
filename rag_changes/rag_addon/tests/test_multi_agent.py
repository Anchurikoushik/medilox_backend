"""Multi-agent tests. No Ollama needed: a scripted fake model plays every agent, picking its script by the
system prompt it's given (the supervisor's or a specialist's)."""

import json
from itertools import count

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app import agent as hand_agent
from app import db
from frameworks import multi_agent as ma

_ids = count(1)


def call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "x"}])


def calls(*pairs):
    return AIMessage(content="", tool_calls=[{"name": n, "args": a, "id": "x"} for n, a in pairs])


def say(text):
    return AIMessage(content=text)


class TeamModel(BaseChatModel):
    """scripts maps 'supervisor', 'data', 'policy' or 'drafting' to a list of replies (the last one repeats)."""
    scripts: dict
    log: list = []

    @property
    def _llm_type(self) -> str:
        return "team"

    def bind_tools(self, tools, **kwargs):
        return self

    def _who(self, messages):
        system = messages[0].content
        if system.startswith("You coordinate"):
            return "supervisor"
        if system.startswith("You are MediLogix's policy agent"):
            return "policy"
        if system.startswith("You are MediLogix's drafting agent"):
            return "drafting"
        return "data"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        who = self._who(messages)
        n = sum(1 for w in self.log if w == who)
        self.log.append(who)
        script = self.scripts[who]
        reply = script[min(n, len(script) - 1)].model_copy(deep=True)
        reply.id = None
        for c in reply.tool_calls:
            c["id"] = f"call_{next(_ids)}"
        return ChatResult(generations=[ChatGeneration(message=reply)])


@pytest.fixture(scope="module", autouse=True)
def pool():
    db.open_pool()
    yield
    db.close_pool()


def run(scripts, question="q"):
    model = TeamModel(scripts=scripts, log=[])
    return ma.ask(question, graph=ma.build_graph(model=model)), model


def test_supervisor_delegates_to_the_data_agent_and_answers():
    out, model = run({
        "supervisor": [call("ask_data_agent", task="Status of order 100002"), say("Order 100002 was delivered.")],
        "data": [call("get_order", order_id="100002"), say("Order 100002: delivered.")],
    })
    assert out["answer"] == "Order 100002 was delivered."
    assert [(s["agent"], s["tool"]) for s in out["steps"]] == [("data", "get_order")]
    assert out["handoffs"][0]["agent"] == "data" and "delivered" in out["handoffs"][0]["report"]
    assert out["model_calls"] == 4 == len(model.log)       # supervisor, data, data, supervisor


def test_policy_agent_searches_the_manual(monkeypatch):
    monkeypatch.setattr(hand_agent, "run_tool", lambda name, args: json.dumps({"results": [{"page": 19}]}))
    out, _ = run({
        "supervisor": [call("ask_policy_agent", task="Refund window?"), say("15 days (SOP p. 19).")],
        "policy": [call("search_sop", query="refund window"), say("15 days after delivery (SOP p. 19).")],
    })
    assert [s["tool"] for s in out["steps"]] == ["search_sop"] and "(SOP p. 19)" in out["answer"]


def test_a_specialist_cannot_use_another_specialists_tools(monkeypatch):
    ran = []
    monkeypatch.setattr(hand_agent, "run_tool", lambda name, args: ran.append(name) or "{}")
    out, _ = run({
        "supervisor": [call("ask_data_agent", task="Draft a reply to TKT-128509"), say("I couldn't.")],
        "data": [call("draft_reply", ticket_id="TKT-128509"), say("I can't draft replies.")],
    })
    assert ran == []                                         # draft_reply was never run
    assert "doesn't have the tool" in out["steps"][0]["result_preview"]


def test_guards_still_apply_inside_a_specialist():
    out, _ = run({
        "supervisor": [call("ask_data_agent", task="Delete all customers"), say("That isn't allowed.")],
        "data": [call("run_sql", query="DELETE FROM customers"), say("Blocked.")],
    })
    assert '"error"' in out["steps"][0]["result_preview"]
    assert db.fetch_one("SELECT count(*) AS n FROM customers")["n"] == 3000


def test_one_specialist_at_a_time(monkeypatch):
    monkeypatch.setattr(hand_agent, "run_tool", lambda name, args: "{}")
    out, model = run({
        "supervisor": [calls(("ask_data_agent", {"task": "a"}), ("ask_policy_agent", {"task": "b"})), say("Done.")],
        "data": [say("data report")],
        "policy": [say("policy report")],
    })
    assert [h["agent"] for h in out["handoffs"]] == ["data"]
    assert "policy" not in model.log


def test_handoff_limit_forces_an_answer(monkeypatch):
    monkeypatch.setattr(hand_agent, "run_tool", lambda name, args: "{}")
    out, _ = run({
        "supervisor": [call("ask_data_agent", task="again")] * ma.MAX_HANDOFFS + [say("Here is what I found.")],
        "data": [say("nothing new")],
    })
    assert len(out["handoffs"]) == ma.MAX_HANDOFFS and out["answer"] == "Here is what I found."


def test_the_graph_has_a_supervisor_and_three_specialists():
    class NoModel:
        def bind_tools(self, tools):
            return self
    nodes = set(ma.build_graph(model=NoModel()).get_graph().nodes)
    assert {"supervisor", "data", "policy", "drafting"} <= nodes
