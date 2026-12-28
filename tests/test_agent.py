"""Agent tests. These don't need Ollama: a fake model plays the LLM's part."""

import json

import pytest
from fastapi.testclient import TestClient

from app import agent
from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:   # starts the app, which opens the database pool
        yield c


# ---- the SQL guard

@pytest.mark.parametrize("bad", [
    "DELETE FROM orders",
    "SELECT 1; DROP TABLE customers",
    "UPDATE customers SET name = 'x'",
    "WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x",
    "COPY customers TO '/tmp/out.csv'",
])
def test_unsafe_sql_is_rejected(bad):
    with pytest.raises(ValueError):
        agent.check_sql(bad)


def test_safe_select_runs_and_is_capped(client):
    out = json.loads(agent.run_tool("run_sql", {"query": "SELECT order_id FROM orders"}))
    assert out["row_count"] == 50


def test_tool_errors_go_back_to_the_model_as_text(client):
    out = json.loads(agent.run_tool("get_order", {"order_id": "999999"}))
    assert "not found" in out["error"]
    out = json.loads(agent.run_tool("run_sql", {"query": "DROP TABLE orders"}))
    assert "error" in out


def test_arguments_sent_as_json_string_work(client):
    out = json.loads(agent.run_tool("get_order", '{"order_id": "ML-100002"}'))
    assert out["order_id"] == 100002


# ---- the full loop, with a fake model

def fake_model(script):
    """Returns a stand-in for agent.chat that replays a scripted conversation."""
    replies = iter(script)
    seen = []

    def chat(messages):
        seen.append(list(messages))
        return next(replies)
    chat.seen = seen
    return chat


def test_agent_loop_calls_tool_then_answers(client, monkeypatch):
    fake = fake_model([
        {"role": "assistant", "content": "",
         "tool_calls": [{"function": {"name": "get_order", "arguments": {"order_id": "ML-100002"}}}]},
        {"role": "assistant", "content": "Order 100002 was delivered."},
    ])
    monkeypatch.setattr(agent, "chat", fake)
    r = client.post("/agent/ask", json={"question": "Status of ML-100002?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Order 100002 was delivered."
    assert body["steps"][0]["tool"] == "get_order"
    # the model's second turn saw the real database result
    tool_msg = fake.seen[1][-1]
    assert tool_msg["role"] == "tool" and '"delivered"' in tool_msg["content"]


def test_agent_stops_after_max_steps(client, monkeypatch):
    looping = {"role": "assistant", "content": "",
               "tool_calls": [{"function": {"name": "orders_by_status", "arguments": {}}}]}
    monkeypatch.setattr(agent, "chat", fake_model([looping] * agent.MAX_STEPS))
    body = client.post("/agent/ask", json={"question": "loop forever"}).json()
    assert "step limit" in body["answer"]
    assert len(body["steps"]) == agent.MAX_STEPS


def test_ollama_not_running_gives_a_clear_error(client, monkeypatch):
    monkeypatch.setattr(agent, "OLLAMA_URL", "http://127.0.0.1:9")
    r = client.post("/agent/ask", json={"question": "hi"})
    assert r.status_code == 503
    assert "Ollama" in r.json()["detail"]
