"""MCP server tests: an in-process MCP client talks to the server, no subprocess needed."""

import asyncio
import json

import pytest
from mcp import Client

from app import agent
from mcp_server.server import mcp


def data(result):
    """Tools returning a plain dict send JSON text; typed tools also send structured content."""
    return result.structured_content or json.loads(result.content[0].text)


def run(coro):
    return asyncio.run(coro)


async def with_client(fn):
    async with Client(mcp) as client:
        return await fn(client)


def test_tools_resources_and_prompts_are_listed():
    async def check(c):
        tools = {t.name: t for t in (await c.list_tools()).tools}
        resources = [str(r.uri) for r in (await c.list_resources()).resources]
        prompts = [p.name for p in (await c.list_prompts()).prompts]
        return tools, resources, prompts
    tools, resources, prompts = run(with_client(check))
    assert {"get_order", "get_ticket", "search_tickets", "get_customer", "search_sop", "support_stats",
            "draft_reply"} <= set(tools)
    assert "run_sql" not in tools                       # least privilege: no raw SQL over MCP
    read_only = {n for n, t in tools.items() if t.annotations and t.annotations.read_only_hint}
    assert read_only == set(tools) - {"draft_reply"}
    assert resources == ["medilogix://data-dictionary"] and prompts == ["triage_ticket"]


def test_get_order_accepts_any_id_format():
    async def call(c):
        return await c.call_tool("get_order", {"order_id": "ML-100002"})
    r = run(with_client(call))
    assert not r.is_error and data(r)["order_id"] == 100002


def test_errors_reach_the_model_as_readable_messages():
    async def call(c):
        return await c.call_tool("get_order", {"order_id": "999999"}), await c.call_tool("get_order", {"order_id": "abc"})
    missing, bad = run(with_client(call))
    assert missing.is_error and "not found" in missing.content[0].text
    assert bad.is_error and "not a valid order ID" in bad.content[0].text


def test_ticket_text_is_masked():
    async def call(c):
        found = await c.call_tool("search_tickets", {"category": "refund", "limit": 50})
        return data(found)
    found = run(with_client(call))
    import re
    assert found["total"] > 0 and not any(re.search(r"@\w+\.|\d{10}", t["body"]) for t in found["items"])


def test_resource_and_prompt():
    async def call(c):
        res = await c.read_resource("medilogix://data-dictionary")
        prompt = await c.get_prompt("triage_ticket", {"ticket_id": "TKT-128509"})
        return res, prompt
    res, prompt = run(with_client(call))
    assert "code 7" in res.contents[0].text
    assert "TKT-128509" in prompt.messages[0].content.text


def test_draft_reply_saves_a_draft_and_sends_nothing(monkeypatch):
    monkeypatch.setattr(agent, "complete", lambda m: "We are checking your order. MediLogix Support")
    async def call(c):
        t = data(await c.call_tool("search_tickets", {"category": "complaint", "limit": 1}))
        return await c.call_tool("draft_reply", {"ticket_id": t["items"][0]["ticket_id"]})
    r = run(with_client(call))
    assert not r.is_error and data(r)["status"] == "draft"
    assert "complaint_escalate" in data(r)["review_flags"]


def test_customer_contact_details_are_not_exposed():
    async def call(c):
        return data(await c.call_tool("get_customer", {"customer_id": "C00410"}))
    cust = run(with_client(call))
    assert cust["name"] and "contact_phone" not in cust and "contact_email" not in cust
