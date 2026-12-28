"""
A small LLM agent that answers questions about MediLogix orders and tickets using the database.

It runs on a local model through Ollama, so there is no API key and no data leaves the laptop.

    ollama pull qwen2.5:0.5b
    python -m app.agent "What is the status of order ML-100002?"
    python -m app.agent            # interactive mode

How it works (the "agent loop"):
  1. Send the question, plus a list of tools the model may call, to the model.
  2. If the model asks for a tool, run it against Postgres and send back the result.
  3. Repeat until the model answers in plain text, or we hit MAX_STEPS.
"""

import json
import os
import re
import sys

import httpx
from dotenv import load_dotenv
from fastapi import HTTPException

from app import db

load_dotenv()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b")
MAX_STEPS = 6
MAX_TOOL_RESULT_CHARS = 4000   # small models get confused by huge tool results

SYSTEM_PROMPT = """You are an assistant for MediLogix's customer support team. You answer questions
about orders and customers using the tools provided. MediLogix is a pharmaceutical distributor in India.

Rules:
- Always use a tool to get facts. Never invent order details, numbers or names.
- If a tool returns nothing or an error, say so plainly.
- Order status 'unknown' means status code 7, which nobody at MediLogix can explain. Say that, don't guess.
- Order IDs may be written as 123456, ML-123456 or #123456. They are the same order.
- Amounts are in Indian rupees (INR). Times are in IST.
- Keep answers short and specific, suitable for a support agent.

Database (Postgres), for the run_sql tool:
- orders(order_id int, customer_id text, ordered_at timestamp, dispatched_at timestamp,
         status_code int, status text, amount_inr numeric, warehouse text, remark text)
  status is one of: placed, shipped, delivered, cancelled, unknown
  warehouse codes: BHW01 Bhiwandi, NGP02 Nagpur, DEL03 Delhi, BLR04 Bengaluru, KOL05 Kolkata
- customers(customer_id text, name text, type text, city text, gstin text,
            contact_phone text, contact_email text, onboarded_on date)
  type is one of: pharmacy, hospital, clinic, distributor
- tickets_for_agent(ticket_id text, created_at timestamptz, channel text, customer_id text, order_id int,
         category text, status text, subject text, body text, first_response_at timestamptz,
         resolved_at timestamptz, mentions_patient boolean)
  category is one of: shipment_status, delivery_delay, refund, damaged_goods, wrong_item, invoice, complaint, other
  status is one of: open, pending, resolved, closed
  Ticket IDs look like 1000123 (2024) or TKT-001234 (2025). Phone numbers and emails in body are masked.
- About 2% of orders have a customer_id with no matching customer. Use LEFT JOIN.
Prefer the specific tools; use run_sql only when none of them fits.
For questions about MediLogix rules and procedures (refunds, cold chain, damaged goods, wrong items, delivery times,
escalation, invoices, privacy, controlled medicines, cancellations, payment), use search_sop and answer only from what
it returns. Cite the page like this: (SOP p. 12). If passages disagree, the Appendix C amendments and newer versions
apply; archived bulletins no longer apply.
To draft a reply to a customer, use draft_reply. It saves a draft for a human to review; nothing is sent."""

# Tool descriptions the model sees. Good descriptions matter more than clever code.
TOOLS = [
    {"type": "function", "function": {
        "name": "get_order",
        "description": "Get one order with its status, dates, amount, warehouse and customer.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string", "description": "Order ID, e.g. 123456 or ML-123456"}},
            "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "list_orders",
        "description": "List orders, newest first, with optional filters. Returns the total count and up to 'limit' orders.",
        "parameters": {"type": "object", "properties": {
            "status": {"type": "string", "enum": ["placed", "shipped", "delivered", "cancelled", "unknown"]},
            "customer_id": {"type": "string", "description": "e.g. C00123"},
            "from_date": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
            "to_date": {"type": "string", "description": "YYYY-MM-DD, inclusive"},
            "limit": {"type": "integer", "description": "Max orders to return, default 10"}}}}},
    {"type": "function", "function": {
        "name": "get_customer",
        "description": "Get one customer's details and their total number of orders.",
        "parameters": {"type": "object", "properties": {
            "customer_id": {"type": "string", "description": "e.g. C00123"}},
            "required": ["customer_id"]}}},
    {"type": "function", "function": {
        "name": "orders_by_status",
        "description": "Count of orders and total value in INR for each status, across all orders.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_ticket",
        "description": "Get one support ticket with its linked order and customer.",
        "parameters": {"type": "object", "properties": {
            "ticket_id": {"type": "string", "description": "e.g. TKT-001234 or 1000123"}},
            "required": ["ticket_id"]}}},
    {"type": "function", "function": {
        "name": "search_tickets",
        "description": "List support tickets, newest first, with optional filters. Returns the total and up to 'limit' tickets.",
        "parameters": {"type": "object", "properties": {
            "category": {"type": "string", "enum": ["shipment_status", "delivery_delay", "refund", "damaged_goods",
                                                    "wrong_item", "invoice", "complaint", "other"]},
            "status": {"type": "string", "enum": ["open", "pending", "resolved", "closed"]},
            "customer_id": {"type": "string", "description": "e.g. C00123"},
            "order_id": {"type": "string", "description": "e.g. 123456 or ML-123456"},
            "limit": {"type": "integer", "description": "Max tickets to return, default 5"}}}}},
    {"type": "function", "function": {
        "name": "draft_reply",
        "description": "Write a reply draft for a ticket and save it for a human to review. Does not send anything.",
        "parameters": {"type": "object", "properties": {
            "ticket_id": {"type": "string", "description": "e.g. TKT-001234 or 1000123"}},
            "required": ["ticket_id"]}}},
    {"type": "function", "function": {
        "name": "search_sop",
        "description": "Search MediLogix's customer support procedures manual (SOP). Returns the most relevant "
                       "passages with their page numbers.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to look up, e.g. 'refund window' or 'cold chain excursion'"}},
            "required": ["query"]}}},

    {"type": "function", "function": {
        "name": "run_sql",
        "description": "Run one read-only SQL SELECT query against orders, customers and tickets_for_agent. "
                       "Use only when no other tool fits. Returns at most 50 rows.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "A single PostgreSQL SELECT statement"}},
            "required": ["query"]}}},
]


# ---------------------------------------------------------------- tool implementations
# The specific tools reuse the API's own functions, so the agent and the API always agree.

def _get_order(order_id: str):
    from app.main import get_order
    return get_order(str(order_id))


def _list_orders(status=None, customer_id=None, from_date=None, to_date=None, limit=10):
    from datetime import date
    from app.main import list_orders
    return list_orders(
        status=status, customer_id=customer_id,
        from_date=date.fromisoformat(from_date) if from_date else None,
        to_date=date.fromisoformat(to_date) if to_date else None,
        limit=min(int(limit or 10), 50), offset=0,
    )


def _get_customer(customer_id: str):
    from app.main import get_customer
    return get_customer(customer_id)


def _orders_by_status():
    from app.main import orders_by_status
    return orders_by_status()


def _get_ticket(ticket_id: str):
    from app.main import get_ticket
    return get_ticket(str(ticket_id))


def _search_tickets(category=None, status=None, customer_id=None, order_id=None, limit=5):
    from app.main import list_tickets
    return list_tickets(category=category, status=status, customer_id=customer_id,
                        order_id=str(order_id) if order_id else None,
                        limit=min(int(limit or 5), 20), offset=0)


def _draft_reply(ticket_id: str):
    from app.drafts import create_draft
    d = create_draft(str(ticket_id))
    return {"draft_id": d["draft_id"], "status": d["status"], "review_flags": d["review_flags"],
            "draft_text": d["draft_text"], "note": "Saved for human review. Nothing was sent."}

def _search_sop(query: str):
    from app.rag import search
    return {"results": search(query, k=4)}


# Tables the model must never read directly: raw ticket text has personal data.
PRIVATE_TABLES = re.compile(r"\b(tickets|tickets_quarantine|ticket_drafts)\b", re.IGNORECASE)

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|copy|call|do|vacuum|set|reset)\b",
    re.IGNORECASE)


def check_sql(query: str) -> str:
    """Reject anything that isn't a single SELECT. This is one layer of defence, not the only one."""
    q = query.strip().rstrip(";").strip()
    if ";" in q:
        raise ValueError("Only one statement is allowed.")
    if not re.match(r"^(select|with)\b", q, re.IGNORECASE):
        raise ValueError("Only SELECT queries are allowed.")
    if FORBIDDEN.search(q):
        raise ValueError("The query contains a keyword that isn't allowed.")
    if PRIVATE_TABLES.search(q):
        raise ValueError("Use the tickets_for_agent view; raw ticket tables aren't available.")
    return q


def _run_sql(query: str):
    q = check_sql(query)
    with db._pool.connection() as conn:
        with conn.transaction():
            # Second and third layers: the transaction itself is read-only, and slow queries are cut off.
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute("SET LOCAL statement_timeout = '5s'")
            rows = conn.execute(f"SELECT * FROM ({q}) AS agent_query LIMIT 50").fetchall()
    return {"row_count": len(rows), "rows": rows}


TOOL_FUNCTIONS = {
    "get_order": _get_order,
    "list_orders": _list_orders,
    "get_customer": _get_customer,
    "orders_by_status": _orders_by_status,
    "get_ticket": _get_ticket,
    "search_tickets": _search_tickets,
    "draft_reply": _draft_reply,
    "run_sql": _run_sql,
    "search_sop": _search_sop,
}


def run_tool(name: str, args) -> str:
    """Run a tool and return its result as text. Errors go back to the model as text, so it can recover."""
    if isinstance(args, str):           # some models send arguments as a JSON string
        args = json.loads(args or "{}")
    fn = TOOL_FUNCTIONS.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool '{name}'"})
    try:
        result = fn(**(args or {}))
    except HTTPException as e:
        result = {"error": e.detail}
    except Exception as e:  # bad arguments, SQL errors, rejected queries
        result = {"error": f"{type(e).__name__}: {e}"}
    text = json.dumps(result, default=str, ensure_ascii=False)
    if len(text) > MAX_TOOL_RESULT_CHARS:
        text = text[:MAX_TOOL_RESULT_CHARS] + '... [truncated: ask for fewer rows]'
    return text


# ---------------------------------------------------------------- the agent loop

def chat(messages: list[dict]) -> dict:
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=180, json={
            "model": MODEL, "messages": messages, "tools": TOOLS, "stream": False,
            "options": {"temperature": 0},
        })
    except httpx.ConnectError:
        raise RuntimeError(f"Can't reach Ollama at {OLLAMA_URL}. Is the Ollama app running?")
    if r.status_code == 404:
        raise RuntimeError(f"Model '{MODEL}' not found. Run: ollama pull {MODEL}")
    r.raise_for_status()
    return r.json()["message"]


def complete(messages: list[dict]) -> str:
    """One model call with no tools, for writing text such as reply drafts."""
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=180, json={
            "model": MODEL, "messages": messages, "stream": False, "options": {"temperature": 0.3},
        })
    except httpx.ConnectError:
        raise RuntimeError(f"Can't reach Ollama at {OLLAMA_URL}. Is the Ollama app running?")
    if r.status_code == 404:
        raise RuntimeError(f"Model '{MODEL}' not found. Run: ollama pull {MODEL}")
    r.raise_for_status()
    return r.json()["message"].get("content", "").strip()


def ask(question: str, verbose: bool = False) -> dict:
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    steps = []
    for _ in range(MAX_STEPS):
        msg = chat(messages)
        messages.append(msg)
        print(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            return {"answer": msg.get("content", "").strip(), "steps": steps}
        for call in calls:
            name = call["function"]["name"]
            args = call["function"].get("arguments", {})
            result = run_tool(name, args)
            steps.append({"tool": name, "arguments": args, "result_preview": result[:300]})
            if verbose:
                print(f"  -> {name}({json.dumps(args, ensure_ascii=False)})")
                print(f"     {result[:200]}")
            messages.append({"role": "tool", "content": result, "tool_name": name})
    return {"answer": "I couldn't finish within the step limit. Try a more specific question.", "steps": steps}


if __name__ == "__main__":
    db.open_pool()
    try:
        if len(sys.argv) > 1:
            out = ask(" ".join(sys.argv[1:]), verbose=True)
            print("\n" + out["answer"])
        else:
            print(f"MediLogix agent ({MODEL}). Type a question, or 'exit'.")
            while (q := input("\n> ").strip()).lower() not in ("exit", "quit"):
                if q:
                    print("\n" + ask(q, verbose=True)["answer"])
    finally:
        db.close_pool()
