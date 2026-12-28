"""MediLogix backend: orders and customers API on top of Postgres.

Run:  uvicorn app.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

import re
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from app.db import close_pool, fetch_all, fetch_one, open_pool


@asynccontextmanager
async def lifespan(app: FastAPI):
    open_pool()
    yield
    close_pool()


app = FastAPI(title="MediLogix Backend", version="0.1.0", lifespan=lifespan)

ORDER_COLUMNS = """
    o.order_id, o.status, o.status_code, o.ordered_at, o.dispatched_at,
    o.amount_inr, o.warehouse, o.remark,
    o.customer_id, c.name AS customer_name, c.city AS customer_city
"""


def normalise_order_id(raw: str) -> int:
    """Tickets say 'ML-123456', '#123456' or '123456'. The database stores 123456."""
    m = re.fullmatch(r"\s*(?:ML-|#)?(\d{6})\s*", raw, flags=re.IGNORECASE)
    if not m:
        raise HTTPException(status_code=422, detail=f"'{raw}' is not a valid order ID")
    return int(m.group(1))


@app.get("/health")
def health():
    row = fetch_one("SELECT count(*) AS orders FROM legacy_orders")
    return {"ok": True, "orders_in_db": row["orders"]}


@app.get("/orders/{order_id}")
def get_order(order_id: str):
    oid = normalise_order_id(order_id)
    # LEFT JOIN: about 2% of orders point to a customer that doesn't exist.
    # An inner JOIN would make those orders silently disappear.
    row = fetch_one(
        f"SELECT {ORDER_COLUMNS} FROM orders o "
        "LEFT JOIN customers c ON c.customer_id = o.customer_id "
        "WHERE o.order_id = %(oid)s",
        {"oid": oid},
    )
    if not row:
        raise HTTPException(status_code=404, detail=f"Order {oid} not found")
    return row


@app.get("/sop/search")
def sop_search(q: str, k: int = Query(4, ge=1, le=10),
               mode: str = Query("hybrid", description="vector, keyword or hybrid")):
    """Search the support procedures manual. Try the three modes on the same question and compare."""
    from app.rag import search
    try:
        return search(q, k=k, mode=mode)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

@app.get("/orders")
def list_orders(
    status: str | None = Query(None, description="placed, shipped, delivered, cancelled or unknown"),
    customer_id: str | None = None,
    from_date: date | None = None,
    to_date: date | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    # Build the WHERE clause from parameters only. Never paste user input into SQL text.
    filters, params = [], {"limit": limit, "offset": offset}
    if status:
        filters.append("o.status = %(status)s")
        params["status"] = status
    if customer_id:
        filters.append("o.customer_id = %(customer_id)s")
        params["customer_id"] = customer_id
    if from_date:
        filters.append("o.ordered_at >= %(from_date)s")
        params["from_date"] = from_date
    if to_date:
        filters.append("o.ordered_at < %(to_date)s::date + 1")
        params["to_date"] = to_date
    where = ("WHERE " + " AND ".join(filters)) if filters else ""

    total = fetch_one(f"SELECT count(*) AS n FROM orders o {where}", params)["n"]
    rows = fetch_all(
        f"SELECT {ORDER_COLUMNS} FROM orders o "
        f"LEFT JOIN customers c ON c.customer_id = o.customer_id {where} "
        "ORDER BY o.ordered_at DESC LIMIT %(limit)s OFFSET %(offset)s",
        params,
    )
    return {"total": total, "limit": limit, "offset": offset, "items": rows}


@app.get("/customers/{customer_id}")
def get_customer(customer_id: str):
    row = fetch_one(
        "SELECT c.*, "
        "  (SELECT count(*) FROM orders o WHERE o.customer_id = c.customer_id) AS order_count "
        "FROM customers c WHERE c.customer_id = %(cid)s",
        {"cid": customer_id},
    )
    if not row:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found")
    return row


@app.get("/customers/{customer_id}/orders")
def customer_orders(customer_id: str, limit: int = Query(20, ge=1, le=200)):
    return fetch_all(
        f"SELECT {ORDER_COLUMNS} FROM orders o "
        "LEFT JOIN customers c ON c.customer_id = o.customer_id "
        "WHERE o.customer_id = %(cid)s ORDER BY o.ordered_at DESC LIMIT %(limit)s",
        {"cid": customer_id, "limit": limit},
    )


@app.get("/stats/orders-by-status")
def orders_by_status():
    return fetch_all(
        "SELECT status, status_code, count(*) AS orders, round(sum(amount_inr)) AS value_inr "
        "FROM orders GROUP BY status, status_code ORDER BY orders DESC"
    )


@app.get("/stats/data-quality")
def data_quality():
    """The problems a client should hear about, as numbers."""
    return fetch_one("""
        SELECT
          (SELECT count(*) FROM orders) AS total_orders,
          (SELECT count(*) FROM orders o
             WHERE NOT EXISTS (SELECT 1 FROM customers c WHERE c.customer_id = o.customer_id))
             AS orders_with_unknown_customer,
          (SELECT count(*) FROM orders WHERE status = 'unknown') AS orders_with_unexplained_status,
          (SELECT count(*) FROM orders
             WHERE status IN ('shipped', 'delivered') AND dispatched_at IS NULL)
             AS shipped_without_dispatch_date
    """)


# ---------------------------------------------------------------- tickets
# Loaded by scripts/load_tickets.py. The API returns body_masked, never the raw body.

TICKET_COLUMNS = """
    t.ticket_id, t.created_at, t.channel, t.category, t.status, t.subject,
    t.body_masked AS body, t.first_response_at, t.resolved_at,
    t.order_id, t.order_id_source, t.customer_id, t.mentions_patient, t.data_flags
"""


@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: str):
    """A ticket with its order and customer: what a support agent needs on one screen."""
    t = fetch_one(f"SELECT {TICKET_COLUMNS} FROM tickets t WHERE t.ticket_id = %(tid)s",
                  {"tid": ticket_id.strip()})
    if not t:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    order = None
    if t["order_id"]:
        order = fetch_one(
            f"SELECT {ORDER_COLUMNS} FROM orders o "
            "LEFT JOIN customers c ON c.customer_id = o.customer_id WHERE o.order_id = %(oid)s",
            {"oid": t["order_id"]})
    customer = fetch_one("SELECT customer_id, name, type, city FROM customers WHERE customer_id = %(cid)s",
                         {"cid": t["customer_id"]}) if t["customer_id"] else None
    return {"ticket": t, "order": order, "customer": customer}


@app.get("/tickets")
def list_tickets(
    category: str | None = Query(None, description="shipment_status, delivery_delay, refund, damaged_goods, "
                                                   "wrong_item, invoice, complaint or other"),
    status: str | None = Query(None, description="open, pending, resolved or closed"),
    customer_id: str | None = None,
    order_id: str | None = None,
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    filters, params = [], {"limit": limit, "offset": offset}
    if category:
        filters.append("t.category = %(category)s"); params["category"] = category
    if status:
        filters.append("t.status = %(status)s"); params["status"] = status
    if customer_id:
        filters.append("t.customer_id = %(customer_id)s"); params["customer_id"] = customer_id
    if order_id:
        filters.append("t.order_id = %(order_id)s"); params["order_id"] = normalise_order_id(order_id)
    where = ("WHERE " + " AND ".join(filters)) if filters else ""
    total = fetch_one(f"SELECT count(*) AS n FROM tickets t {where}", params)["n"]
    rows = fetch_all(f"SELECT {TICKET_COLUMNS} FROM tickets t {where} "
                     "ORDER BY t.created_at DESC LIMIT %(limit)s OFFSET %(offset)s", params)
    return {"total": total, "limit": limit, "offset": offset, "items": rows}


@app.get("/stats/support-times")
def support_times():
    """First response and time to close, by year. Impossible first-response times were nulled by the loader."""
    return fetch_all("""
        SELECT extract(year FROM created_at AT TIME ZONE 'Asia/Kolkata')::int AS year,
               count(*) AS tickets,
               round(avg(extract(epoch FROM first_response_at - created_at)) / 3600, 1) AS avg_first_response_hours,
               round((percentile_cont(0.5) WITHIN GROUP (
                   ORDER BY extract(epoch FROM first_response_at - created_at)) / 3600)::numeric, 1)
                   AS median_first_response_hours,
               round(avg(extract(epoch FROM resolved_at - created_at)) FILTER (
                   WHERE status IN ('resolved', 'closed')) / 3600, 1) AS avg_hours_to_close
        FROM tickets GROUP BY 1 ORDER BY 1
    """)


# ---------------------------------------------------------------- reply drafts (human approval)

class Review(BaseModel):
    reviewer: str
    final_text: str | None = None   # approve: edited text, or leave empty to approve the draft as written
    note: str | None = None         # reject: why


@app.post("/tickets/{ticket_id}/draft")
def draft_for_ticket(ticket_id: str):
    """Ask the local model for a reply draft. Saved with status 'draft'; nothing is sent."""
    from app.drafts import create_draft
    try:
        return create_draft(ticket_id)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/drafts")
def drafts(status: str | None = Query("draft", description="draft, approved or rejected; empty for all"),
           limit: int = Query(20, ge=1, le=200)):
    from app.drafts import list_drafts
    return list_drafts(status or None, limit)


@app.get("/drafts/{draft_id}")
def draft(draft_id: int):
    from app.drafts import get_draft
    return get_draft(draft_id)


@app.post("/drafts/{draft_id}/approve")
def approve_draft(draft_id: int, body: Review):
    from app.drafts import review
    return review(draft_id, "approved", body.reviewer, body.final_text, body.note)


@app.post("/drafts/{draft_id}/reject")
def reject_draft(draft_id: int, body: Review):
    from app.drafts import review
    return review(draft_id, "rejected", body.reviewer, None, body.note)


# ---------------------------------------------------------------- LLM agent


class Question(BaseModel):
    question: str


@app.post("/agent/ask")
def agent_ask(body: Question):
    """Ask the local LLM agent a question about orders and customers."""
    from app.agent import ask   # imported here to avoid a circular import

    try:
        return ask(body.question)
    except RuntimeError as e:   # Ollama not running, or model not pulled
        raise HTTPException(status_code=503, detail=str(e))
