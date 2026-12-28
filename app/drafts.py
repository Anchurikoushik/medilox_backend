"""
Reply drafts: the LLM writes, a human decides.

This is a fixed workflow, not an agent: the code fetches the ticket, its order and customer,
then asks the model for one thing, a draft. Fewer decisions for the model means fewer mistakes,
which matters a lot with a small local model.

Every draft is saved with status 'draft'. A support agent approves (optionally editing) or rejects it.
Nothing in this app sends anything to a customer.
"""

import json
import re

from fastapi import HTTPException

from app import agent
from app.db import fetch_all, fetch_one

DRAFT_PROMPT = """You write reply drafts for MediLogix customer support agents. MediLogix is a pharmaceutical
distributor in India; customers are pharmacies, hospitals and clinics. A human reviews every draft before it is sent.

Rules:
- Use only the facts provided. Never invent order details, dates, amounts or tracking information.
- Reply in the same language the customer used: English, Hindi, or Hinglish (Hindi written in English letters).
- Never promise a refund, replacement, credit or delivery date. Say the team will check and confirm.
- If there is no linked order, politely ask for the order number.
- If the order status is 'unknown', say the team is checking the order and will update them.
- Be polite and brief: at most 120 words. Address the customer by their business name if given.
- End with: MediLogix Support
- Output only the reply text, nothing else."""

PHONE = re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?\d{10}(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PROMISE = re.compile(
    r"\b(will be (refunded|credited|replaced|delivered)|refund (has been|is) (processed|approved)|"
    r"guarantee|by tomorrow|within \d+ (hours|days))\b", re.IGNORECASE)


def review_flags(ticket: dict, order: dict | None) -> list[str]:
    """Reasons a human must look carefully. Computed by code, not by the model."""
    flags = []
    if ticket["mentions_patient"]:
        flags.append("mentions_patient")
    if ticket["category"] == "complaint":
        flags.append("complaint_escalate")
    if ticket["category"] in ("refund", "damaged_goods", "wrong_item"):
        flags.append("money_or_replacement_decision")
    if ticket["order_id"] is None:
        flags.append("no_order_linked")
    elif order is None:
        flags.append("order_not_found")
    elif order["status"] == "unknown":
        flags.append("order_status_unknown")
    return flags


def check_draft(text: str) -> tuple[str, list[str]]:
    """Guardrails on the model's output, also in code."""
    flags = []
    masked = EMAIL.sub("[EMAIL]", PHONE.sub("[PHONE]", text))
    if masked != text:
        flags.append("draft_contained_contact_details")
    if PROMISE.search(masked):
        flags.append("draft_may_promise_something")
    if not masked.strip():
        flags.append("empty_draft")
    return masked, flags


def facts_for(ticket: dict, order: dict | None, customer: dict | None) -> dict:
    facts = {
        "ticket": {k: ticket[k] for k in ("ticket_id", "category", "status", "subject", "created_at")},
        "customer": {"name": customer["name"], "city": customer["city"]} if customer else None,
        "order": None,
    }
    if order:
        facts["order"] = {k: order[k] for k in ("order_id", "status", "ordered_at", "dispatched_at", "warehouse")}
    return facts


def generate_draft(ticket_id: str) -> dict:
    """Write a draft without saving it. Used by create_draft and by the evals."""
    from app.main import get_ticket          # reuse the API's lookup: masked text only
    data = get_ticket(ticket_id)
    ticket, order, customer = data["ticket"], data["order"], data["customer"]

    messages = [
        {"role": "system", "content": DRAFT_PROMPT},
        {"role": "user", "content": "Facts:\n" + json.dumps(facts_for(ticket, order, customer), default=str, indent=1)
                                    + "\n\nCustomer's message:\n" + ticket["body"]},
    ]
    text, output_flags = check_draft(agent.complete(messages))
    return {"ticket": ticket, "order": order, "text": text,
            "flags": review_flags(ticket, order) + output_flags}


def create_draft(ticket_id: str) -> dict:
    g = generate_draft(ticket_id)
    return fetch_one(
        "INSERT INTO ticket_drafts (ticket_id, draft_text, model, review_flags) "
        "VALUES (%(tid)s, %(text)s, %(model)s, %(flags)s) RETURNING *",
        {"tid": g["ticket"]["ticket_id"], "text": g["text"], "model": agent.MODEL, "flags": g["flags"]}
    )

def get_draft(draft_id: int) -> dict:
    d = fetch_one("SELECT * FROM ticket_drafts WHERE draft_id = %(id)s", {"id": draft_id})
    if not d:
        raise HTTPException(status_code=404, detail=f"Draft {draft_id} not found")
    return d


def list_drafts(status: str | None, limit: int) -> list[dict]:
    where = "WHERE status = %(status)s" if status else ""
    return fetch_all(f"SELECT * FROM ticket_drafts {where} ORDER BY created_at DESC LIMIT %(limit)s",
                     {"status": status, "limit": limit})


def review(draft_id: int, decision: str, reviewer: str, final_text: str | None, note: str | None) -> dict:
    d = get_draft(draft_id)
    if d["status"] != "draft":
        raise HTTPException(status_code=409, detail=f"Draft {draft_id} was already {d['status']}")
    if decision == "approved":
        final_text = (final_text or d["draft_text"]).strip()
    return fetch_one(
        "UPDATE ticket_drafts SET status = %(decision)s, reviewer = %(reviewer)s, final_text = %(final)s, "
        "review_note = %(note)s, reviewed_at = now() WHERE draft_id = %(id)s RETURNING *",
        {"decision": decision, "reviewer": reviewer, "final": final_text if decision == "approved" else None,
         "note": note, "id": draft_id}
    )
