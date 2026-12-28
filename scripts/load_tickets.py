"""
Clean the two MediLogix ticket exports and load them into Postgres.

    python scripts/load_tickets.py --kit "C:/path/to/MediLogix_data_kit/data"

Pipeline: extract -> validate -> transform -> load -> report.
Every raw row ends up in exactly one place:
  - tickets             one clean row per real ticket
  - tickets_quarantine  rows we rejected, with the reason (nothing is silently dropped)
  - counted as an exact duplicate of a row already kept

Uses only the standard library plus psycopg, so it runs on locked-down laptops.
Safe to run again: it rebuilds both tables.
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import psycopg
from dotenv import load_dotenv

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/medilogix")

IST = timezone(timedelta(hours=5, minutes=30))
UTC = timezone.utc

# What we learned in profiling and on the call with Arjun:
#   tickets_2024.csv  old ticketing tool, timestamps in IST, customer column 'cust_id'
#   tickets_2025.csv  new tool (from 1 Jan 2025), timestamps in UTC, customer column 'customer_ref'
SOURCES = [
    {"file": "tickets_2024.csv", "tz": IST, "customer_col": "cust_id"},
    {"file": "tickets_2025.csv", "tz": UTC, "customer_col": "customer_ref"},
]

# ------------------------------------------------------------------ transform rules

TIME_FORMATS = ["%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%SZ", "%d/%m/%Y %I:%M %p", "%d/%m/%Y %H:%M"]


def parse_time(raw: str, tz) -> datetime | None:
    """Every format seen in profiling. Day-first dates are Indian style: 05/03 is 5 March."""
    raw = raw.strip()
    if not raw:
        return None
    if re.fullmatch(r"\d{10}", raw):                      # epoch seconds are always UTC
        return datetime.fromtimestamp(int(raw), tz=UTC)
    for fmt in TIME_FORMATS:
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=tz)
        except ValueError:
            continue
    raise ValueError(f"unrecognised timestamp '{raw}'")


# Agreed category map: raw spelling (lowercased, '-' and '_' as spaces) -> canonical category.
CATEGORY_MAP = {
    "shipment status": "shipment_status", "shpment status": "shipment_status",
    "where is my order": "shipment_status", "tracking": "shipment_status", "order status": "shipment_status",
    "delivery delay": "delivery_delay", "delay": "delivery_delay", "delayed delivery": "delivery_delay",
    "late delivery": "delivery_delay",
    "refund": "refund", "refund request": "refund", "refund req": "refund", "refunds": "refund",
    "money back": "refund",
    "damaged goods": "damaged_goods", "damaged": "damaged_goods", "damaged item": "damaged_goods",
    "breakage": "damaged_goods",
    "wrong item": "wrong_item", "incorrect item": "wrong_item", "wrong product": "wrong_item",
    "invoice": "invoice", "billing": "invoice", "invoice query": "invoice", "gst invoice": "invoice",
    "complaint": "complaint", "escalation": "complaint", "complain": "complaint",
    "other": "other", "misc": "other", "general": "other", "n/a": "other", "": "other",
}


def normalise_category(raw: str) -> str | None:
    key = re.sub(r"[-_]+", " ", raw).strip().lower()
    key = re.sub(r"\s+", " ", key)
    return CATEGORY_MAP.get(key)


STATUS_MAP = {"resolved": "resolved", "closed": "closed", "open": "open", "new": "open",
              "pending": "pending", "on hold": "pending"}

ORDER_IN_FIELD = re.compile(r"^(?:ML-|#)?(\d{6})$", re.IGNORECASE)
ORDER_IN_TEXT = re.compile(r"(?:ML-|#|\border(?: no\.)?\s|\bord\s)(\d{6})\b", re.IGNORECASE)


def find_order_id(field: str, body: str) -> tuple[int | None, str | None]:
    m = ORDER_IN_FIELD.match(field.strip())
    if m:
        return int(m.group(1)), "field"
    m = ORDER_IN_TEXT.search(body)
    if m:
        return int(m.group(1)), "body"
    return None, None


def repair_encoding(text: str) -> tuple[str, bool]:
    """Undo UTF-8 text that was wrongly decoded as Latin-1 (looks like 'à¤®à¥')."""
    if not re.search("[ÃÂà][\x80-\xbf]|à¤|â€", text):
        return text, False
    try:
        return text.encode("latin-1").decode("utf-8"), True
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text, False


PHONE = re.compile(r"(?<!\d)(?:\+91[\s-]?|0)?\d{10}(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PATIENT = re.compile(r"\bpatient\b", re.IGNORECASE)


def mask_pii(text: str) -> str:
    """Phones and emails are masked. Names can't be found reliably by pattern, so they are only flagged."""
    return EMAIL.sub("[EMAIL]", PHONE.sub("[PHONE]", text))


TEST_TICKET = re.compile(r"\btest(ing)?\b|pls ignore", re.IGNORECASE)

# ------------------------------------------------------------------ tables

SCHEMA = """
DROP TABLE IF EXISTS tickets;
DROP TABLE IF EXISTS tickets_quarantine;

CREATE TABLE tickets (
    ticket_id          text PRIMARY KEY,
    source_file        text NOT NULL,
    created_at         timestamptz NOT NULL,
    channel            text,
    customer_id        text,
    order_id           integer,
    order_id_source    text,          -- 'field', 'body' (recovered from text) or NULL
    category           text NOT NULL,
    category_raw       text,
    subject            text,
    body               text,          -- original text, contains personal data: restrict access
    body_masked        text,          -- phones and emails masked: use this for LLMs
    agent_id           text,
    status             text NOT NULL,
    first_response_at  timestamptz,
    resolved_at        timestamptz,
    mentions_patient   boolean NOT NULL DEFAULT false,
    data_flags         text[] NOT NULL DEFAULT '{}'
);

CREATE TABLE tickets_quarantine (
    id          serial PRIMARY KEY,
    source_file text NOT NULL,
    line_no     integer NOT NULL,
    ticket_id   text,
    reason      text NOT NULL,
    raw         jsonb NOT NULL
);
"""

INDEXES = """
CREATE INDEX idx_tickets_order    ON tickets (order_id);
CREATE INDEX idx_tickets_customer ON tickets (customer_id);
CREATE INDEX idx_tickets_created  ON tickets (created_at);
CREATE INDEX idx_tickets_category ON tickets (category, status);
"""

COLUMNS = ["ticket_id", "source_file", "created_at", "channel", "customer_id", "order_id", "order_id_source",
           "category", "category_raw", "subject", "body", "body_masked", "agent_id", "status",
           "first_response_at", "resolved_at", "mentions_patient", "data_flags"]


# ------------------------------------------------------------------ pipeline

def transform(row: dict, src: dict) -> dict:
    """Turn one raw row into a clean ticket. Raises ValueError with a reason if it can't."""
    flags = []
    created = parse_time(row["created_at"], src["tz"])
    if created is None:
        raise ValueError("missing created_at")
    first = parse_time(row["first_response_at"], src["tz"])
    resolved = parse_time(row["resolved_at"], src["tz"])
    if first and first < created:
        flags.append("first_response_before_created")
        first = None                                    # impossible value: don't use it in metrics

    category = normalise_category(row["category"])
    if category is None:
        raise ValueError(f"unknown category '{row['category']}'")
    status = STATUS_MAP.get(row["status"].strip().lower())
    if status is None:
        raise ValueError(f"unknown status '{row['status']}'")

    body, repaired = repair_encoding(row["body"])
    if repaired:
        flags.append("encoding_repaired")
    order_id, order_src = find_order_id(row["order_id"], body)
    masked = mask_pii(body)
    if masked != body:
        flags.append("pii_masked")

    return {
        "ticket_id": row["ticket_id"].strip(), "source_file": src["file"], "created_at": created,
        "channel": row["channel"].strip().lower(), "customer_id": row[src["customer_col"]].strip() or None,
        "order_id": order_id, "order_id_source": order_src, "category": category,
        "category_raw": row["category"], "subject": row["subject"], "body": body, "body_masked": masked,
        "agent_id": row["agent_id"], "status": status, "first_response_at": first, "resolved_at": resolved,
        "mentions_patient": bool(PATIENT.search(body)), "data_flags": flags,
    }


def is_stale_copy(row: dict) -> bool:
    """Arjun's migration left stale copies: still Open/Pending, no resolved time, body ends in '[updated]'."""
    return row["body"].rstrip().endswith("[updated]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True, help="Folder holding tickets_2024.csv and tickets_2025.csv")
    args = ap.parse_args()
    kit = Path(args.kit)

    report = Counter()
    seen_rows = set()          # exact duplicates
    kept: dict[str, dict] = {} # ticket_id -> clean ticket
    quarantine = []

    for src in SOURCES:
        path = kit / src["file"]
        if not path.exists():
            sys.exit(f"Can't find {path}. Check the --kit path.")
        with open(path, encoding="utf-8", newline="") as f:
            for line_no, row in enumerate(csv.DictReader(f), start=2):
                report["raw rows"] += 1
                key = tuple(row.values())
                if key in seen_rows:
                    report["exact duplicates removed"] += 1
                    continue
                seen_rows.add(key)

                def reject(reason):
                    quarantine.append((src["file"], line_no, row.get("ticket_id"), reason,
                                       json.dumps(row, ensure_ascii=False)))
                    report[f"quarantined: {reason.split(' ')[0]}"] += 1

                if TEST_TICKET.search(row["subject"]) or TEST_TICKET.search(row["body"]):
                    reject("test_ticket")
                    continue
                if is_stale_copy(row):
                    reject("stale_duplicate")
                    continue
                try:
                    ticket = transform(row, src)
                except ValueError as e:
                    reject(f"invalid {e}")
                    continue
                if ticket["ticket_id"] in kept:
                    reject("duplicate_ticket_id")
                    continue
                kept[ticket["ticket_id"]] = ticket

    tickets = list(kept.values())
    report["tickets loaded"] = len(tickets)

    with psycopg.connect(DATABASE_URL) as conn, conn.cursor() as cur:
        cur.execute(SCHEMA)
        with cur.copy(f"COPY tickets ({', '.join(COLUMNS)}) FROM STDIN") as copy:
            for t in tickets:
                copy.write_row([t[c] for c in COLUMNS])
        with cur.copy("COPY tickets_quarantine (source_file, line_no, ticket_id, reason, raw) FROM STDIN") as copy:
            for q in quarantine:
                copy.write_row(q)
        cur.execute(INDEXES)
        conn.commit()

        # Report: what happened to every row, and the facts the data audit needs.
        cur.execute("""
            SELECT count(*) FILTER (WHERE order_id_source = 'field') AS order_from_field,
                   count(*) FILTER (WHERE order_id_source = 'body')  AS order_from_text,
                   count(*) FILTER (WHERE order_id IS NULL)          AS no_order,
                   count(*) FILTER (WHERE t.order_id IS NOT NULL AND o.ord_no IS NULL) AS order_not_in_db,
                   count(*) FILTER (WHERE 'pii_masked' = ANY(data_flags)) AS pii_masked,
                   count(*) FILTER (WHERE mentions_patient)          AS mentions_patient
            FROM tickets t LEFT JOIN legacy_orders o ON o.ord_no = t.order_id
        """)
        facts = dict(zip([d.name for d in cur.description], cur.fetchone()))

    accounted = report["tickets loaded"] + report["exact duplicates removed"] + len(quarantine)
    print("\nWhat happened to every row")
    for k in ["raw rows", "exact duplicates removed"] + sorted(k for k in report if k.startswith("quarantined")) + ["tickets loaded"]:
        print(f"  {k:<40}{report[k]:>10,}")
    print(f"  {'check: every row accounted for':<40}{'yes' if accounted == report['raw rows'] else 'NO'}")
    print("\nFacts for the data audit")
    labels = {"order_from_field": "order ID from the order_id column", "order_from_text": "order ID recovered from ticket text",
              "no_order": "no order ID found", "order_not_in_db": "order ID not found in legacy_orders",
              "pii_masked": "phone or email masked", "mentions_patient": "mentions a patient (check with legal)"}
    for k, label in labels.items():
        print(f"  {label:<40}{facts[k]:>10,}")


if __name__ == "__main__":
    main()
