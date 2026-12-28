"""Database connection pool.

One pool for the whole app: opening a new Postgres connection for every request is slow,
so the pool keeps a few open and lends them out. It is created when the app starts
and closed when it stops (see lifespan in main.py).
"""

import os

from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/medilogix")

_pool: ConnectionPool | None = None


def open_pool():
    global _pool
    _pool = ConnectionPool(
        conninfo=DATABASE_URL,
        open=True,
        min_size=1,
        max_size=5,
        kwargs={"row_factory": dict_row},  # rows come back as dicts: {"order_id": 100001, ...}
    )
    _pool.wait(timeout=10)  # fail fast at startup if the database is unreachable
    ensure_schema()


# The client's table stays as they sent it. This view gives its columns readable names.
ORDERS_VIEW = """
CREATE OR REPLACE VIEW orders AS
SELECT
    ord_no  AS order_id,
    cst_ref AS customer_id,
    ord_dt  AS ordered_at,      -- IST, no timezone stored
    dt2     AS dispatched_at,   -- IST; NULL when placed or cancelled
    stat_cd AS status_code,
    CASE stat_cd
        WHEN 1 THEN 'placed'
        WHEN 2 THEN 'shipped'
        WHEN 4 THEN 'delivered'
        WHEN 9 THEN 'cancelled'
        ELSE 'unknown'          -- code 7: nobody at MediLogix can explain it
    END     AS status,
    amt     AS amount_inr,
    wh_cd   AS warehouse,
    rmk     AS remark
FROM legacy_orders
"""


def ensure_schema():
    """Works with a database where only orders_dump.sql was loaded."""
    with _pool.connection() as conn:
        tables = {r["table_name"] for r in conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'")}
        if "legacy_orders" not in tables:
            raise RuntimeError("Table legacy_orders not found. Load orders_dump.sql first.")
        if "customers" not in tables:
            raise RuntimeError("Table customers not found. Load customers.csv: "
                               "python scripts/load_data.py --kit <path to the kit's data folder>")
        conn.execute(ORDERS_VIEW)
        if "tickets" in tables:
            conn.execute(TICKETS_FOR_AGENT_VIEW)
        conn.execute(DRAFTS_TABLE)


# What the LLM may see of a ticket: masked text only, never the raw body.
TICKETS_FOR_AGENT_VIEW = """
CREATE OR REPLACE VIEW tickets_for_agent AS
SELECT ticket_id, created_at, channel, customer_id, order_id, category, status,
       subject, body_masked AS body, first_response_at, resolved_at, mentions_patient
FROM tickets
"""

# Reply drafts wait here for a human. Nothing in this app sends a reply to a customer.
DRAFTS_TABLE = """
CREATE TABLE IF NOT EXISTS ticket_drafts (
    draft_id      serial PRIMARY KEY,
    ticket_id     text NOT NULL,
    draft_text    text NOT NULL,
    model         text NOT NULL,
    review_flags  text[] NOT NULL DEFAULT '{}',
    status        text NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'approved', 'rejected')),
    final_text    text,
    reviewer      text,
    review_note   text,
    created_at    timestamptz NOT NULL DEFAULT now(),
    reviewed_at   timestamptz
)
"""


def close_pool():
    if _pool:
        _pool.close()


def fetch_all(sql: str, params: dict | None = None) -> list[dict]:
    with _pool.connection() as conn:
        return conn.execute(sql, params or {}).fetchall()


def fetch_one(sql: str, params: dict | None = None) -> dict | None:
    with _pool.connection() as conn:   # the pool commits when the block ends without an error
        return conn.execute(sql, params or {}).fetchone()
