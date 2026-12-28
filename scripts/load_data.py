"""
Load the MediLogix data kit into Postgres.

    python scripts/load_data.py --kit "C:/path/to/MediLogix_data_kit/data"

What it does:
  1. Runs orders_dump.sql (creates and fills legacy_orders, exactly as the client sent it)
  2. Creates the customers table and loads customers.csv
  3. Creates the `orders` view, which maps the legacy column names to readable ones
  4. Adds indexes for the queries the API runs

Safe to run again: it drops and recreates everything.
"""

import argparse
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/medilogix")

CUSTOMERS_TABLE = """
DROP TABLE IF EXISTS customers CASCADE;
CREATE TABLE customers (
    customer_id   varchar(10) PRIMARY KEY,
    name          text NOT NULL,
    type          text,
    city          text,
    gstin         text,
    contact_phone text,
    contact_email text,
    onboarded_on  date
);
"""

# Schema mapping: legacy column -> what it means (from the profiling and Arjun's call).
ORDERS_VIEW = """
DROP VIEW IF EXISTS orders;
CREATE VIEW orders AS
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
FROM legacy_orders;
"""

INDEXES = """
CREATE INDEX IF NOT EXISTS idx_legacy_orders_cst_ref ON legacy_orders (cst_ref);
CREATE INDEX IF NOT EXISTS idx_legacy_orders_ord_dt  ON legacy_orders (ord_dt);
CREATE INDEX IF NOT EXISTS idx_legacy_orders_stat_cd ON legacy_orders (stat_cd);
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True, help="Folder holding orders_dump.sql and customers.csv")
    args = ap.parse_args()
    kit = Path(args.kit)
    for f in ("orders_dump.sql", "customers.csv"):
        if not (kit / f).exists():
            sys.exit(f"Can't find {kit / f}. Check the --kit path.")

    with psycopg.connect(DATABASE_URL) as conn, conn.cursor() as cur:
        print("1/4 Loading legacy_orders from orders_dump.sql ...")
        cur.execute("DROP VIEW IF EXISTS orders")   # the view depends on the table the dump recreates
        cur.execute((kit / "orders_dump.sql").read_text(encoding="utf-8"))

        print("2/4 Loading customers.csv ...")
        cur.execute(CUSTOMERS_TABLE)
        with open(kit / "customers.csv", "rb") as f, \
                cur.copy("COPY customers FROM STDIN WITH (FORMAT csv, HEADER true)") as copy:
            while chunk := f.read(1 << 16):
                copy.write(chunk)

        print("3/4 Creating the orders view (schema mapping) ...")
        cur.execute(ORDERS_VIEW)

        print("4/4 Adding indexes ...")
        cur.execute(INDEXES)
        conn.commit()

        cur.execute("SELECT count(*) FROM legacy_orders")
        n_orders = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM customers")
        n_customers = cur.fetchone()[0]
        print(f"Done: {n_orders:,} orders, {n_customers:,} customers.")


if __name__ == "__main__":
    main()
