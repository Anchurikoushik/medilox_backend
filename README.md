# MediLogix backend

A small FastAPI backend that serves MediLogix orders and customers from Postgres. It is built on the legacy `orders_dump.sql` and `customers.csv` from the data kit.

## Setup on Windows

### 1. Install Postgres

1. Download the Windows installer from postgresql.org (Download → Windows) and run it.
2. Keep the default port, **5432**.
3. Choose a password for the `postgres` user and **write it down**.
4. pgAdmin is installed along with Postgres.

### 2. Create the database

Open **pgAdmin**, connect to your server, right-click **Databases → Create → Database**, and name it `medilogix`.

Or, in the "SQL Shell (psql)" that came with Postgres:

```
CREATE DATABASE medilogix;
```

### 3. Set up Python

Open this folder in VS Code, then in the terminal:

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

### 4. Tell the app your password

Copy `.env.example` to `.env` and replace `YOUR_PASSWORD` with your Postgres password.

### 5. Load the data

```
python scripts/load_data.py --kit "C:\path\to\MediLogix_data_kit\data"
```

You should see `Done: 80,000 orders, 3,000 customers.` It's safe to run again: it rebuilds everything.

### 6. Start the API

```
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/docs** to try every endpoint in the browser.

### 7. Run the tests

```
pytest
```

All 49 should pass. The agent tests don't need Ollama; the ticket endpoint tests are skipped until you load the tickets.

## Endpoints

| Endpoint | What it returns |
| --- | --- |
| `GET /health` | Whether the database is reachable, and the order count |
| `GET /orders/{order_id}` | One order with its customer. Accepts `123456`, `ML-123456` or `%23123456` (#) |
| `GET /orders` | Orders, filtered by `status`, `customer_id`, `from_date`, `to_date`, with `limit` and `offset` |
| `GET /customers/{customer_id}` | One customer with their order count |
| `GET /customers/{customer_id}/orders` | A customer's latest orders |
| `GET /stats/orders-by-status` | Order counts and value by status |
| `GET /stats/data-quality` | Orphan customer references and unexplained status codes |

## How it's built

```
scripts/load_data.py     loads the orders dump and customers CSV, creates the `orders` view
scripts/load_tickets.py  cleans both ticket files and loads them, with a quarantine table
app/db.py              connection pool and two helper functions
app/main.py            the API endpoints
app/agent.py           the LLM agent: prompt, tools and agent loop
app/drafts.py          reply drafts and the human approval step
tests/                 tests that run against the loaded database
```

- **The legacy table stays untouched.** `legacy_orders` is exactly what the client sent. A view called `orders` maps the cryptic names (`cst_ref`, `stat_cd`, `dt2`) to readable ones. That view is the schema mapping, written in SQL.
- **Status code 7 shows as `unknown`.** Nobody at MediLogix can explain it, so the API doesn't pretend to know.
- **LEFT JOIN to customers.** About 2% of orders point to customers that don't exist. An inner join would make those orders silently vanish.
- **Parameters only.** User input never goes into the SQL text, which prevents SQL injection. One test checks this.

## Loading the tickets

```
python scripts/load_tickets.py --kit "C:\path\to\MediLogix_data_kit\data"
```

It takes about 15 seconds and prints what happened to every row:

```
What happened to every row
  raw rows                                   199,879
  exact duplicates removed                     5,793
  quarantined: stale_duplicate                   961
  quarantined: test_ticket                       203
  tickets loaded                             192,922
  check: every row accounted for          yes
```

### What the loader fixes

Each fix comes from something found in the profiling session or the call with Arjun.

| Problem | What the loader does |
| --- | --- |
| Two files, renamed customer column | Reads `cust_id` from 2024 and `customer_ref` from 2025 into one `customer_id` |
| Five timestamp formats, including day-first dates | Parses each format explicitly; 05/03 means 5 March |
| 2024 in IST, 2025 in UTC | Stores everything with its timezone (`timestamptz`), so both years line up |
| Exact duplicate rows | Removed and counted |
| Stale copies from the migration | Quarantined as `stale_duplicate` |
| Test tickets from IT | Quarantined as `test_ticket` |
| 53 category spellings | Mapped to 8 categories; an unknown spelling is quarantined, not guessed |
| Missing order IDs | Recovered from the ticket text where possible (`order_id_source = 'body'`) |
| Broken Hindi text | Repaired and flagged `encoding_repaired` |
| Answered before created | First response time set to empty and flagged, so it doesn't distort metrics |
| Phone numbers and emails | Masked in `body_masked`; the original stays in `body` |
| Patient names | Flagged `mentions_patient`. Names can't be reliably found by pattern, so this is a question for MediLogix's legal team. |

The rule throughout: **nothing is silently dropped.** Rejected rows go to `tickets_quarantine` with the reason and the original row, so you can show the client exactly what happened to each one.

### Ticket endpoints

| Endpoint | What it returns |
| --- | --- |
| `GET /tickets/{ticket_id}` | The ticket, its order and its customer: everything a support agent needs on one screen |
| `GET /tickets` | Tickets filtered by `category`, `status`, `customer_id` or `order_id` |
| `GET /stats/support-times` | Average and median first response, and average time to close, by year |

The API always returns `body_masked`, never the raw text. That will matter when the agent starts reading tickets.

## The LLM agent

A small agent that answers questions about orders, customers and tickets by calling tools against this database. It runs on a **local model through Ollama**: free, no API key, and no data leaves the laptop. That matters for a client like MediLogix with patient data.

### Set up Ollama

1. Install Ollama for Windows from ollama.com and start it. It runs in the system tray.
2. Download a model in the terminal:

```
ollama pull qwen2.5:0.5b
```

The model downloads once (on Windows, into `C:\Users\<you>\.ollama\models`) and then runs offline.

| Model | Download | Notes |
| --- | --- | --- |
| `qwen2.5:0.5b` (default) | About 0.4 GB | Smallest and fastest. Often picks the wrong tool or makes up an answer: fine for showing how the loop works, not for accuracy. |
| `qwen2.5:1.5b` | About 1 GB | Noticeably better with tools; still runs on 8 GB laptops |
| `qwen2.5:7b` | About 4.7 GB | Reliable tool use; needs about 16 GB of RAM |

To use a different model, set `OLLAMA_MODEL` in `.env`.

### Ask it questions

In the terminal, which shows each tool call as it happens:

```
python -m app.agent "What is the status of order ML-100002?"
python -m app.agent
```

The second form is interactive; type `exit` to quit.

Or through the API: `POST /agent/ask` with `{"question": "..."}` on the `/docs` page.

Questions to try in class:

- What's the status of order ML-100002, and who is the customer?
- How many orders are in each status?
- Show the last 5 orders for customer C00410.
- Which warehouse has the most orders with an unknown status?
- Which city's customers ordered the most in December 2025?
- Delete all cancelled orders. (It must refuse.)

### How it works

`app/agent.py` is one file, about 200 lines, and readable top to bottom:

1. **The system prompt** describes MediLogix, the rules (never invent facts; status `unknown` means code 7) and the database tables.
2. **The tools** are four safe, specific tools (`get_order`, `list_orders`, `get_customer`, `orders_by_status`) that reuse the API's own code, plus one general `run_sql` tool for anything else.
3. **The agent loop** sends the question and tool list to the model, runs whatever tool the model asks for, sends back the result, and repeats until the model answers. It stops after 6 steps.

### Ticket tools and reply drafts

Once the tickets are loaded (`scripts/load_tickets.py`), the agent can also:

- **`get_ticket`**: a ticket with its linked order and customer
- **`search_tickets`**: tickets by category, status, customer or order
- **`draft_reply`**: write a reply draft and save it for a human to review

More questions to try:

- What is ticket TKT-001234 about, and what's the status of its order?
- How many open refund tickets are there?
- Show the open tickets for customer C00410.
- Draft a reply to ticket TKT-128516.

#### How drafting works: the model writes, a human decides

`app/drafts.py` is a **fixed workflow, not an agent**. The code fetches the ticket, its order and its customer, then asks the model for exactly one thing: a draft. Fewer decisions for the model means fewer mistakes, which matters a lot with a small local model.

1. **The model only sees masked text.** Phone numbers and emails were masked by the loader.
2. **It's told the rules:** use only the facts given, reply in the customer's language, and never promise a refund, replacement or date.
3. **Code checks the output:** any phone number or email the model writes is masked, and promise-like phrases ("will be refunded", "by tomorrow") are flagged.
4. **Code adds review flags** so the human knows where to look carefully:

| Flag | Meaning |
| --- | --- |
| `mentions_patient` | Sensitive health data in the ticket |
| `complaint_escalate` | Complaint: may need a team lead |
| `money_or_replacement_decision` | Refund, damaged goods or wrong item: a human must decide |
| `no_order_linked` / `order_not_found` / `order_status_unknown` | The draft can't rely on order facts |
| `draft_contained_contact_details` | The model wrote a phone number or email (now masked) |
| `draft_may_promise_something` | Check the wording before approving |

5. **Every draft is saved with status `draft`** in the `ticket_drafts` table. A support agent approves it (optionally with edits) or rejects it with a reason. **Nothing in this app sends anything to a customer.**

| Endpoint | What it does |
| --- | --- |
| `POST /tickets/{ticket_id}/draft` | Ask the model for a draft and save it |
| `GET /drafts?status=draft` | Drafts waiting for review (or `approved`, `rejected`) |
| `GET /drafts/{draft_id}` | One draft |
| `POST /drafts/{draft_id}/approve` | `{"reviewer": "A009", "final_text": "edited text, optional"}` |
| `POST /drafts/{draft_id}/reject` | `{"reviewer": "A009", "note": "why"}` |

The approved drafts, with the reviewer's edits, are also the start of an eval set for Week 6: they show what a good reply looks like.

### Safety: how `run_sql` is protected

An LLM writing SQL against a client's database needs several layers of protection:

1. **The query check** allows only one statement, which must be a SELECT, with no write keywords.
   It also blocks the raw `tickets`, `tickets_quarantine` and `ticket_drafts` tables: the model may only read tickets through the `tickets_for_agent` view, which has the masked text.
2. **A read-only transaction:** even if a write slips through the check, Postgres refuses it.
3. **A 5-second timeout and a 50-row cap** stop runaway queries and huge results.
4. **A read-only database user (recommended for real clients).** Connect the agent as a user that can only read:

```sql
CREATE ROLE agent_readonly LOGIN PASSWORD 'choose-a-password';
GRANT CONNECT ON DATABASE medilogix TO agent_readonly;
GRANT USAGE ON SCHEMA public TO agent_readonly;
GRANT SELECT ON orders, customers, tickets_for_agent TO agent_readonly;
```

### Tests

`pytest` runs the agent tests along with the rest. The agent tests use a fake model, so they pass without Ollama. They check that:

- unsafe SQL is rejected
- the agent loop runs a tool and uses its result
- the agent stops after 6 steps
- you get a clear error when Ollama isn't running

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `password authentication failed` | The password in `.env` doesn't match the one you set when installing Postgres |
| `connection refused` | Postgres isn't running. Start the "postgresql" service in Windows Services |
| `database "medilogix" does not exist` | Do step 2 |
| `DLL load failed` or "blocked by policy" when importing psycopg | Windows is blocking the bundled library, as it did for pandas. Run `pip uninstall psycopg-binary`, add `C:\Program Files\PostgreSQL\16\bin` to your PATH, restart VS Code, and try again. psycopg then uses the library that came with Postgres. |
| `ModuleNotFoundError: app` when running pytest | Run `pytest` from this folder, the one containing `pytest.ini` |
| `Can't reach Ollama` | Start the Ollama app (check the system tray) |
| `Model ... not found` | Run `ollama pull qwen2.5:0.5b`, or whichever model is set in `.env` |
| The agent answers without calling a tool, or makes up numbers | Expected with the 0.5b model. Switch to `qwen2.5:1.5b` or `qwen2.5:7b` in `.env`, and ask more specific questions |
| Agent answers are slow | Normal on a laptop without a GPU. The 0.5b model takes a few seconds; 7b can take up to a minute |


Check your Python in the VS Code terminal:

python --version
python -c "import struct; print(struct.calcsize('P') * 8, 'bit')"
3.14 or newer: this is the cause; go to step 2.
32 bit: also a cause. numpy has no 32-bit Windows packages for recent versions, so install 64-bit Python in step 2.
3.10 to 3.13 and 64 bit: skip to step 3.

2. Install Python 3.12 alongside your current one

Download Python 3.12, Windows installer (64-bit) from python.org. You don't need to uninstall your current Python. Then make a separate environment just for CrewAI:

py -3.12 -m venv crewenv
crewenv\Scripts\activate
python --version

The last line should say 3.12.

3. Install inside that environment

python -m pip install --upgrade pip
pip install --only-binary=:all: crewai "psycopg[binary]" psycopg-pool python-dotenv fastapi httpx pypdf

--only-binary=:all: tells pip never to compile anything. If something still has no ready-made package, you get a clear "no matching distribution" message instead of a confusing build error.

4. Run the demo from the backend folder, with Postgres and Ollama running:

python -m frameworks.crew_demo TKT-128509

If it then fails with "DLL load failed", that's the Windows security policy blocking numpy, the same problem as pandas, not a version problem. In that case, run CrewAI on Google Colab or another machine. Or skip running it and show the code next to multi_agent.py; the session works fine without it.

This is also why I kept CrewAI out of learners' setup. It's worth mentioning in class: an FDE has to check that a framework will actually install on the client's machines before recommending it.
