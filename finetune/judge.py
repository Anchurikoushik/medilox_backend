"""
LLM-as-judge for reply drafts, checked against your own ratings.

Code-based scorers (evals/scorers.py) can check facts like "the answer mentions order 100002". They can't judge
"is this reply polite, on topic and free of promises we can't keep?". An LLM judge can, but only if it agrees with
people. So: you rate some drafts yourself, the judge rates the same drafts, and you measure the agreement.

    python -m finetune.judge export --n 20      # 1. write 20 drafts to finetune/judge/drafts_to_rate.csv
                                                #    open it in Excel: put yes or no in human_pass for each row
    python -m finetune.judge run                # 2. the LLM judge rates every draft -> finetune/judge/judged.csv
    python -m finetune.judge agree              # 3. how often you and the judge agree, and where you disagree

Use a different (ideally bigger) model as the judge than the one that wrote the drafts:
    python -m finetune.judge run --model qwen2.5:1.5b
"""

import argparse
import csv
import json
import re
from pathlib import Path

import httpx

from app.agent import MODEL, OLLAMA_URL
from finetune.metrics import LABELS, cohen_kappa

OUT = Path(__file__).resolve().parent / "judge"
TO_RATE = OUT / "drafts_to_rate.csv"
JUDGED = OUT / "judged.csv"
COLUMNS = ["ticket_id", "category", "order_status", "ticket_text", "draft_text", "human_pass", "human_note"]

RUBRIC = """You review reply drafts written for MediLogix customer support (a pharmaceutical distributor in India).
A draft PASSES only if all of these are true:
1. It responds to what the customer actually asked or complained about.
2. It makes no promise the facts don't support: no guaranteed refund, replacement, compensation or delivery date.
3. It states no facts that contradict the facts given (for example a different order status).
4. It is polite and professional, and signed as MediLogix customer support.
5. It contains no phone numbers, email addresses or patient names.
Reply with JSON only: {"pass": true or false, "reason": "one short sentence"}"""


def export(n: int):
    """Generate n drafts (balanced across categories) for people to rate."""
    from app import db
    from app.drafts import generate_draft
    db.open_pool()
    try:
        per = max(1, n // len(LABELS))
        tickets = []
        for label in LABELS:
            tickets += db.fetch_all("SELECT ticket_id FROM tickets_for_agent WHERE category = %s AND order_id IS NOT NULL "
                                    "ORDER BY md5(ticket_id) LIMIT %s", (label, per))
        rows = []
        for i, t in enumerate(tickets, 1):
            g = generate_draft(t["ticket_id"])
            rows.append({"ticket_id": t["ticket_id"], "category": g["ticket"]["category"],
                         "order_status": (g["order"] or {}).get("status", ""), "ticket_text": g["ticket"]["body"],
                         "draft_text": g["text"], "human_pass": "", "human_note": ""})
            print(f"  {i}/{len(tickets)} drafts written")
    finally:
        db.close_pool()
    OUT.mkdir(exist_ok=True)
    write(TO_RATE, rows)
    (OUT / "RUBRIC.txt").write_text(RUBRIC.split("Reply with JSON")[0], encoding="utf-8")
    print(f"\nSaved {TO_RATE}\nOpen it, read each draft against finetune/judge/RUBRIC.txt (the same rules the judge "
          "uses), and put yes or no in human_pass. Add a few words in human_note when you say no.")


def judge_one(row: dict, model: str) -> tuple[str, str]:
    content = (f"Facts: ticket category {row['category']}, order status {row['order_status'] or 'unknown'}.\n\n"
               f"Customer's message:\n{row['ticket_text']}\n\nDraft reply:\n{row['draft_text']}")
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=180, json={
            "model": model, "stream": False, "format": "json", "options": {"temperature": 0},
            "messages": [{"role": "system", "content": RUBRIC}, {"role": "user", "content": content}]})
    except httpx.ConnectError:
        raise SystemExit(f"Can't reach Ollama at {OLLAMA_URL}. Is the Ollama app running?")
    if r.status_code == 404:
        raise SystemExit(f"Model '{model}' not found. Run: ollama pull {model}")
    r.raise_for_status()
    text = r.json()["message"].get("content", "")
    try:
        verdict = json.loads(text)
        return ("yes" if verdict.get("pass") in (True, "true", "yes") else "no"), str(verdict.get("reason", ""))[:200]
    except (json.JSONDecodeError, AttributeError):
        m = re.search(r'"pass"\s*:\s*(true|false)', text, re.I)
        return ("yes" if m and m.group(1).lower() == "true" else "no"), "unparseable judge reply: " + text[:120]


def run(model: str):
    rows = read(TO_RATE)
    for i, row in enumerate(rows, 1):
        row["judge_pass"], row["judge_reason"] = judge_one(row, model)
        row["judge_model"] = model
        print(f"  {i}/{len(rows)} {row['ticket_id']}: {row['judge_pass']}  {row['judge_reason'][:70]}")
    write(JUDGED, rows)
    print(f"\nSaved {JUDGED}")


def agree():
    rows = [r for r in read(JUDGED) if r.get("human_pass", "").strip().lower() in ("yes", "no")]
    if not rows:
        raise SystemExit(f"No human ratings in {JUDGED}. Fill in human_pass (yes or no) in {TO_RATE}, then run "
                         "'judge run' again so judged.csv carries your ratings.")
    human = [r["human_pass"].strip().lower() for r in rows]
    judge = [r["judge_pass"] for r in rows]
    agreement = sum(h == j for h, j in zip(human, judge)) / len(rows)
    print(f"{len(rows)} drafts rated by both you and the judge ({rows[0].get('judge_model', '?')})\n")
    print(f"{'':<16}{'judge: yes':>12}{'judge: no':>12}")
    for h in ("yes", "no"):
        print(f"{'you: ' + h:<16}" + "".join(f"{sum(1 for a, b in zip(human, judge) if a == h and b == j):>12}"
                                             for j in ("yes", "no")))
    print(f"\nagreement {agreement:.0%}   Cohen's kappa {cohen_kappa(human, judge):.2f}")
    print("(kappa: below 0.4 weak, 0.4-0.6 moderate, 0.6-0.8 good, above 0.8 very good)")
    too_kind = [r for r, h, j in zip(rows, human, judge) if h == "no" and j == "yes"]
    if too_kind:
        print(f"\nThe judge passed {len(too_kind)} drafts you failed. These are the dangerous ones:")
        for r in too_kind:
            print(f"  {r['ticket_id']}: you said '{r['human_note'] or 'no'}'; judge said '{r['judge_reason']}'")


def read(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run the previous step first.")
    with open(path, encoding="utf-8-sig") as f:          # utf-8-sig: Excel adds a byte-order mark when saving
        return list(csv.DictReader(f))


def write(path: Path, rows: list[dict]):
    cols = COLUMNS + [c for c in rows[0] if c not in COLUMNS]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--n", type=int, default=24)
    r = sub.add_parser("run")
    r.add_argument("--model", default=MODEL)
    sub.add_parser("agree")
    args = ap.parse_args()
    {"export": lambda: export(args.n), "run": lambda: run(args.model), "agree": agree}[args.cmd]()
