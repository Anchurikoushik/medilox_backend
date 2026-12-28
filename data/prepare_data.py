"""
Build train, validation and test sets for ticket-category classification, without leakage.

    python -m finetune.prepare_data

The task: given a ticket's text, predict its category (refund, invoice, damaged_goods, ...).

Two traps this script avoids, and prints so you can see them:
  1. The subject line gives the answer away. There are only 24 distinct subjects ("Refund request",
     "Invoice request"...). A model trained on subjects learns nothing useful. We use the ticket body only.
  2. Template leakage. Many tickets are the same sentence with a different order number. If one copy lands in
     training and another in the test set, the test only checks memory. We group tickets by their text with
     numbers and names removed, and keep each group entirely in one split.

Output (finetune/data/): train.jsonl, val.jsonl, test.jsonl, one {"id", "text", "label"} per line.
The test set has the same number of tickets per category, so per-category scores are comparable.
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from app import db
from finetune.metrics import LABELS

OUT = Path(__file__).resolve().parent / "data"
SEED = 7


def template_key(text: str) -> str:
    """The ticket text with IDs, numbers and masked fields removed: tickets with the same key are 'the same ticket'."""
    t = text.lower()
    t = re.sub(r"\[(phone|email|name)\]", " ", t)
    t = re.sub(r"patient name:.*?(\.|$)", " ", t)
    t = re.sub(r"(ml-|#|tkt-)?\d+", " ", t)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", t)).strip()


def main(argv=None, write_files=True):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-per-class", type=int, default=400)
    ap.add_argument("--val-per-class", type=int, default=50)
    ap.add_argument("--test-per-class", type=int, default=100)
    args = ap.parse_args(argv)

    db.open_pool()
    try:
        rows = db.fetch_all("SELECT ticket_id, subject, body, category FROM tickets_for_agent "
                            "WHERE body IS NOT NULL AND body <> '' ORDER BY ticket_id")
    finally:
        db.close_pool()
    print(f"{len(rows):,} tickets with text")

    subjects = defaultdict(set)
    for r in rows:
        subjects[r["subject"]].add(r["category"])
    giveaway = sum(1 for cats in subjects.values() if len(cats) == 1)
    print(f"Trap 1: {len(subjects)} distinct subjects, {giveaway} of them always mean one category. "
          "Using the body only.")

    rng = random.Random(SEED)
    by_label = defaultdict(lambda: defaultdict(list))         # label -> template key -> tickets
    for r in rows:
        by_label[r["category"]][template_key(r["body"])].append(r)
    n_keys = sum(len(v) for v in by_label.values())
    print(f"Trap 2: {len(rows):,} tickets but only {n_keys:,} distinct templates once IDs are removed.")

    # What a naive random split would have leaked
    sample = rng.sample(rows, min(20000, len(rows)))
    half = len(sample) // 2
    train_keys = {template_key(r["body"]) for r in sample[:half]}
    leaked = sum(1 for r in sample[half:] if template_key(r["body"]) in train_keys)
    print(f"        With a random split, {leaked / (len(sample) - half):.0%} of test tickets would have a twin "
          "in training. Splitting by template instead.")

    labels_of = defaultdict(set)
    for label, keys in by_label.items():
        for k in keys:
            labels_of[k].add(label)
    mixed = sum(1 for v in labels_of.values() if len(v) > 1)
    print(f"Note:   {mixed} templates appear under more than one category. Some labels are inconsistent, as in "
          "most real data, so no model can score 100%.")

    splits = {"train": [], "val": [], "test": []}
    wanted = {"test": args.test_per_class, "val": args.val_per_class, "train": args.train_per_class}
    held_out = set()                                   # template keys used by val or test, in any category
    for split in ("test", "val"):
        for label in LABELS:
            keys = [k for k in by_label[label] if k not in held_out]
            rng.shuffle(keys)
            for k in keys[:wanted[split]]:             # one ticket per template
                held_out.add(k)
                t = rng.choice(by_label[label][k])
                splits[split].append({"id": t["ticket_id"], "text": t["body"], "label": label})
    for label in LABELS:
        rest = [t for k, ts in by_label[label].items() if k not in held_out for t in ts]
        rng.shuffle(rest)
        splits["train"] += [{"id": t["ticket_id"], "text": t["body"], "label": label}
                            for t in rest[:wanted["train"]]]

    if write_files:
        OUT.mkdir(exist_ok=True)
    for split, items in splits.items():
        rng.shuffle(items)
        if not write_files:
            continue
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        counts = defaultdict(int)
        for item in items:
            counts[item["label"]] += 1
        print(f"{split:>5}: {len(items):>5} tickets  " + "  ".join(f"{l}={counts[l]}" for l in LABELS))

    train_keys = {template_key(x["text"]) for x in splits["train"]}
    overlap = sum(1 for x in splits["test"] if template_key(x["text"]) in train_keys)
    print(f"Check: {overlap} test tickets share a template with training (should be 0).")
    if write_files:
        print(f"Saved to {OUT}")
    return splits


if __name__ == "__main__":
    main()
