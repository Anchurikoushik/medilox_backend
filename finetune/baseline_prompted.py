"""
Baseline 2: ask the local LLM to classify each ticket, with a prompt and no training.

    python -m finetune.baseline_prompted --limit 160              # zero-shot, 20 tickets per category
    python -m finetune.baseline_prompted --shots 2 --limit 160    # few-shot: 2 examples per category in the prompt
    python -m finetune.baseline_prompted --model qwen2.5:1.5b     # a bigger model, if your laptop runs it

This is "prompting" in prompting vs RAG vs fine-tuning. It needs no training data at all (zero-shot), or a few
examples (few-shot). Compare its scores and speed with Naive Bayes and with the fine-tuned model.

Saves predictions to finetune/results/prompted_<model>_<shots>shot.csv for compare.py.
"""

import argparse
import random
import re
import time

import httpx

from app.agent import MODEL, OLLAMA_URL
from finetune.baseline_nb import load, save_predictions
from finetune.metrics import LABELS, print_confusion, print_report, report

DESCRIPTIONS = {
    "shipment_status": "asking where an order is or for tracking",
    "delivery_delay": "the order is late or the delivery date was missed",
    "refund": "asking for money back",
    "damaged_goods": "items arrived broken, leaking, or spoiled (including cold chain problems)",
    "wrong_item": "received a different product or quantity than ordered",
    "invoice": "about an invoice, bill, GST or payment amount",
    "complaint": "unhappy with service, staff or the company in general",
    "other": "anything else",
}


def build_prompt(text: str, examples: list[dict]) -> list[dict]:
    cats = "\n".join(f"- {k}: {v}" for k, v in DESCRIPTIONS.items())
    system = ("You classify customer support tickets for MediLogix, a pharmaceutical distributor in India. "
              "Tickets may be in English or Hinglish.\nCategories:\n" + cats +
              "\nReply with the category name only, exactly as written above.")
    messages = [{"role": "system", "content": system}]
    for ex in examples:
        messages += [{"role": "user", "content": ex["text"]}, {"role": "assistant", "content": ex["label"]}]
    return messages + [{"role": "user", "content": text}]


def parse(reply: str) -> str:
    """Find a category name in the model's reply. Small models add words, quotes or capitals."""
    r = reply.lower().replace(" ", "_")
    for label in sorted(LABELS, key=len, reverse=True):     # longest first, so 'delivery_delay' beats 'delay'
        if label in r:
            return label
    return "invalid"


def classify(text: str, examples: list[dict], model: str) -> str:
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=120, json={
            "model": model, "messages": build_prompt(text, examples), "stream": False,
            "options": {"temperature": 0, "num_predict": 10}})
    except httpx.ConnectError:
        raise SystemExit(f"Can't reach Ollama at {OLLAMA_URL}. Is the Ollama app running?")
    if r.status_code == 404:
        raise SystemExit(f"Model '{model}' not found. Run: ollama pull {model}")
    r.raise_for_status()
    return parse(r.json()["message"].get("content", ""))


def balanced(items: list[dict], n: int) -> list[dict]:
    """The first n/8 tickets of each category, so a small run still covers every category equally."""
    per = max(1, n // len(LABELS))
    picked = []
    for label in LABELS:
        picked += [x for x in items if x["label"] == label][:per]
    return picked


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=0, help="examples per category to include in the prompt")
    ap.add_argument("--limit", type=int, help="classify only this many test tickets (balanced across categories)")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()

    test = load("test")
    if args.limit:
        test = balanced(test, args.limit)
    rng = random.Random(1)
    train = load("train")
    examples = []
    for label in LABELS:
        examples += rng.sample([x for x in train if x["label"] == label], args.shots)
    rng.shuffle(examples)

    preds, start = [], time.time()
    for i, item in enumerate(test, 1):
        preds.append(classify(item["text"], examples, args.model))
        if i % 20 == 0:
            print(f"  {i}/{len(test)} tickets, {(time.time() - start) / i:.2f}s each")
    y = [x["label"] for x in test]
    print_report(report(y, preds), f"Prompted {args.model}, {args.shots}-shot, "
                                   f"{(time.time() - start) / len(test):.2f}s per ticket")
    print_confusion(y, preds)
    name = f"prompted_{re.sub(r'[^a-z0-9.]+', '_', args.model.lower())}_{args.shots}shot"
    save_predictions(name, test, preds)
