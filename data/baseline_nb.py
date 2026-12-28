"""
Baseline 1: a classic Naive Bayes classifier, about 40 lines of plain Python. No LLM, no GPU.

    python -m finetune.baseline_nb

Always try the simplest thing before fine-tuning a language model. If a word-counting model already gets most
categories right, an LLM has to beat it by enough to justify its cost. Naive Bayes counts which words appear in
each category's training tickets, then picks the category whose words best match a new ticket.

Saves predictions to finetune/results/naive_bayes.csv for compare.py.
"""

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from finetune.metrics import LABELS, print_confusion, print_report, report

HERE = Path(__file__).resolve().parent


def load(split: str) -> list[dict]:
    path = HERE / "data" / f"{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run first: python -m finetune.prepare_data")
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", text.lower())       # Hinglish and English words; numbers dropped
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]   # single words and word pairs


class NaiveBayes:
    def fit(self, texts, labels):
        self.word_counts = defaultdict(Counter)
        self.label_counts = Counter(labels)
        for text, label in zip(texts, labels):
            self.word_counts[label].update(tokens(text))
        self.vocab = {w for c in self.word_counts.values() for w in c}
        self.totals = {l: sum(c.values()) for l, c in self.word_counts.items()}
        return self

    def predict(self, text: str) -> str:
        n = sum(self.label_counts.values())
        best, best_score = None, -math.inf
        for label in self.label_counts:
            score = math.log(self.label_counts[label] / n)
            for w in tokens(text):
                # add-one smoothing: a word never seen in this category doesn't make the score zero
                score += math.log((self.word_counts[label][w] + 1) / (self.totals[label] + len(self.vocab)))
            if score > best_score:
                best, best_score = label, score
        return best


def save_predictions(name: str, test: list[dict], preds: list[str]):
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "text", "label", "prediction"])
        for item, p in zip(test, preds):
            w.writerow([item["id"], item["text"], item["label"], p])
    print(f"Saved finetune/results/{name}.csv")


if __name__ == "__main__":
    train, test = load("train"), load("test")
    model = NaiveBayes().fit([x["text"] for x in train], [x["label"] for x in train])
    preds = [model.predict(x["text"]) for x in test]
    y = [x["label"] for x in test]
    print_report(report(y, preds, LABELS), f"Naive Bayes, trained on {len(train)} tickets")
    print_confusion(y, preds)
    save_predictions("naive_bayes", test, preds)
