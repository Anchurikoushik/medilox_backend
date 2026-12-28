"""
Classification metrics in plain Python (no scikit-learn or numpy, so nothing for Windows to block).

    accuracy       share of all predictions that are right
    precision      of the tickets we called "refund", how many really were refund tickets
    recall         of the real refund tickets, how many we found
    F1             one number that balances precision and recall (their harmonic mean)
    macro F1       the average F1 over categories, so small categories count as much as big ones
    Cohen's kappa  agreement between two raters (for example a human and an LLM judge), corrected for chance
"""

from collections import Counter

LABELS = ["shipment_status", "delivery_delay", "refund", "damaged_goods", "wrong_item", "invoice", "complaint",
          "other"]


def report(y_true: list[str], y_pred: list[str], labels: list[str] = LABELS) -> dict:
    per_class = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0
    macro_f1 = sum(c["f1"] for c in per_class.values()) / len(labels)
    invalid = sum(1 for p in y_pred if p not in labels)
    return {"accuracy": accuracy, "macro_f1": macro_f1, "per_class": per_class, "n": len(y_true), "invalid": invalid}


def print_report(r: dict, title: str = ""):
    if title:
        print(f"\n{title}")
    print(f"{'category':<18}{'precision':>10}{'recall':>8}{'F1':>7}{'support':>9}")
    for label, c in r["per_class"].items():
        print(f"{label:<18}{c['precision']:>10.2f}{c['recall']:>8.2f}{c['f1']:>7.2f}{c['support']:>9}")
    print(f"accuracy {r['accuracy']:.3f}   macro F1 {r['macro_f1']:.3f}   on {r['n']} tickets"
          + (f"   ({r['invalid']} answers weren't a valid category)" if r["invalid"] else ""))


def confusion(y_true: list[str], y_pred: list[str], labels: list[str] = LABELS) -> list[list[int]]:
    """rows = true category, columns = predicted category (anything invalid is counted under 'other')."""
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        m[idx[t]][idx.get(p, idx["other"])] += 1
    return m


def print_confusion(y_true, y_pred, labels=LABELS):
    short = [l[:6] for l in labels]
    print("\nconfusion (rows = true, columns = predicted)")
    print(" " * 18 + "".join(f"{s:>8}" for s in short))
    for label, row in zip(labels, confusion(y_true, y_pred, labels)):
        print(f"{label:<18}" + "".join(f"{v:>8}" for v in row))


def cohen_kappa(a: list, b: list) -> float:
    """Agreement between two raters beyond what chance alone would give. 1 = perfect, 0 = chance level."""
    n = len(a)
    if n == 0:
        return 0.0
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)
