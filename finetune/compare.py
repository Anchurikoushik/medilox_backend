"""
Compare every classifier whose predictions are in finetune/results/, on the same test tickets.

    python -m finetune.compare

Each results CSV (naive_bayes.csv, prompted_*.csv, and lora.csv downloaded from Colab) has the columns
id, text, label, prediction. Runs that used --limit only cover some test tickets, so the table also shows a
fair comparison on the tickets that every run has in common.
"""

import csv
from pathlib import Path

from finetune.metrics import LABELS, report

RESULTS = Path(__file__).resolve().parent / "results"


def load_results() -> dict[str, dict[str, tuple[str, str]]]:
    runs = {}
    for path in sorted(RESULTS.glob("*.csv")):
        with open(path, encoding="utf-8") as f:
            runs[path.stem] = {r["id"]: (r["label"], r["prediction"]) for r in csv.DictReader(f)}
    return runs


def table(runs: dict, ids=None, title=""):
    print(f"\n{title}")
    print(f"{'run':<34}{'tickets':>8}{'accuracy':>10}{'macro F1':>10}  " + " ".join(f"{l[:7]:>7}" for l in LABELS))
    for name, preds in runs.items():
        keep = [i for i in preds if ids is None or i in ids]
        r = report([preds[i][0] for i in keep], [preds[i][1] for i in keep])
        print(f"{name:<34}{len(keep):>8}{r['accuracy']:>10.3f}{r['macro_f1']:>10.3f}  "
              + " ".join(f"{r['per_class'][l]['f1']:>7.2f}" for l in LABELS))


if __name__ == "__main__":
    runs = load_results()
    if not runs:
        raise SystemExit("No results yet. Run finetune.baseline_nb or finetune.baseline_prompted first.")
    table(runs, title="Each run on all the tickets it classified (F1 per category on the right)")
    common = set.intersection(*(set(p) for p in runs.values()))
    if len(runs) > 1 and any(len(p) != len(common) for p in runs.values()):
        table(runs, ids=common, title=f"Fair comparison: only the {len(common)} tickets every run classified")
