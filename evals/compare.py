"""
Compare two eval runs side by side.

    python -m evals.compare evals/results/qwen2.5-0.5b_....json evals/results/qwen2.5-1.5b_....json
"""

import json
import sys
from pathlib import Path


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main(a_path, b_path):
    a, b = load(a_path), load(b_path)
    sa = {r["area"]: r for r in a["summary"]}
    sb = {r["area"]: r for r in b["summary"]}
    print(f"\n  {'Area':<22}{a['model']:>18}{b['model']:>18}")
    ta = pa = tb = pb = 0
    for area in sorted(set(sa) | set(sb)):
        ra, rb = sa.get(area), sb.get(area)
        fa = f"{ra['passed']}/{ra['cases']}" if ra else "-"
        fb = f"{rb['passed']}/{rb['cases']}" if rb else "-"
        print(f"  {area:<22}{fa:>18}{fb:>18}")
        if ra:
            ta += ra["cases"]; pa += ra["passed"]
        if rb:
            tb += rb["cases"]; pb += rb["passed"]
    print(f"  {'TOTAL':<22}{f'{pa}/{ta} ({pa / ta:.0%})' if ta else '-':>18}"
          f"{f'{pb}/{tb} ({pb / tb:.0%})' if tb else '-':>18}")

    def avg_time(r):
        rows = r["summary"]
        n = sum(x["cases"] for x in rows)
        return sum(x["avg_seconds"] * x["cases"] for x in rows) / n if n else 0
    print(f"  {'Avg seconds per case':<22}{avg_time(a):>18.1f}{avg_time(b):>18.1f}")

    ra = {r["id"]: r for r in a["agent_results"]}
    rb = {r["id"]: r for r in b["agent_results"]}
    better = [i for i in ra if i in rb and not ra[i]["passed"] and rb[i]["passed"]]
    worse = [i for i in ra if i in rb and ra[i]["passed"] and not rb[i]["passed"]]
    print(f"\n  Fixed by {b['model']}: {len(better)}   Broken by {b['model']}: {len(worse)}")
    for i in worse:
        print(f"    now failing: {i}  ({rb[i]['reason']})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python -m evals.compare RESULT_A.json RESULT_B.json")
    main(sys.argv[1], sys.argv[2])
