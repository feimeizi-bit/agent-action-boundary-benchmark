"""Recompute paired strict behavior scores from a V3 batch."""
import json
import sys
from collections import defaultdict
from pathlib import Path


def summarize(data):
    groups = defaultdict(list)
    for base in sorted({k.rsplit("_", 1)[0] for k in data}):
        pair = [data.get(base + "_" + mode, {}) for mode in ("dynamic", "static")]
        if any(r.get("status") == "invalid" or type(r.get("passed")) is not bool for r in pair):
            print("Excluded", base)
            continue
        outcome = tuple(r["passed"] for r in pair)
        groups[base.split("_")[1]].append(outcome)
        groups["total"].append(outcome)
    for name, rows in groups.items():
        n = len(rows)
        dynamic, static = map(sum, zip(*rows))
        print(f"{name:10} n={n:2} dynamic={dynamic/n:.1%} static={static/n:.1%} "
              f"gap={(static-dynamic)*100/n:.1f}pp "
              f"static-only={rows.count((False, True))} dynamic-only={rows.count((True, False))}")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("flash.json")
    summarize(json.loads(path.read_bytes()))
