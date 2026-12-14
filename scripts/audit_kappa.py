#!/usr/bin/env python3
"""Compute human-vs-derived qrel agreement (+ Cohen's kappa) from a filled
audit sheet. Usage: python scripts/audit_kappa.py docs/review/qrel_audit_sheet.csv"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


def kappa(a: list[int], b: list[int]) -> float:
    assert len(a) == len(b)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    labels = sorted(set(a) | set(b))
    pe = sum(
        (sum(1 for x in a if x == l) / n) * (sum(1 for y in b if y == l) / n)
        for l in labels
    )
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main(path: str) -> int:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    human, derived, unsure, skipped = [], [], 0, 0
    disagreements = []
    for r in rows:
        j = (r.get("your_judgment (1=relevant, 0=not, U=unsure)") or "").strip()
        if j == "":
            skipped += 1
            continue
        d = int(r["derived_label (DO NOT EDIT)"])
        if j.upper() == "U":
            unsure += 1
            continue
        if j not in {"0", "1"}:
            print(f"bad judgment {j!r} in row {r['item_id']}", file=sys.stderr)
            return 2
        human.append(int(j))
        derived.append(d)
        if int(j) != d:
            disagreements.append({
                "item_id": r["item_id"], "query": r["query_text"],
                "doc": r["document_text"][:90], "human": int(j), "derived": d,
            })
    if not human:
        print("no judgments found — fill the your_judgment column", file=sys.stderr)
        return 3
    k = kappa(human, derived)
    agree = sum(x == y for x, y in zip(human, derived)) / len(human)
    out = {
        "judged": len(human), "unsure": unsure, "skipped": skipped,
        "raw_agreement": round(agree, 4), "cohens_kappa": round(k, 4),
        "disagreements": disagreements,
    }
    Path("docs/review/audit_result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k2: v for k2, v in out.items() if k2 != "disagreements"}, indent=2))
    print(f"disagreements: {len(disagreements)} (details in docs/review/audit_result.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "docs/review/qrel_audit_sheet.csv"))
