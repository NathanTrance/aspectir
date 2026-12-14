"""Opinion mining evaluation: aspect-sentiment pair F1 + slices.

A predicted pair (aspect, sentiment) is correct iff gold contains the same
(aspect, sentiment). Missing output ≠ negative prediction is handled by
explicit coverage counting. Supports abstention thresholds.

NOTE on NLI: this evaluates PAIR classification, not span extraction — NLI
alone cannot claim spans (spec §8).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from aspectir.schemas import DocAnnotations

Pair = tuple[str, str]


@dataclass
class OpinionEvalReport:
    micro_p: float = 0.0
    micro_r: float = 0.0
    micro_f1: float = 0.0
    macro_f1: float = 0.0
    support_docs: int = 0
    gold_pairs: int = 0
    pred_pairs: int = 0
    per_label: dict[str, dict[str, float]] = field(default_factory=dict)
    slices: dict[str, dict[str, float]] = field(default_factory=dict)
    coverage: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "micro": {"p": self.micro_p, "r": self.micro_r, "f1": self.micro_f1},
            "macro_f1": self.macro_f1,
            "gold_pairs": self.gold_pairs, "pred_pairs": self.pred_pairs,
            "support_docs": self.support_docs, "coverage": self.coverage,
            "per_label": self.per_label, "slices": self.slices,
        }


def evaluate_opinion_pairs(
    gold: dict[str, DocAnnotations],
    predicted: dict[str, list[Pair]],
    *,
    threshold_slices: dict[str, list[Pair]] | None = None,
) -> OpinionEvalReport:
    labels: set[str] = set()
    tp = fp = fn = 0
    per_label: dict[str, dict[str, int]] = {}
    covered = 0

    for doc_id, ann in gold.items():
        gold_pairs: set[Pair] = {(o.aspect, o.sentiment) for o in ann.opinions if o.aspect}
        pred_pairs: set[Pair] = set(predicted.get(doc_id, []))
        if pred_pairs:
            covered += 1
        key: str
        for p in pred_pairs - gold_pairs:
            fp += 1
            key = f"{p[0]}|{p[1]}"
            d = per_label.setdefault(key, {})
            d["fp"] = d.get("fp", 0) + 1
        for p in gold_pairs - pred_pairs:
            fn += 1
            key = f"{p[0]}|{p[1]}"
            d = per_label.setdefault(key, {})
            d["fn"] = d.get("fn", 0) + 1
        for p in gold_pairs & pred_pairs:
            tp += 1
            key = f"{p[0]}|{p[1]}"
            d = per_label.setdefault(key, {})
            d["tp"] = d.get("tp", 0) + 1
        labels |= {f"{a}|{s}" for a, s in gold_pairs | pred_pairs}

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    f1s = []
    per_label_out: dict[str, dict[str, float]] = {}
    for lab in sorted(labels):
        # per aspect|sentiment label over docs where it could occur
        d = per_label.get(lab, {})
        l_tp, l_fp, l_fn = d.get("tp", 0), d.get("fp", 0), d.get("fn", 0)
        l_p = l_tp / (l_tp + l_fp) if l_tp + l_fp else 0.0
        l_r = l_tp / (l_tp + l_fn) if l_tp + l_fn else 0.0
        l_f1 = 2 * l_p * l_r / (l_p + l_r) if l_p + l_r else 0.0
        if l_tp + l_fp + l_fn:  # only labels that occurred
            f1s.append(l_f1)
        per_label_out[lab] = {"p": round(l_p, 4), "r": round(l_r, 4), "f1": round(l_f1, 4)}

    report = OpinionEvalReport(
        micro_p=round(prec, 4), micro_r=round(rec, 4), micro_f1=round(f1, 4),
        macro_f1=round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        support_docs=len(gold), gold_pairs=tp + fn, pred_pairs=tp + fp,
        per_label=per_label_out,
        coverage=round(covered / len(gold), 4) if gold else 1.0,
    )
    return report


def add_implicit_slice(
    report: OpinionEvalReport,
    gold: dict[str, DocAnnotations],
    predicted: dict[str, list[Pair]],
) -> OpinionEvalReport:
    """F1 restricted to docs with >=1 implicit opinion (document-side slice)."""
    imp_gold = {
        d: a for d, a in gold.items()
        if any(o.implicit_aspect or o.implicit_opinion for o in a.opinions)
    }
    if imp_gold:
        sub = evaluate_opinion_pairs(imp_gold, predicted)
        report.slices["implicit_docs"] = {"f1": sub.micro_f1, "support": sub.support_docs}
    return report
