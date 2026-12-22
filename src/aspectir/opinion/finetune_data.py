"""Build NLI fine-tuning data from gold train-split annotations.

Supervision policy (leakage-clean, no absence-assumptions):
- ENTAIL: every gold (sentence, aspect, polarity) → all decl-v2 hypothesis
  wordings of that polarity ("The food was good.", "The food was great.", …).
- CONTRADICTION: same aspect with the two OTHER polarities' wordings —
  gold-verified negatives (gold says food=positive, so "The food was bad."
  contradicts). Aspects NOT annotated for a sentence are NEVER used as
  negatives (missing annotation ≠ verified absence — spec §6 rule).
- Neutral handling: gold neutral → "okay/average" wording entails; "good"/"bad"
  wordings contradict (functionally: push non-entail probability down; the
  scorer only consumes entail prob).

Only train-split doc ids may enter (hard guard). Output: JSONL
{premise, hypothesis, label} with string labels mapped to the target model's
label2id at training time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from aspectir.io_utils import write_jsonl
from aspectir.opinion.nli import hypothesis_bank
from aspectir.pipeline import load_prepared_split

POLARITIES = ("positive", "negative", "neutral")


def build_nli_examples(
    *,
    prepared_dir: str | Path,
    dataset: str = "mams_acsa",
    split: str = "train",
) -> list[dict]:
    docs, anns, _, _ = load_prepared_split(prepared_dir, dataset, split)
    doc_text = {d.doc_id: d.text for d in docs}
    allowed_ids = set(doc_text)
    seen: set[tuple[str, str, str]] = set()
    out: list[dict] = []
    n_entail = n_contra = 0
    for ann in anns:
        if ann.doc_id not in allowed_ids:
            raise ValueError(f"annotation from wrong split leaked: {ann.doc_id}")
        premise = doc_text[ann.doc_id]
        gold_pol: dict[str, str] = {}
        for o in ann.opinions:
            if o.aspect and o.aspect not in gold_pol:
                gold_pol[o.aspect] = o.sentiment
        for aspect, pol in gold_pol.items():
            for h in hypothesis_bank(aspect, pol):
                key = (premise, h, "entailment")
                if key not in seen:
                    seen.add(key)
                    out.append({"premise": premise, "hypothesis": h, "label": "entailment"})
                    n_entail += 1
            for other in POLARITIES:
                if other == pol:
                    continue
                for h in hypothesis_bank(aspect, other):
                    key = (premise, h, "contradiction")
                    if key not in seen:
                        seen.add(key)
                        out.append({"premise": premise, "hypothesis": h, "label": "contradiction"})
                        n_contra += 1
    return out


def write_training_file(examples: list[dict], path: str | Path) -> dict:
    write_jsonl(path, examples)
    return {"examples": len(examples),
            "entailment": sum(1 for e in examples if e["label"] == "entailment"),
            "contradiction": sum(1 for e in examples if e["label"] == "contradiction")}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", default="data/prepared")
    ap.add_argument("--dataset", default="mams_acsa")
    ap.add_argument("--out", default="data/prepared/mams_acsa/train/nli_train.jsonl")
    args = ap.parse_args()
    ex = build_nli_examples(prepared_dir=args.prepared_dir, dataset=args.dataset)
    stats = write_training_file(ex, args.out)
    print(json.dumps(stats))
