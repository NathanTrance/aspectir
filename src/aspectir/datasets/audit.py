"""Split audits: exact-duplicate resolution, near-duplicate flags, leakage."""

from __future__ import annotations

from dataclasses import dataclass, field

from aspectir.ids import jaccard_tokens, text_hash
from aspectir.schemas import DocAnnotations, Document

NEAR_DUP_JACCARD = 0.90
HELD_OUT = ("dev", "test")


@dataclass
class AuditReport:
    removed_doc_ids: list[str] = field(default_factory=list)
    near_duplicates: list[tuple[str, str, float]] = field(default_factory=list)
    id_collisions: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "removed_doc_ids": self.removed_doc_ids,
            "near_duplicates": [
                {"a": a, "b": b, "jaccard": round(j, 3)} for a, b, j in self.near_duplicates
            ],
            "id_collisions": [list(p) for p in self.id_collisions],
            "warnings": self.warnings,
        }


def audit_splits(
    corpus: list[Document],
    annotations: list[DocAnnotations],
    *,
    dataset: str | None = None,
    near_dup_jaccard: float = NEAR_DUP_JACCARD,
) -> tuple[list[Document], list[DocAnnotations], AuditReport]:
    """Enforce split hygiene.

    1. doc_id appearing in two splits of the same dataset → hard error data.
    2. Exact normalized-text duplicates spanning train↔held-out → the TRAIN
       side is removed (held-out material never moves into training).
    3. Near-duplicates (Jaccard ≥ 0.90) across train↔held-out are flagged,
       reported, never silently removed.
    """
    report = AuditReport()

    scope = [d for d in corpus if dataset is None or d.dataset == dataset]
    others = [d for d in corpus if dataset is not None and d.dataset != dataset]

    # 1. id / split collision
    seen: dict[str, str] = {}
    for d in scope:
        if d.doc_id in seen and seen[d.doc_id] != d.split:
            report.id_collisions.append((d.doc_id, f"{seen[d.doc_id]}+{d.split}"))
        seen.setdefault(d.doc_id, d.split)

    # 2. exact duplicates across the train/held-out boundary
    held_hashes = {text_hash(d.text): d.doc_id for d in scope if d.split in HELD_OUT}
    remove: set[str] = set()
    for d in scope:
        if d.split == "train" and text_hash(d.text) in held_hashes:
            remove.add(d.doc_id)
            report.removed_doc_ids.append(d.doc_id)
            report.warnings.append(
                f"{d.doc_id}: exact duplicate of held-out {held_hashes[text_hash(d.text)]}; removed from train"
            )

    # 3. near-duplicate flags (train vs held-out, same dataset)
    train_docs = [d for d in scope if d.split == "train" and d.doc_id not in remove]
    held_docs = [d for d in scope if d.split in HELD_OUT]
    for t in train_docs:
        for h in held_docs:
            j = jaccard_tokens(t.text, h.text)
            if j >= near_dup_jaccard and text_hash(t.text) != text_hash(h.text):
                report.near_duplicates.append((t.doc_id, h.doc_id, j))

    kept_ids = {d.doc_id for d in scope if d.doc_id not in remove}
    new_corpus = [d for d in scope if d.doc_id in kept_ids] + others
    new_annotations = [a for a in annotations if a.doc_id in kept_ids]
    return new_corpus, new_annotations, report
