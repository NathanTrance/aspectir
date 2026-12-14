"""Deterministic benchmark construction.

All query wording is template-generated from constraint signatures; the
generator never sees review text or qrels. LLM paraphrases are a separate,
later track (machine A only, teacher-tagged).

Relevance rule (binary, AND): a document is relevant iff *every* requested
(aspect, polarity) pair is present in its gold annotations. For aspect-only
constraints any polarity suffices. Partial satisfaction is NON-relevant in the
core task.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

from aspectir.benchmark.lexicon import AspectLexicon
from aspectir.ids import need_id_for, query_id_for
from aspectir.schemas import Constraint, DocAnnotations, Document, Query, Split

TEMPLATE_VERSION = "template_v1"

_SENT_WORD = {"positive": "positive", "negative": "negative", "neutral": "neutral"}
_NEG_OF = {"positive": "negative", "negative": "positive"}


@dataclass
class Signature:
    constraints: list[Constraint]
    kind: str  # aspect_only | single_aspect_polarity | two_aspect_same | two_aspect_conflict

    def key(self) -> tuple[tuple[str, str | None], ...]:
        return tuple(sorted((c.aspect, c.sentiment) for c in self.constraints))


def satisfies_all(ann: DocAnnotations, constraints: list[Constraint]) -> bool:
    """Gold AND-matching with explicit handling of multi-polarity aspects."""
    for c in constraints:
        pols = ann.polarities_for(c.aspect)
        if c.sentiment is None:
            if not pols:
                return False
        elif c.sentiment not in pols:
            return False
    return True


def enumerate_signatures(
    annotations: list[DocAnnotations],
    lexicon: AspectLexicon,
    *,
    max_aspects: int = 2,
) -> list[Signature]:
    """Enumerate supported signatures from the annotation inventory.

    Excludes same-aspect conflicting-polarity signatures (ambiguous semantics)
    and neutral-including conflicting pairs (conflict requires pos+neg).
    """
    pairs: set[tuple[str, str]] = set()
    for ann in annotations:
        for o in o_iter(ann):
            if o.aspect is not None:
                pairs.add((o.aspect, o.sentiment))

    signatures: list[Signature] = []
    seen: set[tuple[tuple[str, str | None], ...]] = set()

    for aspect in {a for a, _ in pairs}:
        sig = Signature([Constraint(aspect=aspect)], "aspect_only")
        if sig.key() not in seen:
            seen.add(sig.key())
            signatures.append(sig)
    for aspect, pol in sorted(pairs):
        sig = Signature([Constraint(aspect=aspect, sentiment=pol)], "single_aspect_polarity")
        if sig.key() not in seen:
            seen.add(sig.key())
            signatures.append(sig)

    if max_aspects >= 2:
        for (a1, p1), (a2, p2) in combinations(sorted(pairs), 2):
            if a1 == a2:
                continue  # ambiguous same-aspect conflicts excluded by design
            if p1 == p2:
                kind = "two_aspect_same"
            elif {p1, p2} == {"positive", "negative"}:
                kind = "two_aspect_conflict"
            else:
                continue
            sig = Signature(
                [Constraint(aspect=a1, sentiment=p1), Constraint(aspect=a2, sentiment=p2)], kind
            )
            if sig.key() not in seen:
                seen.add(sig.key())
                signatures.append(sig)

    return sorted(signatures, key=lambda s: (s.kind, s.key()))


def o_iter(ann: DocAnnotations):
    return ann.opinions


def render_template(sig: Signature) -> list[str]:
    """Two deterministic template variants per signature."""
    cs = sorted(sig.constraints, key=lambda c: c.aspect)
    if sig.kind == "aspect_only":
        a = cs[0].aspect
        return [
            f"Find reviews mentioning {a}.",
            f"Reviews with opinions about {a}.",
        ]
    if sig.kind == "single_aspect_polarity":
        c = cs[0]
        w = _SENT_WORD[c.sentiment]
        return [
            f"Find reviews with {w} opinions about {c.aspect}.",
            f"{w} {c.aspect}",
        ]
    if sig.kind == "two_aspect_same":
        w = _SENT_WORD[cs[0].sentiment]
        a1, a2 = cs[0].aspect, cs[1].aspect
        return [
            f"Find {w} {a1} and {w} {a2}.",
            f"Reviews praising both {a1} and {a2}.",
        ]
    # two_aspect_conflict
    pos = next(c for c in cs if c.sentiment == "positive")
    neg = next(c for c in cs if c.sentiment == "negative")
    return [
        f"Great {pos.aspect} but poor {neg.aspect}.",
        f"Find {pos.aspect} praised while {neg.aspect} is criticized.",
    ]


def signature_queries(
    sig: Signature,
    *,
    dataset: str,
    split: Split,
    domain: str,
    need_index: int,
) -> list[Query]:
    texts = render_template(sig)
    return [
        Query(
            query_id=query_id_for(dataset, split, need_index, vi),
            need_id=need_id_for(domain, sig.constraints),
            dataset=dataset,
            split=split,
            text=texts[vi],
            constraints=sig.constraints,
            type=sig.kind,
            variant=f"template_{vi + 1}",
            provenance=TEMPLATE_VERSION,
        )
        for vi in range(len(texts))
    ]


@dataclass
class SplitBenchmark:
    dataset: str
    domain: str
    split: Split
    documents: list[Document] = field(default_factory=list)
    annotations: list[DocAnnotations] = field(default_factory=list)
    queries: list[Query] = field(default_factory=list)
    qrels: list[tuple[str, str, int]] = field(default_factory=list)
    excluded_needs: dict[str, int] = field(default_factory=dict)  # need_id -> positives count
    sparsity_notes: list[str] = field(default_factory=list)


def build_benchmark(
    *,
    dataset: str,
    domain: str,
    split: Split,
    documents: list[Document],
    annotations: list[DocAnnotations],
    lexicon: AspectLexicon,
    min_positives: int = 1,
    target_positives: int = 3,
) -> SplitBenchmark:
    ann_by_id = {a.doc_id: a for a in annotations}
    docs = [d for d in documents if d.split == split and d.synthetic is False]

    signatures = enumerate_signatures(
        [ann_by_id[d.doc_id] for d in docs if d.doc_id in ann_by_id], lexicon
    )

    out = SplitBenchmark(dataset=dataset, domain=domain, split=split, documents=docs,
                         annotations=[ann_by_id[d.doc_id] for d in docs if d.doc_id in ann_by_id])

    need_index = 0
    for sig in signatures:
        positives = [d.doc_id for d in docs if satisfies_all(ann_by_id.get(d.doc_id, DocAnnotations(doc_id=d.doc_id)), sig.constraints)]
        if len(positives) < min_positives:
            out.excluded_needs[need_id_for(domain, sig.constraints)] = len(positives)
            continue
        if len(positives) < target_positives:
            out.sparsity_notes.append(
                f"{need_id_for(domain, sig.constraints)}: only {len(positives)} positives (<{target_positives})"
            )
        need_index += 1
        for q in signature_queries(sig, dataset=dataset, split=split, domain=domain, need_index=need_index):
            out.queries.append(q)
            for did in sorted(positives):
                out.qrels.append((q.query_id, did, 1))

    return out
